"""Rename C declarations and bound uses, with byte offsets from libclang 18."""
from collections import Counter
from ctypes import byref,c_uint
from clang import cindex
from pathlib import Path
import re
import subprocess

from clang.cindex import CursorKind as K, Index, TranslationUnit
from prepare import PRELUDE

ROOT=Path('runs/source_norm')
FILE='sample.c'
KINDS={K.FUNCTION_DECL:'func',K.PARM_DECL:'arg',K.VAR_DECL:'var',
       K.STRUCT_DECL:'struct',K.UNION_DECL:'union',K.FIELD_DECL:'field',
       K.TYPEDEF_DECL:'type',K.ENUM_DECL:'enum',K.ENUM_CONSTANT_DECL:'item'}
REFS={K.DECL_REF_EXPR,K.TYPE_REF,K.MEMBER_REF_EXPR,K.MEMBER_REF}
ARGS=['-std=gnu11','-isystem',subprocess.check_output(['gcc','-print-file-name=include'],text=True).strip()]
IDENT=re.compile(rb'[a-zA-Z_]\w*')


def header(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    tu=Index.create(True).parse('headers.h',ARGS+['-xc-header'],unsaved_files=[('headers.h',PRELUDE)],
                                options=TranslationUnit.PARSE_INCOMPLETE)
    errors=[str(d) for d in tu.diagnostics if d.severity>=3]
    if errors:
        raise RuntimeError(errors)
    tu.save(str(path))


def local(c):
    f=c.location.file
    return f is not None and f.name==FILE


class Normalizer:
    def __init__(self,pch):
        self.index=Index.create(True)
        self.args=ARGS+['-include-pch',str(pch)]
        # Protect even locally redeclared libc functions absent from PRELUDE.
        self.system=set()
        for lib in ('libc.so.6','libm.so.6'):
            path=subprocess.check_output(['gcc','-print-file-name='+lib],text=True).strip()
            symbols=subprocess.check_output(['nm','-D','--defined-only',path],text=True)
            self.system.update(line.split()[-1].partition('@')[0] for line in symbols.splitlines())

    def parse(self,src):
        tu=self.index.parse(FILE,self.args,unsaved_files=[(FILE,src)])
        if not any(d.severity>=3 for d in tu.diagnostics):
            return tu

    def normalize(self,src,symbols=None):
        tu=self.parse(src)
        if tu is None:
            return src,'parse'
        raw=src.encode()
        decls={}
        uses={}
        linked=set()
        for c in tu.cursor.walk_preorder():
            kind=c.kind
            if kind in KINDS:
                target=c.canonical
            elif kind in REFS and c.referenced:
                target=c.referenced.canonical
            else:
                continue
            if target.kind not in KINDS or not local(target):
                continue
            name=target.spelling
            if not name or not IDENT.fullmatch(name.encode()):
                continue
            if target.kind==K.FUNCTION_DECL and (name in self.system or name.startswith(
                    ('__builtin_','__sync_','__atomic_')) or target.location.offset==c.location.offset and kind in REFS):
                continue
            # Get the written argument location for macros like isalpha(x).
            written=c_uint()
            f=cindex.c_object_p()
            cindex.conf.lib.clang_getSpellingLocation(c.location,byref(f),None,None,byref(written))
            if not f or cindex.File(f).name!=FILE:
                return src,'indirect'
            offset=written.value
            token=IDENT.match(raw,offset)
            if not token or token[0]!=name.encode() or (offset and raw[offset-1:offset].isalnum()):
                # Macro expansions can point at the macro rather than its argument.
                return src,'indirect'
            key=(target.location.offset,target.kind.value)
            if target.kind==K.FUNCTION_DECL or (target.kind==K.VAR_DECL and
                    target.storage_class in (cindex.StorageClass.EXTERN,cindex.StorageClass.STATIC)):
                linked.add(key)
            decls[key]=(KINDS[target.kind],name)
            if offset in uses and uses[offset]!=key:
                return src,'ambiguous'
            uses[offset]=key
        # Avoid capture by any unmodified identifier, including macros and labels.
        reserved={m[0].decode() for m in IDENT.finditer(raw) if m.start() not in uses}
        counts=Counter()
        names={}
        for key,(prefix,old) in sorted(decls.items()):
            while prefix+str(counts[prefix]) in reserved:
                counts[prefix]+=1
            names[key]=prefix+str(counts[prefix])
            counts[prefix]+=1
        parts=[]
        pos=0
        for offset,key in sorted(uses.items()):
            parts.extend([raw[pos:offset],names[key].encode()])
            pos=offset+len(decls[key][1])
        out=b''.join(parts+[raw[pos:]]).decode()
        if out==src:
            return src,'unchanged'
        if self.parse(out) is None:
            return src,'recheck'
        if symbols is not None:
            mapping={}
            for key in sorted(linked):
                old=decls[key][1]
                if old in mapping and mapping[old]!=names[key]:
                    return src,'ambiguous'
                mapping[old]=names[key]
            symbols.update(mapping)
        return out,'normalized'


# Match symbol positions only. The same spelling may be a register, opcode,
# offset, or part of a different identifier. Never replace those globally.
SYMBOL=re.compile(r'(?P<lead><|\bR_X86_64_\w+[ \t]+|^(?:callq?|j\w+)[ \t]+\*?(?![a-fA-F0-9]+[ \t]+<))'
                  r'(?P<name>[A-Za-z_]\w*)(?=[.@+>\s-]|$)',re.M)


def assembly(asm,symbols):
    def replace(m):
        name=m['name']
        return m['lead']+symbols.get(name,name)
    return SYMBOL.sub(replace,asm)
