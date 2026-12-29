from tempfile import TemporaryDirectory
from pathlib import Path
from experiments.source_norm.normalize import Normalizer,header,assembly


def test_cases():
    with TemporaryDirectory() as tmp:
        p=Path(tmp)/'c.pch'
        header(p)
        norm=Normalizer(p)
        cases=[
            ('int invoke(int (*cb)(int),int x){return cb(x);}',
             'int func0(int (*arg0)(int),int arg1){return arg0(arg1);}'),
            ('int sum(void){int a[3]={1,2,3};return a[0]+a[2];}',
             'int func0(void){int var0[3]={1,2,3};return var0[0]+var0[2];}'),
            ('int foo(int a){int arg0=4;return a+arg0;}',
             'int func0(int arg0){int var0=4;return arg0+var0;}'),
            ('int check(int ch){return isalpha(ch);}',
             'int func0(int arg0){return isalpha(arg0);}'),
            ('int rec(int x){int y=x; {int x=3;y+=x;} return x?rec(x-1):y;}',
             'int func0(int arg0){int var0=arg0; {int var1=3;var0+=var1;} return arg0?func0(arg0-1):var0;}'),
            ('void f(char *s){char b[3]={0,1,2}; memcpy(b,s,2); printf("中文 s %s",b); /* s */}',
             'void func0(char *arg0){char var0[3]={0,1,2}; memcpy(var0,arg0,2); printf("中文 s %s",var0); /* s */}'),
            ('double calc(void){typedef struct Point {double x;} P; P p={.x=1.25e-3}; return p.x;}',
             'double func0(void){typedef struct struct0 {double field0;} type0; type0 var0={.field0=1.25e-3}; return var0.field0;}'),
            ('int api(int a); int call(int b){return api(b)+abs(b);}',
             'int func0(int arg0); int func1(int arg1){return func0(arg1)+abs(arg1);}'),
            ('int foo(int x){enum Kind{A=0x1}; union U{int v;} u; u.v=x;return u.v+A;}',
             'int func0(int arg0){enum enum0{item0=0x1}; union union0{int field0;} var0; var0.field0=arg0;return var0.field0+item0;}')]
        for before,after in cases:
            result=norm.normalize(before)
            assert result==(after,'normalized'),result
        mapping={}
        src='int jump(int n){extern int helper(int);return helper(n)+abs(n);}'
        assert norm.normalize(src,mapping)[0]=='int func0(int arg0){extern int func1(int);return func1(arg0)+abs(arg0);}'
        assert mapping=={'jump':'func0','helper':'func1'}
        asm='<jump>:\njne 8 <jump+0x8>\ncall helper@plt\n9: R_X86_64_PLT32 helper-0x4\ncall abs\ncall helper2'
        expected='<func0>:\njne 8 <func0+0x8>\ncall func1@plt\n9: R_X86_64_PLT32 func1-0x4\ncall abs\ncall helper2'
        assert assembly(asm,mapping)==expected
        # A real ExeBench function named ed jumps to the hexadecimal address ed.
        assert assembly('jmp ed <ed+0xb8>',{'ed':'func0'})=='jmp ed <func0+0xb8>'
        assert norm.normalize('int bad( {')[1]=='parse'


if __name__=='__main__':
    test_cases()
