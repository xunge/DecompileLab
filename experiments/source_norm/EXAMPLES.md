# ExeBench 源码和汇编同步改名示例

摘自本次训练候选，序号从 0 开始。源码完整展示，汇编节选入口、符号引用和重定位。

## _append_str（第 520 号）

原始

```c
static void *_append_str(uint8_t *ptr, const char *str)
{
    uint16_t len = strlen(str);

    memcpy(ptr, str, len);

    ptr += len;

    ((char *)ptr)[0] = '\0';

    return ++ptr;
}
```

```asm
<_append_str>:
call 4b <_append_str+0x16>
47: R_X86_64_PLT32 strlen-0x4
call 5c <_append_str+0x27>
58: R_X86_64_PLT32 memcpy-0x4
```

同步归一化后

```c
static void *func0(uint8_t *arg0, const char *arg1)
{
    uint16_t var0 = strlen(arg1);

    memcpy(arg0, arg1, var0);

    arg0 += var0;

    ((char *)arg0)[0] = '\0';

    return ++arg0;
}
```

```asm
<func0>:
call 4b <func0+0x16>
47: R_X86_64_PLT32 strlen-0x4
call 5c <func0+0x27>
58: R_X86_64_PLT32 memcpy-0x4
```

## to_real2f（第 1143 号）

原始

```c
inline static float to_real2f(uint32_t v)
{
  union {
      float f;
      uint32_t u;
  } x;
  x.u = 0x3f800000 | (v >> 9);
  return x.f - 1.0f;

}
```

```asm
<to_real2f>:
subss 0x0(%rip),%xmm0 # 79 <to_real2f+0x19>
75: R_X86_64_PC32 .LC0-0x4
```

同步归一化后

```c
inline static float func0(uint32_t arg0)
{
  union {
      float field0;
      uint32_t field1;
  } var0;
  var0.field1 = 0x3f800000 | (arg0 >> 9);
  return var0.field0 - 1.0f;

}
```

```asm
<func0>:
subss 0x0(%rip),%xmm0 # 79 <func0+0x19>
75: R_X86_64_PC32 .LC0-0x4
```

## getErrorStr（第 2506 号）

原始

```c
char *getErrorStr(int err) {
    static char *errMsgs[] = {
        "No error",
        "Internal Error"
    };
    return errMsgs[err];
}
```

```asm
<getErrorStr>:
lea 0x0(%rip),%rax # 6e <getErrorStr+0xe>
6a: R_X86_64_PC32 .data.rel.ro.local-0x4
```

同步归一化后

```c
char *func0(int arg0) {
    static char *var0[] = {
        "No error",
        "Internal Error"
    };
    return var0[arg0];
}
```

```asm
<func0>:
lea 0x0(%rip),%rax # 6e <func0+0xe>
6a: R_X86_64_PC32 .data.rel.ro.local-0x4
```

## expdev（第 7199 号）

原始

```c
float expdev(int *idum)

{
 float dum,ran1();

 do
  dum=ran1(idum);
 while (dum == 0.0);
 return -log(dum);
}
```

```asm
<expdev>:
call 7a <expdev+0x1a>
76: R_X86_64_PLT32 ran1-0x4
jp 85 <expdev+0x25>
je 70 <expdev+0x10>
call 8e <expdev+0x2e>
8a: R_X86_64_PLT32 log-0x4
xorps 0x0(%rip),%xmm0 # 9a <expdev+0x3a>
96: R_X86_64_PC32 .LC1-0x4
```

同步归一化后

```c
float func0(int *arg0)

{
 float var0,func1();

 do
  var0=func1(arg0);
 while (var0 == 0.0);
 return -log(var0);
}
```

```asm
<func0>:
call 7a <func0+0x1a>
76: R_X86_64_PLT32 func1-0x4
jp 85 <func0+0x25>
je 70 <func0+0x10>
call 8e <func0+0x2e>
8a: R_X86_64_PLT32 log-0x4
xorps 0x0(%rip),%xmm0 # 9a <func0+0x3a>
96: R_X86_64_PC32 .LC1-0x4
```

## f13（第 196842 号）

原始

```c
void f13(void){
 struct foo {int a; int b;};
 typedef struct foo named;
 named i;
 i.a = 'a';
 i.b = 'b';
 putchar(i.a);
 putchar(i.b);
}
```

```asm
<f13>:
mov 0x0(%rip),%rsi # 6f <f13+0xf>
6b: R_X86_64_PC32 stdout-0x4
call 79 <f13+0x19>
75: R_X86_64_PLT32 putc-0x4
mov 0x0(%rip),%rsi # 80 <f13+0x20>
7c: R_X86_64_PC32 stdout-0x4
jmp 8e <f13+0x2e>
8a: R_X86_64_PLT32 putc-0x4
```

同步归一化后

```c
void func0(void){
 struct struct0 {int field0; int field1;};
 typedef struct struct0 type0;
 type0 var0;
 var0.field0 = 'a';
 var0.field1 = 'b';
 putchar(var0.field0);
 putchar(var0.field1);
}
```

```asm
<func0>:
mov 0x0(%rip),%rsi # 6f <func0+0xf>
6b: R_X86_64_PC32 stdout-0x4
call 79 <func0+0x19>
75: R_X86_64_PLT32 putc-0x4
mov 0x0(%rip),%rsi # 80 <func0+0x20>
7c: R_X86_64_PC32 stdout-0x4
jmp 8e <func0+0x2e>
8a: R_X86_64_PLT32 putc-0x4
```
