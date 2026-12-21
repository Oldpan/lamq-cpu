// x86-64 SysV. Packed trellis codes run backwards within each output row.
// k=2 indexes 4 FP32s with 18 bits. k=3/4 indexes 2 FP32s with 15/16 bits.
// The first block zero extends every high-edge window without padding reads.
.intel_syntax noprefix
.altmacro
.text

// 2-bit: four consecutive overlapping 12-bit windows form one 18-bit key.
// The byte at offset i selects one 16-byte row of the four-value table.
.macro IDX2 dst,i,top
 .if (\top)*(\i<3)
  mov \dst,DWORD PTR [rdi-4]
  shr \dst,8*(3-\i)
 .else
  mov \dst,DWORD PTR [rdi-1-\i]
 .endif
 and \dst,262143
 shl \dst,4
.endm
.macro QUADS i,top
 IDX2 eax,\i,\top
 IDX2 ebx,%(\i+1),\top
 IDX2 ecx,%(\i+2),\top
 IDX2 edx,%(\i+3),\top
 vmovaps xmm0,XMMWORD PTR [r8+rax]
 vmovaps xmm1,XMMWORD PTR [r8+rcx]
 vinsertf128 ymm0,ymm0,XMMWORD PTR [r8+rbx],1
 vinsertf128 ymm1,ymm1,XMMWORD PTR [r8+rdx],1
 vinsertf32x8 zmm0,zmm0,ymm1,1
.endm

// 3/4-bit: load 64 codes, permute bytes to form 32 LUT indices,
// then gather 8 FP32 pairs per FMA vector. Clear the merge destination
// before each gather so it never depends on a previous gather's result.
.macro FMA_VEC dst,addr:vararg
 vfmadd231ps zmm\dst,zmm0,ZMMWORD PTR \addr
.endm
// v8 batched prompt GEMM uses two accumulators per token, while
// singletons and the speculative verifier use four.
#ifdef PREFILL
#ifdef XEON_LUT
#define ZNAME ip
#else
#define ZNAME pp
#endif
.set chains,2
#else
#ifdef XEON_LUT
#define ZNAME ix
#else
#define ZNAME zen
#endif
.set chains,4
#endif
.macro STEP k,t,q,top
#ifdef XEON_LUT
 .if 1
#else
 .if \k>2
#endif
  .if \q==0
   .if \top
    vmovdqu8 zmm5{k7}{z},ZMMWORD PTR [rdi-8*\k]
   .else
    vmovdqu8 zmm5{k6}{z},ZMMWORD PTR [rdi-8*\k]
   .endif
  .endif
#ifdef XEON_LUT
  .if \k>2
   // 3/4-bit on Xeon: use all 16 gather lanes, with 4096 FP32
   // values in L1 instead of 32768/65536 pairs in L2.
  .if \q==0
   vpermb zmm3,zmm6,zmm5
  .elseif \q==1
   vpermb zmm3,zmm7,zmm5
  .elseif \q==2
   vpermb zmm3,zmm10,zmm5
  .else
   vpermb zmm3,zmm11,zmm5
  .endif
  vpsrlvd zmm3,zmm3,zmm8
  vpandd zmm3,zmm3,zmm9
  vpxord xmm0,xmm0,xmm0
  kxnorw k1,k1,k1
  vpgatherdd zmm0{k1},DWORD PTR [r8+zmm3*4]
  .else
#endif
  .if \q==0
   vpermb zmm3,zmm6,zmm5
  .elseif \q==2
   vpermb zmm3,zmm7,zmm5
  .else
   vextractf64x4 ymm3,zmm3,1
  .endif
  .if (\q==0)+(\q==2)
   .if \k!=4
    vpsrlvd zmm3,zmm3,zmm8
   .endif
   vpandd zmm3,zmm3,zmm9
  .endif
  vpxord xmm0,xmm0,xmm0
  kxnorw k1,k1,k1
  vpgatherdq zmm0{k1},QWORD PTR [r8+ymm3*8]
#ifdef XEON_LUT
  .endif
#endif
 .else
  QUADS %(\q*4),\top
 .endif
 FMA_VEC %(16+(\q%chains)), [rsi+\q*64]
 .if \t >= 2
  FMA_VEC %(20+(\q%chains)), [rsi+r10+\q*64]
 .endif
 .if \t >= 3
  FMA_VEC %(24+(\q%chains)), [rsi+r10*2+\q*64]
 .endif
 .if \t >= 4
  FMA_VEC %(28+(\q%chains)), [rsi+r9+\q*64]
 .endif
 .if \t >= 5
  FMA_VEC %(18+(\q%chains)), [rsi+r10*4+\q*64]
 .endif
 .if \t >= 6
  FMA_VEC %(22+(\q%chains)), [rsi+r12+\q*64]
 .endif
 .if \t >= 7
  FMA_VEC %(26+(\q%chains)), [rsi+r13+\q*64]
 .endif
 .if \t >= 8
  FMA_VEC %(30+(\q%chains)), [rsi+r14+\q*64]
 .endif
 .if \t >= 9
  FMA_VEC %(12+(\q%chains)), [rsi+r10*8+\q*64]
 .endif
 .if \t >= 10
  FMA_VEC %(14+(\q%chains)), [rsi+r15+\q*64]
 .endif
.endm

.macro BLOCK k,t,top
 STEP \k,\t,0,\top
 STEP \k,\t,1,\top
 STEP \k,\t,2,\top
 STEP \k,\t,3,\top
 sub rdi,(8*\k)
 add rsi,256
 cmp rsi,r11
.endm

// Keep Stock's FP32 tree: (a+d)+(b+c), followed by 8,4,2,1 lane offsets.
.macro FINISH a,b,c,d,i
 .if chains==2
 vaddps zmm0,zmm\a,zmm\b
 .else
 vaddps zmm0,zmm\a,zmm\d
 vaddps zmm1,zmm\b,zmm\c
 vaddps zmm0,zmm0,zmm1
 .endif
 vextractf64x4 ymm1,zmm0,1
 vaddps ymm0,ymm1,ymm0
 vextractf128 xmm1,ymm0,1
 vaddps xmm0,xmm1,xmm0
 vpermilps xmm1,xmm0,0x4e
 vaddps xmm0,xmm1,xmm0
 vpermilps xmm1,xmm0,0x55
 vaddss xmm0,xmm0,xmm1
 vmulss xmm0,xmm0,xmm4
 vmovss DWORD PTR [rdx],xmm0
 .if \i
  add rdx,rbp
 .endif
.endm

// void fn(const uint8_t* end_of_first_row, const float *X, float *Y,
//         const _Float16 *scales, const void *lut, long rows, long n, long m)
.macro KERNEL k,t
 .p2align 6
 .globl ZNAME\k\()x\t
 .hidden ZNAME\k\()x\t
 .type ZNAME\k\()x\t,@function
ZNAME\k\()x\t:
#ifdef PREFILL
 push r12
 push r13
 push r14
 push r15
#endif
 push rbp
 push rbx
 push r9
 push rcx
 push rdx
#ifdef PREFILL
 mov r10,[rsp+80]
#else
 mov r10,[rsp+48]
#endif

 shl r10,2
 lea r9,[r10+r10*2]
 lea r11,[rsi+r10]
 .if \t>4
  lea r12,[r10+4*r10]
  lea r13,[r9+r9]
  lea r14,[r9+4*r10]
  lea r15,[r10+8*r10]
 .endif
#ifdef XEON_LUT
 .if 1
#else
 .if \k>2
#endif
  vmovdqa64 zmm6,[rip+.Lperma\k]
  vmovdqa64 zmm7,[rip+.Lpermb\k]
  vmovdqa64 zmm8,[rip+.Lshift\k]
#ifdef XEON_LUT
  .if \k>2
   vmovdqa64 zmm10,[rip+.Lperma\k+128]
   vmovdqa64 zmm11,[rip+.Lperma\k+192]
   mov eax,4095
  .else
#endif
  mov eax,(1<<(12+\k))-1
#ifdef XEON_LUT
  .endif
#endif
  vpbroadcastd zmm9,eax
  mov rax,(1<<(8*\k))-1
  kmovq k7,rax
  mov rax,(1<<(8*\k+2))-1
  kmovq k6,rax
 .endif
 .p2align 5
 .Lrow\@:
 .if \t > 8
  vxorps xmm12,xmm12,xmm12
  vxorps xmm13,xmm13,xmm13
  vxorps xmm14,xmm14,xmm14
  vxorps xmm15,xmm15,xmm15
 .endif
 .irp reg,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
  .if \reg < 16+4*\t
   vxorps xmm\reg,xmm\reg,xmm\reg
  .endif
 .endr
 BLOCK \k,\t,1
 je .Lfinish\@
 .p2align 5
 .Lloop\@:
 BLOCK \k,\t,0
 jne .Lloop\@
 .Lfinish\@:
#ifdef PREFILL
 mov rbp,[rsp+88]
#else
 mov rbp,[rsp+56]
#endif
 shl rbp,2
 mov rcx,[rsp+8]
 mov rdx,[rsp]
 movzx ecx,WORD PTR [rcx]
 vmovd xmm4,ecx
 vcvtph2ps xmm4,xmm4
 add QWORD PTR [rsp+8],2
 add QWORD PTR [rsp],4
 FINISH 16,17,18,19,%(\t>1)
 .if \t >= 2
  FINISH 20,21,22,23,%(\t>2)
 .endif
 .if \t >= 3
  FINISH 24,25,26,27,%(\t>3)
 .endif
 .if \t >= 4
  FINISH 28,29,30,31,%(\t>4)
 .endif
 .if \t >= 5
  FINISH 18,19,0,0,%(\t>5)
 .endif
 .if \t >= 6
  FINISH 22,23,0,0,%(\t>6)
 .endif
 .if \t >= 7
  FINISH 26,27,0,0,%(\t>7)
 .endif
 .if \t >= 8
  FINISH 30,31,0,0,%(\t>8)
 .endif
 .if \t >= 9
  FINISH 12,13,0,0,%(\t>9)
 .endif
 .if \t >= 10
  FINISH 14,15,0,0,%(\t>10)
 .endif
 sub rsi,r10
 .if \k==3
  mov rax,r9
 .else
  mov rax,r10
 .endif
 .if \k==3
  shr rax,4
 .elseif \k==2
  shr rax,3
 .else
  shr rax,2
 .endif
 add rdi,rax
 dec QWORD PTR [rsp+16]
 jne .Lrow\@
 vzeroupper
 add rsp,24
 pop rbx
 pop rbp
#ifdef PREFILL
 pop r15
 pop r14
 pop r13
 pop r12
#endif
 ret
 .size ZNAME\k\()x\t,.-ZNAME\k\()x\t
.endm

.irp bits,2,3,4
#ifdef PREFILL
 .irp tt,1,2,3,4,5,6,7,8,9,10
#else
 .irp tt,1,2,3,4
#endif
 KERNEL \bits,\tt
 .endr
.endr
.section .note.GNU-stack,"",@progbits

.section .rodata
.align 64
// The pair and direct tables use the same row boundaries. Direct
// gathers consume one 12-bit window per lane instead of two.
.macro PERMUTE_TABLE k,width
 .Lperma\k:
 .set pos,(64/\width)-1
 .rept (64/\width)
  .if pos==(64/\width)-17
   .Lpermb\k:
  .endif
  .set first,(pos*\width*\k)/8
  .byte first,first+1,first+2,first+3
  .set pos,pos-1
 .endr
 .Lshift\k:
 .set pos,15
 .rept 16
  .long (pos*\width*\k)%8
  .set pos,pos-1
 .endr
.endm
#ifdef XEON_LUT
PERMUTE_TABLE 2,2
PERMUTE_TABLE 3,1
PERMUTE_TABLE 4,1
#else
PERMUTE_TABLE 3,2
PERMUTE_TABLE 4,2
#endif
