#pragma once
#include <stdint.h>

// ── SHA-256 round constants ───────────────────────────────────────────────────
__constant__ static const uint32_t K256[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,
    0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,
    0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,
    0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,
    0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,
    0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,
    0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,
    0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,
    0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

__constant__ static const uint32_t SHA256_IV[8] = {
    0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
    0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
};

__device__ __forceinline__ uint32_t rotr32(uint32_t x, uint32_t n){
    return (x >> n) | (x << (32u - n));
}
#define CH(e,f,g)  (((e)&(f))^(~(e)&(g)))
#define MAJ(a,b,c) (((a)&(b))^((a)&(c))^((b)&(c)))
#define EP0(a)     (rotr32(a,2)^rotr32(a,13)^rotr32(a,22))
#define EP1(e)     (rotr32(e,6)^rotr32(e,11)^rotr32(e,25))
#define SIG0(x)    (rotr32(x,7)^rotr32(x,18)^((x)>>3))
#define SIG1(x)    (rotr32(x,17)^rotr32(x,19)^((x)>>10))

__device__ __forceinline__
void sha256_compress(uint32_t h[8], const uint32_t m[16])
{
    uint32_t w[64];
    #pragma unroll 16
    for(int i=0;i<16;i++) w[i]=m[i];
    #pragma unroll 48
    for(int i=16;i<64;i++) w[i]=SIG1(w[i-2])+w[i-7]+SIG0(w[i-15])+w[i-16];
    uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
    #pragma unroll 64
    for(int i=0;i<64;i++){
        uint32_t t1=hh+EP1(e)+CH(e,f,g)+K256[i]+w[i];
        uint32_t t2=EP0(a)+MAJ(a,b,c);
        hh=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;
    }
    h[0]+=a;h[1]+=b;h[2]+=c;h[3]+=d;
    h[4]+=e;h[5]+=f;h[6]+=g;h[7]+=hh;
}

// ── Per-job GPU constants (precomputed on host via cuda_set_job) ──────────────
__constant__ uint32_t c_midstate[8];   // SHA state after block1 (bytes 0-63)
__constant__ uint32_t c_b2pre[5];      // block2 words[0..4]  (bytes 64-83)
__constant__ uint32_t c_b2suf[9];      // block2 words[7..15] (bytes 92-127)
__constant__ uint32_t c_b3[16];        // block3 (bytes 128-191)
__constant__ uint32_t c_b4[16];        // block4 (bytes 192-251 + 0x80 pad)
__constant__ uint32_t c_b5[16];        // block5 (length: 252*8 = 0x7e0)
__constant__ uint8_t  c_share_target[32];

// ── Fast per-thread SHA256d: only nonce varies ────────────────────────────────
__device__ __forceinline__
void sha256d_fast(uint64_t nonce, uint8_t out[32])
{
    uint32_t h[8];
    #pragma unroll 8
    for(int i=0;i<8;i++) h[i]=c_midstate[i];

    uint32_t m[16];
    #pragma unroll 5
    for(int i=0;i<5;i++) m[i]=c_b2pre[i];

    // Nonce at bytes 84-91 (LE uint64) → words m[5] and m[6] in BE
    uint32_t lo = (uint32_t)(nonce & 0xFFFFFFFFu);
    uint32_t hi = (uint32_t)(nonce >> 32u);
    m[5] = __byte_perm(lo, 0, 0x0123u);
    m[6] = __byte_perm(hi, 0, 0x0123u);

    #pragma unroll 9
    for(int i=0;i<9;i++) m[7+i]=c_b2suf[i];
    sha256_compress(h,m);

    #pragma unroll 16
    for(int i=0;i<16;i++) m[i]=c_b3[i];
    sha256_compress(h,m);

    #pragma unroll 16
    for(int i=0;i<16;i++) m[i]=c_b4[i];
    sha256_compress(h,m);

    #pragma unroll 16
    for(int i=0;i<16;i++) m[i]=c_b5[i];
    sha256_compress(h,m);

    // SHA-256 pass 2
    uint32_t h2[8];
    #pragma unroll 8
    for(int i=0;i<8;i++) h2[i]=SHA256_IV[i];
    uint32_t m3[16];
    #pragma unroll 8
    for(int i=0;i<8;i++) m3[i]=h[i];
    m3[8]=0x80000000u;
    m3[9]=0u;m3[10]=0u;m3[11]=0u;m3[12]=0u;m3[13]=0u;m3[14]=0u;
    m3[15]=0x00000100u;
    sha256_compress(h2,m3);

    #pragma unroll 8
    for(int i=0;i<8;i++){
        out[i*4  ]=(h2[i]>>24)&0xFF;
        out[i*4+1]=(h2[i]>>16)&0xFF;
        out[i*4+2]=(h2[i]>> 8)&0xFF;
        out[i*4+3]=(h2[i]    )&0xFF;
    }
}

__device__ __forceinline__
bool hash_le_target(const uint8_t hash[32])
{
    #pragma unroll 32
    for(int i=0;i<32;i++){
        if(hash[i] < c_share_target[i]) return true;
        if(hash[i] > c_share_target[i]) return false;
    }
    return true;
}
