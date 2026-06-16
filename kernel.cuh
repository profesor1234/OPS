#pragma once
#include "sha256d.cuh"
#include <string.h>

// ── Launch bounds tuned per GPU generation ────────────────────────────────────
// sm_61 (GTX 10xx): 10 SM,  2048 thr/SM, 65536 regs/SM → 128 thr/block, 16 blocks/SM
// sm_75 (RTX 20xx): 68 SM,  1024 thr/SM, 65536 regs/SM → 128 thr/block,  8 blocks/SM
// sm_86 (RTX 30xx): 84 SM,  1536 thr/SM, 65536 regs/SM → 128 thr/block, 12 blocks/SM
// sm_89 (RTX 40xx): 76 SM,  1536 thr/SM, 65536 regs/SM → 128 thr/block, 12 blocks/SM
// Using (128, 8) as the safe universal minimum — compiler will use more if regs allow
__global__
__launch_bounds__(128, 8)
void mine_kernel(
    uint64_t nonce_base,
    uint32_t count,
    uint64_t* __restrict__ out_nonces,
    uint32_t* __restrict__ out_count)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if(tid >= count) return;

    uint64_t nonce = nonce_base + (uint64_t)tid;
    uint8_t hash[32];
    sha256d_fast(nonce, hash);

    if(!hash_le_target(hash)) return;

    uint32_t idx = atomicAdd(out_count, 1u);
    if(idx < 1024) out_nonces[idx] = nonce;
}

// ── Host-side SHA-256 (for midstate precompute on CPU) ───────────────────────
static const uint32_t K256_HOST[64] = {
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

static inline uint32_t rotr32h(uint32_t x,uint32_t n){return(x>>n)|(x<<(32u-n));}

static void sha256_compress_host(uint32_t h[8], const uint32_t m[16])
{
    uint32_t w[64];
    for(int i=0;i<16;i++) w[i]=m[i];
    for(int i=16;i<64;i++){
        uint32_t s0=rotr32h(w[i-15],7)^rotr32h(w[i-15],18)^(w[i-15]>>3);
        uint32_t s1=rotr32h(w[i-2],17)^rotr32h(w[i-2],19)^(w[i-2]>>10);
        w[i]=w[i-16]+s0+w[i-7]+s1;
    }
    uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
    for(int i=0;i<64;i++){
        uint32_t S1=rotr32h(e,6)^rotr32h(e,11)^rotr32h(e,25);
        uint32_t ch=(e&f)^(~e&g);
        uint32_t t1=hh+S1+ch+K256_HOST[i]+w[i];
        uint32_t S0=rotr32h(a,2)^rotr32h(a,13)^rotr32h(a,22);
        uint32_t maj=(a&b)^(a&c)^(b&c);
        uint32_t t2=S0+maj;
        hh=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;
    }
    h[0]+=a;h[1]+=b;h[2]+=c;h[3]+=d;
    h[4]+=e;h[5]+=f;h[6]+=g;h[7]+=hh;
}

static inline uint32_t be_word(const uint8_t*b){
    return((uint32_t)b[0]<<24)|((uint32_t)b[1]<<16)|((uint32_t)b[2]<<8)|(uint32_t)b[3];
}

static void precompute_job_constants(const uint8_t pre252[252], const uint8_t share_target[32])
{
    uint32_t midstate[8]={
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    uint32_t b1m[16];
    for(int i=0;i<16;i++) b1m[i]=be_word(pre252+i*4);
    sha256_compress_host(midstate,b1m);
    cudaMemcpyToSymbol(c_midstate,midstate,8*4);

    uint32_t b2pre[5];
    for(int i=0;i<5;i++) b2pre[i]=be_word(pre252+64+i*4);
    cudaMemcpyToSymbol(c_b2pre,b2pre,5*4);

    uint32_t b2suf[9];
    for(int i=0;i<9;i++) b2suf[i]=be_word(pre252+92+i*4);
    cudaMemcpyToSymbol(c_b2suf,b2suf,9*4);

    uint32_t b3[16];
    for(int i=0;i<16;i++) b3[i]=be_word(pre252+128+i*4);
    cudaMemcpyToSymbol(c_b3,b3,16*4);

    uint32_t b4[16];
    for(int i=0;i<15;i++) b4[i]=be_word(pre252+192+i*4);
    b4[15]=0x80000000u;
    cudaMemcpyToSymbol(c_b4,b4,16*4);

    uint32_t b5[16]={};
    b5[15]=0x000007e0u;
    cudaMemcpyToSymbol(c_b5,b5,16*4);

    cudaMemcpyToSymbol(c_share_target,share_target,32);
}

// ── Persistent GPU buffers ────────────────────────────────────────────────────
static uint64_t*    d_nonces = nullptr;
static uint32_t*    d_count  = nullptr;
static cudaStream_t g_stream = nullptr;

static void ensure_gpu_buffers()
{
    if(!d_nonces){
        cudaMalloc(&d_nonces,1024*8);
        cudaMalloc(&d_count,sizeof(uint32_t));
        cudaStreamCreate(&g_stream);
    }
}

extern "C"
void cuda_set_job(const uint8_t* pre252, const uint8_t* share_target)
{
    ensure_gpu_buffers();
    precompute_job_constants(pre252,share_target);
}

extern "C"
uint32_t cuda_mine(
    const uint8_t* /*unused*/,
    const uint8_t* /*unused*/,
    uint64_t nonce_start,
    uint32_t count,
    uint64_t* out_nonces,
    uint32_t max_nonces)
{
    ensure_gpu_buffers();
    cudaMemsetAsync(d_count,0,sizeof(uint32_t),g_stream);
    const int T=128;
    mine_kernel<<<(count+T-1)/T, T, 0, g_stream>>>(nonce_start,count,d_nonces,d_count);
    uint32_t found=0;
    cudaMemcpyAsync(&found,d_count,sizeof(uint32_t),cudaMemcpyDeviceToHost,g_stream);
    cudaStreamSynchronize(g_stream);
    if(found>max_nonces) found=max_nonces;
    if(found>0) cudaMemcpy(out_nonces,d_nonces,found*8,cudaMemcpyDeviceToHost);
    return found;
}
