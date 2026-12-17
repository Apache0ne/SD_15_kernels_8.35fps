// SM120a, stride 1, zero-padded 3x3. Test 5 computes 16x16 pixels per CTA.
// The K order is channel * 9 + tap, including the checkpoint's padded tail.
#include "hyper_implicit.h"

namespace hyper {
namespace implicit12 {
struct alignas(16) Patch { bf16 pix[60][40]; };
struct alignas(16) Fragments {
    uint32_t a[32][36]; // 128 data bytes and 16 skew bytes per row
    uint8_t scales[32][8];
};
__device__ __forceinline__ int origin(int k) { return (k/9)&~7; }

template<int Threads>
__device__ __forceinline__ void stage(Patch& p, const Implicit3x3& x,
                                       int b, int y, int u, int base) {
    // Each 256-wide K slice spans at most 36 channels after alignment.
    const int c0=origin(base);
    for(int t=threadIdx.x;t<300;t+=Threads) {
        int r=t/5, c=(t%5)*8, iy=y+r/10-1, ix=u+r%10-1;
        auto* d=reinterpret_cast<uint4*>(&p.pix[r][c]);
        if(c0+c<x.cin && unsigned(iy)<unsigned(x.h) && unsigned(ix)<unsigned(x.w)) {
            cp_async_16b(d,x.input+((size_t(b)*x.h+iy)*x.w+ix)*x.cin+c0+c);
        } else *d=make_uint4(0,0,0,0);
    }
    cp_async_commit();
}

template<int TN>
__global__ void __launch_bounds__(TN, 2) implicit_mxfp4_conv3x3(Implicit3x3 x) {
    static_assert(TN==160 || TN==320);
    constexpr int NW=TN/32;
    __shared__ Patch buf[2];
    __shared__ Fragments frag;
    __shared__ float2 affine[40];
    const int tid=threadIdx.x, warp=tid/32, lane=tid%32;
    const int b=blockIdx.z, u=blockIdx.x*8, y=blockIdx.y*4;
    const int n0=(blockIdx.y/(x.h/4))*TN;
    const int ty=y%x.h;
    const int m=(warp/(NW/2))*16; // overridden below for the 5-warp tile
    const int sub=lane&3, quad=lane>>2;
    const int col=n0+(warp%5)*(TN/5);
    constexpr int J=TN/40;
    constexpr int MT=TN==320?1:2;
    const int row0=TN==320?m:0;
    float acc[MT][J][4]={};
    stage<TN>(buf[0],x,b,ty,u,0);
    for(int base=0;base<x.k;base+=256) {
        const int slot=(base>>8)&1, c0=origin(base);
        Patch& patch=buf[slot];
        if(tid<40) {
            const int c=c0+tid;
            float2 a=make_float2(0,0);
            if(c<x.cin) {
                float2 st=reinterpret_cast<const float2*>(x.stats)[32*b+c/(x.cin/32)];
                float add=x.bias_in?__bfloat162float(x.bias_in[c]):0.f;
                if(x.temb) add+=__bfloat162float(x.temb[c]);
                a.x=st.y*__bfloat162float(x.gamma[c]);
                a.y=__fmaf_rn(add-st.x,a.x,__bfloat162float(x.beta[c]));
            }
            affine[tid]=a;
        }
        cp_async_wait<0>();
        __syncthreads(); // raw patch ready, previous MMA readers finished
        if(base+256<x.k) stage<TN>(buf[slot^1],x,b,ty,u,base+256);

        // Normalize once per halo pixel. Padding must stay zero after SiLU.
        for(int t=tid;t<300;t+=TN) {
            int pos=t/5,c=t%5*8;
            int iy=ty+pos/10-1, ix=u+pos%10-1;
            if(c0+c<x.cin && unsigned(iy)<unsigned(x.h) && unsigned(ix)<unsigned(x.w)) {
                uint4 z=*reinterpret_cast<uint4*>(&patch.pix[pos][c]);
                auto* v=reinterpret_cast<bf162*>(&z);
                #pragma unroll
                for(int j=0;j<4;j++){
                    float2 f=__bfloat1622float2(v[j]);
                    float2 a=affine[c+j*2], d=affine[c+j*2+1];
                    v[j]=__floats2bfloat162_rn(fast_silu(__fmaf_rn(f.x,a.x,a.y)),
                                               fast_silu(__fmaf_rn(f.y,d.x,d.y)));
                }
                *reinterpret_cast<uint4*>(&patch.pix[pos][c])=z;
            }
        }
        __syncthreads();
        const int k0=base+8*lane;
        uint4 g=*reinterpret_cast<const uint4*>(x.gain+k0);
        auto* gain=reinterpret_cast<const bf16*>(&g);
        int offset[8];
        #pragma unroll
        for(int j=0;j<8;j++){
            const int k=k0+j, tap=k%9;
            offset[j]=((tap/3)*10+tap%3)*40+(k/9-c0);
        }
        for(int r=warp;r<32;r+=NW){
            const bf16* start=&patch.pix[(r/8)*10+(r%8)][0];
            float v[8];
            #pragma unroll
            for(int j=0;j<8;j++) v[j]=__bfloat162float(start[offset[j]]);
            auto q=warp8g_fwht32_mxfp4(v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],
                gain[0],gain[1],gain[2],gain[3],gain[4],gain[5],gain[6],gain[7],
                extract_fwht_sign_mask(x.signs));
            frag.a[r][lane]=q.q;
            if(!sub) frag.scales[r][lane>>2]=uint8_t(q.e);
        }
        __syncthreads();
        #pragma unroll
        for(int pair=0;pair<2;pair++) {
            int kg=base/128+pair;
            uint4 av[MT][2];
            uint32_t sa[MT][2];
            #pragma unroll
            for(int mi=0;mi<MT;mi++) {
                int rm=row0+mi*16;
                #pragma unroll
                for(int t=0;t<2;t++) {
                    int step=pair*2+t;
                    av[mi][t]=ldmatrix_x4(&frag.a[rm+(lane&15)][step*8+(lane>>4)*4]);
                    sa[mi][t]=*reinterpret_cast<const uint16_t*>(
                        &frag.scales[rm+quad+8*(lane&1)][step*2]);
                }
            }
            #pragma unroll
            for(int j=0;j<J;j++){
                int ch=col+j*8+quad;
                uint32_t sb=*reinterpret_cast<const uint32_t*>(x.sw+sm120_sfk_u32_offset(ch,kg,x.k));
                auto* w=reinterpret_cast<const uint32_t*>(x.weights+size_t(ch)*(x.k/2)+kg*64)+sub;
                #pragma unroll
                for(int mi=0;mi<MT;mi++){
                    mma_mxf4_m16n8k64(acc[mi][j],av[mi][0],make_uint2(w[0],w[4]),sa[mi][0],0,0,sb&65535,0,0);
                    mma_mxf4_m16n8k64(acc[mi][j],av[mi][1],make_uint2(w[8],w[12]),sa[mi][1],0,0,sb>>16,0,0);
                }
            }
        }
    }
    #pragma unroll
    for(int mi=0;mi<MT;mi++){
        #pragma unroll
        for(int r=0;r<2;r++){
            int pos=row0+mi*16+quad+r*8;
            size_t pixel=(size_t(b)*x.h+ty+pos/8)*x.w+u+pos%8;
            #pragma unroll
            for(int j=0;j<J;j++){
                int c=col+j*8+sub*2;
                size_t off=pixel*x.cout+c;
                float a=acc[mi][j][2*r], d=acc[mi][j][2*r+1];
                if(x.bias){a+=__bfloat162float(x.bias[c]);d+=__bfloat162float(x.bias[c+1]);}
                if(x.residual){a+=__bfloat162float(x.residual[off]);d+=__bfloat162float(x.residual[off+1]);}
                *reinterpret_cast<bf162*>(x.output+off)=__floats2bfloat162_rn(a,d);
            }
        }
    }
}
// Test 5: M256 N128 K128. Sixteen warps arranged as a 4x4 grid.
// Each warp accumulates 64 spatial rows x 32 channels in 64 FP32 registers/lane.
struct alignas(16) Test5Storage {
    // 128 taps with an 8-channel aligned start span at most 23 channels.
    bf16 patch[2][18*18*24];
    float2 affine[24];
    uint32_t packed[256][16];
    uint32_t scales[256];
};
static_assert(sizeof(Test5Storage) <= 48*1024);

__device__ __forceinline__ void stage5(Test5Storage& s, const Implicit3x3& x,
                                       int b,int ty,int tx,int base) {
    int c0=origin(base);
    bf16* dst=s.patch[(base>>7)&1];
    for(int i=threadIdx.x;i<18*18*3;i+=512) {
        int p=i/3,c=c0+8*(i%3),y=ty+p/18-1,u=tx+p%18-1;
        if(c<x.cin && unsigned(y)<unsigned(x.h) && unsigned(u)<unsigned(x.w))
            cp_async_16b(dst+i*8,x.input+((size_t(b)*x.h+y)*x.w+u)*x.cin+c);
        else
            *reinterpret_cast<uint4*>(dst+i*8)=make_uint4(0,0,0,0);
    }
    cp_async_commit();
}

__global__ void __launch_bounds__(512,1)
implicit_mxfp4_m256n128k128(Implicit3x3 x) {
    __shared__ Test5Storage s;
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,quad=lane>>2,sub=lane&3;
    const int b=blockIdx.z,tx=blockIdx.x*16,ty=(blockIdx.y%(x.h/16))*16;
    const int m=(warp>>2)*64,n=(blockIdx.y/(x.h/16))*128+(warp&3)*32;
    const int halfLane=lane&15;
    float acc[4][4][4]={};
    stage5(s,x,b,ty,tx,0);
    for(int base=0;base<x.k;base+=128) {
        int c0=origin(base);
        bf16* patch=s.patch[(base>>7)&1];
        if(tid<24) {
            int c=c0+tid;
            float2 a=make_float2(0,0);
            if(c<x.cin) {
                float2 stat=reinterpret_cast<const float2*>(x.stats)[32*b+c/(x.cin/32)];
                float add=x.bias_in?__bfloat162float(x.bias_in[c]):0.f;
                if(x.temb) add+=__bfloat162float(x.temb[c]);
                a.x=stat.y*__bfloat162float(x.gamma[c]);
                a.y=__fmaf_rn(add-stat.x,a.x,__bfloat162float(x.beta[c]));
            }
            s.affine[tid]=a;
        }
        cp_async_wait<0>();
        __syncthreads();
        if(base+128<x.k) stage5(s,x,b,ty,tx,base+128);
        for(int i=tid;i<18*18*3;i+=512) {
            int p=i/3,c=8*(i%3);
            if(c0+c<x.cin && unsigned(ty+p/18-1)<unsigned(x.h) &&
               unsigned(tx+p%18-1)<unsigned(x.w)) {
                uint4 z=*reinterpret_cast<uint4*>(patch+8*i);
                auto* v=reinterpret_cast<bf162*>(&z);
                #pragma unroll
                for(int j=0;j<4;j++){
                    float2 f=__bfloat1622float2(v[j]);
                    float2 a=s.affine[c+2*j],d=s.affine[c+2*j+1];
                    v[j]=__floats2bfloat162_rn(fast_silu(__fmaf_rn(f.x,a.x,a.y)),
                                               fast_silu(__fmaf_rn(f.y,d.x,d.y)));
                }
                *reinterpret_cast<uint4*>(patch+8*i)=z;
            }
        }
        __syncthreads();
        // Two rows per warp. All 32 lanes participate in FWHT shuffles.
        int k0=base+halfLane*8;
        uint4 g=*reinterpret_cast<const uint4*>(x.gain+k0);
        const bf16* gain=reinterpret_cast<const bf16*>(&g);
        int off[8];
        #pragma unroll
        for(int j=0;j<8;j++) {
            int k=k0+j,tap=k%9;
            off[j]=(tap/3*18+tap%3)*24+k/9-c0;
        }
        #pragma unroll 2
        for(int r=tid/16;r<256;r+=32) {
            const bf16* pixel=patch+((r/16)*18+r%16)*24;
            float v[8];
            #pragma unroll
            for(int j=0;j<8;j++) v[j]=__bfloat162float(pixel[off[j]]);
            auto q=warp8g_fwht32_mxfp4(v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],
                gain[0],gain[1],gain[2],gain[3],gain[4],gain[5],gain[6],gain[7],
                extract_fwht_sign_mask(x.signs));
            // XOR 16-byte sectors instead of padding rows. Undo at ldmatrix.
            s.packed[r][halfLane^((r&3)*4)]=q.q;
            uint32_t e=q.e;
            uint32_t e1=__shfl_down_sync(kFullMask,e,4,16);
            uint32_t e2=__shfl_down_sync(kFullMask,e,8,16);
            uint32_t e3=__shfl_down_sync(kFullMask,e,12,16);
            if(!halfLane) s.scales[r]=e|(e1<<8)|(e2<<16)|(e3<<24);
        }
        __syncthreads();
        // All warps participate in staging even when the final N tile is partial.
        // n is warp-uniform and the supported widths are multiples of 32.
        if(n<x.cout) {
            #pragma unroll
            for(int t=0;t<2;t++){
                uint4 a[4];
                uint32_t sa[4];
                #pragma unroll
                for(int i=0;i<4;i++){
                    int rm=m+i*16,ar=rm+(lane&15);
                    a[i]=ldmatrix_x4(&s.packed[ar][(t*8+(lane>>4)*4)^((ar&3)*4)]);
                    sa[i]=(s.scales[rm+quad+8*(lane&1)]>>(16*t))&65535u;
                }
                #pragma unroll
                for(int j=0;j<4;j++){
                    int ch=n+8*j+quad;
                    uint32_t sb=*reinterpret_cast<const uint32_t*>(
                        x.sw+sm120_sfk_u32_offset(ch,base/128,x.k));
                    const uint32_t* w=reinterpret_cast<const uint32_t*>(
                        x.weights+size_t(ch)*(x.k/2)+base/2+t*32)+sub;
                    uint2 wb=make_uint2(w[0],w[4]);
                    #pragma unroll
                    for(int i=0;i<4;i++)
                        mma_mxf4_m16n8k64(acc[i][j],a[i],wb,sa[i],0,0,(sb>>(16*t))&65535u,0,0);
                }
            }
        }
    }
    if(n>=x.cout) return;
    #pragma unroll
    for(int i=0;i<4;i++) {
        #pragma unroll
        for(int r=0;r<2;r++) {
            int pos=m+i*16+quad+r*8;
            size_t pixel=(size_t(b)*x.h+ty+pos/16)*x.w+tx+pos%16;
            #pragma unroll
            for(int j=0;j<4;j++){
                int c=n+j*8+2*sub;
                size_t dst=pixel*x.cout+c;
                float a=acc[i][j][2*r],d=acc[i][j][2*r+1];
                if(x.bias){a+=__bfloat162float(x.bias[c]);d+=__bfloat162float(x.bias[c+1]);}
                if(x.residual){a+=__bfloat162float(x.residual[dst]);d+=__bfloat162float(x.residual[dst+1]);}
                *reinterpret_cast<bf162*>(x.output+dst)=__floats2bfloat162_rn(a,d);
            }
        }
    }
}
// Test 6. Two five-warp cohorts each own 32 rows and all 160 output channels.
// Their private fragment banks let one cohort encode while the other does MMA.
struct alignas(16) Stage6 {
    bf16 raw[2][100*40];
    float2 affine[40];
    uint32_t a[64][32];
    uint32_t scale[64][2];
};
static_assert(sizeof(Stage6)==25024);

__device__ __forceinline__ void prefetch6(Stage6& s,const Implicit3x3& x,
                                         int b,int y,int u,int base) {
    const int c0=origin(base);
    bf16* dst=s.raw[(base>>8)&1];
    for(int t=threadIdx.x;t<500;t+=320) {
        int p=t/5,c=c0+(t%5)*8,iy=y+p/10-1,ix=u+p%10-1;
        if(c<x.cin && unsigned(iy)<unsigned(x.h) && unsigned(ix)<unsigned(x.w))
            cp_async_16b(dst+8*t,x.input+((size_t(b)*x.h+iy)*x.w+ix)*x.cin+c);
        else *reinterpret_cast<uint4*>(dst+8*t)=make_uint4(0,0,0,0);
    }
    cp_async_commit();
}

__device__ __forceinline__ void encode6(Stage6& s,const Implicit3x3& x,
                                       int base,int m,int localWarp,int lane) {
    const bf16* patch=s.raw[(base>>8)&1];
    int k0=base+lane*8,c0=origin(base);
    uint4 g=*reinterpret_cast<const uint4*>(x.gain+k0);
    const bf16* gain=reinterpret_cast<const bf16*>(&g);
    int off[8];
    #pragma unroll
    for(int j=0;j<8;j++) {
        int k=k0+j,t=k%9;
        off[j]=(t/3*10+t%3)*40+k/9-c0;
    }
    for(int r=m+localWarp;r<m+32;r+=5) {
        const bf16* src=patch+(r/8*10+r%8)*40;
        float v[8];
        #pragma unroll
        for(int j=0;j<8;j++) v[j]=__bfloat162float(src[off[j]]);
        auto q=warp8g_fwht32_mxfp4(v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],
            gain[0],gain[1],gain[2],gain[3],gain[4],gain[5],gain[6],gain[7],
            extract_fwht_sign_mask(x.signs));
        // Permute 16-byte sectors across eight rows for ldmatrix.x4.
        s.a[r][lane^((r&7)*4)]=q.q;
        if((lane&3)==0)
            reinterpret_cast<uint8_t*>(s.scale[r])[lane>>2]=uint8_t(q.e);
    }
}

__device__ __forceinline__ void consume6(const Stage6& s,const Implicit3x3& x,
    int base,int m,int n,int lane,float (&acc)[2][4][4]) {
    const int quad=lane>>2,sub=lane&3;
    #pragma unroll
    for(int pair=0;pair<2;pair++) {
        const int kg=base/128+pair;
        uint4 a[2][2];
        uint32_t sa[2];
        #pragma unroll
        for(int i=0;i<2;i++) {
            int rm=m+i*16,ar=rm+(lane&15);
            sa[i]=s.scale[rm+quad+8*(lane&1)][pair];
            #pragma unroll
            for(int t=0;t<2;t++) {
                int sector=(pair*4+2*t+(lane>>4))^(ar&7);
                a[i][t]=ldmatrix_x4(&s.a[ar][sector*4]);
            }
        }
        #pragma unroll
        for(int j=0;j<4;j++) {
            int ch=n+8*j+quad;
            uint32_t sb=*reinterpret_cast<const uint32_t*>(x.sw+sm120_sfk_u32_offset(ch,kg,x.k));
            const uint32_t* w=reinterpret_cast<const uint32_t*>(
                x.weights+size_t(ch)*(x.k/2)+kg*64)+sub;
            uint2 lo=make_uint2(w[0],w[4]),hi=make_uint2(w[8],w[12]);
            #pragma unroll
            for(int i=0;i<2;i++) {
                mma_mxf4_m16n8k64(acc[i][j],a[i][0],lo,sa[i]&65535u,0,0,sb&65535u,0,0);
                mma_mxf4_m16n8k64(acc[i][j],a[i][1],hi,sa[i]>>16,0,0,sb>>16,0,0);
            }
        }
    }
}

__global__ void __launch_bounds__(320,2)
implicit_mxfp4_m64n160k256(Implicit3x3 x) {
    __shared__ Stage6 s;
    const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,localWarp=warp%5;
    const bool upper=warp>=5;
    const int m=upper?32:0;
    const int b=blockIdx.z,ty=blockIdx.y%(x.h/8)*8,tx=blockIdx.x*8;
    const int n=blockIdx.y/(x.h/8)*160+localWarp*32;
    float acc[2][4][4]={};
    prefetch6(s,x,b,ty,tx,0);
    for(int base=0;base<x.k;base+=256) {
        int c0=origin(base);
        if(tid<40) {
            int c=c0+tid;
            float2 a=make_float2(0,0);
            if(c<x.cin){
                float2 st=reinterpret_cast<const float2*>(x.stats)[b*32+c/(x.cin/32)];
                float add=x.bias_in?__bfloat162float(x.bias_in[c]):0.f;
                if(x.temb) add+=__bfloat162float(x.temb[c]);
                a.x=st.y*__bfloat162float(x.gamma[c]);
                a.y=__fmaf_rn(add-st.x,a.x,__bfloat162float(x.beta[c]));
            }
            s.affine[tid]=a;
        }
        cp_async_wait<0>();
        __syncthreads(); // finishes previous upper encode and lower MMA
        if(base+256<x.k) prefetch6(s,x,b,ty,tx,base+256);
        bf16* patch=s.raw[(base>>8)&1];
        for(int t=tid;t<500;t+=320) {
            int p=t/5,c=(t%5)*8;
            if(c0+c<x.cin && unsigned(ty+p/10-1)<unsigned(x.h) &&
               unsigned(tx+p%10-1)<unsigned(x.w)) {
                uint4 z=*reinterpret_cast<uint4*>(patch+8*t);
                auto* v=reinterpret_cast<bf162*>(&z);
                #pragma unroll
                for(int j=0;j<4;j++){
                    float2 f=__bfloat1622float2(v[j]);
                    float2 a=s.affine[c+j*2],d=s.affine[c+j*2+1];
                    v[j]=__floats2bfloat162_rn(fast_silu(__fmaf_rn(f.x,a.x,a.y)),
                                               fast_silu(__fmaf_rn(f.y,d.x,d.y)));
                }
                *reinterpret_cast<uint4*>(patch+8*t)=z;
            }
        }
        __syncthreads(); // halo and normalization ready
        if(!upper) encode6(s,x,base,m,localWarp,lane);
        else if(base) consume6(s,x,base-256,m,n,lane,acc);
        __syncthreads(); // lower ready, upper safe to overwrite
        if(upper) encode6(s,x,base,m,localWarp,lane);
        else consume6(s,x,base,m,n,lane,acc);
    }
    __syncthreads();
    if(upper) consume6(s,x,x.k-256,m,n,lane,acc);
    #pragma unroll
    for(int i=0;i<2;i++){
        #pragma unroll
        for(int r=0;r<2;r++){
            int pos=m+i*16+(lane>>2)+8*r;
            size_t pixel=(size_t(b)*x.h+ty+pos/8)*x.w+tx+pos%8;
            #pragma unroll
            for(int j=0;j<4;j++){
                int c=n+j*8+(lane&3)*2;
                size_t dst=pixel*x.cout+c;
                float a=acc[i][j][2*r],d=acc[i][j][2*r+1];
                if(x.bias){a+=__bfloat162float(x.bias[c]);d+=__bfloat162float(x.bias[c+1]);}
                if(x.residual){a+=__bfloat162float(x.residual[dst]);d+=__bfloat162float(x.residual[dst+1]);}
                *reinterpret_cast<bf162*>(x.output+dst)=__floats2bfloat162_rn(a,d);
            }
        }
    }
}

// Test 7: fixed warp roles, spatially specialized M/N, K256.
// P producer warps build one spatial tile. Ten consumer warps own 32x32 or 16x64
// outputs each. Only producer warps touch raw patches and normalization state.
// Barriers 1/2 publish a packed slot, 3/4 release it, 5 is producer-only.
// Nonblocking arrivals on opposite sides avoid a CTA-wide phase rendezvous.
template<int M> struct alignas(16) Packed7 {
    uint32_t a[M][32];
    uint32_t scale[M][2];
};
template<int M> struct alignas(16) Stage7 {
    bf16 raw[2][(M/8+2)*10*48]; // 48-channel pitch changes the bank mapping of 3x3 taps
    float2 affine[40];
    Packed7<M> slots[2];
};
static_assert(sizeof(Stage7<64>)==36928);

template<int P>
__device__ __forceinline__ void producer_sync7() {
    asm volatile("bar.sync 5, %0;" :: "n"(P*32) : "memory");
}
template<int P>
__device__ __forceinline__ void wait7(int id) {
    asm volatile("bar.sync %0, %1;" :: "r"(id),"n"((P+10)*32) : "memory");
}
template<int P>
__device__ __forceinline__ void arrive7(int id) {
    asm volatile("bar.arrive %0, %1;" :: "r"(id),"n"((P+10)*32) : "memory");
}
template<int P,int M>
__device__ __forceinline__ void stage7(Stage7<M>& s,const Implicit3x3& x,
                                       int b,int ty,int tx,int base){
    const int c0=origin(base);
    bf16* raw=s.raw[(base>>8)&1];
    #pragma unroll
    for(int t=threadIdx.x;t<(M/8+2)*60;t+=P*32){
        if(t%6==5) continue; // leave pitch padding untouched
        const int p=t/6,c=(t%6)*8,iy=ty+p/10-1,ix=tx+p%10-1;
        auto* dst=reinterpret_cast<uint4*>(raw+p*48+c);
        if(c0+c<x.cin && unsigned(iy)<unsigned(x.h) && unsigned(ix)<unsigned(x.w))
            cp_async_16b(dst,x.input+((size_t(b)*x.h+iy)*x.w+ix)*x.cin+c0+c);
        else *dst=make_uint4(0,0,0,0);
    }
    cp_async_commit();
}

template<int P,int M>
__device__ __forceinline__ void produce7(Stage7<M>& s,const Implicit3x3& x,
                                         int b,int ty,int tx) {
    const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    const unsigned signMask=extract_fwht_sign_mask(x.signs);
    stage7<P>(s,x,b,ty,tx,0);
    #pragma unroll 1
    for(int base=0;base<x.k;base+=256) {
        const int slot=(base>>8)&1,c0=origin(base);
        if(tid<40) {
            const int c=c0+tid;
            float2 af=make_float2(0,0);
            if(c<x.cin) {
                float2 st=reinterpret_cast<const float2*>(x.stats)[b*32+c/(x.cin/32)];
                float add=x.bias_in?__bfloat162float(x.bias_in[c]):0.f;
                if(x.temb) add+=__bfloat162float(x.temb[c]);
                af.x=st.y*__bfloat162float(x.gamma[c]);
                af.y=__fmaf_rn(add-st.x,af.x,__bfloat162float(x.beta[c]));
            }
            s.affine[tid]=af;
        }
        cp_async_wait<0>();
        producer_sync7<P>(); // also retires all reads from the previous raw patch
        if(base+256<x.k) stage7<P>(s,x,b,ty,tx,base+256);
        bf16* raw=s.raw[slot];
        #pragma unroll 1
        for(int t=tid;t<(M/8+2)*60;t+=P*32){
            if(t%6==5) continue;
            int p=t/6,c=t%6*8;
            if(c0+c<x.cin && unsigned(ty+p/10-1)<unsigned(x.h) &&
               unsigned(tx+p%10-1)<unsigned(x.w)){
                auto* dst=reinterpret_cast<uint4*>(raw+48*p+c);
                uint4 z=*dst;
                auto* v=reinterpret_cast<bf162*>(&z);
                #pragma unroll
                for(int j=0;j<4;j++){
                    float2 f=__bfloat1622float2(v[j]);
                    float2 a=s.affine[c+2*j],d=s.affine[c+2*j+1];
                    v[j]=__floats2bfloat162_rn(fast_silu(__fmaf_rn(f.x,a.x,a.y)),
                                               fast_silu(__fmaf_rn(f.y,d.x,d.y)));
                }
                *dst=z;
            }
        }
        producer_sync7<P>();
        // Slots start empty. Reuse only when all consumers release this slot.
        if(base>=512) wait7<P>(3+slot);
        const int k0=base+8*lane;
        uint4 g=*reinterpret_cast<const uint4*>(x.gain+k0);
        const bf16* gain=reinterpret_cast<const bf16*>(&g);
        int off[8];
        #pragma unroll
        for(int j=0;j<8;j++){
            int k=k0+j,t=k%9;
            off[j]=(t/3*10+t%3)*48+k/9-c0;
        }
        // Distribute all M positions across P warps.
        #pragma unroll 1
        for(int r=warp;r<M;r+=P){
            int dx=r&7;
            const bf16* src=raw+(r/8*10+dx)*48;
            float v[8];
            #pragma unroll
            for(int j=0;j<8;j++) v[j]=__bfloat162float(src[off[j]]);
            auto q=warp8g_fwht32_mxfp4(v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],
                gain[0],gain[1],gain[2],gain[3],gain[4],gain[5],gain[6],gain[7],
                signMask);
            // XOR the 16-byte sector with row bits. Each ldmatrix octet spans 32 banks.
            s.slots[slot].a[r][lane^(dx*4)]=q.q;
            // Two aligned stores replace eight separately addressed byte stores.
            unsigned e=q.e;
            unsigned e1=__shfl_down_sync(kFullMask,e,4,16);
            unsigned e2=__shfl_down_sync(kFullMask,e,8,16);
            unsigned e3=__shfl_down_sync(kFullMask,e,12,16);
            if((lane&15)==0)
                s.slots[slot].scale[r][lane>>4]=e|(e1<<8)|(e2<<16)|(e3<<24);
        }
        arrive7<P>(1+slot);
    }
}


// One slab is 32 output channels by K64. Each lane gets two aligned
// vectors containing exactly the four B fragments used by that lane.
__global__ void reorder7(const uint8_t* w,const uint8_t* sw,uint4* dst,
                         uint32_t* scales,int n,int k){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=n*(k/32)) return;
    int slab=id/64,lane=id&31;
    int ch=slab/(k/64)*32+((id>>5)&1)*16+(lane>>2);
    const auto* src=reinterpret_cast<const uint32_t*>(w+size_t(ch)*(k/2)
                     +(slab%(k/64))*32)+(lane&3);
    // Eight rows of K/2 bytes equal K uint32 words.
    dst[id]=make_uint4(src[0],src[4],src[k],src[k+4]);
    if(id<n*(k/128)){
        int g=id/32,c=g/(k/128)*32+lane;
        scales[id]=*reinterpret_cast<const uint32_t*>(sw+sm120_sfk_u32_offset(c,g%(k/128),k));
    }
}
// H=0 retains the general geometry for other sizes. Each warp computes
// 32x32 or 16x64 with exactly 32 FP32 accumulators per lane.
template<int H,bool Wide=false> struct Shape7 {
    static_assert(!Wide || H==64);
    static constexpr int M=H==8 || H==16 ? 16 : (H==32 || Wide) ? 32 : 64;
    static constexpr int N=10240/M, Rows=M/8, Groups=M==16?2:1;
    static constexpr int Bytes=10*128*Groups*sizeof(uint4);
};

template<int G>
__device__ __forceinline__ void fetch7(uint4* buf,const uint4* src,int k,int q,int lane){
    #pragma unroll
    for(int g=0;g<G;g++){
        auto* out=buf+g*128+(q&1)*64+lane;
        auto* in=src+g*k+q*64+lane;
        cp_async_16b(out,in);
        cp_async_16b(out+32,in+32);
    }
    cp_async_commit();
}

template<int M>
__device__ __forceinline__ void consume7(const Packed7<M>& f,const Implicit3x3& x,
    uint4* buf,const uint4* src,int base,int m,int n,int lane,float (&acc)[2][4][4]){
    constexpr int G=M==16?2:1, R=2/G;
    const int quad=lane>>2;
    #pragma unroll 1
    for(int pair=0;pair<2;pair++){
        const int kg=base/128+pair;
        uint32_t sa[R],scale[G];
        #pragma unroll
        for(int g=0;g<G;g++)
            scale[g]=reinterpret_cast<const uint32_t*>(x.sw)[((n/32+g)*(x.k/128)+kg)*32+lane];
        #pragma unroll
        for(int i=0;i<R;i++) sa[i]=f.scale[m+i*16+quad+8*(lane&1)][pair];
        #pragma unroll 1
        for(int t=0;t<2;t++){
            uint4 a[R];
            #pragma unroll
            for(int i=0;i<R;i++){
                int ar=m+i*16+(lane&15);
                int sector=(pair*4+t*2+(lane>>4))^(ar&7);
                a[i]=ldmatrix_x4(&f.a[ar][sector*4]);
            }
            const int q=kg*2+t;
            if(q+1<x.k/64) cp_async_wait<1>();
            else cp_async_wait<0>();
            // Only this lane reads its own copies. Each group covers 32 channels.
            #pragma unroll
            for(int g=0;g<G;g++){
                #pragma unroll
                for(int h=0;h<2;h++){
                    uint4 w=buf[g*128+t*64+h*32+lane];
                    #pragma unroll
                    for(int v=0;v<2;v++){
                        int j=h*2+v;
                        uint2 wb=v?make_uint2(w.z,w.w):make_uint2(w.x,w.y);
                        unsigned sb=__shfl_sync(kFullMask,scale[g],j*8+quad);
                        #pragma unroll
                        for(int i=0;i<R;i++)
                            mma_mxf4_m16n8k64(acc[g*R+i][j],a[i],wb,(sa[i]>>(16*t))&65535u,
                                0,0,(sb>>(16*t))&65535u,0,0);
                    }
                }
            }
            asm volatile("" ::: "memory");
            if(q+2<x.k/64) fetch7<G>(buf,src,x.k,q+2,lane);
        }
    }
}

template<int P,int H,bool Wide=false>
__global__ void __launch_bounds__((P+10)*32,1)
implicit_mxfp4_test7_spatial(Implicit3x3 x){
    using S=Shape7<H,Wide>;
    constexpr int M=S::M,N=S::N,G=S::Groups,R=2/G;
    if constexpr(H!=0){ x.h=H; x.w=H; }
    __shared__ Stage7<M> s;
    const int tid=threadIdx.x,lane=tid&31;
    const int b=blockIdx.z,ty=blockIdx.y%(x.h/S::Rows)*S::Rows,tx=blockIdx.x*8;
    if(tid<P*32){
        produce7<P>(s,x,b,ty,tx);
        wait7<P>(6);
        return;
    }
    const int warp=(tid>>5)-P;
    constexpr int across=N/(G*32);
    const int m=warp/across*(16*R),n=blockIdx.y/(x.h/S::Rows)*N+(warp%across)*32*G;
    extern __shared__ uint4 weight_slots7[];
    uint4* buf=weight_slots7+warp*128*G;
    const uint4* src=reinterpret_cast<const uint4*>(x.weights)+size_t(n/32)*x.k;
    fetch7<G>(buf,src,x.k,0,lane);
    fetch7<G>(buf,src,x.k,1,lane);
    float acc[2][4][4]={};
    #pragma unroll 1
    for(int base=0;base<x.k;base+=256){
        int slot=(base>>8)&1;
        wait7<P>(1+slot);
        consume7(s.slots[slot],x,buf,src,base,m,n,lane,acc);
        if(base+512<x.k) arrive7<P>(3+slot);
    }
    wait7<P>(6);
    // Preserve FP32 bias then residual addition, with a single final BF16 rounding.
    #pragma unroll
    for(int z=0;z<2;z++){
        #pragma unroll
        for(int r=0;r<2;r++){
            int pos=m+(z%R)*16+(lane>>2)+8*r;
            size_t pixel=(size_t(b)*x.h+ty+pos/8)*x.w+tx+pos%8;
            #pragma unroll
            for(int j=0;j<4;j++){
                int c=n+(z/R)*32+j*8+(lane&3)*2;
                size_t dst=pixel*x.cout+c;
                float a=acc[z][j][2*r],d=acc[z][j][2*r+1];
                if(x.bias){a+=__bfloat162float(x.bias[c]);d+=__bfloat162float(x.bias[c+1]);}
                if(x.residual){a+=__bfloat162float(x.residual[dst]);d+=__bfloat162float(x.residual[dst+1]);}
                *reinterpret_cast<bf162*>(x.output+dst)=__floats2bfloat162_rn(a,d);
            }
        }
    }
}

template<int P,int H,bool Wide=false>
void configure7(){
    cuda_check(cudaFuncSetAttribute(implicit_mxfp4_test7_spatial<P,H,Wide>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,Shape7<H,Wide>::Bytes),"Test 7 shared memory");
}
template<int P>
void configureShapes7(){
    configure7<P,0>(); configure7<P,64>(); configure7<P,64,true>(); configure7<P,32>(); configure7<P,16>(); configure7<P,8>();
}
template<int P,int H,bool Wide=false>
void run7(Implicit3x3 x,int batch,cudaStream_t stream){
    using S=Shape7<H,Wide>;
    dim3 grid(x.w/8,(x.h/S::Rows)*(x.cout/S::N),batch);
    implicit_mxfp4_test7_spatial<P,H,Wide><<<grid,(P+10)*32,S::Bytes,stream>>>(x);
}
template<int P>
void dispatch7(Implicit3x3 x,int batch,cudaStream_t stream){
    if(x.h==x.w){
        // 4x8 pixels, one complete 320-channel output per CTA. Same grid
        // cardinality as 8x8 pixels with two 160-channel tiles.
        if(x.h==64 && x.wide64 && x.cout==320) return run7<P,64,true>(x,batch,stream);
        if(x.h==64) return run7<P,64>(x,batch,stream);
        if(x.h==32 && x.cout%320==0) return run7<P,32>(x,batch,stream);
        if(x.h==16 && x.cout%640==0) return run7<P,16>(x,batch,stream);
        if(x.h==8 && x.cout%640==0) return run7<P,8>(x,batch,stream);
    }
    run7<P,0>(x,batch,stream);
}
} // implicit12

void prepare_implicit7(const uint8_t* w,const uint8_t* sw,uint8_t* dst,uint8_t* scales,
                       int n,int k,int producers,cudaStream_t stream){
    using namespace implicit12;
    switch(producers){
    case 4: configureShapes7<4>(); break;
    case 6: configureShapes7<6>(); break;
    case 8: configureShapes7<8>(); break;
    case 16: configureShapes7<16>(); break;
    default: throw std::invalid_argument("Invalid Test 7 producer count");
    }
    if(!w) return; // validated offline data already uploaded
    reorder7<<<(n*(k/32)+255)/256,256,0,stream>>>(w,sw,reinterpret_cast<uint4*>(dst),
        reinterpret_cast<uint32_t*>(scales),n,k);
    cuda_check(cudaGetLastError(),"Test 7 weight reorder");
}

void launch_implicit3x3(Implicit3x3 x,int batch,int tile_n,cudaStream_t stream){
    if(tile_n==7) {
        if(x.cout%160 || x.cin%64 || x.h%8 || x.w%8 ||
           x.k!=((9*x.cin+255)&~255) || x.input==x.output)
            throw std::invalid_argument("Unsupported Test 7 convolution shape or alias");
        using namespace implicit12;
        switch(x.producers){
        case 4: dispatch7<4>(x,batch,stream); break;
        case 6: dispatch7<6>(x,batch,stream); break;
        case 8: dispatch7<8>(x,batch,stream); break;
        case 16: dispatch7<16>(x,batch,stream); break;
        default: throw std::invalid_argument("Invalid Test 7 producer count");
        }
        cuda_check(cudaGetLastError(),"implicit_mxfp4_test7_spatial");
        return;
    }
    if(tile_n==6) { // Test 6 selector, distinct from the legacy N160 kernel
        if(x.cout%160 || x.cin%64 || x.h%8 || x.w%8 ||
           x.k!=((9*x.cin+255)&~255) || x.input==x.output)
            throw std::invalid_argument("Unsupported Test 6 convolution shape or alias");
        dim3 grid(x.w/8,(x.h/8)*(x.cout/160),batch);
        implicit12::implicit_mxfp4_m64n160k256<<<grid,320,0,stream>>>(x);
        cuda_check(cudaGetLastError(),"implicit_mxfp4_m64n160k256");
        return;
    }
    if(tile_n==128) {
        if(x.cout%32 || x.cin%64 || x.h%16 || x.w%16 ||
           x.k!=((9*x.cin+255)&~255) || x.input==x.output)
            throw std::invalid_argument("Unsupported Test 5 convolution shape or alias");
        dim3 grid(x.w/16,(x.h/16)*((x.cout+127)/128),batch);
        implicit12::implicit_mxfp4_m256n128k128<<<grid,512,0,stream>>>(x);
        cuda_check(cudaGetLastError(),"implicit_mxfp4_m256n128k128");
        return;
    }
    if((tile_n!=160 && tile_n!=320) || x.cout%tile_n || x.cin%64 ||
       x.h%4 || x.w%8 || x.k!=((9*x.cin+255)&~255) || x.input==x.output)
        throw std::invalid_argument("Unsupported implicit convolution shape or alias");
    dim3 grid(x.w/8,(x.h/4)*(x.cout/tile_n),batch);
    if(tile_n==320) implicit12::implicit_mxfp4_conv3x3<320><<<grid,320,0,stream>>>(x);
    else implicit12::implicit_mxfp4_conv3x3<160><<<grid,160,0,stream>>>(x);
    cuda_check(cudaGetLastError(),"implicit_mxfp4_conv3x3");
}
} // hyper
