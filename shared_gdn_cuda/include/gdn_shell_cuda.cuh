#pragma once

#include "gdn_math.hpp"
#include "gdn_cuda_compute.cuh"

namespace gdn { namespace shell_cuda {

// Feature-parallel shell, independent from WY products and parameter-gradient
// reduction. One warp owns one token or (token,head); all 32 lanes participate
// even when the feature width is odd/smaller than a warp. Only the FP32 sum
// order changes. No low-precision products, atomics, added global buffers or
// changes to the state/cache/hidden-storage rounding contracts.
__device__ inline float warp_sum(float value) {
    for (int offset=16;offset;offset/=2)
        value+=__shfl_down_sync(0xffffffffU,value,offset);
    return __shfl_sync(0xffffffffU,value,0);
}

template<int Phase,class Storage> __global__ void forward_kernel(
    Config c,std::size_t n,const Storage* parameters,const Storage* input,float* w,
    bool save_intermediates,int wy_chunk,std::size_t batches) {
    static_assert(Phase==0 || Phase==3 || Phase==5,"unsupported forward shell phase");
    const ReadStorage<float,Storage> p{parameters},x{input};
    const ParamLayout a(c); const WorkspaceLayout b(c,n,save_intermediates,wy_chunk,batches);
    const std::size_t d=c.dim,kd=c.key_dim,vd=c.value_dim,hcount=c.heads;
    const std::size_t qn=c.q_width(),vn=c.v_width();
    const std::size_t rows=n*batches*(Phase==0?1:hcount);
    const unsigned lane=threadIdx.x%32;
    for (std::size_t job=(std::size_t(blockIdx.x)*blockDim.x+threadIdx.x)/32;
         job<rows;job+=std::size_t(blockDim.x/32)*gridDim.x) {
        if constexpr (Phase==0) {
            float sum=0.f;
            for (std::size_t i=lane;i<d;i+=32) { const float v=x[job*d+i]; sum+=v*v; }
            const float inv=1.f/::sqrt(warp_sum(sum)/float(d)+float(c.norm_epsilon));
            if (!lane) w[b.inv_x+job]=inv;
            for (std::size_t i=lane;i<d;i+=32) w[b.z+job*d+i]=x[job*d+i]*inv*p[a.in_norm+i];
        } else if constexpr (Phase==3) {
            const std::size_t t=job/hcount,h=job%hcount;
            float sq=0.f,sk=0.f;
            for (std::size_t i=lane;i<kd;i+=32) {
                const float q=silu(w[b.pre_q+t*qn+h*kd+i]);
                const float k=silu(w[b.pre_k+t*qn+h*kd+i]); sq+=q*q; sk+=k*k;
            }
            const float iq=1.f/::sqrt(warp_sum(sq)+1e-6f),ik=1.f/::sqrt(warp_sum(sk)+1e-6f);
            const float scale=1.f/::sqrt(float(kd));
            if (!lane) {
                w[b.inv_q+job]=iq; w[b.inv_k+job]=ik;
                w[b.alpha+job]=::exp(-::exp(p[a.A_log+h])*softplus(w[b.dt+job]+p[a.dt_bias+h]));
                w[b.beta+job]=sigmoid(w[b.beta_logit+job]+p[a.beta_bias+h]);
            }
            for (std::size_t i=lane;i<kd;i+=32) {
                w[b.q+t*qn+h*kd+i]=silu(w[b.pre_q+t*qn+h*kd+i])*iq*scale;
                w[b.k+t*qn+h*kd+i]=silu(w[b.pre_k+t*qn+h*kd+i])*ik;
            }
        } else {
            const std::size_t t=job/hcount,h=job%hcount;
            float sum=0.f;
            for (std::size_t j=lane;j<vd;j+=32) { const float r=w[b.readout+t*vn+h*vd+j]; sum+=r*r; }
            const float inv=1.f/::sqrt(warp_sum(sum)/float(vd)+float(c.norm_epsilon));
            if (!lane) w[b.inv_r+job]=inv;
            for (std::size_t j=lane;j<vd;j+=32) {
                const std::size_t at=t*vn+h*vd+j;
                w[b.mixed+at]=w[b.readout+at]*inv*p[a.out_norm+j]*silu(w[b.gate+at]);
            }
        }
    }
}

template<int Phase,class Storage> __global__ void backward_kernel(
    Config c,std::size_t n,const Storage* parameters,const Storage* input,float* w,
    const Storage* output_grad,Storage* input_grad,int wy_chunk,std::size_t batches) {
    static_assert(Phase==1 || Phase==3 || Phase==6,"unsupported backward shell phase");
    const ReadStorage<float,Storage> p{parameters},x{input},dy{output_grad};
    const ParamLayout a(c); const WorkspaceLayout b(c,n,true,wy_chunk,batches);
    const std::size_t d=c.dim,kd=c.key_dim,vd=c.value_dim,hcount=c.heads;
    const std::size_t qn=c.q_width(),vn=c.v_width();
    const std::size_t rows=n*batches*(Phase==6?1:hcount);
    const unsigned lane=threadIdx.x%32;
    for (std::size_t job=(std::size_t(blockIdx.x)*blockDim.x+threadIdx.x)/32;
         job<rows;job+=std::size_t(blockDim.x/32)*gridDim.x) {
        if constexpr (Phase==1) {
            const std::size_t t=job/hcount,h=job%hcount;
            const float inv=w[b.inv_r+job];
            float dot=0.f;
            for (std::size_t j=lane;j<vd;j+=32) {
                const std::size_t at=t*vn+h*vd+j;
                dot+=w[b.d_mixed+at]*silu(w[b.gate+at])*p[a.out_norm+j]*w[b.readout+at];
            }
            dot=warp_sum(dot);
            for (std::size_t j=lane;j<vd;j+=32) {
                const std::size_t at=t*vn+h*vd+j;
                const float r=w[b.readout+at],g=w[b.gate+at],dm=w[b.d_mixed+at];
                w[b.d_readout+at]=inv*dm*silu(g)*p[a.out_norm+j]-r*inv*inv*inv*dot/float(vd);
                w[b.d_gate+at]=dm*r*inv*p[a.out_norm+j]*silu_derivative(g);
            }
        } else if constexpr (Phase==3) {
            const std::size_t t=job/hcount,h=job%hcount;
            const float iq=w[b.inv_q+job],ik=w[b.inv_k+job],scale=1.f/::sqrt(float(kd));
            float dotq=0.f,dotk=0.f;
            for (std::size_t i=lane;i<kd;i+=32) {
                const std::size_t at=t*qn+h*kd+i;
                dotq+=w[b.d_q+at]*silu(w[b.pre_q+at]);
                dotk+=w[b.d_k+at]*silu(w[b.pre_k+at]);
            }
            dotq=warp_sum(dotq); dotk=warp_sum(dotk);
            for (std::size_t i=lane;i<kd;i+=32) {
                const std::size_t at=t*qn+h*kd+i;
                const float pq=w[b.pre_q+at],pk=w[b.pre_k+at];
                w[b.d_pre_q+at]=scale*iq*(w[b.d_q+at]-silu(pq)*iq*iq*dotq)*silu_derivative(pq);
                w[b.d_pre_k+at]=ik*(w[b.d_k+at]-silu(pk)*ik*ik*dotk)*silu_derivative(pk);
            }
            for (std::size_t j=lane;j<vd;j+=32) {
                const std::size_t at=t*vn+h*vd+j;
                w[b.d_pre_v+at]=w[b.d_v+at]*silu_derivative(w[b.pre_v+at]);
            }
            if (!lane) {
                const float u=w[b.dt+job]+p[a.dt_bias+h],apos=::exp(p[a.A_log+h]);
                const float dlogalpha=w[b.d_alpha+job]*w[b.alpha+job];
                w[b.d_dt+job]=-dlogalpha*apos*softplus_derivative(u);
                w[b.d_A_log+job]=-dlogalpha*apos*softplus(u);
                const float beta=w[b.beta+job];
                w[b.d_beta_logit+job]=w[b.d_beta+job]*beta*(1.f-beta);
            }
        } else {
            const float inv=w[b.inv_x+job];
            float dot=0.f;
            for (std::size_t i=lane;i<d;i+=32) dot+=w[b.d_z+job*d+i]*p[a.in_norm+i]*x[job*d+i];
            dot=warp_sum(dot);
            for (std::size_t i=lane;i<d;i+=32)
                input_grad[job*d+i]=dy[job*d+i]+inv*w[b.d_z+job*d+i]*p[a.in_norm+i]
                    -x[job*d+i]*inv*inv*inv*dot/float(d);
        }
    }
}

template<class Storage> inline bool forward(cudaStream_t stream,int phase,
    const Config& c,std::size_t n,const Storage* p,const Storage* x,float* w,
    bool save,int wc,std::size_t batches) {
    if (phase!=0 && phase!=3 && phase!=5) return false;
    const auto rows=n*batches*(phase==0?1:std::size_t(c.heads));
    if (!rows) return true;
    const unsigned blocks=unsigned(std::min<std::size_t>(65535,(rows+3)/4));
    if (phase==0) forward_kernel<0,Storage><<<blocks,128,0,stream>>>(c,n,p,x,w,save,wc,batches);
    else if (phase==3) forward_kernel<3,Storage><<<blocks,128,0,stream>>>(c,n,p,x,w,save,wc,batches);
    else forward_kernel<5,Storage><<<blocks,128,0,stream>>>(c,n,p,x,w,save,wc,batches);
    cuda_compute::cuda_check(cudaGetLastError(),"launch GDN warp shell forward");
    return true;
}

template<class Storage> inline bool backward(cudaStream_t stream,int phase,
    const Config& c,std::size_t n,const Storage* p,const Storage* x,float* w,
    const Storage* dy,Storage* dx,int wc,std::size_t batches) {
    if (phase!=1 && phase!=3 && phase!=6) return false;
    const auto rows=n*batches*(phase==6?1:std::size_t(c.heads));
    if (!rows) return true;
    const unsigned blocks=unsigned(std::min<std::size_t>(65535,(rows+3)/4));
    if (phase==1) backward_kernel<1,Storage><<<blocks,128,0,stream>>>(c,n,p,x,w,dy,dx,wc,batches);
    else if (phase==3) backward_kernel<3,Storage><<<blocks,128,0,stream>>>(c,n,p,x,w,dy,dx,wc,batches);
    else backward_kernel<6,Storage><<<blocks,128,0,stream>>>(c,n,p,x,w,dy,dx,wc,batches);
    cuda_compute::cuda_check(cudaGetLastError(),"launch GDN warp shell backward");
    return true;
}

} } // namespace gdn::shell_cuda
