#pragma once

#include "gdn_types.hpp"
#include "gdn_bfloat16.hpp"
#include <cmath>

namespace gdn {

// Scalar correctness baseline, compiled unchanged by the CPU and CUDA
// launchers. No Tensor Cores, atomics, implicit state reset, or AD dependency.
// Launch every phase in order with a barrier between phases. A phase's jobs
// may execute in any order. Tensor/state/gradient buffers must not alias;
// especially si/so and dso/dsi history moves are not in-place operations.
// si and dso may be null (all zero); so, dsi and dp may be null (discard).
// The caller validates positive configuration dimensions and allocation sizes.
// Backward requires the forward tape for the same p, x, si and n. It covers
// the loss on both y and final cache, including convolution-history adjoints.
// dx/dsi are overwritten, dp is accumulated; the caller initializes dp once.
template<class T> GDN_HD inline T sigmoid(T x) {
  if (x >= T(0)) return T(1)/(T(1)+::exp(-x));
  const T e=::exp(x); return e/(T(1)+e);
}
template<class T> GDN_HD inline T silu(T x) { return x*sigmoid(x); }
template<class T> GDN_HD inline T silu_derivative(T x) {
  const T s=sigmoid(x); return s*(T(1)+x*(T(1)-s));
}
template<class T> GDN_HD inline T softplus(T x) {
  if (x > T(20)) return x;
  return (x > T(0) ? x : T(0)) + ::log1p(::exp(x > T(0) ? -x : x));
}
template<class T> GDN_HD inline T softplus_derivative(T x) {
  return x > T(20) ? T(1) : sigmoid(x);
}

template<class T> GDN_HD inline T history_value(
    const T* raw, const T* si, std::size_t history_offset,
    std::size_t width, int history, long long token, std::size_t channel) {
  if (token >= 0) return raw[std::size_t(token)*width+channel];
  return si ? si[history_offset+std::size_t(token+history)*width+channel] : T(0);
}

template<class T,class Storage> GDN_HD inline void forward_job(
    int phase, std::size_t job, const Config& c, std::size_t n,
    const Storage* parameters, const Storage* input, const T* si, T* w, Storage* y, T* so,
    bool save_intermediates=true, int wy_chunk=0, std::size_t batches=1,bool bf16_dot=false) {
  const ReadStorage<T,Storage> p{parameters},x{input};
  const ParamLayout a(c); const StateLayout s(c); const WorkspaceLayout b(c,n,save_intermediates,wy_chunk,batches);
  const std::size_t qn=c.q_width(), vn=c.v_width(), sn=qn*c.value_dim;
  const std::size_t d=c.dim, hcount=c.heads, kd=c.key_dim, vd=c.value_dim;
  const int history=c.conv_size-1;
  if (job >= forward_jobs(phase,c,n,batches)) return;
  if (phase == 0) {
    const std::size_t t=job;
    T sum=0;
    for (std::size_t i=0;i<d;++i) { const T v=x[t*d+i]; sum+=v*v; }
    const T inv=T(1)/::sqrt(sum/T(d)+T(c.norm_epsilon));
    w[b.inv_x+t]=inv;
    for (std::size_t i=0;i<d;++i) w[b.z+t*d+i]=x[t*d+i]*inv*p[a.in_norm+i];
  } else if (phase == 1) {
    const std::size_t width=2*qn+2*vn+2*hcount;
    const std::size_t t=job/width;
    std::size_t j=job%width, po=0, wo=0;
    if (j<qn) { po=a.q; wo=b.raw_q; }
    else if ((j-=qn)<qn) { po=a.k; wo=b.raw_k; }
    else if ((j-=qn)<vn) { po=a.v; wo=b.raw_v; }
    else if ((j-=vn)<vn) { po=a.gate; wo=b.gate; }
    else if ((j-=vn)<hcount) { po=a.dt_proj; wo=b.dt; }
    else { j-=hcount; po=a.beta; wo=b.beta_logit; }
    const std::size_t outwidth=(wo==b.raw_q||wo==b.raw_k)?qn:
      ((wo==b.raw_v||wo==b.gate)?vn:hcount);
    T sum=0;
    for (std::size_t i=0;i<d;++i) sum+=projection_operand<T,Storage>(p[po+j*d+i],bf16_dot)*projection_operand<T,Storage>(w[b.z+t*d+i],bf16_dot);
    w[wo+t*outwidth+j]=sum;
  } else if (phase == 2) {
    const std::size_t width=2*qn+vn, t=job/width, sample=t/n, local=t%n;
    std::size_t j=job%width, raw, pre, kernel, hoff, cw;
    if (j<qn) { raw=b.raw_q; pre=b.pre_q; kernel=a.conv_q; hoff=s.conv_q; cw=qn; }
    else if ((j-=qn)<qn) { raw=b.raw_k; pre=b.pre_k; kernel=a.conv_k; hoff=s.conv_k; cw=qn; }
    else { j-=qn; raw=b.raw_v; pre=b.pre_v; kernel=a.conv_v; hoff=s.conv_v; cw=vn; }
    T sum=0;
    // Reverse tap order matches the existing scalar reference's accumulation.
    for (int tap=c.conv_size-1;tap>=0;--tap) {
      const long long token=static_cast<long long>(local)-history+tap;
      sum+=p[kernel+j*c.conv_size+tap]*history_value(w+raw+sample*n*cw,
          si?si+sample*s.total:nullptr,hoff,cw,history,token,j);
    }
    w[pre+t*cw+j]=sum;
    if (pre==b.pre_v) w[b.v+t*vn+j]=silu(sum);
  } else if (phase == 3) {
    const std::size_t t=job/hcount, h=job%hcount;
    T sq=0, sk=0;
    for (std::size_t i=0;i<kd;++i) {
      const T q=silu(w[b.pre_q+t*qn+h*kd+i]);
      const T k=silu(w[b.pre_k+t*qn+h*kd+i]); sq+=q*q; sk+=k*k;
    }
    const T iq=T(1)/::sqrt(sq+T(1e-6)), ik=T(1)/::sqrt(sk+T(1e-6));
    const T scale=T(1)/::sqrt(T(kd));
    w[b.inv_q+job]=iq; w[b.inv_k+job]=ik;
    for (std::size_t i=0;i<kd;++i) {
      w[b.q+t*qn+h*kd+i]=silu(w[b.pre_q+t*qn+h*kd+i])*iq*scale;
      w[b.k+t*qn+h*kd+i]=silu(w[b.pre_k+t*qn+h*kd+i])*ik;
    }
    w[b.alpha+job]=::exp(-::exp(p[a.A_log+h])*softplus(w[b.dt+job]+p[a.dt_bias+h]));
    w[b.beta+job]=sigmoid(w[b.beta_logit+job]+p[a.beta_bias+h]);
  } else if (phase == 4) {
    const std::size_t sample=job/hcount,h=job%hcount,hs=h*kd*vd;
    const std::size_t tape=sample*(save_intermediates?n+1:2)*sn,cache=sample*s.total;
    for (std::size_t i=0;i<kd*vd;++i) w[b.states+tape+hs+i]=si?si[cache+hs+i]:T(0);
    for (std::size_t t=0;t<n;++t) {
      const std::size_t row=sample*n+t;
      const std::size_t previous=save_intermediates?t:t%2;
      const std::size_t next=save_intermediates?t+1:(t+1)%2;
      const T alpha=w[b.alpha+row*hcount+h], beta=w[b.beta+row*hcount+h];
      for (std::size_t j=0;j<vd;++j) {
        T pred=0;
        for (std::size_t i=0;i<kd;++i)
          pred+=w[b.k+row*qn+h*kd+i]*w[b.states+tape+previous*sn+hs+i*vd+j];
        const T e=w[b.v+row*vn+h*vd+j]-alpha*pred;
        if (save_intermediates) w[b.error+row*vn+h*vd+j]=e;
        T r=0;
        for (std::size_t i=0;i<kd;++i) {
          const T value=alpha*w[b.states+tape+previous*sn+hs+i*vd+j]
            +beta*w[b.k+row*qn+h*kd+i]*e;
          w[b.states+tape+next*sn+hs+i*vd+j]=value;
          r+=w[b.q+row*qn+h*kd+i]*value;
        }
        w[b.readout+row*vn+h*vd+j]=r;
      }
    }
    if (so) for (std::size_t i=0;i<kd*vd;++i)
      so[cache+hs+i]=w[b.states+tape+(save_intermediates?n:n%2)*sn+hs+i];
  } else if (phase == 5) {
    const std::size_t t=job/hcount, h=job%hcount;
    T sum=0;
    for (std::size_t j=0;j<vd;++j) { const T r=w[b.readout+t*vn+h*vd+j]; sum+=r*r; }
    const T inv=T(1)/::sqrt(sum/T(vd)+T(c.norm_epsilon));
    w[b.inv_r+job]=inv;
    for (std::size_t j=0;j<vd;++j) {
      const std::size_t at=t*vn+h*vd+j;
      w[b.mixed+at]=w[b.readout+at]*inv*p[a.out_norm+j]*silu(w[b.gate+at]);
    }
  } else if (phase == 6) {
    const std::size_t t=job/d, j=job%d;
    T sum=0;
    for (std::size_t i=0;i<vn;++i) sum+=projection_operand<T,Storage>(p[a.out+j*vn+i],bf16_dot)*projection_operand<T,Storage>(w[b.mixed+t*vn+i],bf16_dot);
    y[job]=x[job]+sum;
  } else if (phase == 7 && so) {
    const std::size_t width=2*qn+vn, packed_row=job/width;
    const std::size_t sample=packed_row/std::size_t(history),row=packed_row%std::size_t(history);
    std::size_t j=job%width, raw, hoff, cw;
    if (j<qn) { raw=b.raw_q; hoff=s.conv_q; cw=qn; }
    else if ((j-=qn)<qn) { raw=b.raw_k; hoff=s.conv_k; cw=qn; }
    else { j-=qn; raw=b.raw_v; hoff=s.conv_v; cw=vn; }
    const long long token=static_cast<long long>(n)-history+static_cast<long long>(row);
    so[sample*s.total+hoff+row*cw+j]=history_value(w+raw+sample*n*cw,
        si?si+sample*s.total:nullptr,hoff,cw,history,token,j);
  }
}

template<class T,class Storage> GDN_HD inline void backward_job(
    int phase, std::size_t job, const Config& c, std::size_t n,
    const Storage* parameters, const Storage* input, const T* si, T* w,
    const Storage* output_grad, const T* dso, Storage* dx, T* dsi, T* dp, int wy_chunk=0, std::size_t batches=1,bool bf16_dot=false) {
  const ReadStorage<T,Storage> p{parameters},x{input},dy{output_grad};
  const ParamLayout a(c); const StateLayout s(c); const WorkspaceLayout b(c,n,true,wy_chunk,batches);
  const std::size_t qn=c.q_width(), vn=c.v_width(), sn=qn*c.value_dim;
  const std::size_t d=c.dim, hcount=c.heads, kd=c.key_dim, vd=c.value_dim;
  const int history=c.conv_size-1;
  if (job >= backward_jobs(phase,c,n,batches)) return;
  if (phase == 0) {
    const std::size_t t=job/vn, j=job%vn;
    T sum=0;
    for (std::size_t i=0;i<d;++i) sum+=gradient_operand(dy[t*d+i],bf16_dot)*projection_operand<T,Storage>(p[a.out+i*vn+j],bf16_dot);
    w[b.d_mixed+job]=sum;
  } else if (phase == 1) {
    const std::size_t t=job/hcount, h=job%hcount;
    const T inv=w[b.inv_r+job];
    T dot=0;
    for (std::size_t j=0;j<vd;++j) {
      const std::size_t at=t*vn+h*vd+j;
      dot+=w[b.d_mixed+at]*silu(w[b.gate+at])*p[a.out_norm+j]*w[b.readout+at];
    }
    for (std::size_t j=0;j<vd;++j) {
      const std::size_t at=t*vn+h*vd+j;
      const T r=w[b.readout+at], g=w[b.gate+at], dm=w[b.d_mixed+at];
      w[b.d_readout+at]=inv*dm*silu(g)*p[a.out_norm+j]-r*inv*inv*inv*dot/T(vd);
      w[b.d_gate+at]=dm*r*inv*p[a.out_norm+j]*silu_derivative(g);
    }
  } else if (phase == 2) {
    // One (sample,head) owns its adjoint. Different samples never share state.
    const std::size_t sample=job/hcount,h=job%hcount,hs=h*kd*vd;
    const std::size_t tape=sample*(n+1)*sn,adjoint=sample*sn,cache=sample*s.total;
    for (std::size_t i=0;i<kd*vd;++i) w[b.d_state+adjoint+hs+i]=dso?dso[cache+hs+i]:T(0);
    for (std::size_t ti=n;ti>0;--ti) {
      const std::size_t t=ti-1,row=sample*n+t,hat=row*hcount+h;
      const T alpha=w[b.alpha+hat], beta=w[b.beta+hat];
      for (std::size_t i=0;i<kd;++i) {
        T dq=0;
        for (std::size_t j=0;j<vd;++j) {
          const T dr=w[b.d_readout+row*vn+h*vd+j];
          dq+=dr*w[b.states+tape+(t+1)*sn+hs+i*vd+j];
          w[b.d_state+adjoint+hs+i*vd+j]+=w[b.q+row*qn+h*kd+i]*dr;
        }
        w[b.d_q+row*qn+h*kd+i]=dq;
      }
      T dbeta=0;
      for (std::size_t j=0;j<vd;++j) {
        T dot=0;
        for (std::size_t i=0;i<kd;++i)
          dot+=w[b.k+row*qn+h*kd+i]*w[b.d_state+adjoint+hs+i*vd+j];
        const T de=beta*dot;
        w[b.d_error+sample*vn+h*vd+j]=de;
        w[b.d_v+row*vn+h*vd+j]=de;
        dbeta+=dot*w[b.error+row*vn+h*vd+j];
      }
      T dalpha=0;
      for (std::size_t i=0;i<kd;++i) {
        const T k=w[b.k+row*qn+h*kd+i];
        T dk=0;
        for (std::size_t j=0;j<vd;++j) {
          const T ds=w[b.d_state+adjoint+hs+i*vd+j];
          const T de=w[b.d_error+sample*vn+h*vd+j];
          const T prev=w[b.states+tape+t*sn+hs+i*vd+j];
          dk+=beta*ds*w[b.error+row*vn+h*vd+j]-alpha*prev*de;
          const T ddecayed=ds-k*de;
          dalpha+=ddecayed*prev;
          w[b.d_state+adjoint+hs+i*vd+j]=alpha*ddecayed;
        }
        w[b.d_k+row*qn+h*kd+i]=dk;
      }
      w[b.d_alpha+hat]=dalpha; w[b.d_beta+hat]=dbeta;
    }
    if (dsi) for (std::size_t i=0;i<kd*vd;++i) dsi[cache+hs+i]=w[b.d_state+adjoint+hs+i];
  } else if (phase == 3) {
    const std::size_t t=job/hcount, h=job%hcount;
    const T iq=w[b.inv_q+job], ik=w[b.inv_k+job], scale=T(1)/::sqrt(T(kd));
    T dotq=0, dotk=0;
    for (std::size_t i=0;i<kd;++i) {
      const std::size_t at=t*qn+h*kd+i;
      dotq+=w[b.d_q+at]*silu(w[b.pre_q+at]);
      dotk+=w[b.d_k+at]*silu(w[b.pre_k+at]);
    }
    for (std::size_t i=0;i<kd;++i) {
      const std::size_t at=t*qn+h*kd+i;
      const T pq=w[b.pre_q+at], pk=w[b.pre_k+at];
      w[b.d_pre_q+at]=scale*iq*(w[b.d_q+at]-silu(pq)*iq*iq*dotq)*silu_derivative(pq);
      w[b.d_pre_k+at]=ik*(w[b.d_k+at]-silu(pk)*ik*ik*dotk)*silu_derivative(pk);
    }
    for (std::size_t j=0;j<vd;++j) {
      const std::size_t at=t*vn+h*vd+j;
      w[b.d_pre_v+at]=w[b.d_v+at]*silu_derivative(w[b.pre_v+at]);
    }
    const T u=w[b.dt+job]+p[a.dt_bias+h], apos=::exp(p[a.A_log+h]);
    const T dlogalpha=w[b.d_alpha+job]*w[b.alpha+job];
    w[b.d_dt+job]=-dlogalpha*apos*softplus_derivative(u);
    w[b.d_A_log+job]=-dlogalpha*apos*softplus(u);
    const T beta=w[b.beta+job];
    w[b.d_beta_logit+job]=w[b.d_beta+job]*beta*(T(1)-beta);
  } else if (phase == 4) {
    // Gather the adjoints of causal-convolution consumers. Include the final
    // history's identity path, including short chunks carrying old history.
    const std::size_t width=2*qn+vn,packed_row=job/width;
    const std::size_t sample=packed_row/(n+history),row=packed_row%(n+history);
    const long long pos=static_cast<long long>(row)-history;
    std::size_t j=job%width, dpre, draw, kernel, hoff, cw;
    if (j<qn) { dpre=b.d_pre_q; draw=b.d_raw_q; kernel=a.conv_q; hoff=s.conv_q; cw=qn; }
    else if ((j-=qn)<qn) { dpre=b.d_pre_k; draw=b.d_raw_k; kernel=a.conv_k; hoff=s.conv_k; cw=qn; }
    else { j-=qn; dpre=b.d_pre_v; draw=b.d_raw_v; kernel=a.conv_v; hoff=s.conv_v; cw=vn; }
    const long long begin=pos>0?pos:0;
    const long long last=static_cast<long long>(n)-1;
    const long long end=pos+history<last?pos+history:last;
    T sum=0;
    for (long long t=begin;t<=end;++t) {
      const std::size_t tap=std::size_t(pos-t+history);
      sum+=w[dpre+(sample*n+std::size_t(t))*cw+j]*p[kernel+j*c.conv_size+tap];
    }
    const long long final_row=pos-static_cast<long long>(n)+history;
    if (dso && final_row>=0 && final_row<history)
      sum+=dso[sample*s.total+hoff+std::size_t(final_row)*cw+j];
    if (pos>=0) w[draw+(sample*n+std::size_t(pos))*cw+j]=sum;
    else if (dsi) dsi[sample*s.total+hoff+row*cw+j]=sum;
  } else if (phase == 5) {
    const std::size_t t=job/d, i=job%d;
    T sum=0;
    for (std::size_t j=0;j<qn;++j)
      sum+=projection_operand<T,Storage>(p[a.q+j*d+i],bf16_dot)*gradient_operand(w[b.d_raw_q+t*qn+j],bf16_dot)+projection_operand<T,Storage>(p[a.k+j*d+i],bf16_dot)*gradient_operand(w[b.d_raw_k+t*qn+j],bf16_dot);
    for (std::size_t j=0;j<vn;++j)
      sum+=projection_operand<T,Storage>(p[a.v+j*d+i],bf16_dot)*gradient_operand(w[b.d_raw_v+t*vn+j],bf16_dot)+projection_operand<T,Storage>(p[a.gate+j*d+i],bf16_dot)*gradient_operand(w[b.d_gate+t*vn+j],bf16_dot);
    for (std::size_t j=0;j<hcount;++j)
      sum+=projection_operand<T,Storage>(p[a.dt_proj+j*d+i],bf16_dot)*gradient_operand(w[b.d_dt+t*hcount+j],bf16_dot)
          +projection_operand<T,Storage>(p[a.beta+j*d+i],bf16_dot)*gradient_operand(w[b.d_beta_logit+t*hcount+j],bf16_dot);
    w[b.d_z+job]=sum;
  } else if (phase == 6) {
    const std::size_t t=job;
    const T inv=w[b.inv_x+t];
    T dot=0;
    for (std::size_t i=0;i<d;++i) dot+=w[b.d_z+t*d+i]*p[a.in_norm+i]*x[t*d+i];
    for (std::size_t i=0;i<d;++i)
      dx[t*d+i]=dy[t*d+i]+inv*w[b.d_z+t*d+i]*p[a.in_norm+i]
        -x[t*d+i]*inv*inv*inv*dot/T(d);
  } else if (phase == 7 && dp) {
    // Each shared parameter has one writer. += accumulates contributions from
    // all samples and successive chunks/loops directly into the persistent gradient buffer.
    T sum=0;
    if (job<a.out_norm) {
      const std::size_t i=job-a.in_norm;
      for (std::size_t t=0;t<n*batches;++t) sum+=w[b.d_z+t*d+i]*x[t*d+i]*w[b.inv_x+t];
    } else if (job<a.q) {
      const std::size_t j=job-a.out_norm;
      for (std::size_t t=0;t<n*batches;++t) for (std::size_t h=0;h<hcount;++h) {
        const std::size_t at=t*vn+h*vd+j;
        sum+=w[b.d_mixed+at]*silu(w[b.gate+at])*w[b.readout+at]*w[b.inv_r+t*hcount+h];
      }
    } else if (job<a.out || (job>=a.dt_proj && job<a.beta_bias)) {
      std::size_t po, go, width;
      if (job<a.k) { po=a.q; go=b.d_raw_q; width=qn; }
      else if (job<a.v) { po=a.k; go=b.d_raw_k; width=qn; }
      else if (job<a.gate) { po=a.v; go=b.d_raw_v; width=vn; }
      else if (job<a.out) { po=a.gate; go=b.d_gate; width=vn; }
      else if (job<a.beta) { po=a.dt_proj; go=b.d_dt; width=hcount; }
      else { po=a.beta; go=b.d_beta_logit; width=hcount; }
      const std::size_t j=(job-po)/d, i=(job-po)%d;
      for (std::size_t t=0;t<n*batches;++t) sum+=gradient_operand(w[go+t*width+j],bf16_dot)*projection_operand<T,Storage>(w[b.z+t*d+i],bf16_dot);
    } else if (job<a.dt_proj) {
      const std::size_t j=(job-a.out)/vn, i=(job-a.out)%vn;
      for (std::size_t t=0;t<n*batches;++t) sum+=gradient_operand(dy[t*d+j],bf16_dot)*projection_operand<T,Storage>(w[b.mixed+t*vn+i],bf16_dot);
    } else if (job<a.conv_q) {
      std::size_t h, go;
      if (job<a.A_log) { h=job-a.beta_bias; go=b.d_beta_logit; }
      else if (job<a.D) { h=job-a.A_log; go=b.d_A_log; }
      else if (job<a.dt_bias) { return; }  // Registered, unused official D.
      else { h=job-a.dt_bias; go=b.d_dt; }
      for (std::size_t t=0;t<n*batches;++t) sum+=w[go+t*hcount+h];
    } else {
      std::size_t po, raw, pre, hoff, width;
      if (job<a.conv_k) { po=a.conv_q; raw=b.raw_q; pre=b.d_pre_q; hoff=s.conv_q; width=qn; }
      else if (job<a.conv_v) { po=a.conv_k; raw=b.raw_k; pre=b.d_pre_k; hoff=s.conv_k; width=qn; }
      else { po=a.conv_v; raw=b.raw_v; pre=b.d_pre_v; hoff=s.conv_v; width=vn; }
      const std::size_t channel=(job-po)/c.conv_size, tap=(job-po)%c.conv_size;
      for (std::size_t t=0;t<n*batches;++t) {
        const std::size_t sample=t/n,local=t%n;
        const long long pos=static_cast<long long>(local)-history+static_cast<long long>(tap);
        sum+=w[pre+t*width+channel]*history_value(w+raw+sample*n*width,
            si?si+sample*s.total:nullptr,hoff,width,history,pos,channel);
      }
    }
    dp[job]+=sum;
  }
}

// Keep the original homogeneous template overload, including callers that pass
// literal nullptr for unused phase arguments (Storage cannot be deduced there).
template<class T> GDN_HD inline void forward_job(
    int phase,std::size_t job,const Config& c,std::size_t n,
    const T* p,const T* x,const T* si,T* w,T* y,T* so,
    bool save=true,int wy_chunk=0,std::size_t batches=1,bool bf16_dot=false) {
    forward_job<T,T>(phase,job,c,n,p,x,si,w,y,so,save,wy_chunk,batches,bf16_dot);
}
template<class T> GDN_HD inline void backward_job(
    int phase,std::size_t job,const Config& c,std::size_t n,
    const T* p,const T* x,const T* si,T* w,const T* dy,const T* dso,
    T* dx,T* dsi,T* dp,int wy_chunk=0,std::size_t batches=1,bool bf16_dot=false) {
    backward_job<T,T>(phase,job,c,n,p,x,si,w,dy,dso,dx,dsi,dp,wy_chunk,batches,bf16_dot);
}

}  // namespace gdn
