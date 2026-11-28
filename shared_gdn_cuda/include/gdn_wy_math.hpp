#pragma once

// Exact chunk-WY factorization and analytic VJP of the existing GDN update.
// All arithmetic uses T, with no inverse decay or reduced-precision products.
// The work buffer stores microchunk boundary matrices, never every token S_t.
#include "gdn_types.hpp"
#include <cstddef>

namespace gdn { namespace wy {

struct Shape {
    std::size_t n,h,k,v,c;
    GDN_HD Shape(std::size_t n_,std::size_t h_,std::size_t k_,std::size_t v_,std::size_t c_)
        : n(n_),h(h_),k(k_),v(v_),c(c_) {}
    GDN_HD Shape(const Config& cfg,std::size_t tokens,std::size_t chunk)
        : n(tokens),h(cfg.heads),k(cfg.key_dim),v(cfg.value_dim),c(chunk) {}
    GDN_HD std::size_t blocks() const { return n?1+(n-1)/c:0; }
    GDN_HD std::size_t length(std::size_t block) const { return n-block*c<c?n-block*c:c; }
    GDN_HD std::size_t row(std::size_t block,std::size_t head,std::size_t i) const {
        return ((block*c+i)*h+head);
    }
    GDN_HD std::size_t matrix(std::size_t block,std::size_t head,std::size_t i,std::size_t j) const {
        return ((block*h+head)*c+i)*c+j;
    }
    GDN_HD std::size_t state(std::size_t block,std::size_t head,std::size_t i,std::size_t j) const {
        return ((block*h+head)*k+i)*v+j;
    }
};

struct Layout {
    std::size_t prefix,decay,lower,gram,qk,w,u,states;
    std::size_t r,d_states,du_dot,ru_dot,d_decay,d_prefix,sdo,total;
    GDN_HD Layout(const Shape& s,bool training) {
        const auto rows=s.n*s.h, matrices=s.blocks()*s.h*s.c*s.c;
        const auto boundary=(s.blocks()+1)*s.h*s.k*s.v;
        std::size_t at=0;
#define GDN_WY_FIELD(name,count) name=at; at+=(count)
        GDN_WY_FIELD(prefix,rows);
        GDN_WY_FIELD(decay,matrices); GDN_WY_FIELD(lower,matrices);
        GDN_WY_FIELD(gram,matrices); GDN_WY_FIELD(qk,matrices);
        GDN_WY_FIELD(w,rows*s.k); GDN_WY_FIELD(u,rows*s.v);
        GDN_WY_FIELD(states,boundary);
#undef GDN_WY_FIELD
#define GDN_WY_FIELD(name,count) name=at; at+=(training?(count):0)
        GDN_WY_FIELD(r,rows*s.v); GDN_WY_FIELD(d_states,boundary);
        GDN_WY_FIELD(du_dot,matrices); GDN_WY_FIELD(ru_dot,matrices);
        GDN_WY_FIELD(d_decay,matrices); GDN_WY_FIELD(d_prefix,rows);
        GDN_WY_FIELD(sdo,rows*s.k);
#undef GDN_WY_FIELD
        total=at;
    }
    GDN_HD Layout(const Config& cfg,std::size_t tokens,std::size_t chunk,bool training)
        : Layout(Shape(cfg,tokens,chunk),training) {}
};

template<class T> struct Inputs { const T *q,*k,*v,*alpha,*beta; };
template<class T> struct Gradients { T *dq,*dk,*dv,*dalpha,*dbeta; };

GDN_HD inline std::size_t matrix_jobs(const Shape& s) { return s.blocks()*s.h*s.c*s.c; }
GDN_HD inline std::size_t solve_jobs(const Shape& s) { return s.blocks()*s.h*(s.k+s.v); }
GDN_HD inline std::size_t output_jobs(const Shape& s) { return s.n*s.h*s.v; }
GDN_HD inline std::size_t boundary_jobs(const Shape& s) { return s.h*s.v; }
GDN_HD inline std::size_t state_product_jobs(const Shape& s) { return s.n*s.h*s.k; }
GDN_HD inline std::size_t local_gradient_jobs(const Shape& s) { return s.n*s.h*(2*s.k+s.v+1); }
GDN_HD inline std::size_t product_vjp_jobs(const Shape& s) { return s.blocks()*s.h*(s.c+1); }

// prefix_i = product(alpha_0..alpha_i), D_ij = product(alpha_(j+1)..alpha_i).
// lower stores the strict lower part of T=I+beta_i D_ij dot(k_i,k_j).
// qk stores the unscaled QK dot: F_ij=D_ij*qk_ij. Every padded cell is written.
template<class T> GDN_HD inline void prepare_matrix_job(
    std::size_t job,const Shape& s,const Inputs<T>& in,T* work,bool training) {
    if (job>=matrix_jobs(s)) return;
    const Layout a(s,training);
    const auto j=job%s.c,i=(job/s.c)%s.c,bh=job/(s.c*s.c),h=bh%s.h,b=bh/s.h;
    const auto count=s.length(b);
    T decay=0,gram=0,qk=0,lower=0;
    if (i<count && j<=i) {
        const auto ri=s.row(b,h,i),rj=s.row(b,h,j);
        decay=T(1);
        for (std::size_t t=j+1;t<=i;++t) decay*=in.alpha[s.row(b,h,t)];
        for (std::size_t p=0;p<s.k;++p) {
            gram+=in.k[ri*s.k+p]*in.k[rj*s.k+p];
            qk+=in.q[ri*s.k+p]*in.k[rj*s.k+p];
        }
        if (j<i) lower=in.beta[ri]*decay*gram;
        if (!j) {
            T prefix=T(1);
            for (std::size_t t=0;t<=i;++t) prefix*=in.alpha[s.row(b,h,t)];
            work[a.prefix+ri]=prefix;
        }
    }
    work[a.decay+job]=decay; work[a.gram+job]=gram;
    work[a.qk+job]=qk; work[a.lower+job]=lower;
}

// Each feature owns a complete forward substitution. No explicit matrix
// inverse is formed. u initially contains Z, then the boundary pass writes U.
template<class T> GDN_HD inline void solve_feature_job(
    std::size_t job,const Shape& s,const Inputs<T>& in,T* work,bool training) {
    if (job>=solve_jobs(s)) return;
    const Layout a(s,training);
    const auto feature=job%(s.k+s.v),bh=job/(s.k+s.v),h=bh%s.h,b=bh/s.h;
    const bool key=feature<s.k;
    const auto f=key?feature:feature-s.k,width=key?s.k:s.v,offset=key?a.w:a.u;
    for (std::size_t i=0;i<s.length(b);++i) {
        const auto ri=s.row(b,h,i);
        T value=in.beta[ri]*(key?work[a.prefix+ri]*in.k[ri*s.k+f]:in.v[ri*s.v+f]);
        for (std::size_t j=0;j<i;++j)
            value-=work[a.lower+s.matrix(b,h,i,j)]*work[offset+s.row(b,h,j)*width+f];
        work[offset+ri*width+f]=value;
    }
}

// CPU/reference boundary pass. CUDA can replace this with shared live-state
// storage while preserving exactly these dependencies and boundary slots.
template<class T> GDN_HD inline void forward_boundary_column(
    std::size_t job,const Shape& s,const Inputs<T>& in,T* work,
    const T* initial,T* final,bool training) {
    if (job>=boundary_jobs(s)) return;
    const Layout a(s,training);
    const auto h=job/s.v,j=job%s.v;
    for (std::size_t p=0;p<s.k;++p) {
        const auto at=s.state(0,h,p,j);
        work[a.states+at]=initial?initial[at]:T(0);
    }
    for (std::size_t b=0;b<s.blocks();++b) {
        const auto count=s.length(b),last=count-1;
        for (std::size_t i=0;i<count;++i) {
            const auto ri=s.row(b,h,i);
            T value=work[a.u+ri*s.v+j];
            for (std::size_t p=0;p<s.k;++p)
                value-=work[a.w+ri*s.k+p]*work[a.states+s.state(b,h,p,j)];
            work[a.u+ri*s.v+j]=value;
        }
        for (std::size_t p=0;p<s.k;++p) {
            T value=work[a.prefix+s.row(b,h,last)]*work[a.states+s.state(b,h,p,j)];
            for (std::size_t i=0;i<count;++i)
                value+=work[a.decay+s.matrix(b,h,last,i)]*in.k[s.row(b,h,i)*s.k+p]*work[a.u+s.row(b,h,i)*s.v+j];
            work[a.states+s.state(b+1,h,p,j)]=value;
        }
    }
    if (final) for (std::size_t p=0;p<s.k;++p)
        final[s.state(0,h,p,j)]=work[a.states+s.state(s.blocks(),h,p,j)];
}

template<class T> GDN_HD inline void output_job(
    std::size_t job,const Shape& s,const Inputs<T>& in,T* work,T* output,bool training) {
    if (job>=output_jobs(s)) return;
    const Layout a(s,training);
    const auto j=job%s.v,row=job/s.v,h=row%s.h,t=row/s.h,b=t/s.c,i=t%s.c;
    T value=0;
    for (std::size_t p=0;p<s.k;++p)
        value+=in.q[row*s.k+p]*work[a.states+s.state(b,h,p,j)];
    value*=work[a.prefix+row];
    for (std::size_t r=0;r<=i;++r) {
        const auto at=s.matrix(b,h,i,r);
        value+=work[a.decay+at]*work[a.qk+at]*work[a.u+s.row(b,h,r)*s.v+j];
    }
    output[job]=value;
}

// Reverse chunk boundary pass. R solves T^T R = F^T dO + E dS_exit.
// This pass depends on Q/K/alpha/beta and dO/dS, not on token states.
template<class T> GDN_HD inline void backward_boundary_column(
    std::size_t job,const Shape& s,const Inputs<T>& in,T* work,
    const T* dout,const T* dfinal,T* dinitial) {
    if (job>=boundary_jobs(s)) return;
    const Layout a(s,true);
    const auto h=job/s.v,j=job%s.v;
    for (std::size_t p=0;p<s.k;++p)
        work[a.d_states+s.state(s.blocks(),h,p,j)]=dfinal?dfinal[s.state(0,h,p,j)]:T(0);
    for (std::size_t bb=s.blocks();bb>0;--bb) {
        const auto b=bb-1,count=s.length(b),last=count-1;
        for (std::size_t i=0;i<count;++i) {
            const auto ri=s.row(b,h,i);
            T value=0;
            for (std::size_t p=0;p<s.k;++p)
                value+=in.k[ri*s.k+p]*work[a.d_states+s.state(b+1,h,p,j)];
            value*=work[a.decay+s.matrix(b,h,last,i)];
            for (std::size_t r=i;r<count;++r) {
                const auto at=s.matrix(b,h,r,i);
                value+=work[a.decay+at]*work[a.qk+at]*dout[s.row(b,h,r)*s.v+j];
            }
            work[a.r+ri*s.v+j]=value;
        }
        for (std::size_t ii=count;ii>0;--ii) {
            const auto i=ii-1,ri=s.row(b,h,i);
            T value=work[a.r+ri*s.v+j];
            for (std::size_t r=i+1;r<count;++r)
                value-=work[a.lower+s.matrix(b,h,r,i)]*work[a.r+s.row(b,h,r)*s.v+j];
            work[a.r+ri*s.v+j]=value;
        }
        for (std::size_t p=0;p<s.k;++p) {
            T value=work[a.prefix+s.row(b,h,last)]*work[a.d_states+s.state(b+1,h,p,j)];
            for (std::size_t i=0;i<count;++i) {
                const auto ri=s.row(b,h,i);
                value+=work[a.prefix+ri]*(in.q[ri*s.k+p]*dout[ri*s.v+j]
                    -in.beta[ri]*in.k[ri*s.k+p]*work[a.r+ri*s.v+j]);
            }
            work[a.d_states+s.state(b,h,p,j)]=value;
        }
    }
    if (dinitial) for (std::size_t p=0;p<s.k;++p)
        dinitial[s.state(0,h,p,j)]=work[a.d_states+s.state(0,h,p,j)];
}

// The two pairwise dot products feed all remaining local VJPs.
template<class T> GDN_HD inline void pair_dot_job(
    std::size_t job,const Shape& s,const Inputs<T>&,T* work,const T* dout) {
    if (job>=matrix_jobs(s)) return;
    const Layout a(s,true);
    const auto j=job%s.c,i=(job/s.c)%s.c,bh=job/(s.c*s.c),h=bh%s.h,b=bh/s.h;
    T du=0,ru=0;
    if (i<s.length(b) && j<=i) for (std::size_t p=0;p<s.v;++p) {
        const T u=work[a.u+s.row(b,h,j)*s.v+p];
        du+=dout[s.row(b,h,i)*s.v+p]*u;
        ru+=work[a.r+s.row(b,h,i)*s.v+p]*u;
    }
    work[a.du_dot+job]=du; work[a.ru_dot+job]=ru;
}

// W is dead after boundary propagation and is reused as S_entry*R_i.
// dk is provisionally dS_exit*U_i; decay_partial_job must run before the
// actual local_gradient_job overwrites it with the complete key gradient.
template<class T> GDN_HD inline void state_product_job(
    std::size_t job,const Shape& s,const Inputs<T>&,T* work,
    const T* dout,const Gradients<T>& grad) {
    if (job>=state_product_jobs(s)) return;
    const Layout a(s,true);
    const auto p=job%s.k,row=job/s.k,h=row%s.h,t=row/s.h,b=t/s.c;
    T sdo=0,sr=0,dsu=0;
    for (std::size_t j=0;j<s.v;++j) {
        const T state=work[a.states+s.state(b,h,p,j)];
        sdo+=state*dout[row*s.v+j]; sr+=state*work[a.r+row*s.v+j];
        dsu+=work[a.d_states+s.state(b+1,h,p,j)]*work[a.u+row*s.v+j];
    }
    work[a.sdo+job]=sdo; work[a.w+job]=sr; grad.dk[job]=dsu;
}

// Cotangents of p_i and D_ij before differentiating their products.
template<class T> GDN_HD inline void decay_partial_job(
    std::size_t job,const Shape& s,const Inputs<T>& in,T* work,const Gradients<T>& grad) {
    if (job>=matrix_jobs(s)) return;
    const Layout a(s,true);
    const auto j=job%s.c,i=(job/s.c)%s.c,bh=job/(s.c*s.c),h=bh%s.h,b=bh/s.h;
    const auto count=s.length(b);
    T value=0;
    if (i<count && j<=i) {
        const auto ri=s.row(b,h,i),rj=s.row(b,h,j);
        value=work[a.qk+job]*work[a.du_dot+job];
        if (j<i) value-=in.beta[ri]*work[a.gram+job]*work[a.ru_dot+job];
        if (i+1==count) for (std::size_t p=0;p<s.k;++p)
            value+=in.k[rj*s.k+p]*grad.dk[rj*s.k+p];
        if (!j) {
            T dp=0;
            for (std::size_t p=0;p<s.k;++p)
                dp+=in.q[ri*s.k+p]*work[a.sdo+ri*s.k+p]
                    -in.beta[ri]*in.k[ri*s.k+p]*work[a.w+ri*s.k+p];
            if (i+1==count) for (std::size_t p=0;p<s.k;++p) for (std::size_t v=0;v<s.v;++v)
                dp+=work[a.states+s.state(b,h,p,v)]*work[a.d_states+s.state(b+1,h,p,v)];
            work[a.d_prefix+ri]=dp;
        }
    }
    work[a.d_decay+job]=value;
}

template<class T> GDN_HD inline void local_gradient_job(
    std::size_t job,const Shape& s,const Inputs<T>& in,T* work,const Gradients<T>& grad) {
    const auto width=2*s.k+s.v+1;
    if (job>=local_gradient_jobs(s)) return;
    const Layout a(s,true);
    const auto f=job%width,row=job/width,h=row%s.h,t=row/s.h,b=t/s.c,i=t%s.c;
    const auto count=s.length(b);
    const T beta=in.beta[row],prefix=work[a.prefix+row];
    if (f<s.k) {
        T value=prefix*work[a.sdo+row*s.k+f];
        for (std::size_t j=0;j<=i;++j) {
            const auto at=s.matrix(b,h,i,j);
            value+=work[a.decay+at]*in.k[s.row(b,h,j)*s.k+f]*work[a.du_dot+at];
        }
        grad.dq[row*s.k+f]=value;
    } else if (f<2*s.k) {
        const auto p=f-s.k;
        T value=work[a.decay+s.matrix(b,h,count-1,i)]*grad.dk[row*s.k+p]
            -beta*prefix*work[a.w+row*s.k+p];
        for (std::size_t r=i;r<count;++r) {
            const auto at=s.matrix(b,h,r,i),rr=s.row(b,h,r);
            value+=work[a.decay+at]*in.q[rr*s.k+p]*work[a.du_dot+at];
            if (r>i) value-=in.beta[rr]*work[a.decay+at]*in.k[rr*s.k+p]*work[a.ru_dot+at];
        }
        for (std::size_t j=0;j<i;++j) {
            const auto at=s.matrix(b,h,i,j);
            value-=beta*work[a.decay+at]*in.k[s.row(b,h,j)*s.k+p]*work[a.ru_dot+at];
        }
        grad.dk[row*s.k+p]=value;
    } else if (f<2*s.k+s.v) {
        const auto p=f-2*s.k;
        grad.dv[row*s.v+p]=beta*work[a.r+row*s.v+p];
    } else {
        T value=0;
        for (std::size_t p=0;p<s.v;++p) value+=work[a.r+row*s.v+p]*in.v[row*s.v+p];
        for (std::size_t p=0;p<s.k;++p) value-=prefix*in.k[row*s.k+p]*work[a.w+row*s.k+p];
        for (std::size_t j=0;j<i;++j) {
            const auto at=s.matrix(b,h,i,j);
            value-=work[a.decay+at]*work[a.gram+at]*work[a.ru_dot+at];
        }
        grad.dbeta[row]=value;
    }
}

// Independent reverse differentiation of each product column; no division by
// alpha/prefix is used, so zero and underflowed decay are handled naturally.
// Column C owns prefix; each other column owns one strict-lower D column.
template<class T> GDN_HD inline void product_vjp_job(
    std::size_t job,const Shape& s,const Inputs<T>& in,T* work) {
    if (job>=product_vjp_jobs(s)) return;
    const Layout a(s,true);
    const auto col=job%(s.c+1),bh=job/(s.c+1),h=bh%s.h,b=bh/s.h,count=s.length(b);
    T carry=0;
    if (col==s.c) {
        for (std::size_t ii=count;ii>0;--ii) {
            const auto i=ii-1,row=s.row(b,h,i);
            carry+=work[a.d_prefix+row];
            work[a.d_prefix+row]=carry*(i?work[a.prefix+s.row(b,h,i-1)]:T(1));
            carry*=in.alpha[row];
        }
    } else if (col<count) {
        for (std::size_t ii=count;ii>col+1;--ii) {
            const auto i=ii-1,at=s.matrix(b,h,i,col);
            carry+=work[a.d_decay+at];
            work[a.d_decay+at]=carry*work[a.decay+s.matrix(b,h,i-1,col)];
            carry*=in.alpha[s.row(b,h,i)];
        }
    }
}

template<class T> GDN_HD inline void alpha_reduce_job(
    std::size_t row,const Shape& s,const Inputs<T>&,T* work,const Gradients<T>& grad) {
    if (row>=s.n*s.h) return;
    const Layout a(s,true);
    const auto h=row%s.h,t=row/s.h,b=t/s.c,i=t%s.c;
    T value=work[a.d_prefix+row];
    for (std::size_t j=0;j<i;++j) value+=work[a.d_decay+s.matrix(b,h,i,j)];
    grad.dalpha[row]=value;
}

// Host execution of the same independent jobs used by the CUDA implementation.
// Passing training=false omits every backward-only array from the allocation.
template<class T> inline void forward(const Shape& s,const Inputs<T>& in,const T* initial,
                                     T* work,T* output,T* final,bool training) {
    for (std::size_t j=0;j<matrix_jobs(s);++j) prepare_matrix_job(j,s,in,work,training);
    for (std::size_t j=0;j<solve_jobs(s);++j) solve_feature_job(j,s,in,work,training);
    for (std::size_t j=0;j<boundary_jobs(s);++j) forward_boundary_column(j,s,in,work,initial,final,training);
    for (std::size_t j=0;j<output_jobs(s);++j) output_job(j,s,in,work,output,training);
}
template<class T> inline void backward(const Shape& s,const Inputs<T>& in,T* work,
    const T* dout,const T* dfinal,const Gradients<T>& grad,T* dinitial) {
    for (std::size_t j=0;j<boundary_jobs(s);++j) backward_boundary_column(j,s,in,work,dout,dfinal,dinitial);
    for (std::size_t j=0;j<matrix_jobs(s);++j) pair_dot_job(j,s,in,work,dout);
    for (std::size_t j=0;j<state_product_jobs(s);++j) state_product_job(j,s,in,work,dout,grad);
    for (std::size_t j=0;j<matrix_jobs(s);++j) decay_partial_job(j,s,in,work,grad);
    for (std::size_t j=0;j<local_gradient_jobs(s);++j) local_gradient_job(j,s,in,work,grad);
    for (std::size_t j=0;j<product_vjp_jobs(s);++j) product_vjp_job(j,s,in,work);
    for (std::size_t j=0;j<s.n*s.h;++j) alpha_reduce_job(j,s,in,work,grad);
}

} } // namespace gdn::wy
