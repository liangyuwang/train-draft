#pragma once

#include <cstddef>

#if defined(__CUDACC__)
#define GDN_HD __host__ __device__
#else
#define GDN_HD
#endif

namespace gdn {

struct Config {
  int dim = 8;
  int heads = 2;
  int key_dim = 3;
  int value_dim = 6;
  int loops = 3;
  int conv_size = 4;
  double norm_epsilon = 1e-5;
  GDN_HD std::size_t q_width() const { return std::size_t(heads) * key_dim; }
  GDN_HD std::size_t v_width() const { return std::size_t(heads) * value_dim; }
};

// Matrices are output-major. This order matches shared_gdn.core parameters.
struct ParamLayout {
  std::size_t in_norm, out_norm, q, k, v, gate, out, dt_proj, beta;
  std::size_t beta_bias, A_log, D, dt_bias, conv_q, conv_k, conv_v, total;
  GDN_HD explicit ParamLayout(const Config& c) {
    const std::size_t d = c.dim, h = c.heads, qn = c.q_width(), vn = c.v_width();
    in_norm = 0; out_norm = in_norm + d; q = out_norm + c.value_dim;
    k = q + qn*d; v = k + qn*d; gate = v + vn*d; out = gate + vn*d;
    dt_proj = out + d*vn; beta = dt_proj + h*d; beta_bias = beta + h*d;
    A_log = beta_bias + h; D = A_log + h; dt_bias = D + h;
    conv_q = dt_bias + h; conv_k = conv_q + qn*c.conv_size;
    conv_v = conv_k + qn*c.conv_size; total = conv_v + vn*c.conv_size;
  }
};

// Histories are fixed-size chronological raw projections, zero-padded on the
// left at sequence start. Each logical loop owns an independent state record.
struct StateLayout {
  std::size_t recurrent, conv_q, conv_k, conv_v, total;
  GDN_HD explicit StateLayout(const Config& c) {
    recurrent = 0; conv_q = c.q_width()*c.value_dim;
    conv_k = conv_q + std::size_t(c.conv_size-1)*c.q_width();
    conv_v = conv_k + std::size_t(c.conv_size-1)*c.q_width();
    total = conv_v + std::size_t(c.conv_size-1)*c.v_width();
  }
};

// One bounded sequence chunk. Forward tape and analytic-adjoint scratch share
// this allocation; every field is initialized by its owning phase/job.
// Forward-only mode keeps two state slots and omits all adjoint allocations.
// Full token-state tape is needed only by the recurrent backward. WY appends
// its own chunk-boundary storage and omits both token states and token errors.
struct WorkspaceLayout {
  std::size_t z, raw_q, raw_k, raw_v, gate, dt, beta_logit;
  std::size_t pre_q, pre_k, pre_v, q, k, v, alpha, beta;
  std::size_t states, error, readout, mixed, inv_x, inv_q, inv_k, inv_r;
  std::size_t d_mixed, d_readout, d_gate, d_q, d_k, d_v, d_alpha, d_beta;
  std::size_t d_dt, d_beta_logit, d_A_log, d_pre_q, d_pre_k, d_pre_v;
  std::size_t d_raw_q, d_raw_k, d_raw_v, d_z, d_state, d_error, total;
  GDN_HD WorkspaceLayout(const Config& c, std::size_t n, bool save_intermediates=true, int wy_chunk=0) {
    const std::size_t qn=c.q_width(), vn=c.v_width(), hn=n*c.heads;
    const std::size_t sn=qn*c.value_dim;
    std::size_t o=0;
#define GDN_FIELD(name, count) name=o; o+=(count)
    GDN_FIELD(z,n*c.dim); GDN_FIELD(raw_q,n*qn); GDN_FIELD(raw_k,n*qn);
    GDN_FIELD(raw_v,n*vn); GDN_FIELD(gate,n*vn); GDN_FIELD(dt,hn);
    GDN_FIELD(beta_logit,hn); GDN_FIELD(pre_q,n*qn); GDN_FIELD(pre_k,n*qn);
    GDN_FIELD(pre_v,n*vn); GDN_FIELD(q,n*qn); GDN_FIELD(k,n*qn);
    GDN_FIELD(v,n*vn); GDN_FIELD(alpha,hn); GDN_FIELD(beta,hn);
    GDN_FIELD(states,wy_chunk?0:(save_intermediates?n+1:2)*sn);
    GDN_FIELD(error,save_intermediates && !wy_chunk?n*vn:0);
    GDN_FIELD(readout,n*vn); GDN_FIELD(mixed,n*vn);
    GDN_FIELD(inv_x,n); GDN_FIELD(inv_q,hn); GDN_FIELD(inv_k,hn); GDN_FIELD(inv_r,hn);
#undef GDN_FIELD
#define GDN_FIELD(name, count) name=o; o+=(save_intermediates?(count):0)
    GDN_FIELD(d_mixed,n*vn); GDN_FIELD(d_readout,n*vn); GDN_FIELD(d_gate,n*vn);
    GDN_FIELD(d_q,n*qn); GDN_FIELD(d_k,n*qn); GDN_FIELD(d_v,n*vn);
    GDN_FIELD(d_alpha,hn); GDN_FIELD(d_beta,hn); GDN_FIELD(d_dt,hn);
    GDN_FIELD(d_beta_logit,hn); GDN_FIELD(d_A_log,hn);
    GDN_FIELD(d_pre_q,n*qn); GDN_FIELD(d_pre_k,n*qn); GDN_FIELD(d_pre_v,n*vn);
    GDN_FIELD(d_raw_q,n*qn); GDN_FIELD(d_raw_k,n*qn); GDN_FIELD(d_raw_v,n*vn);
    GDN_FIELD(d_z,n*c.dim); GDN_FIELD(d_state,sn); GDN_FIELD(d_error,vn);
#undef GDN_FIELD
    total=o;
  }
};

GDN_HD inline int forward_phases() { return 8; }
GDN_HD inline int backward_phases() { return 8; }

GDN_HD inline std::size_t forward_jobs(int phase, const Config& c, std::size_t n) {
  const std::size_t qn=c.q_width(), vn=c.v_width();
  switch (phase) {
    case 0: return n;
    case 1: return n*(2*qn+2*vn+2*c.heads);
    case 2: return n*(2*qn+vn);
    case 3: return n*c.heads;
    case 4: return c.heads;
    case 5: return n*c.heads;
    case 6: return n*c.dim;
    case 7: return std::size_t(c.conv_size-1)*(2*qn+vn);
    default: return 0;
  }
}

GDN_HD inline std::size_t backward_jobs(int phase, const Config& c, std::size_t n) {
  switch (phase) {
    case 0: return n*c.v_width();
    case 1: return n*c.heads;
    case 2: return c.heads;
    case 3: return n*c.heads;
    case 4: return (n+c.conv_size-1)*(2*c.q_width()+c.v_width());
    case 5: return n*c.dim;
    case 6: return n;
    case 7: return ParamLayout(c).total;
    default: return 0;
  }
}

}  // namespace gdn
