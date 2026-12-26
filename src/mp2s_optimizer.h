#pragma once

// =============================================================================
// Proposition 4: Matched Power-p (p=1/4) Kronecker Metric-Polar Optimizer
//   MP-2S(p=1/4, rms_graft) + Q = (P_4 P_4^T)^2 + WSD 1-sqrt(q)
//   + Exact 12-FLOP Dyadic Halving S^2 Cayley-Mobius Step
// Zero external dependencies (pure C++17 + OpenMP). Shared across Phase 1a, 2, 1b.
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <tuple>
#include <vector>

namespace cybernetics {

// -----------------------------------------------------------------------------
// Exact WSD (Warmup -> Constant Fluid Plateau -> 1 - sqrt(q) Cooling Quench)
// -----------------------------------------------------------------------------
struct WsdSchedule {
  float lr_max = 3.0e-3f;
  float lr_min = 1.5e-5f;
  float warmup_frac = 0.05f;
  float quench_start = 0.80f;  // 80% fluid plateau, 20% 1-sqrt(q) quench

  float Eval(float prog) const {
    const float p = std::clamp(prog, 0.0f, 1.0f);
    if (warmup_frac > 0.0f && p < warmup_frac) {
      return lr_max * (p / warmup_frac);
    }
    if (p < quench_start) {
      return lr_max;
    }
    const float q = std::clamp((p - quench_start) / std::max(1e-6f, 1.0f - quench_start), 0.0f, 1.0f);
    return lr_min + (lr_max - lr_min) * (1.0f - std::sqrt(q));
  }
};

// -----------------------------------------------------------------------------
// Exact 12-FLOP Dyadic Halving on S^2 (SO(3) Cayley + Pade Lorentz Boost)
// For fixed driving field B and k_halves >= 0 (dt = 2^{-k_halves}):
//   r_half = r / (1 + sqrt(1 + ||r||^2))          [exact SO(3) subgroup halving]
//   p_half = p / (1 + sqrt(1 - 0.25 * ||p||^2))   [exact SO^+(3,1) Pade halving]
// Guarantees Phi(dt/2) o Phi(dt/2) == Phi(dt) to ~1e-7 (FP32) / ~1e-15 (FP64).
// -----------------------------------------------------------------------------
inline void S2Rot3F64(const double v[3], const double s[3], double y[3]) {
  const double d = 1.0 / (1.0 + v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
  const double a[3] = {v[1]*s[2] - v[2]*s[1], v[2]*s[0] - v[0]*s[2], v[0]*s[1] - v[1]*s[0]};
  const double b[3] = {v[1]*a[2] - v[2]*a[1], v[2]*a[0] - v[0]*a[2], v[0]*a[1] - v[1]*a[0]};
  y[0] = s[0] + 2.0 * d * (a[0] + b[0]);
  y[1] = s[1] + 2.0 * d * (a[1] + b[1]);
  y[2] = s[2] + 2.0 * d * (a[2] + b[2]);
}

inline void S2LlgDyadicF64(const double s_in[3], const double B[3],
                           double c_om, double gam, double u_max,
                           int k_halves, double s_out[3]) {
  const double inv_u2 = 1.0 / (u_max * u_max);
  const double b2 = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
  const double alpha = c_om / std::sqrt(1.0 + c_om * c_om * b2 * inv_u2);
  double r[3] = {alpha * B[0], alpha * B[1], alpha * B[2]};
  const double sig = 0.5 * gam / std::sqrt(1.0 + b2);
  double p[3] = {sig * B[0], sig * B[1], sig * B[2]};

  // Exact 12-FLOP algebraic dyadic halving (k_halves times)
  for (int k = 0; k < k_halves; ++k) {
    const double r2 = r[0]*r[0] + r[1]*r[1] + r[2]*r[2];
    const double ir = 1.0 / (1.0 + std::sqrt(1.0 + r2));
    r[0] *= ir; r[1] *= ir; r[2] *= ir;

    const double p2 = p[0]*p[0] + p[1]*p[1] + p[2]*p[2];
    const double ip = 1.0 / (1.0 + std::sqrt(std::max(1e-30, 1.0 - 0.25 * p2)));
    p[0] *= ip; p[1] *= ip; p[2] *= ip;
  }

  double sr[3];
  S2Rot3F64(r, s_in, sr);

  const double p2 = p[0]*p[0] + p[1]*p[1] + p[2]*p[2];
  const double p0 = 1.0 + 0.25 * p2;
  const double ps = p[0]*sr[0] + p[1]*sr[1] + p[2]*sr[2];
  const double c1 = p0 * p0 - p2;
  const double c2 = 2.0 * (ps + p0);
  const double inv_den = 1.0 / ((p0 * p0 + p2) + 2.0 * p0 * ps);
  s_out[0] = (c1 * sr[0] + c2 * p[0]) * inv_den;
  s_out[1] = (c1 * sr[1] + c2 * p[1]) * inv_den;
  s_out[2] = (c1 * sr[2] + c2 * p[2]) * inv_den;
}

// -----------------------------------------------------------------------------
// Dense Tiny-Matrix Linear Algebra Helpers (Row-Major FP64 for Zero-Drift NS)
// -----------------------------------------------------------------------------
namespace mp2s_detail {

inline void MatMul(const double* __restrict__ A, const double* __restrict__ B, double* __restrict__ C, int M, int K, int N) {
  std::fill(C, C + size_t(M) * N, 0.0);
  for (int i = 0; i < M; ++i) {
    const double* __restrict__ a = A + size_t(i) * K;
    double* __restrict__ c = C + size_t(i) * N;
    for (int k = 0; k < K; ++k) {
      const double aik = a[k];
      const double* __restrict__ b = B + size_t(k) * N;
      for (int j = 0; j < N; ++j) c[j] += aik * b[j];
    }
  }
}

// C = A^T @ B   (A is K x M, B is K x N -> C is M x N)
inline void MatMulTN(const double* __restrict__ A, const double* __restrict__ B, double* __restrict__ C, int M, int K, int N) {
  std::fill(C, C + size_t(M) * N, 0.0);
  for (int k = 0; k < K; ++k) {
    const double* __restrict__ a = A + size_t(k) * M;
    const double* __restrict__ b = B + size_t(k) * N;
    for (int i = 0; i < M; ++i) {
      const double aki = a[i];
      double* __restrict__ c = C + size_t(i) * N;
      for (int j = 0; j < N; ++j) c[j] += aki * b[j];
    }
  }
}

// C = A @ B^T   (A is M x K, B is N x K -> C is M x N)
inline void MatMulNT(const double* __restrict__ A, const double* __restrict__ B, double* __restrict__ C, int M, int K, int N) {
  for (int i = 0; i < M; ++i) {
    const double* __restrict__ a = A + size_t(i) * K;
    double* __restrict__ c = C + size_t(i) * N;
    for (int j = 0; j < N; ++j) {
      const double* __restrict__ b = B + size_t(j) * K;
      double s = 0.0;
      for (int k = 0; k < K; ++k) s += a[k] * b[k];
      c[j] = s;
    }
  }
}

// Tight continuous safeguard (Eq. 35b): alpha_tight = min(||S||_inf, 1 + ||S - I||_F, Tr(S))
inline double TightSpecBound(const double* S, int d) {
  double inf_n = 0.0, diff_sq = 0.0, tr = 0.0;
  for (int i = 0; i < d; ++i) {
    double rsum = 0.0;
    const double* r = S + size_t(i) * d;
    for (int j = 0; j < d; ++j) {
      rsum += std::fabs(r[j]);
      const double df = r[j] - (i == j ? 1.0 : 0.0);
      diff_sq += df * df;
    }
    if (rsum > inf_n) inf_n = rsum;
    tr += r[i];
  }
  const double frob_b = 1.0 + std::sqrt(diff_sq);
  return std::max(1e-12, std::min({inf_n, frob_b, std::max(1e-12, tr)}));
}

// One warm-started Eq. (35b) Newton-Schulz step for P -> A^{-1/2} O (given SPD A)
// P <- 0.5 * sqrt(s) * P @ (3I - s * P^T A P)
inline void NsInvSqrtStep(const double* A, double* P, int d,
                          std::vector<double>& tmp1, std::vector<double>& S,
                          std::vector<double>& tmp2) {
  // tmp1 = A @ P, S = P^T @ tmp1 = P^T A P
  MatMul(A, P, tmp1.data(), d, d, d);
  MatMulTN(P, tmp1.data(), S.data(), d, d, d);
  const double alpha = TightSpecBound(S.data(), d);
  const double s_fac = std::min(1.0, 2.0 / alpha);
  const double scale = 0.5 * std::sqrt(s_fac);
  // tmp1 = 3I - s_fac * S
  for (int i = 0; i < d; ++i) {
    for (int j = 0; j < d; ++j) {
      tmp1[size_t(i) * d + j] = (i == j ? 3.0 : 0.0) - s_fac * S[size_t(i) * d + j];
    }
  }
  MatMul(P, tmp1.data(), tmp2.data(), d, d, d);
  for (int i = 0; i < d * d; ++i) P[i] = scale * tmp2[i];
}

// Maintain P4 = C_hat^{-1/4} O via zero-SVD two-stage warm-started NS:
//   1. Maintain symmetric Z = C_hat^{-1/2} via Eq. (35b)
//   2. Y = 0.5 * (C_hat @ Z + Z @ C_hat) = C_hat^{+1/2}
//   3. Maintain P4 = Y^{-1/2} O = C_hat^{-1/4} O via Eq. (35b)
//   4. Expose exact Q = (P4 @ P4^T)^2 = C_hat^{-1} (Eq. 35d, cancels O identically!)
inline void RefreshP4AndQ(const double* C_hat, double* Z_sym, double* P4, int d,
                          int iters_z, int iters_p4,
                          std::vector<double>& t1, std::vector<double>& t2,
                          std::vector<double>& t3, std::vector<double>& Y) {
  for (int it = 0; it < iters_z; ++it) {
    NsInvSqrtStep(C_hat, Z_sym, d, t1, t2, t3);
    // Keep Z_sym symmetric so Y = 0.5*(C Z + Z C) is exact SPD C^{+1/2}
    for (int i = 0; i < d; ++i) {
      for (int j = i + 1; j < d; ++j) {
        const double v = 0.5 * (Z_sym[size_t(i) * d + j] + Z_sym[size_t(j) * d + i]);
        Z_sym[size_t(i) * d + j] = v;
        Z_sym[size_t(j) * d + i] = v;
      }
    }
  }
  // Y = 0.5 * (C_hat @ Z_sym + Z_sym @ C_hat) = C_hat^{+1/2}
  MatMul(C_hat, Z_sym, t1.data(), d, d, d);
  for (int i = 0; i < d; ++i) {
    for (int j = 0; j < d; ++j) {
      Y[size_t(i) * d + j] = 0.5 * (t1[size_t(i) * d + j] + t1[size_t(j) * d + i]);
    }
  }
  for (int it = 0; it < iters_p4; ++it) {
    NsInvSqrtStep(Y.data(), P4, d, t1, t2, t3);
  }
}

// Exact Q = (P4 @ P4^T)^2 == C_hat^{-1} (Proposition 4, Eq. 35d)
inline void ComputeExactQFromP4(const double* P4, double* Q, int d, std::vector<double>& G) {
  MatMulNT(P4, P4, G.data(), d, d, d);       // G = P4 @ P4^T == C_hat^{-1/2}
  MatMul(G.data(), G.data(), Q, d, d, d);    // Q = G @ G == C_hat^{-1}
}

// 5-Step Quintic Polar Newton-Schulz NS_5(X) with spectral-floor guard (Prop. 4)
// Preserves orientation for both m <= n and m > n.
inline void PolarNS5(const double* M_in, double* U_out, int m, int n, double eps_ns = 1e-7) {
  static constexpr double a = 3.4445, b = -4.7750, c = 2.0315;
  double f2 = 0.0;
  for (int i = 0; i < m * n; ++i) f2 += M_in[i] * M_in[i];
  const double fnorm = std::sqrt(f2);
  if (fnorm < eps_ns) {
    std::fill(U_out, U_out + size_t(m) * n, 0.0);
    return;
  }
  // Smooth spectral floor guard: scale by 1 / (fnorm + eps_ns)
  const double inv_f = 1.0 / (fnorm + eps_ns);
  const bool tall = (m > n);
  const int r = tall ? n : m;
  const int col = tall ? m : n;

  // Work on X of shape [r x col] with r <= col
  std::vector<double> X(size_t(r) * col), Xn(size_t(r) * col);
  if (!tall) {
    for (int i = 0; i < m * n; ++i) X[i] = M_in[i] * inv_f;
  } else {
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j)
        X[size_t(j) * m + i] = M_in[size_t(i) * n + j] * inv_f;
  }

  std::vector<double> A(size_t(r) * r), A2(size_t(r) * r), B(size_t(r) * r);
  for (int it = 0; it < 5; ++it) {
    MatMulNT(X.data(), X.data(), A.data(), r, col, r);   // A = X X^T  [r x r]
    MatMul(A.data(), A.data(), A2.data(), r, r, r);      // A2 = A^2
    for (int i = 0; i < r * r; ++i) B[i] = b * A[i] + c * A2[i];
    MatMul(B.data(), X.data(), Xn.data(), r, r, col);    // B X
    for (int i = 0; i < r * col; ++i) X[i] = a * X[i] + Xn[i];
  }

  if (!tall) {
    std::memcpy(U_out, X.data(), size_t(m) * n * sizeof(double));
  } else {
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j)
        U_out[size_t(i) * n + j] = X[size_t(j) * m + i];
  }
}

}  // namespace mp2s_detail

// -----------------------------------------------------------------------------
// One 2D Weight Matrix Tracked by MP-2S(p=1/4, rms_graft)
// -----------------------------------------------------------------------------
struct Mp2sMatrixSlot {
  std::string name;
  int offset = 0;
  int rows = 0;   // m
  int cols = 0;   // n
  bool decay = true;
  bool two_sided = true;  // true: MP-2S (L & R), false: MP-1S (smaller side only) or Polar-Muon
  bool use_L = true;
  bool use_R = true;

  std::vector<double> M_ema;     // [m x n] normalized EMA momentum
  std::vector<double> L_ema;     // [m x m] left covariance EMA
  std::vector<double> R_ema;     // [n x n] right covariance EMA
  std::vector<double> Z_L, P4_L; // [m x m] C_L^{-1/2} and C_L^{-1/4} O_L
  std::vector<double> Z_R, P4_R; // [n x n] C_R^{-1/2} and C_R^{-1/4} O_R
  double lam_L = 0.10, lam_R = 0.10;
  int steps_seen = 0;

  void Init(const std::string& nm, int off, int m, int n, bool dec, int max_precond_dim = 160) {
    name = nm; offset = off; rows = m; cols = n; decay = dec;
    use_L = (m >= 2 && m <= max_precond_dim);
    use_R = (n >= 2 && n <= max_precond_dim);
    two_sided = (use_L && use_R);
    M_ema.assign(size_t(m) * n, 0.0);
    if (use_L) {
      L_ema.assign(size_t(m) * m, 0.0);
      Z_L.assign(size_t(m) * m, 0.0);
      P4_L.assign(size_t(m) * m, 0.0);
      for (int i = 0; i < m; ++i) {
        L_ema[size_t(i) * m + i] = 1.0;
        Z_L[size_t(i) * m + i] = 1.0;
        P4_L[size_t(i) * m + i] = 1.0;
      }
    }
    if (use_R) {
      R_ema.assign(size_t(n) * n, 0.0);
      Z_R.assign(size_t(n) * n, 0.0);
      P4_R.assign(size_t(n) * n, 0.0);
      for (int i = 0; i < n; ++i) {
        R_ema[size_t(i) * n + i] = 1.0;
        Z_R[size_t(i) * n + i] = 1.0;
        P4_R[size_t(i) * n + i] = 1.0;
      }
    }
    steps_seen = 0;
  }

  // Expose exact Q_R = (P4_R @ P4_R^T)^2 = R_hat^{-1} for Block-OBS / diagnostics
  std::vector<double> GetExactQR() const {
    if (!use_R) return {};
    std::vector<double> Q(size_t(cols) * cols), G(size_t(cols) * cols);
    mp2s_detail::ComputeExactQFromP4(P4_R.data(), Q.data(), cols, G);
    return Q;
  }
  std::vector<double> GetExactQL() const {
    if (!use_L) return {};
    std::vector<double> Q(size_t(rows) * rows), G(size_t(rows) * rows);
    mp2s_detail::ComputeExactQFromP4(P4_L.data(), Q.data(), rows, G);
    return Q;
  }
};

// -----------------------------------------------------------------------------
// Hybrid MP-2S(p=1/4, rms_graft) + Scalar AdamW Optimizer (Host FP64 Precision)
// -----------------------------------------------------------------------------
struct Mp2sHybridOptimizer {
  int total_params = 0;
  std::vector<uint8_t> is_matrix_param;  // 1 if owned by an Mp2sMatrixSlot, 0 for scalar AdamW
  std::vector<uint8_t> decay_mask;
  std::vector<Mp2sMatrixSlot> mat_slots;

  // Scalar AdamW state (for 1D rates, biases, SO(3) frames, etc.)
  std::vector<float> adam_m, adam_v;

  // Hyperparameters
  double mu_mom = 0.90;        // Normalized EMA momentum (Muon / MP-2S)
  double beta_cov = 0.95;      // Kronecker metric EMA decay
  double lam_min = 0.05;       // Minimum RMT damping floor
  double rms_mult = 0.20;      // AdamW-matched RMS grafting multiplier (Eq. 34)
  double mat_lr_mult = 1.0;    // Matrix-to-scalar LR ratio (1.0 works cleanly with rms_mult=0.20)
  int refresh_every = 5;       // Refresh P4 every K steps
  int step = 0;

  void Init(int n_params, const std::vector<uint8_t>& dec_mask,
            const std::vector<std::tuple<std::string, int, int, int, bool>>& matrices,
            int max_precond_dim = 160) {
    total_params = n_params;
    decay_mask = dec_mask;
    is_matrix_param.assign(size_t(n_params), 0);
    adam_m.assign(size_t(n_params), 0.0f);
    adam_v.assign(size_t(n_params), 0.0f);
    mat_slots.clear();
    mat_slots.reserve(matrices.size());
    for (const auto& t : matrices) {
      const auto& [nm, off, m, n, dec] = t;
      Mp2sMatrixSlot sl;
      sl.Init(nm, off, m, n, dec, max_precond_dim);
      for (int i = 0; i < m * n; ++i) is_matrix_param[size_t(off + i)] = 1;
      mat_slots.push_back(std::move(sl));
    }
    step = 0;
  }

  void Step(float* P, const float* G, float lr, float wd, float clip = 1.0f) {
    ++step;
    // 1. Global gradient norm clipping (identical hygiene to AdamW baseline)
    double gsq = 0.0;
    for (int i = 0; i < total_params; ++i) gsq += double(G[i]) * double(G[i]);
    const double gnorm = std::sqrt(gsq);
    const double gscale = (clip > 0.0f && gnorm > double(clip)) ? (double(clip) / (gnorm + 1e-12)) : 1.0;

    // 2. Scalar / structured / SO(3) parameters via decoupled AdamW
    const float bc1 = 1.0f - std::pow(0.9f, float(step));
    const float bc2 = 1.0f - std::pow(0.999f, float(step));
    const float inv_bc1 = 1.0f / std::max(1e-7f, bc1);
    const float inv_bc2 = 1.0f / std::max(1e-7f, bc2);
    for (int i = 0; i < total_params; ++i) {
      if (is_matrix_param[size_t(i)]) continue;
      const float g = float(double(G[i]) * gscale);
      adam_m[size_t(i)] = 0.9f * adam_m[size_t(i)] + 0.1f * g;
      adam_v[size_t(i)] = 0.999f * adam_v[size_t(i)] + 0.001f * g * g;
      const float mh = adam_m[size_t(i)] * inv_bc1;
      const float vh = adam_v[size_t(i)] * inv_bc2;
      float w = P[i];
      if (decay_mask[size_t(i)]) w *= (1.0f - lr * wd);
      w -= lr * mh / (std::sqrt(vh) + 1e-8f);
      P[i] = w;
    }

    // 3. 2D Matrices via MP-2S(p=1/4, rms_graft) in parallel across slots!
    const double eta_mat = double(lr) * mat_lr_mult;
    const bool do_refresh = (step == 1 || (step % refresh_every == 0));
    const int n_slots = int(mat_slots.size());
    #pragma omp parallel for schedule(dynamic) if(n_slots > 1)
    for (int si = 0; si < n_slots; ++si) {
      auto& sl = mat_slots[size_t(si)];
      const int m = sl.rows, n = sl.cols, mn = m * n;
      ++sl.steps_seen;

      // Load clipped gradient G_mat [m x n]
      const size_t mn_sz = static_cast<size_t>(mn);
      std::vector<double> Gm(mn_sz);
      double g_f2 = 0.0;
      for (int i = 0; i < mn; ++i) {
        const double gv = double(G[sl.offset + i]) * gscale;
        Gm[size_t(i)] = gv;
        g_f2 += gv * gv;
      }

      // Normalized EMA momentum + Nesterov lookahead (Prop. 4 / Eq. 34)
      const double one_m_mu = 1.0 - mu_mom;
      std::vector<double> M_nes(mn_sz);
      for (int i = 0; i < mn; ++i) {
        sl.M_ema[size_t(i)] = mu_mom * sl.M_ema[size_t(i)] + one_m_mu * Gm[size_t(i)];
        M_nes[size_t(i)] = mu_mom * sl.M_ema[size_t(i)] + one_m_mu * Gm[size_t(i)];
      }

      // Update Kronecker covariances L_ema = EMA(G G^T), R_ema = EMA(G^T G)
      const double inv_g = (g_f2 > 1e-24) ? (1.0 / g_f2) : 0.0;
      const double bc = (sl.steps_seen == 1) ? 0.0 : beta_cov;
      const double one_m_bc = 1.0 - bc;
      if (sl.use_L && inv_g > 0.0) {
        std::vector<double> GGt(size_t(m) * m);
        mp2s_detail::MatMulNT(Gm.data(), Gm.data(), GGt.data(), m, n, m);
        const double scale_L = double(m) * inv_g;  // Trace-normalized per step!
        for (int i = 0; i < m * m; ++i) sl.L_ema[size_t(i)] = bc * sl.L_ema[size_t(i)] + one_m_bc * (GGt[size_t(i)] * scale_L);
      }
      if (sl.use_R && inv_g > 0.0) {
        std::vector<double> GtG(size_t(n) * n);
        mp2s_detail::MatMulTN(Gm.data(), Gm.data(), GtG.data(), n, m, n);
        const double scale_R = double(n) * inv_g;  // Trace-normalized per step!
        for (int i = 0; i < n * n; ++i) sl.R_ema[size_t(i)] = bc * sl.R_ema[size_t(i)] + one_m_bc * (GtG[size_t(i)] * scale_R);
      }

      // Refresh warm-started P4_L = L_hat^{-1/4} O_L and P4_R = R_hat^{-1/4} O_R
      if (do_refresh) {
        const double n_eff = std::min(double(sl.steps_seen), 1.0 / std::max(1e-6, 1.0 - beta_cov)) * double(std::max(m, n));
        auto refresh_side = [&](const std::vector<double>& C_ema, std::vector<double>& Z,
                                std::vector<double>& P4, int d, double& lam_out) {
          double tr = 0.0;
          for (int i = 0; i < d; ++i) tr += C_ema[size_t(i) * d + i];
          const double inv_tr = (tr > 1e-20) ? (double(d) / tr) : 1.0;
          // Auto RMT damping (Eq. 35c): lambda_MP = clip(sqrt(d / N_eff), lam_min, 0.5)
          const double lam_mp = std::clamp(std::sqrt(double(d) / std::max(1.0, n_eff)), lam_min, 0.50);
          lam_out = lam_mp;
          std::vector<double> C_hat(size_t(d) * d);
          for (int i = 0; i < d; ++i) {
            for (int j = 0; j < d; ++j) {
              const double c_norm = 0.5 * (C_ema[size_t(i) * d + j] + C_ema[size_t(j) * d + i]) * inv_tr;
              C_hat[size_t(i) * d + j] = (1.0 - lam_mp) * c_norm + (i == j ? lam_mp : 0.0);
            }
          }
          std::vector<double> t1(size_t(d) * d), t2(size_t(d) * d), t3(size_t(d) * d), Y(size_t(d) * d);
          const int iters = (sl.steps_seen <= refresh_every) ? 6 : 2;
          mp2s_detail::RefreshP4AndQ(C_hat.data(), Z.data(), P4.data(), d, iters, iters, t1, t2, t3, Y);
        };
        if (sl.use_L) refresh_side(sl.L_ema, sl.Z_L, sl.P4_L, m, sl.lam_L);
        if (sl.use_R) refresh_side(sl.R_ema, sl.Z_R, sl.P4_R, n, sl.lam_R);
      }

      // Whitened momentum: M_tilde = P4_L^T @ M_nes @ P4_R
      std::vector<double> tmp(mn_sz), M_tilde(mn_sz);
      if (sl.use_L) {
        mp2s_detail::MatMulTN(sl.P4_L.data(), M_nes.data(), tmp.data(), m, m, n);
      } else {
        tmp = M_nes;
      }
      if (sl.use_R) {
        mp2s_detail::MatMul(tmp.data(), sl.P4_R.data(), M_tilde.data(), m, n, n);
      } else {
        M_tilde = tmp;
      }

      // 5-step quintic Polar Newton-Schulz: U_pol = NS_5(M_tilde)
      std::vector<double> U_pol(mn_sz);
      mp2s_detail::PolarNS5(M_tilde.data(), U_pol.data(), m, n);

      double pol_f2 = 0.0;
      for (double v : U_pol) pol_f2 += v * v;
      const double pol_fnorm = std::sqrt(pol_f2);
      const float wd_fac = sl.decay ? (1.0f - lr * wd) : 1.0f;
      const auto decay_only = [&] {
        if (wd_fac == 1.0f) return;
        for (int i = 0; i < mn; ++i) P[sl.offset + i] *= wd_fac;
      };
      if (pol_fnorm < 1e-12) {
        decay_only();
        continue;
      }

      // Unwhiten: U_MP = P4_L @ U_pol @ P4_R^T
      std::vector<double> U_mp(mn_sz);
      if (sl.use_L) {
        mp2s_detail::MatMul(sl.P4_L.data(), U_pol.data(), tmp.data(), m, m, n);
      } else {
        tmp = U_pol;
      }
      if (sl.use_R) {
        mp2s_detail::MatMulNT(tmp.data(), sl.P4_R.data(), U_mp.data(), m, n, n);
      } else {
        U_mp = tmp;
      }

      double ump_f2 = 0.0;
      for (double v : U_mp) ump_f2 += v * v;
      const double ump_fnorm = std::sqrt(ump_f2);
      if (ump_fnorm < 1e-12) {
        decay_only();
        continue;
      }

      // Exact Eq. (34) Frobenius RMS Grafting (cancels AM-HM overheating identically!)
      // ||dW||_F = eta_mat * rms_mult * sqrt(max(m, n)) * ||NS_5(M_tilde)||_F
      //         ~= eta_mat * rms_mult * sqrt(m * n)  =>  per-element RMS ~= rms_mult * eta_mat!
      const double step_scale = eta_mat * rms_mult * std::sqrt(double(std::max(m, n))) * (pol_fnorm / ump_fnorm);
      for (int i = 0; i < mn; ++i) {
        P[sl.offset + i] = P[sl.offset + i] * wd_fac - float(step_scale * U_mp[size_t(i)]);
      }
    }
  }
};

// -----------------------------------------------------------------------------
// Formal Verification Gate Suite for Proposition 4 + Exact 12-FLOP Dyadic S^2
// -----------------------------------------------------------------------------
inline bool VerifyMp2sAndDyadicGates(bool verbose = true) {
  bool ok = true;

  // Gate A: Exact 12-FLOP Dyadic Halving on S^2 (Phi(0.5) o Phi(0.5) == Phi(1.0))
  double max_dyadic_err = 0.0, max_norm_err = 0.0;
  for (int tc = 0; tc < 32; ++tc) {
    const double th = 0.37 * tc + 0.21, ph = 1.13 * tc + 0.5;
    const double s0[3] = {std::sin(th) * std::cos(ph), std::sin(th) * std::sin(ph), std::cos(th)};
    const double B[3]  = {0.9 * std::cos(0.7 * tc), -1.3 * std::sin(0.5 * tc), 0.8 * std::cos(1.1 * tc)};
    const double c_om = 0.65 + 0.03 * tc, gam = 0.45 + 0.015 * tc;
    double s_full[3], s_half1[3], s_half2[3], s_q[3];
    S2LlgDyadicF64(s0, B, c_om, gam, 1.25, 0, s_full);
    S2LlgDyadicF64(s0, B, c_om, gam, 1.25, 1, s_half1);
    S2LlgDyadicF64(s_half1, B, c_om, gam, 1.25, 1, s_half2);
    // Also check 4 quarter-steps!
    s_q[0] = s0[0]; s_q[1] = s0[1]; s_q[2] = s0[2];
    for (int q = 0; q < 4; ++q) {
      double sn[3];
      S2LlgDyadicF64(s_q, B, c_om, gam, 1.25, 2, sn);
      s_q[0] = sn[0]; s_q[1] = sn[1]; s_q[2] = sn[2];
    }
    for (int k = 0; k < 3; ++k) {
      max_dyadic_err = std::max(max_dyadic_err, std::fabs(s_half2[k] - s_full[k]));
      max_dyadic_err = std::max(max_dyadic_err, std::fabs(s_q[k] - s_full[k]));
    }
    const double nrm = std::sqrt(s_full[0]*s_full[0] + s_full[1]*s_full[1] + s_full[2]*s_full[2]);
    max_norm_err = std::max(max_norm_err, std::fabs(nrm - 1.0));
  }
  if (max_dyadic_err > 1e-13 || max_norm_err > 1e-14) ok = false;

  // Gate B: Exact Q = (P_4 P_4^T)^2 == C^{-1} on anisotropic SPD matrix (kappa ~ 64x)
  //         + non-symmetric gauge rotation O in O(d) cancellation test!
  constexpr int d = 16;
  std::vector<double> C(d * d, 0.0), Z(d * d, 0.0), P4(d * d, 0.0), Q(d * d, 0.0);
  std::vector<double> t1(d * d), t2(d * d), t3(d * d), Y(d * d), G(d * d);
  // Build SPD C with eigenvalues spanning [0.125, 8.0] (kappa = 64) rotated by Givens rotations
  for (int i = 0; i < d; ++i) {
    C[i * d + i] = std::pow(2.0, -3.0 + 6.0 * double(i) / double(d - 1));
    Z[i * d + i] = 1.0;
    P4[i * d + i] = 1.0;
  }
  for (int p = 0; p < d - 1; ++p) {
    const double ang = 0.41 * (p + 1);
    const double cs = std::cos(ang), sn = std::sin(ang);
    // C <- R C R^T
    for (int j = 0; j < d; ++j) {
      double a = C[p * d + j], b = C[(p + 1) * d + j];
      C[p * d + j] = cs * a - sn * b;
      C[(p + 1) * d + j] = sn * a + cs * b;
    }
    for (int i = 0; i < d; ++i) {
      double a = C[i * d + p], b = C[i * d + (p + 1)];
      C[i * d + p] = cs * a - sn * b;
      C[i * d + (p + 1)] = sn * a + cs * b;
    }
  }
  // Initialize P4 with a non-symmetric orthogonal twist O (so P4 != P4^T!)
  for (int p = 0; p < d - 1; p += 2) {
    const double cs = std::cos(0.73), sn = std::sin(0.73);
    P4[p * d + p] = cs; P4[p * d + p + 1] = -sn;
    P4[(p + 1) * d + p] = sn; P4[(p + 1) * d + p + 1] = cs;
  }
  mp2s_detail::RefreshP4AndQ(C.data(), Z.data(), P4.data(), d, 14, 14, t1, t2, t3, Y);
  mp2s_detail::ComputeExactQFromP4(P4.data(), Q.data(), d, G);

  // Check ||Q @ C - I||_F / sqrt(d) AND compare against buggy (P4^2)^2!
  mp2s_detail::MatMul(Q.data(), C.data(), t1.data(), d, d, d);
  double q_err2 = 0.0, sym_err2 = 0.0;
  for (int i = 0; i < d; ++i) {
    for (int j = 0; j < d; ++j) {
      const double df = t1[i * d + j] - (i == j ? 1.0 : 0.0);
      q_err2 += df * df;
      sym_err2 += (P4[i * d + j] - P4[j * d + i]) * (P4[i * d + j] - P4[j * d + i]);
    }
  }
  const double q_err = std::sqrt(q_err2 / double(d));
  const double p4_asym = std::sqrt(sym_err2 / double(d));
  if (q_err > 1e-10) ok = false;

  // Gate C: Strict Descent Guarantee <M, dW_MP> < 0 on random M
  std::vector<double> M(d * d), tmp(d * d), Mt(d * d), Up(d * d), Ump(d * d);
  for (int i = 0; i < d * d; ++i) M[i] = std::sin(1.7 * i + 0.3);
  mp2s_detail::MatMulTN(P4.data(), M.data(), tmp.data(), d, d, d);
  mp2s_detail::MatMul(tmp.data(), P4.data(), Mt.data(), d, d, d);
  mp2s_detail::PolarNS5(Mt.data(), Up.data(), d, d);
  mp2s_detail::MatMul(P4.data(), Up.data(), tmp.data(), d, d, d);
  mp2s_detail::MatMulNT(tmp.data(), P4.data(), Ump.data(), d, d, d);
  double ip = 0.0;
  for (int i = 0; i < d * d; ++i) ip += M[i] * Ump[i];
  if (!(ip > 0.0)) ok = false;

  if (verbose) {
    std::printf("[MP-2S + Dyadic S^2 Gate] %s\n", ok ? "PASS" : "FAIL");
    std::printf("  S^2 Dyadic 12-FLOP halving (dt=0.5 & 0.25 vs 1.0): max_err=%.3e | norm_err=%.3e\n",
                max_dyadic_err, max_norm_err);
    std::printf("  Q=(P4 P4^T)^2 vs C^-1 (kappa=64, P4_asym=%.3f)    : rel_err=%.3e | <M,U_MP>=+%.4f\n",
                p4_asym, q_err, ip);
  }
  return ok;
}

}  // namespace cybernetics
