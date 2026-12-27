// =============================================================================
// Mars v4 — Apple Silicon Metal 3.1 Exact FP32 Training Shaders (Forward & Backward)
//
// Zero external dependencies. Runtime-compiled via [MTLDevice newLibraryWithSource:]
// with MTLLanguageVersion3_1. Pairs with MPSMatrixMultiplication (SGEMM) and
// src/mp2s_optimizer.h (MP-2S p=1/4 + WSD 1-sqrt(q)) in mac/marsv4_train_metal.mm.
// =============================================================================
#include <metal_stdlib>
using namespace metal;

constant float kUMaxS2      = 1.25f;
constant int   kAnaOps      = 11;
constant int   kGaugeLinks  = 3;
constant int   kOrbits      = 10;
constant int   kDedTiles    = 3;
constant int   kHopfFeats   = 18;
constant int   kQuadDim     = 3;
constant int   kPhaseDim    = 13;
constant int   kPolPhaseDim = 12;
constant int   kPolSkip     = 5;
constant int   kNumRegs     = 15;
constant int   kRegTypes    = 5;
constant int   kMacroOrbs   = 44;
constant int   kMaxPolHid   = 20;
constant int   kMaxRv       = 8;
constant int   kMaxValFeat  = 672;
constant int   kVcNodes     = 17;
constant int   kVcChans     = 7;
constant int   kVcCorSlots  = 6;
constant int   kNumSlots    = 17;
constant int   kMaxH        = 32;
constant int   kMaxD        = 96;
constant int   kPolMaxD     = 72;
constant int   kAttnBwdChunk = 32;
constant int   kPolBwdChunk  = 4;

// Exact byte-matched geometry tables (floats -> uint16 -> uint8/int8 for zero padding ambiguity)
struct TrainGeoTables {
    float    vc_wt[64][7][2];
    ushort   orb_off[101];
    ushort   orb_pairs[4096];
    uchar    sq_orbit[64];
    uchar    reg_len[15];
    uchar    reg_sq[15][16];
    uchar    reg_slot[15][16];
    uchar    reg_type[15];
    uchar    macro_orb[15][15];
    char     sq_q_idx[64];
    uchar    sq_e_cnt[64];
    uchar    sq_e_idx[64][2];
    uchar    sq_dc_cnt[64];
    uchar    sq_dc_idx[64][2];
    uchar    vc_idx[64][7][2];
    uchar    _pad[3];
};

// Exact byte-matched model spec offsets & dimensions (all int32_t)
struct TrainSpecOff {
    int H, D, R_e, R_o, R_ax, d_hid, R_ax_m, d_hid_m;
    int emacro_rank, val_mode, pol_ctx_mode, mnorm_grp, mnorm_dim;
    int R_v, R_m, pol_hid, R_pb, R_pfg, val_feat;
    int off_tile, off_hopf, off_orbit;
    int off_vrot_vc, off_vrot, off_wvc, off_omvc, off_gamvc;
    int off_mtype, off_m_mqk_abw, off_m_mqk_ang, off_m_vscale, off_m_rv;
    int off_m_emacro, off_m_ebias, off_m_eu, off_m_ev;
    int off_m_beta, off_m_omega, off_m_gamma;
    int off_m_pin, off_m_pphi, off_m_wup, off_m_bup, off_m_wdn, off_m_bdn, off_m_qout, off_m_bout;
    int off_m_omega_mix, off_m_gamma_mix;
    int off_vthin, off_vmar, off_wvp, off_wmp, off_wvphi, off_bv2, off_wmphi, off_bm2;
    int off_wvfg, off_wvfb, off_wv2r, off_wm2r;
    int off_bpol, off_cp_self, off_cp_qin, off_cp_qout, off_cp_e, off_cp_dc;
    int off_greg, off_wpmfin, off_wpskip, off_bp1, off_upfg, off_vpfg;
    int off_wp2, off_bp2, off_wpass, off_bpass, off_wleg, off_cleg, off_aleg;
};

struct DispatchParams {
    int   a;
    int   b;
    int   c;
    int   d;
    float f0;
    float f1;
    float f2;
    int   flags;
};

// =============================================================================
// Atomic & Math Helpers
// =============================================================================
inline void dev_atomic_add(device atomic<float>* addr, float val) {
    atomic_fetch_add_explicit(addr, val, memory_order_relaxed);
}

inline void tg_atomic_add(threadgroup atomic<uint>* addr, float val) {
    uint expected = atomic_load_explicit(addr, memory_order_relaxed);
    while (true) {
        uint desired = as_type<uint>(as_type<float>(expected) + val);
        if (atomic_compare_exchange_weak_explicit(addr, &expected, desired,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

inline float m_sig(float x) { return 1.0f / (1.0f + exp(-x)); }

inline float m_sp(float x) {
    if (x > 20.0f) return x;
    if (x < -12.0f) return exp(x);
    return log(1.0f + exp(x));
}

inline float m_tanh(float x) {
    if (x > 18.0f) return 1.0f;
    if (x < -18.0f) return -1.0f;
    return tanh(x);
}

inline void m_cross3(const thread float a[3], const thread float b[3], thread float c[3]) {
    c[0] = a[1]*b[2] - a[2]*b[1];
    c[1] = a[2]*b[0] - a[0]*b[2];
    c[2] = a[0]*b[1] - a[1]*b[0];
}

// Exact Cayley SO(3) Rotation: R(v) s = s + 2/(1+|v|^2) * (v x s + v x (v x s))
inline void m_rot3_fwd(const thread float v[3], const thread float s[3], thread float y[3]) {
    const float d = 1.0f / (1.0f + v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    float a[3], b[3];
    m_cross3(v, s, a);
    m_cross3(v, a, b);
    const float td = 2.0f * d;
    y[0] = s[0] + td * (a[0] + b[0]);
    y[1] = s[1] + td * (a[1] + b[1]);
    y[2] = s[2] + td * (a[2] + b[2]);
}

inline void m_rot3_bwd_add(const thread float v[3], const thread float s[3], const thread float gy[3],
                           thread float gv_add[3], thread float gs_add[3]) {
    const float d = 1.0f / (1.0f + v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    float a[3], b[3];
    m_cross3(v, s, a);
    m_cross3(v, a, b);
    const float c[3] = {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
    const float gd = 2.0f * (gy[0]*c[0] + gy[1]*c[1] + gy[2]*c[2]);
    const float td = 2.0f * d;
    const float gc[3] = {td * gy[0], td * gy[1], td * gy[2]};
    const float dvd = -2.0f * d * d * gd;
    float axgc[3], gcxv[3], sxga[3], gaxv[3];
    m_cross3(a, gc, axgc);
    m_cross3(gc, v, gcxv);
    const float ga[3] = {gc[0] + gcxv[0], gc[1] + gcxv[1], gc[2] + gcxv[2]};
    m_cross3(s, ga, sxga);
    m_cross3(ga, v, gaxv);
    gv_add[0] += dvd * v[0] + axgc[0] + sxga[0];
    gv_add[1] += dvd * v[1] + axgc[1] + sxga[1];
    gv_add[2] += dvd * v[2] + axgc[2] + sxga[2];
    gs_add[0] += gy[0] + gaxv[0];
    gs_add[1] += gy[1] + gaxv[1];
    gs_add[2] += gy[2] + gaxv[2];
}

// Native 3-Float S^2 LLG Step: Exact Cayley SO(3) Precession + Exact Pade Lorentz Boost
inline void m_s2_llg_fwd(const thread float s_in[3], const thread float B[3], float c_om, float gam,
                         thread float s_out[3]) {
    const float kInvU2 = 1.0f / (kUMaxS2 * kUMaxS2);
    const float b2 = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
    const float t = rsqrt(1.0f + c_om * c_om * b2 * kInvU2);
    const float alpha = c_om * t;
    const float r[3] = {alpha * B[0], alpha * B[1], alpha * B[2]};
    float sr[3];
    m_rot3_fwd(r, s_in, sr);

    const float beta = rsqrt(1.0f + b2);
    const float sig = 0.5f * gam * beta;
    const float px = sig * B[0], py = sig * B[1], pz = sig * B[2];
    const float p2 = px*px + py*py + pz*pz;
    const float p0 = 1.0f + 0.25f * p2;
    const float ps = px*sr[0] + py*sr[1] + pz*sr[2];
    const float c1 = p0*p0 - p2;
    const float c2 = 2.0f * (ps + p0);
    const float inv_den = 1.0f / ((p0*p0 + p2) + 2.0f*p0*ps);
    s_out[0] = (c1*sr[0] + c2*px) * inv_den;
    s_out[1] = (c1*sr[1] + c2*py) * inv_den;
    s_out[2] = (c1*sr[2] + c2*pz) * inv_den;
}

inline void m_s2_llg_bwd(const thread float s_in[3], const thread float B[3], float c_om, float gam,
                         const thread float gy[3], thread float gs_in[3], thread float gB_add[3],
                         thread float& g_com_add, thread float& g_gam_add) {
    const float kInvU2 = 1.0f / (kUMaxS2 * kUMaxS2);
    const float b2 = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
    const float t = rsqrt(1.0f + c_om * c_om * b2 * kInvU2);
    const float alpha = c_om * t;
    const float r[3] = {alpha * B[0], alpha * B[1], alpha * B[2]};
    float sr[3];
    m_rot3_fwd(r, s_in, sr);

    const float beta = rsqrt(1.0f + b2);
    const float sig = 0.5f * gam * beta;
    const float p[3] = {sig * B[0], sig * B[1], sig * B[2]};
    const float p2 = p[0]*p[0] + p[1]*p[1] + p[2]*p[2];
    const float p0 = 1.0f + 0.25f * p2;
    const float ps = p[0]*sr[0] + p[1]*sr[1] + p[2]*sr[2];
    const float c1 = p0*p0 - p2;
    const float c2 = 2.0f * (ps + p0);
    const float inv_den = 1.0f / ((p0*p0 + p2) + 2.0f*p0*ps);
    const float sout[3] = {(c1*sr[0] + c2*p[0])*inv_den, (c1*sr[1] + c2*p[1])*inv_den, (c1*sr[2] + c2*p[2])*inv_den};

    // Backward Step B (Pade Lorentz Boost on S^2)
    const float gnum[3] = {inv_den * gy[0], inv_den * gy[1], inv_den * gy[2]};
    const float gden = -inv_den * (gy[0]*sout[0] + gy[1]*sout[1] + gy[2]*sout[2]);
    const float gc1 = gnum[0]*sr[0] + gnum[1]*sr[1] + gnum[2]*sr[2];
    const float gc2 = gnum[0]*p[0]  + gnum[1]*p[1]  + gnum[2]*p[2];
    const float gps = 2.0f * gc2 + 2.0f * p0 * gden;
    const float gp0 = 2.0f * p0 * (gc1 + gden) + 2.0f * gc2 + 2.0f * ps * gden;
    const float gp2 = (-gc1 + gden) + 0.25f * gp0;
    const float gsr[3] = {c1*gnum[0] + gps*p[0], c1*gnum[1] + gps*p[1], c1*gnum[2] + gps*p[2]};
    const float gp[3]  = {c2*gnum[0] + gps*sr[0] + 2.0f*gp2*p[0],
                          c2*gnum[1] + gps*sr[1] + 2.0f*gp2*p[1],
                          c2*gnum[2] + gps*sr[2] + 2.0f*gp2*p[2]};
    const float gsig = gp[0]*B[0] + gp[1]*B[1] + gp[2]*B[2];
    g_gam_add += 0.5f * beta * gsig;
    const float cb_p = sig * beta * beta * gsig;
    gB_add[0] += sig * gp[0] - cb_p * B[0];
    gB_add[1] += sig * gp[1] - cb_p * B[1];
    gB_add[2] += sig * gp[2] - cb_p * B[2];

    // Backward Step A (Cayley SO(3) Precession)
    float gr[3] = {0.0f, 0.0f, 0.0f};
    gs_in[0] = 0.0f; gs_in[1] = 0.0f; gs_in[2] = 0.0f;
    m_rot3_bwd_add(r, s_in, gsr, gr, gs_in);
    const float g_alpha = gr[0]*B[0] + gr[1]*B[1] + gr[2]*B[2];
    g_com_add += g_alpha * (t * t * t);
    const float cb_r = g_alpha * alpha * alpha * alpha * kInvU2;
    gB_add[0] += alpha * gr[0] - cb_r * B[0];
    gB_add[1] += alpha * gr[1] - cb_r * B[1];
    gB_add[2] += alpha * gr[2] - cb_r * B[2];
}

// =============================================================================
// SWAR Othello Bitboard Helpers & Layer-0 Kernel
// =============================================================================
inline ulong sh_neighbors8(ulong x) {
    const ulong kNA = 0xFEFEFEFEFEFEFEFEUL, kNH = 0x7F7F7F7F7F7F7F7FUL;
    const ulong lr = ((x & kNH) << 1) | ((x & kNA) >> 1);
    const ulong xlr = x | lr;
    return lr | (xlr << 8) | (xlr >> 8);
}

inline ulong sh_edge_wedge(ulong leg, ulong other) {
    const ulong kHE = 0x7E0000000000007EUL;
    const ulong kVE = 0x0081818181818100UL;
    return leg & ((((other << 1) & (other >> 1)) & kHE) | (((other << 8) & (other >> 8)) & kVE));
}

inline int sh_cor_edge_chain(ulong bb) {
    const int kC[4]  = {0, 7, 56, 63};
    const int kD1[4] = {1, -1, 1, -1};
    const int kD2[4] = {8, 8, -8, -8};
    int cnt = 0;
    for (int c = 0; c < 4; ++c) {
        if ((bb >> kC[c]) & 1UL) {
            for (int k = 1; k <= 6; ++k) { if ((bb >> (kC[c] + k * kD1[c])) & 1UL) ++cnt; else break; }
            for (int k = 1; k <= 6; ++k) { if ((bb >> (kC[c] + k * kD2[c])) & 1UL) ++cnt; else break; }
        }
    }
    return cnt;
}

inline ulong m_sh_bb(ulong x, int d) {
    const ulong kNA = 0xFEFEFEFEFEFEFEFEUL, kNH = 0x7F7F7F7F7F7F7F7FUL;
    switch (d) {
        case 0: return (x & kNH) << 1; case 1: return (x & kNA) >> 1;
        case 2: return x << 8;         case 3: return x >> 8;
        case 4: return (x & kNH) << 9; case 5: return (x & kNA) << 7;
        case 6: return (x & kNH) >> 7; default: return (x & kNA) >> 9;
    }
}

inline ulong m_legal_bb(ulong my, ulong opp) {
    const ulong kNA = 0xFEFEFEFEFEFEFEFEUL, kNH = 0x7F7F7F7F7F7F7F7FUL;
    const ulong dm[8] = {kNA, kNH, ~0UL, ~0UL, kNA, kNH, kNA, kNH};
    const ulong em = ~(my | opp);
    ulong lg = 0UL;
    for (int d = 0; d < 8; ++d) {
        ulong mo = opp & dm[d], f = mo & m_sh_bb(my, d);
        for (int s = 0; s < 5; ++s) f |= mo & m_sh_bb(f, d);
        lg |= em & m_sh_bb(f, d);
    }
    return lg;
}

inline ulong m_stab2d_bb(ulong mine) {
    const ulong kNA = 0xFEFEFEFEFEFEFEFEUL, kNH = 0x7F7F7F7F7F7F7F7FUL;
    ulong st = 0UL;
    for (int k = 0; k < 12; ++k) {
        const ulong n_ok  = 0x00000000000000FFUL | (st << 8);
        const ulong s_ok  = 0xFF00000000000000UL | (st >> 8);
        const ulong w_ok  = 0x0101010101010101UL | ((st & kNH) << 1);
        const ulong e_ok  = 0x8080808080808080UL | ((st & kNA) >> 1);
        const ulong nw_ok = 0x01010101010101FFUL | ((st & kNH) << 9);
        const ulong se_ok = 0xFF80808080808080UL | ((st & kNA) >> 9);
        const ulong ne_ok = 0x80808080808080FFUL | ((st & kNA) << 7);
        const ulong sw_ok = 0xFF01010101010101UL | ((st & kNH) >> 7);
        const ulong nxt = mine & (n_ok | s_ok) & (w_ok | e_ok) & (nw_ok | se_ok) & (ne_ok | sw_ok);
        if (nxt == st) break;
        st = nxt;
    }
    return st;
}

inline ulong m_flips_and_rays(ulong my, ulong opp, int sq, thread int& rays_out) {
    const ulong kNA = 0xFEFEFEFEFEFEFEFEUL, kNH = 0x7F7F7F7F7F7F7F7FUL;
    const ulong dm[8] = {kNA, kNH, ~0UL, ~0UL, kNA, kNH, kNA, kNH};
    const ulong p = 1UL << sq;
    ulong fl = 0UL;
    int rays = 0;
    for (int d = 0; d < 8; ++d) {
        ulong mo = opp & dm[d], f = mo & m_sh_bb(p, d);
        for (int s = 0; s < 5; ++s) f |= mo & m_sh_bb(f, d);
        if (m_sh_bb(f, d) & my) { fl |= f; ++rays; }
    }
    rays_out = rays;
    return fl;
}

inline void sh_compute_gauge_links(ulong my_bb, ulong opp_bb, int sq,
                                   thread ulong& m_opp, thread ulong& m_my, thread ulong& m_bi) {
    const int kDR[8] = {-1, -1, -1,  0, 0,  1, 1, 1};
    const int kDC[8] = {-1,  0,  1, -1, 1, -1, 0, 1};
    const int r0 = sq >> 3, c0 = sq & 7;
    ulong lo = 0UL, lm = 0UL, lb = 0UL;
    for (int d = 0; d < 8; ++d) {
        const int dr = kDR[d], dc = kDC[d];
        int r = r0 + dr, c = c0 + dc;
        if ((r | c) & ~7) continue;
        const ulong b1 = 1UL << ((r << 3) | c);
        bool sm = (my_bb  & b1) != 0UL;
        bool so = (opp_bb & b1) != 0UL;
        if (!(sm | so)) continue;
        for (;;) {
            r += dr; c += dc;
            if ((r | c) & ~7) break;
            const ulong bj = 1UL << ((r << 3) | c);
            if (sm && so) lb |= bj;
            else if (so)  lo |= bj;
            else          lm |= bj;
            const bool jm = (my_bb  & bj) != 0UL;
            const bool jo = (opp_bb & bj) != 0UL;
            if (!(jm | jo)) break;
            sm |= jm; so |= jo;
        }
    }
    m_opp = lo; m_my = lm; m_bi = lb;
}

kernel void k_layer0_v4_swar(device const uchar* boards       [[buffer(0)]],
                             device uchar*       ded_tile     [[buffer(1)]],
                             device float*       ded_feat     [[buffer(2)]],
                             device float*       phase_phi    [[buffer(3)]],
                             device ulong*       gauge_links  [[buffer(4)]],
                             device uint*        gcode_out    [[buffer(5)]],
                             constant DispatchParams& p       [[buffer(6)]],
                             uint tg_id [[threadgroup_position_in_grid]],
                             uint tid   [[thread_index_in_threadgroup]]) {
    const int b = int(tg_id), B = p.a;
    if (b >= B) return;
    const int i = int(tid);
    const uchar raw = boards[b * 64 + i];

    threadgroup uint  s_my[2], s_opp[2];
    threadgroup ulong s_leg_m, s_leg_o, s_st_m, s_st_o, s_wdg_m, s_wdg_o;
    threadgroup uchar s_csz[64];
    threadgroup int   s_cur_st, s_cur_fr_m, s_cur_pm_diff;

    const uint m_my  = uint((simd_vote::vote_t)simd_ballot(raw == 1u));
    const uint m_opp = uint((simd_vote::vote_t)simd_ballot(raw == 2u));
    if ((i & 31) == 0) { s_my[i >> 5] = m_my; s_opp[i >> 5] = m_opp; }
    s_csz[i] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong my_bb  = ulong(s_my[0])  | (ulong(s_my[1])  << 32);
    const ulong opp_bb = ulong(s_opp[0]) | (ulong(s_opp[1]) << 32);
    const ulong em_bb  = ~(my_bb | opp_bb);

    if (i == 0) {
        s_leg_m = m_legal_bb(my_bb, opp_bb);
        const int emp = int(popcount(em_bb));
        const float u = min(1.0f, max(0.0f, float(emp) / 60.0f));
        device float* ph = phase_phi + b * kPhaseDim;
        ph[0] = 1.0f;
        ph[1] = u;
        ph[2] = u * u;
        ph[3] = (emp & 1) ? 1.0f : -1.0f;
    } else if (i == 1) {
        s_leg_o = m_legal_bb(opp_bb, my_bb);
    } else if (i == 2) {
        ulong stm = m_stab2d_bb(my_bb);
        s_st_m = stm;
        s_cur_st = int(popcount(stm));
    } else if (i == 3) {
        s_st_o = m_stab2d_bb(opp_bb);
    } else if (i == 5) {
        s_cur_fr_m    = int(popcount(my_bb & sh_neighbors8(em_bb)));
        s_cur_pm_diff = int(popcount(em_bb & sh_neighbors8(opp_bb))) - int(popcount(em_bb & sh_neighbors8(my_bb)));
    } else if (i == 6) {
        const int ch_diff = sh_cor_edge_chain(my_bb) - sh_cor_edge_chain(opp_bb);
        phase_phi[b * kPhaseDim + 6] = max(-1.0f, min(1.0f, float(ch_diff) * (1.0f / 16.0f)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (i == 0) {
        const int priv_diff = int(popcount(s_leg_m & ~s_leg_o)) - int(popcount(s_leg_o & ~s_leg_m));
        device float* ph = phase_phi + b * kPhaseDim;
        ph[5]  = max(-1.0f, min(1.0f, float(priv_diff) * (1.0f / 12.0f)));
        ph[11] = ((s_leg_m & 0x8100000000000081UL) != 0UL) ? 1.0f : 0.0f;
        ph[12] = ((s_leg_o & 0x8100000000000081UL) != 0UL) ? 1.0f : 0.0f;
        s_wdg_m = sh_edge_wedge(s_leg_m, opp_bb);
        s_wdg_o = sh_edge_wedge(s_leg_o, my_bb);
    } else if (i == 4) {
        const ulong kNA = 0xFEFEFEFEFEFEFEFEUL, kNH = 0x7F7F7F7F7F7F7F7FUL;
        int odd_regs = 0, even_regs = 0, my_only = 0, opp_only = 0, shared_r = 0, my_odd = 0, opp_odd = 0;
        ulong rem = em_bb;
        while (rem) {
            ulong comp = rem & (~rem + 1UL);
            for (;;) {
                ulong grow = comp | (em_bb & (((comp & kNH) << 1) | ((comp & kNA) >> 1) | (comp << 8) | (comp >> 8)));
                if (grow == comp) break;
                comp = grow;
            }
            const uchar sz = uchar(popcount(comp));
            const bool is_odd = (sz & 1u) != 0u;
            const bool hm = (comp & s_leg_m) != 0UL;
            const bool ho = (comp & s_leg_o) != 0UL;
            if (is_odd) ++odd_regs; else ++even_regs;
            if (hm && !ho) { ++my_only; if (is_odd) ++my_odd; }
            else if (ho && !hm) { ++opp_only; if (is_odd) ++opp_odd; }
            else if (hm && ho) { ++shared_r; }
            rem ^= comp;
            ulong c = comp;
            while (c) {
                const int sq = int(ctz(c)); c &= c - 1UL;
                s_csz[sq] = sz;
            }
        }
        device float* ph = phase_phi + b * kPhaseDim;
        ph[4]  = min(float(odd_regs),  8.0f) * 0.125f;
        ph[7]  = min(float(even_regs), 8.0f) * 0.125f;
        ph[8]  = max(-1.0f, min(1.0f, float(my_only - opp_only) * (1.0f / 6.0f)));
        ph[9]  = min(float(shared_r),  6.0f) * (1.0f / 6.0f);
        ph[10] = max(-1.0f, min(1.0f, float(my_odd - opp_odd) * 0.25f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong bit = 1UL << i;
    const int leg_my  = (s_leg_m & bit) ? 1 : 0;
    const int leg_opp = (s_leg_o & bit) ? 1 : 0;
    int rays_my = 0, flips_my = 0, rays_opp = 0, flips_opp = 0;
    float cf0 = 0.0f, cf1 = 0.0f, cf2 = 0.0f, cf3 = 0.0f, cf4 = 0.0f, cf5 = 0.0f, cf6 = 0.0f;

    if (leg_my) {
        const ulong fl = m_flips_and_rays(my_bb, opp_bb, i, rays_my);
        flips_my = int(popcount(fl));
        const ulong n_my  = my_bb | bit | fl;
        const ulong n_opp = opp_bb & ~fl;
        const ulong n_emp = ~(n_my | n_opp);
        const ulong oleg  = m_legal_bb(n_opp, n_my);
        const int om = int(popcount(oleg));
        cf0 = min(float(om), 16.0f) * (1.0f / 16.0f);
        cf1 = (om == 0) ? 1.0f : 0.0f;
        cf2 = ((oleg & 0x8100000000000081UL) != 0UL) ? 1.0f : 0.0f;
        int max_ofl = 0;
        ulong m = oleg;
        while (m) {
            const int osq = int(ctz(m)); m &= m - 1UL;
            int dummy = 0;
            const int ofl = int(popcount(m_flips_and_rays(n_opp, n_my, osq, dummy)));
            if (ofl > max_ofl) max_ofl = ofl;
        }
        cf3 = min(float(max_ofl), 18.0f) * (1.0f / 18.0f);
        const int new_st = int(popcount(m_stab2d_bb(n_my)));
        cf4 = min(float(max(0, new_st - s_cur_st)), 8.0f) * 0.125f;
        const int n_fr_m    = int(popcount(n_my & sh_neighbors8(n_emp)));
        const int n_pm_diff = int(popcount(n_emp & sh_neighbors8(n_opp))) - int(popcount(n_emp & sh_neighbors8(n_my)));
        cf5 = max(-1.0f, min(1.0f, float(n_fr_m - s_cur_fr_m) * 0.125f));
        cf6 = max(-1.0f, min(1.0f, float(n_pm_diff - s_cur_pm_diff) * (1.0f / 12.0f)));
    }
    if (leg_opp) {
        const ulong fl = m_flips_and_rays(opp_bb, my_bb, i, rays_opp);
        flips_opp = int(popcount(fl));
    }

    const int bi = b * 64 + i;
    ded_tile[bi] = raw;
    device float* df = ded_feat + ulong(bi) * kHopfFeats;
    df[0]  = float(leg_my);
    df[1]  = float(leg_opp);
    df[2]  = min(float(flips_my),  18.0f) * (1.0f / 18.0f);
    df[3]  = min(float(flips_opp), 18.0f) * (1.0f / 18.0f);
    df[4]  = min(float(rays_my),   4.0f)  * 0.25f;
    df[5]  = min(float(rays_opp),  4.0f)  * 0.25f;
    df[6]  = (raw == 1u) ? float((s_st_m & bit) != 0UL) : ((raw == 2u) ? float((s_st_o & bit) != 0UL) : 0.0f);
    df[7]  = (raw == 0u && (s_csz[i] & 1u)) ? 1.0f : 0.0f;
    df[8]  = (raw == 0u) ? (log(1.0f + float(s_csz[i])) * (1.0f / 4.2f)) : 0.0f;
    df[9]  = cf0; df[10] = cf1; df[11] = cf2; df[12] = cf3; df[13] = cf4;
    df[14] = cf5; df[15] = cf6;
    df[16] = float(leg_my && !leg_opp) - float(leg_opp && !leg_my);
    df[17] = float((s_wdg_m & bit) != 0UL) - float((s_wdg_o & bit) != 0UL);

    ulong lo = 0UL, lm = 0UL, lb = 0UL;
    sh_compute_gauge_links(my_bb, opp_bb, i, lo, lm, lb);
    device ulong* gl = gauge_links + ulong(bi) * kGaugeLinks;
    gl[0] = lo; gl[1] = lm; gl[2] = lb;
    device uint* gc_dst = gcode_out + ulong(bi) * 4;
    for (int ln = 0; ln < 4; ++ln) {
        const uint o16 = uint(lo >> (ln * 16)) & 0xFFFFu;
        const uint m16 = uint(lm >> (ln * 16)) & 0xFFFFu;
        const uint b16 = uint(lb >> (ln * 16)) & 0xFFFFu;
        uint gc = 0u;
        if ((o16 | m16 | b16) != 0u) {
            for (int t = 0; t < 16; ++t) {
                const uint c = ((o16 >> t) & 1u) | (((m16 >> t) & 1u) << 1) | (((b16 >> t) & 1u) * 3u);
                gc |= c << (2 * t);
            }
        }
        gc_dst[ln] = gc;
    }
}

// =============================================================================
// Embedding Forward & Backward
// =============================================================================
kernel void k_v4_embed_fwd(device const uchar*          ded_tile [[buffer(0)]],
                           device const float*          ded_feat [[buffer(1)]],
                           device const float*          P        [[buffer(2)]],
                           device const TrainGeoTables& geo      [[buffer(3)]],
                           device float*                S0       [[buffer(4)]],
                           constant TrainSpecOff&       sp       [[buffer(5)]],
                           constant DispatchParams&     p        [[buffer(6)]],
                           uint gid [[thread_position_in_grid]]) {
    const int B = p.a, H = sp.H, D = sp.D;
    const int idx = int(gid);
    if (idx >= B * 64 * H) return;
    const int h = idx % H, bi = idx / H, sq = bi & 63;
    const int t = ded_tile[bi], o = geo.sq_orbit[sq];
    device const float* df = ded_feat + ulong(bi) * kHopfFeats;
    device const float* tile_e = P + sp.off_tile;
    device const float* hopf_w = P + sp.off_hopf;
    device const float* orb_e  = P + sp.off_orbit;
    float e[3], n2 = 0.0f;
    for (int q = 0; q < 3; ++q) {
        const int d = h * 3 + q;
        float v = tile_e[t * D + d] + orb_e[o * D + d];
        for (int f = 0; f < kHopfFeats; ++f) v += hopf_w[f * D + d] * df[f];
        e[q] = v; n2 += v * v;
    }
    const float inv = rsqrt(n2 + 1e-8f);
    S0[bi * D + h * 3 + 0] = e[0] * inv;
    S0[bi * D + h * 3 + 1] = e[1] * inv;
    S0[bi * D + h * 3 + 2] = e[2] * inv;
}

kernel void k_v4_embed_bwd(device const uchar*          ded_tile  [[buffer(0)]],
                           device const float*          ded_feat  [[buffer(1)]],
                           device const float*          P         [[buffer(2)]],
                           device const TrainGeoTables& geo       [[buffer(3)]],
                           device const float*          S0        [[buffer(4)]],
                           device const float*          g_S_trunk [[buffer(5)]],
                           device const float*          g_S0      [[buffer(6)]],
                           device atomic<float>*        G         [[buffer(7)]],
                           constant TrainSpecOff&       sp        [[buffer(8)]],
                           constant DispatchParams&     p         [[buffer(9)]],
                           uint tg_id  [[threadgroup_position_in_grid]],
                           uint ntg    [[threadgroups_per_grid]],
                           uint tid    [[thread_index_in_threadgroup]],
                           uint tg_sz  [[threads_per_threadgroup]]) {
    threadgroup atomic<uint> s_gt[kDedTiles][kMaxD];
    threadgroup atomic<uint> s_gh[kHopfFeats][kMaxD];
    threadgroup atomic<uint> s_go[kOrbits][kMaxD];
    const int B = p.a, H = sp.H, D = sp.D;
    const uint zbits = as_type<uint>(0.0f);
    for (int i = int(tid); i < kDedTiles  * D; i += int(tg_sz)) atomic_store_explicit(&s_gt[i / D][i % D], zbits, memory_order_relaxed);
    for (int i = int(tid); i < kHopfFeats * D; i += int(tg_sz)) atomic_store_explicit(&s_gh[i / D][i % D], zbits, memory_order_relaxed);
    for (int i = int(tid); i < kOrbits    * D; i += int(tg_sz)) atomic_store_explicit(&s_go[i / D][i % D], zbits, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* tile_e = P + sp.off_tile;
    device const float* hopf_w = P + sp.off_hopf;
    device const float* orb_e  = P + sp.off_orbit;
    const int total = B * 64 * H;
    const int stride = int(ntg * tg_sz);
    for (int idx = int(tg_id * tg_sz + tid); idx < total; idx += stride) {
        const int h = idx % H, bi = idx / H, sq = bi & 63;
        const int t = ded_tile[bi], o = geo.sq_orbit[sq];
        device const float* df = ded_feat + ulong(bi) * kHopfFeats;
        const int off = bi * D + h * 3;
        const float s[3]  = {S0[off], S0[off + 1], S0[off + 2]};
        const float gs[3] = {g_S_trunk[off] + g_S0[off],
                             g_S_trunk[off + 1] + g_S0[off + 1],
                             g_S_trunk[off + 2] + g_S0[off + 2]};
        float n2 = 0.0f;
        for (int q = 0; q < 3; ++q) {
            const int d = h * 3 + q;
            float v = tile_e[t * D + d] + orb_e[o * D + d];
            for (int f = 0; f < kHopfFeats; ++f) v += hopf_w[f * D + d] * df[f];
            n2 += v * v;
        }
        const float inv = rsqrt(n2 + 1e-8f);
        const float dot = s[0]*gs[0] + s[1]*gs[1] + s[2]*gs[2];
        for (int q = 0; q < 3; ++q) {
            const float ge = (gs[q] - dot * s[q]) * inv;
            const int d = h * 3 + q;
            tg_atomic_add(&s_gt[t][d], ge);
            tg_atomic_add(&s_go[o][d], ge);
            for (int f = 0; f < kHopfFeats; ++f) {
                const float fv = df[f];
                if (fv != 0.0f) tg_atomic_add(&s_gh[f][d], ge * fv);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device atomic<float>* g_tile = G + sp.off_tile;
    device atomic<float>* g_hopf = G + sp.off_hopf;
    device atomic<float>* g_orb  = G + sp.off_orbit;
    for (int i = int(tid); i < kDedTiles * D; i += int(tg_sz)) {
        const float v = as_type<float>(atomic_load_explicit(&s_gt[i / D][i % D], memory_order_relaxed));
        if (v != 0.0f) dev_atomic_add(&g_tile[i], v);
    }
    for (int i = int(tid); i < kHopfFeats * D; i += int(tg_sz)) {
        const float v = as_type<float>(atomic_load_explicit(&s_gh[i / D][i % D], memory_order_relaxed));
        if (v != 0.0f) dev_atomic_add(&g_hopf[i], v);
    }
    for (int i = int(tid); i < kOrbits * D; i += int(tg_sz)) {
        const float v = as_type<float>(atomic_load_explicit(&s_go[i / D][i % D], memory_order_relaxed));
        if (v != 0.0f) dev_atomic_add(&g_orb[i], v);
    }
}

// =============================================================================
// Small-Matrix Factorization & Parameter Reconstruction Kernels
// =============================================================================
kernel void k_reconstruct_eorb(device const float*      U_oq  [[buffer(0)]],
                               device const float*      U_ok  [[buffer(1)]],
                               device float*            E_orb [[buffer(2)]],
                               constant DispatchParams& p     [[buffer(3)]],
                               uint gid [[thread_position_in_grid]]) {
    const int H = p.a, R_o = p.b, idx = int(gid);
    if (idx >= H * 100) return;
    const int h = idx / 100, rem = idx % 100, oi = rem / 10, oj = rem % 10;
    float s = 0.0f;
    for (int r = 0; r < R_o; ++r) s += U_oq[(h * R_o + r) * 10 + oi] * U_ok[(h * R_o + r) * 10 + oj];
    E_orb[idx] = s;
}

kernel void k_eorb_factor_bwd(device const float*      gE_orb [[buffer(0)]],
                              device const float*      U_oq   [[buffer(1)]],
                              device const float*      U_ok   [[buffer(2)]],
                              device float*            gU_oq  [[buffer(3)]],
                              device float*            gU_ok  [[buffer(4)]],
                              constant DispatchParams& p      [[buffer(5)]],
                              uint gid [[thread_position_in_grid]]) {
    const int H = p.a, R_o = p.b, idx = int(gid);
    if (idx >= H * R_o * 10) return;
    const int hr = idx / 10, o = idx % 10, h = hr / R_o, r = hr % R_o;
    float sq = 0.0f, sk = 0.0f;
    for (int j = 0; j < 10; ++j) {
        sq += gE_orb[h * 100 + o * 10 + j] * U_ok[(h * R_o + r) * 10 + j];
        sk += gE_orb[h * 100 + j * 10 + o] * U_oq[(h * R_o + r) * 10 + j];
    }
    gU_oq[idx] += sq;
    gU_ok[idx] += sk;
}

kernel void k_mat_factor_fwd(device const float*      U [[buffer(0)]],
                             device const float*      V [[buffer(1)]],
                             device float*            W [[buffer(2)]],
                             constant DispatchParams& p [[buffer(3)]],
                             uint gid [[thread_position_in_grid]]) {
    const int M = p.a, R = p.b, N = p.c, idx = int(gid);
    if (idx >= M * N) return;
    const int i = idx / N, j = idx % N;
    float s = 0.0f;
    for (int r = 0; r < R; ++r) s += U[i * R + r] * V[r * N + j];
    W[idx] = s;
}

kernel void k_mat_factor_bwd_u(device const float*      gW [[buffer(0)]],
                               device const float*      V  [[buffer(1)]],
                               device float*            gU [[buffer(2)]],
                               constant DispatchParams& p  [[buffer(3)]],
                               uint gid [[thread_position_in_grid]]) {
    const int M = p.a, R = p.b, N = p.c, idx = int(gid);
    if (idx >= M * R) return;
    const int i = idx / R, r = idx % R;
    float s = 0.0f;
    for (int j = 0; j < N; ++j) s += gW[i * N + j] * V[r * N + j];
    gU[idx] += s;
}

kernel void k_mat_factor_bwd_v(device const float*      gW [[buffer(0)]],
                               device const float*      U  [[buffer(1)]],
                               device float*            gV [[buffer(2)]],
                               constant DispatchParams& p  [[buffer(3)]],
                               uint gid [[thread_position_in_grid]]) {
    const int M = p.a, R = p.b, N = p.c, idx = int(gid);
    if (idx >= R * N) return;
    const int r = idx / N, j = idx % N;
    float s = 0.0f;
    for (int i = 0; i < M; ++i) s += U[i * R + r] * gW[i * N + j];
    gV[idx] += s;
}

kernel void k_reconstruct_mqk7(device const float*      abw   [[buffer(0)]],
                               device const float*      ang   [[buffer(1)]],
                               device float*            M_out [[buffer(2)]],
                               constant DispatchParams& p     [[buffer(3)]],
                               uint gid [[thread_position_in_grid]]) {
    const int h = int(gid), H = p.a;
    if (h >= H) return;
    const float a  = abw[h * 5 + 0], b  = abw[h * 5 + 1];
    const float wx = abw[h * 5 + 2], wy = abw[h * 5 + 3], wz = abw[h * 5 + 4];
    const float th = ang[h * 2 + 0], ph = ang[h * 2 + 1];
    const float st = sin(th), ct = cos(th), sp = sin(ph), cp = cos(ph);
    const float nx = st * cp, ny = st * sp, nz = ct;
    device float* m = M_out + h * 9;
    m[0] = a + b * nx * nx; m[1] = b * nx * ny - wz; m[2] = b * nx * nz + wy;
    m[3] = b * ny * nx + wz; m[4] = a + b * ny * ny; m[5] = b * ny * nz - wx;
    m[6] = b * nz * nx - wy; m[7] = b * nz * ny + wx; m[8] = a + b * nz * nz;
}

kernel void k_mqk7_bwd(device const float*      gM    [[buffer(0)]],
                       device const float*      abw   [[buffer(1)]],
                       device const float*      ang   [[buffer(2)]],
                       device float*            g_abw [[buffer(3)]],
                       device float*            g_ang [[buffer(4)]],
                       constant DispatchParams& p     [[buffer(5)]],
                       uint gid [[thread_position_in_grid]]) {
    const int h = int(gid), H = p.a;
    if (h >= H) return;
    const float b  = abw[h * 5 + 1];
    const float th = ang[h * 2 + 0], ph = ang[h * 2 + 1];
    const float st = sin(th), ct = cos(th), sp = sin(ph), cp = cos(ph);
    const float nx = st * cp, ny = st * sp, nz = ct;
    device const float* gm = gM + h * 9;
    const float s01 = gm[1] + gm[3], s02 = gm[2] + gm[6], s12 = gm[5] + gm[7];
    g_abw[h * 5 + 0] += gm[0] + gm[4] + gm[8];
    g_abw[h * 5 + 1] += gm[0]*nx*nx + s01*nx*ny + s02*nx*nz + gm[4]*ny*ny + s12*ny*nz + gm[8]*nz*nz;
    g_abw[h * 5 + 2] += gm[7] - gm[5];
    g_abw[h * 5 + 3] += gm[2] - gm[6];
    g_abw[h * 5 + 4] += gm[3] - gm[1];
    const float gnx = b * (2.0f*gm[0]*nx + s01*ny + s02*nz);
    const float gny = b * (s01*nx + 2.0f*gm[4]*ny + s12*nz);
    const float gnz = b * (s02*nx + s12*ny + 2.0f*gm[8]*nz);
    g_ang[h * 2 + 0] += gnx*(ct*cp) + gny*(ct*sp) - gnz*st;
    g_ang[h * 2 + 1] += -gnx*(st*sp) + gny*(st*cp);
}

kernel void k_pfg10_fwd(device const float*      U   [[buffer(0)]],
                        device const float*      V10 [[buffer(1)]],
                        device float*            W11 [[buffer(2)]],
                        constant DispatchParams& p   [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
    const int M = p.a, R = p.b, idx = int(gid);
    if (idx >= M * kPhaseDim) return;
    const int i = idx / kPhaseDim, ph = idx % kPhaseDim;
    if (ph == 3) { W11[idx] = 0.0f; return; }
    const int p10 = (ph < 3) ? ph : (ph - 1);
    float s = 0.0f;
    for (int r = 0; r < R; ++r) s += U[i * R + r] * V10[r * kPolPhaseDim + p10];
    W11[idx] = s;
}

kernel void k_pfg10_bwd_u(device const float*      gW11 [[buffer(0)]],
                          device const float*      V10  [[buffer(1)]],
                          device float*            gU   [[buffer(2)]],
                          constant DispatchParams& p    [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    const int M = p.a, R = p.b, idx = int(gid);
    if (idx >= M * R) return;
    const int i = idx / R, r = idx % R;
    float s = 0.0f;
    for (int p10 = 0; p10 < kPolPhaseDim; ++p10) {
        const int p11 = (p10 < 3) ? p10 : (p10 + 1);
        s += gW11[i * kPhaseDim + p11] * V10[r * kPolPhaseDim + p10];
    }
    gU[idx] += s;
}

kernel void k_pfg10_bwd_v(device const float*      gW11 [[buffer(0)]],
                          device const float*      U    [[buffer(1)]],
                          device float*            gV10 [[buffer(2)]],
                          constant DispatchParams& p    [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    const int M = p.a, R = p.b, idx = int(gid);
    if (idx >= R * kPolPhaseDim) return;
    const int r = idx / kPolPhaseDim, p10 = idx % kPolPhaseDim;
    const int p11 = (p10 < 3) ? p10 : (p10 + 1);
    float s = 0.0f;
    for (int i = 0; i < M; ++i) s += U[i * R + r] * gW11[i * kPhaseDim + p11];
    gV10[idx] += s;
}

kernel void k_expand_efull(device const float*          U_e    [[buffer(0)]],
                           device const float*          ana64  [[buffer(1)]],
                           device const float*          E_orb  [[buffer(2)]],
                           device const TrainGeoTables& geo    [[buffer(3)]],
                           device float*                E_full [[buffer(4)]],
                           constant DispatchParams&     p      [[buffer(5)]],
                           uint gid [[thread_position_in_grid]]) {
    const int H = p.a, R_e = p.b, idx = int(gid);
    if (idx >= H * 4096) return;
    const int h = idx >> 12, ij = idx & 4095, i = ij >> 6, j = ij & 63;
    float s = E_orb[h * 100 + geo.sq_orbit[i] * 10 + geo.sq_orbit[j]];
    device const float* u = U_e + h * R_e;
    for (int r = 0; r < R_e; ++r) s += u[r] * ana64[r * 4096 + ij];
    E_full[idx] = s;
}

kernel void k_ue_bwd(device const float*      g_Efull [[buffer(0)]],
                     device const float*      ana64   [[buffer(1)]],
                     device float*            gU_e    [[buffer(2)]],
                     constant DispatchParams& p       [[buffer(3)]],
                     uint tg_id [[threadgroup_position_in_grid]],
                     uint tid   [[thread_index_in_threadgroup]]) {
    const int H = p.a, R_e = p.b, hr = int(tg_id);
    if (hr >= H * R_e) return;
    const int h = hr / R_e, r = hr % R_e;
    device const float* ge = g_Efull + h * 4096;
    device const float* ba = ana64 + r * 4096;
    float acc = 0.0f;
    for (int pos = int(tid); pos < 4096; pos += 256) acc += ge[pos] * ba[pos];
    acc = simd_sum(acc);
    threadgroup float ws[8];
    if ((tid & 31u) == 0u) ws[tid >> 5] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += ws[w];
        gU_e[hr] += tot;
    }
}

kernel void k_reduce_georb(device const float*          g_Efull [[buffer(0)]],
                           device const TrainGeoTables& geo     [[buffer(1)]],
                           device float*                g_Eorb  [[buffer(2)]],
                           constant DispatchParams&     p       [[buffer(3)]],
                           uint tg_id [[threadgroup_position_in_grid]],
                           uint tid   [[thread_index_in_threadgroup]]) {
    const int H = p.a, h = int(tg_id);
    if (h >= H) return;
    device const float* ge = g_Efull + h * 4096;
    for (int k = int(tid); k < 100; k += 64) {
        float acc = 0.0f;
        const int p0 = geo.orb_off[k], p1 = geo.orb_off[k + 1];
        for (int pos = p0; pos < p1; ++pos) acc += ge[geo.orb_pairs[pos]];
        g_Eorb[h * 100 + k] = acc;
    }
}

// =============================================================================
// Coalesced Row-Major [B, 64, D] <-> Head-Major float4 [B, H, 64] Converters
// =============================================================================
kernel void k_rm_to_hm_f4(device const float*      src [[buffer(0)]],
                          device float4*           dst [[buffer(1)]],
                          constant DispatchParams& p   [[buffer(2)]],
                          uint tg_id [[threadgroup_position_in_grid]],
                          uint tid   [[thread_index_in_threadgroup]]) {
    const int b = int(tg_id), B = p.a, H = p.b, D = 3 * H;
    if (b >= B) return;
    threadgroup float s_buf[64 * kMaxD];
    device const float* sb = src + ulong(b) * 64 * D;
    for (int idx = int(tid); idx < 64 * D; idx += 128) s_buf[idx] = sb[idx];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float4* db = dst + ulong(b) * H * 64;
    for (int idx = int(tid); idx < H * 64; idx += 128) {
        const int h = idx >> 6, sq = idx & 63;
        threadgroup const float* ptr = s_buf + sq * D + h * 3;
        db[idx] = float4(ptr[0], ptr[1], ptr[2], 0.0f);
    }
}

kernel void k_hm_to_rm_f4(device const float4*     src [[buffer(0)]],
                          device float*            dst [[buffer(1)]],
                          constant DispatchParams& p   [[buffer(2)]],
                          uint tg_id [[threadgroup_position_in_grid]],
                          uint tid   [[thread_index_in_threadgroup]]) {
    const int b = int(tg_id), B = p.a, H = p.b, D = 3 * H;
    if (b >= B) return;
    threadgroup float s_buf[64 * kMaxD];
    device const float4* sb = src + ulong(b) * H * 64;
    for (int idx = int(tid); idx < H * 64; idx += 128) {
        const float4 u = sb[idx];
        const int h = idx >> 6, sq = idx & 63;
        threadgroup float* ptr = s_buf + sq * D + h * 3;
        ptr[0] = u.x; ptr[1] = u.y; ptr[2] = u.z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* db = dst + ulong(b) * 64 * D;
    for (int idx = int(tid); idx < 64 * D; idx += 128) db[idx] = s_buf[idx];
}

// =============================================================================
// 256-Thread Exact FP32 Head-Major S^2 Attention Forward & Backward
// =============================================================================
struct AttnOff {
    int B, H, save_b;
    int off_vscale, off_rv, off_wg, off_beta, off_omega, off_gamma;
};

kernel void k_v4_attn_fwd(device const float4* S_in_hm   [[buffer(0)]],
                          device const float*  M_qk      [[buffer(1)]],
                          device const float*  P         [[buffer(2)]],
                          device const float*  E_full    [[buffer(3)]],
                          device const uint*   gcode     [[buffer(4)]],
                          device float4*       S_mid_hm  [[buffer(5)]],
                          device float4*       B_attn_hm [[buffer(6)]],
                          constant AttnOff&    ao        [[buffer(7)]],
                          uint tg_id [[threadgroup_position_in_grid]],
                          uint tid   [[thread_index_in_threadgroup]]) {
    const int H = ao.H, bh = int(tg_id), b = bh / H, h = bh % H;
    if (b >= ao.B) return;
    const int i = int(tid >> 2), lane = int(tid & 3u), j0 = lane * 16;
    threadgroup float s_S[64][3], s_Q[64][3], s_mq[9], s_vm[9], s_wg[4];

    device const float* V_scale   = P + ao.off_vscale;
    device const float* r_V       = P + ao.off_rv;
    device const float* w_gauge   = P + ao.off_wg;
    device const float* beta_raw  = P + ao.off_beta;
    device const float* omega_raw = P + ao.off_omega;
    device const float* gamma_raw = P + ao.off_gamma;

    if (tid < 9u) s_mq[tid] = M_qk[h * 9 + int(tid)];
    if (tid < 4u) s_wg[tid] = (tid == 0u) ? 0.0f : w_gauge[h * kGaugeLinks + (int(tid) - 1)];
    if (tid == 0u) {
        const float vx = r_V[h * 3], vy = r_V[h * 3 + 1], vz = r_V[h * 3 + 2];
        const float vs = V_scale[h];
        const float td = 2.0f / (1.0f + vx*vx + vy*vy + vz*vz);
        s_vm[0] = vs * (1.0f - td*(vy*vy + vz*vz)); s_vm[1] = vs * td*(vx*vy - vz);             s_vm[2] = vs * td*(vx*vz + vy);
        s_vm[3] = vs * td*(vx*vy + vz);             s_vm[4] = vs * (1.0f - td*(vx*vx + vz*vz)); s_vm[5] = vs * td*(vy*vz - vx);
        s_vm[6] = vs * td*(vx*vz - vy);             s_vm[7] = vs * td*(vy*vz + vx);             s_vm[8] = vs * (1.0f - td*(vx*vx + vy*vy));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        const float4 u = S_in_hm[ulong(bh) * 64 + tid];
        s_S[tid][0] = u.x; s_S[tid][1] = u.y; s_S[tid][2] = u.z;
        s_Q[tid][0] = s_mq[0]*u.x + s_mq[1]*u.y + s_mq[2]*u.z;
        s_Q[tid][1] = s_mq[3]*u.x + s_mq[4]*u.y + s_mq[5]*u.z;
        s_Q[tid][2] = s_mq[6]*u.x + s_mq[7]*u.y + s_mq[8]*u.z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta = 0.1f + 9.9f * m_sig(beta_raw[h]);
    const float bq0 = beta * s_Q[i][0], bq1 = beta * s_Q[i][1], bq2 = beta * s_Q[i][2];
    device const float* ef = E_full + (h * 64 + i) * 64 + j0;
    const uint gc = gcode[(b * 64 + i) * 4 + lane];

    float z[16], mx = -1e30f;
    for (int t = 0; t < 16; ++t) {
        const int j = j0 + t;
        const float v = bq0*s_S[j][0] + bq1*s_S[j][1] + bq2*s_S[j][2] + ef[t] + s_wg[(gc >> (2 * t)) & 3u];
        z[t] = v;
        mx = max(mx, v);
    }
    mx = max(mx, simd_shuffle_xor(mx, 1));
    mx = max(mx, simd_shuffle_xor(mx, 2));

    float sm = 0.0f, u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
    for (int t = 0; t < 16; ++t) {
        const int j = j0 + t;
        const float e = exp(z[t] - mx);
        sm += e;
        u0 += e * s_S[j][0]; u1 += e * s_S[j][1]; u2 += e * s_S[j][2];
    }
    sm += simd_shuffle_xor(sm, 1); sm += simd_shuffle_xor(sm, 2);
    u0 += simd_shuffle_xor(u0, 1); u0 += simd_shuffle_xor(u0, 2);
    u1 += simd_shuffle_xor(u1, 1); u1 += simd_shuffle_xor(u1, 2);
    u2 += simd_shuffle_xor(u2, 1); u2 += simd_shuffle_xor(u2, 2);

    if (lane == 0) {
        const float inv_sm = 1.0f / sm;
        const float ux = u0 * inv_sm, uy = u1 * inv_sm, uz = u2 * inv_sm;
        const float Bi[3] = {
            s_vm[0]*ux + s_vm[1]*uy + s_vm[2]*uz,
            s_vm[3]*ux + s_vm[4]*uy + s_vm[5]*uz,
            s_vm[6]*ux + s_vm[7]*uy + s_vm[8]*uz
        };
        const ulong hm_off = ulong(bh) * 64 + ulong(i);
        if (ao.save_b) B_attn_hm[hm_off] = float4(Bi[0], Bi[1], Bi[2], 0.0f);
        const float c_om  = 0.5f * m_sp(omega_raw[h]);
        const float gamma = 0.8f * m_sig(gamma_raw[h]);
        const float s_i[3] = {s_S[i][0], s_S[i][1], s_S[i][2]};
        float smid[3];
        m_s2_llg_fwd(s_i, Bi, c_om, gamma, smid);
        S_mid_hm[hm_off] = float4(smid[0], smid[1], smid[2], 0.0f);
    }
}

kernel void k_v4_attn_bwd(device const float4*  S_in_hm    [[buffer(0)]],
                          device const float4*  B_attn_hm  [[buffer(1)]],
                          device const float*   M_qk       [[buffer(2)]],
                          device const float*   P          [[buffer(3)]],
                          device const float*   E_full     [[buffer(4)]],
                          device const uint*    gcode      [[buffer(5)]],
                          device const float4*  g_S_mid_hm [[buffer(6)]],
                          device float4*        g_S_in_hm  [[buffer(7)]],
                          device atomic<float>* g_Mqk      [[buffer(8)]],
                          device atomic<float>* g_Efull    [[buffer(9)]],
                          device atomic<float>* G          [[buffer(10)]],
                          constant AttnOff&     ao         [[buffer(11)]],
                          uint tg_id [[threadgroup_position_in_grid]],
                          uint tid   [[thread_index_in_threadgroup]]) {
    const int B = ao.B, H = ao.H;
    const int nchunks = (B + kAttnBwdChunk - 1) / kAttnBwdChunk;
    const int cid = int(tg_id) / H, h = int(tg_id) % H;
    const int b0 = cid * kAttnBwdChunk;
    const int b1 = min(B, b0 + kAttnBwdChunk);
    if (b0 >= B || cid >= nchunks) return;

    const int i = int(tid >> 2), lane = int(tid & 3u), j0 = lane * 16;
    const ushort lane0_src = ushort((tid & 31u) & ~3u);

    threadgroup float s_T[64][65];
    threadgroup float s_S[64][3], s_Q[64][3], s_gU[64][3], s_gsllg[64][3], s_gB[64][3];
    threadgroup float s_acc64[64][16];
    threadgroup float s_mq[9], s_rv[3], s_wg[4], s_wred[8][3];

    device const float* V_scale   = P + ao.off_vscale;
    device const float* r_V       = P + ao.off_rv;
    device const float* w_gauge   = P + ao.off_wg;
    device const float* beta_raw  = P + ao.off_beta;
    device const float* omega_raw = P + ao.off_omega;
    device const float* gamma_raw = P + ao.off_gamma;

    if (tid < 9u) s_mq[tid] = M_qk[h * 9 + int(tid)];
    if (tid < 3u) s_rv[tid] = r_V[h * 3 + int(tid)];
    if (tid < 4u) s_wg[tid] = (tid == 0u) ? 0.0f : w_gauge[h * kGaugeLinks + (int(tid) - 1)];
    for (int idx = int(tid); idx < 64 * 16; idx += 256) s_acc64[idx >> 4][idx & 15] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sig_b = m_sig(beta_raw[h]), beta = 0.1f + 9.9f * sig_b, db_dr = 9.9f * sig_b * (1.0f - sig_b);
    const float c_om  = 0.5f * m_sp(omega_raw[h]), dcom_dr = 0.5f * m_sig(omega_raw[h]);
    const float sig_g = m_sig(gamma_raw[h]), gamma = 0.8f * sig_g, dg_dr = 0.8f * sig_g * (1.0f - sig_g);
    const float vs    = V_scale[h];
    device const float* ef = E_full + (h * 64 + i) * 64 + j0;

    float acc_ge[16];
    for (int t = 0; t < 16; ++t) acc_ge[t] = 0.0f;
    float acc_wg0 = 0.0f, acc_wg1 = 0.0f, acc_wg2 = 0.0f;

    for (int b = b0; b < b1; ++b) {
        const ulong bh_base = ulong(b * H + h) * 64;
        if (tid < 64u) {
            const ulong hm_off = bh_base + tid;
            const float4 su = S_in_hm[hm_off], bu = B_attn_hm[hm_off], gu = g_S_mid_hm[hm_off];
            const float s_i[3] = {su.x, su.y, su.z};
            const float Bi[3]  = {bu.x, bu.y, bu.z};
            const float gsm[3] = {gu.x, gu.y, gu.z};
            s_S[tid][0] = s_i[0]; s_S[tid][1] = s_i[1]; s_S[tid][2] = s_i[2];
            s_Q[tid][0] = s_mq[0]*s_i[0] + s_mq[1]*s_i[1] + s_mq[2]*s_i[2];
            s_Q[tid][1] = s_mq[3]*s_i[0] + s_mq[4]*s_i[1] + s_mq[5]*s_i[2];
            s_Q[tid][2] = s_mq[6]*s_i[0] + s_mq[7]*s_i[1] + s_mq[8]*s_i[2];
            float gs_llg[3], gB_i[3] = {0.0f, 0.0f, 0.0f}, g_com_i = 0.0f, g_gam_i = 0.0f;
            m_s2_llg_bwd(s_i, Bi, c_om, gamma, gsm, gs_llg, gB_i, g_com_i, g_gam_i);
            s_gsllg[tid][0] = gs_llg[0]; s_gsllg[tid][1] = gs_llg[1]; s_gsllg[tid][2] = gs_llg[2];
            s_gB[tid][0]    = gB_i[0];   s_gB[tid][1]    = gB_i[1];   s_gB[tid][2]    = gB_i[2];
            s_acc64[tid][14] += g_com_i * dcom_dr;
            s_acc64[tid][15] += g_gam_i * dg_dr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint gc = gcode[(b * 64 + i) * 4 + lane];
        const float qi0 = s_Q[i][0], qi1 = s_Q[i][1], qi2 = s_Q[i][2];
        const float bq0 = beta * qi0, bq1 = beta * qi1, bq2 = beta * qi2;
        float z[16], mx = -1e30f;
        for (int t = 0; t < 16; ++t) {
            const int j = j0 + t;
            const float v = bq0*s_S[j][0] + bq1*s_S[j][1] + bq2*s_S[j][2] + ef[t] + s_wg[(gc >> (2 * t)) & 3u];
            z[t] = v;
            mx = max(mx, v);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 2));

        float sm = 0.0f, u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
        for (int t = 0; t < 16; ++t) {
            const int j = j0 + t;
            const float e = exp(z[t] - mx);
            z[t] = e;
            sm += e;
            u0 += e * s_S[j][0]; u1 += e * s_S[j][1]; u2 += e * s_S[j][2];
        }
        sm += simd_shuffle_xor(sm, 1); sm += simd_shuffle_xor(sm, 2);
        u0 += simd_shuffle_xor(u0, 1); u0 += simd_shuffle_xor(u0, 2);
        u1 += simd_shuffle_xor(u1, 1); u1 += simd_shuffle_xor(u1, 2);
        u2 += simd_shuffle_xor(u2, 1); u2 += simd_shuffle_xor(u2, 2);

        const float inv_sm = 1.0f / sm;
        float gu0 = 0.0f, gu1 = 0.0f, gu2 = 0.0f, dot_ag = 0.0f;
        if (lane == 0) {
            const float ui[3] = {u0 * inv_sm, u1 * inv_sm, u2 * inv_sm};
            const float rv_l[3] = {s_rv[0], s_rv[1], s_rv[2]};
            float yi[3];
            m_rot3_fwd(rv_l, ui, yi);
            const float gBi[3] = {s_gB[i][0], s_gB[i][1], s_gB[i][2]};
            s_acc64[i][12] += gBi[0]*yi[0] + gBi[1]*yi[1] + gBi[2]*yi[2];
            const float gy_i[3] = {vs * gBi[0], vs * gBi[1], vs * gBi[2]};
            float gu_i[3] = {0.0f, 0.0f, 0.0f}, arv[3] = {0.0f, 0.0f, 0.0f};
            m_rot3_bwd_add(rv_l, ui, gy_i, arv, gu_i);
            s_acc64[i][9]  += arv[0]; s_acc64[i][10] += arv[1]; s_acc64[i][11] += arv[2];
            gu0 = gu_i[0]; gu1 = gu_i[1]; gu2 = gu_i[2];
            s_gU[i][0] = gu0; s_gU[i][1] = gu1; s_gU[i][2] = gu2;
            dot_ag = ui[0]*gu0 + ui[1]*gu1 + ui[2]*gu2;
        }
        gu0    = simd_shuffle(gu0,    lane0_src);
        gu1    = simd_shuffle(gu1,    lane0_src);
        gu2    = simd_shuffle(gu2,    lane0_src);
        dot_ag = simd_shuffle(dot_ag, lane0_src);

        for (int t = 0; t < 16; ++t) {
            const int j = j0 + t;
            const float a = z[t] * inv_sm;
            s_T[i][j] = a;
            z[t] = a * (gu0*s_S[j][0] + gu1*s_S[j][1] + gu2*s_S[j][2] - dot_ag);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float gv0 = 0.0f, gv1 = 0.0f, gv2 = 0.0f;
        for (int t = 0; t < 16; ++t) {
            const int m = j0 + t;
            const float am = s_T[m][i];
            gv0 += am * s_gU[m][0]; gv1 += am * s_gU[m][1]; gv2 += am * s_gU[m][2];
        }
        gv0 += simd_shuffle_xor(gv0, 1); gv0 += simd_shuffle_xor(gv0, 2);
        gv1 += simd_shuffle_xor(gv1, 1); gv1 += simd_shuffle_xor(gv1, 2);
        gv2 += simd_shuffle_xor(gv2, 1); gv2 += simd_shuffle_xor(gv2, 2);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float gq0 = 0.0f, gq1 = 0.0f, gq2 = 0.0f, gb_l = 0.0f;
        for (int t = 0; t < 16; ++t) {
            const int j = j0 + t;
            const float gz = z[t];
            s_T[i][j] = gz;
            acc_ge[t] += gz;
            const uint c = (gc >> (2 * t)) & 3u;
            if (c != 0u) {
                if (c == 1u) acc_wg0 += gz;
                else if (c == 2u) acc_wg1 += gz;
                else acc_wg2 += gz;
            }
            const float sj0 = s_S[j][0], sj1 = s_S[j][1], sj2 = s_S[j][2];
            gb_l += gz * (qi0*sj0 + qi1*sj1 + qi2*sj2) * db_dr;
            const float sc = gz * beta;
            gq0 += sc * sj0; gq1 += sc * sj1; gq2 += sc * sj2;
        }
        gq0  += simd_shuffle_xor(gq0,  1); gq0  += simd_shuffle_xor(gq0,  2);
        gq1  += simd_shuffle_xor(gq1,  1); gq1  += simd_shuffle_xor(gq1,  2);
        gq2  += simd_shuffle_xor(gq2,  1); gq2  += simd_shuffle_xor(gq2,  2);
        gb_l += simd_shuffle_xor(gb_l, 1); gb_l += simd_shuffle_xor(gb_l, 2);
        if (lane == 0) {
            s_acc64[i][13] += gb_l;
            const float si0 = s_S[i][0], si1 = s_S[i][1], si2 = s_S[i][2];
            s_acc64[i][0] += gq0 * si0; s_acc64[i][1] += gq0 * si1; s_acc64[i][2] += gq0 * si2;
            s_acc64[i][3] += gq1 * si0; s_acc64[i][4] += gq1 * si1; s_acc64[i][5] += gq1 * si2;
            s_acc64[i][6] += gq2 * si0; s_acc64[i][7] += gq2 * si1; s_acc64[i][8] += gq2 * si2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float gsk0 = 0.0f, gsk1 = 0.0f, gsk2 = 0.0f;
        for (int t = 0; t < 16; ++t) {
            const int m = j0 + t;
            const float ksc = s_T[m][i] * beta;
            gsk0 += ksc * s_Q[m][0]; gsk1 += ksc * s_Q[m][1]; gsk2 += ksc * s_Q[m][2];
        }
        gsk0 += simd_shuffle_xor(gsk0, 1); gsk0 += simd_shuffle_xor(gsk0, 2);
        gsk1 += simd_shuffle_xor(gsk1, 1); gsk1 += simd_shuffle_xor(gsk1, 2);
        gsk2 += simd_shuffle_xor(gsk2, 1); gsk2 += simd_shuffle_xor(gsk2, 2);
        if (lane == 0) {
            g_S_in_hm[bh_base + ulong(i)] = float4(
                s_gsllg[i][0] + gsk0 + gv0 + s_mq[0]*gq0 + s_mq[3]*gq1 + s_mq[6]*gq2,
                s_gsllg[i][1] + gsk1 + gv1 + s_mq[1]*gq0 + s_mq[4]*gq1 + s_mq[7]*gq2,
                s_gsllg[i][2] + gsk2 + gv2 + s_mq[2]*gq0 + s_mq[5]*gq1 + s_mq[8]*gq2, 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device atomic<float>* gef_i = g_Efull + (h * 64 + i) * 64 + j0;
    for (int t = 0; t < 16; ++t) {
        if (acc_ge[t] != 0.0f) dev_atomic_add(&gef_i[t], acc_ge[t]);
    }

    const int wid = int(tid >> 5), wlane = int(tid & 31u);
    const float w0 = simd_sum(acc_wg0), w1 = simd_sum(acc_wg1), w2 = simd_sum(acc_wg2);
    if (wlane == 0) { s_wred[wid][0] = w0; s_wred[wid][1] = w1; s_wred[wid][2] = w2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        float tot = 0.0f;
        for (int sq = 0; sq < 64; ++sq) tot += s_acc64[sq][tid];
        if (tot != 0.0f) {
            if (tid < 9u)        dev_atomic_add(&g_Mqk[h*9 + int(tid)],                 tot);
            else if (tid < 12u)  dev_atomic_add(&G[ao.off_rv + h*3 + (int(tid) - 9)],   tot);
            else if (tid == 12u) dev_atomic_add(&G[ao.off_vscale + h],                  tot);
            else if (tid == 13u) dev_atomic_add(&G[ao.off_beta + h],                    tot);
            else if (tid == 14u) dev_atomic_add(&G[ao.off_omega + h],                   tot);
            else                 dev_atomic_add(&G[ao.off_gamma + h],                   tot);
        }
    } else if (tid < 19u) {
        const int g = int(tid) - 16;
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_wred[w][g];
        if (tot != 0.0f) dev_atomic_add(&G[ao.off_wg + h * kGaugeLinks + g], tot);
    }
}

// =============================================================================
// Elementwise Reaction MLP Helpers & Mix-LLG Forward/Backward
// =============================================================================
kernel void k_add_inplace(device float*            dst [[buffer(0)]],
                          device const float*      src [[buffer(1)]],
                          constant DispatchParams& p   [[buffer(2)]],
                          uint gid [[thread_position_in_grid]]) {
    const int idx = int(gid);
    if (idx < p.a) dst[idx] += src[idx];
}

kernel void k_add_bias_fwd(device float*            y    [[buffer(0)]],
                           device const float*      bias [[buffer(1)]],
                           constant DispatchParams& p    [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
    const int M = p.a, C = p.b, idx = int(gid);
    if (idx >= M * C) return;
    y[idx] += bias[idx % C];
}

kernel void k_add_res_bias_fwd(device float*            y    [[buffer(0)]],
                               device const float*      res  [[buffer(1)]],
                               device const float*      bias [[buffer(2)]],
                               constant DispatchParams& p    [[buffer(3)]],
                               uint gid [[thread_position_in_grid]]) {
    const int M = p.a, C = p.b, idx = int(gid);
    if (idx >= M * C) return;
    y[idx] += res[idx] + bias[idx % C];
}

kernel void k_bias_silu_fwd(device float*            pre  [[buffer(0)]],
                            device float*            act  [[buffer(1)]],
                            device const float*      bias [[buffer(2)]],
                            constant DispatchParams& p    [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
    const int M = p.a, C = p.b, idx = int(gid);
    if (idx >= M * C) return;
    const float z = pre[idx] + bias[idx % C];
    pre[idx] = z; act[idx] = z * m_sig(z);
}

kernel void k_bias_silu_bwd(device const float*      pre   [[buffer(0)]],
                            device const float*      g_act [[buffer(1)]],
                            device float*            g_pre [[buffer(2)]],
                            constant DispatchParams& p     [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
    const int M = p.a, C = p.b, idx = int(gid);
    if (idx >= M * C) return;
    const float z = pre[idx], s = m_sig(z);
    g_pre[idx] = g_act[idx] * (s * (1.0f + z * (1.0f - s)));
}

kernel void k_bias_bwd(device const float*      dy     [[buffer(0)]],
                       device atomic<float>*    g_bias [[buffer(1)]],
                       constant DispatchParams& p      [[buffer(2)]],
                       uint2 tg_id   [[threadgroup_position_in_grid]],
                       uint2 grid_sz [[threadgroups_per_grid]],
                       uint2 tid     [[thread_position_in_threadgroup]]) {
    threadgroup float s_sum[8][32];
    const int M = p.a, C = p.b;
    const int c = int(tg_id.x) * 32 + int(tid.x);
    float acc = 0.0f;
    if (c < C) {
        const int step = int(grid_sz.y) * 8;
        for (int m = int(tg_id.y) * 8 + int(tid.y); m < M; m += step) acc += dy[m * C + c];
    }
    s_sum[tid.y][tid.x] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid.y == 0u && c < C) {
        float tot = 0.0f;
        for (int r = 0; r < 8; ++r) tot += s_sum[r][tid.x];
        if (tot != 0.0f) dev_atomic_add(&g_bias[c], tot);
    }
}

kernel void k_v4_mix_llg_fwd(device const float*      S_mid       [[buffer(0)]],
                             device const float*      B_mix       [[buffer(1)]],
                             device const float*      om_mix_raw  [[buffer(2)]],
                             device const float*      gam_mix_raw [[buffer(3)]],
                             device float*            S_out       [[buffer(4)]],
                             constant DispatchParams& p           [[buffer(5)]],
                             uint gid [[thread_position_in_grid]]) {
    const int B = p.a, H = p.b, idx = int(gid);
    if (idx >= B * 64 * H) return;
    const int h = idx % H, bi = idx / H, D = 3 * H;
    const float c_mix = 0.5f * m_sp(om_mix_raw[h]);
    const float g_mix = 0.8f * m_sig(gam_mix_raw[h]);
    const int off = bi * D + h * 3;
    const float s_in[3] = {S_mid[off], S_mid[off + 1], S_mid[off + 2]};
    const float bm[3]   = {B_mix[off], B_mix[off + 1], B_mix[off + 2]};
    float so[3];
    m_s2_llg_fwd(s_in, bm, c_mix, g_mix, so);
    S_out[off + 0] = so[0]; S_out[off + 1] = so[1]; S_out[off + 2] = so[2];
}

kernel void k_v4_mix_llg_bwd(device const float*      S_mid       [[buffer(0)]],
                             device const float*      B_mix       [[buffer(1)]],
                             device const float*      om_mix_raw  [[buffer(2)]],
                             device const float*      gam_mix_raw [[buffer(3)]],
                             device const float*      g_S_out     [[buffer(4)]],
                             device float*            g_S_mid     [[buffer(5)]],
                             device float*            g_B_mix     [[buffer(6)]],
                             device atomic<float>*    g_om_mix    [[buffer(7)]],
                             device atomic<float>*    g_gam_mix   [[buffer(8)]],
                             constant DispatchParams& p           [[buffer(9)]],
                             uint tg_id [[threadgroup_position_in_grid]],
                             uint ntg   [[threadgroups_per_grid]],
                             uint tid   [[thread_index_in_threadgroup]],
                             uint tg_sz [[threads_per_threadgroup]]) {
    threadgroup atomic<uint> s_om[kMaxH], s_gm[kMaxH];
    const uint zbits = as_type<uint>(0.0f);
    if (int(tid) < kMaxH) {
        atomic_store_explicit(&s_om[tid], zbits, memory_order_relaxed);
        atomic_store_explicit(&s_gm[tid], zbits, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int B = p.a, H = p.b, D = 3 * H, total = B * 64 * H;
    const int stride = int(ntg * tg_sz);
    for (int idx = int(tg_id * tg_sz + tid); idx < total; idx += stride) {
        const int h = idx % H, bi = idx / H;
        const float c_mix = 0.5f * m_sp(om_mix_raw[h]), dcm = 0.5f * m_sig(om_mix_raw[h]);
        const float sg = m_sig(gam_mix_raw[h]), g_mix = 0.8f * sg, dgm = 0.8f * sg * (1.0f - sg);
        const int off = bi * D + h * 3;
        const float s_in[3] = {S_mid[off], S_mid[off + 1], S_mid[off + 2]};
        const float bm[3]   = {B_mix[off], B_mix[off + 1], B_mix[off + 2]};
        const float go[3]   = {g_S_out[off], g_S_out[off + 1], g_S_out[off + 2]};
        float gsm[3], gbm[3] = {0.0f, 0.0f, 0.0f}, gcom = 0.0f, ggm = 0.0f;
        m_s2_llg_bwd(s_in, bm, c_mix, g_mix, go, gsm, gbm, gcom, ggm);
        g_S_mid[off + 0] = gsm[0]; g_S_mid[off + 1] = gsm[1]; g_S_mid[off + 2] = gsm[2];
        g_B_mix[off + 0] = gbm[0]; g_B_mix[off + 1] = gbm[1]; g_B_mix[off + 2] = gbm[2];
        tg_atomic_add(&s_om[h], gcom * dcm);
        tg_atomic_add(&s_gm[h], ggm * dgm);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < H) {
        const float vom = as_type<float>(atomic_load_explicit(&s_om[tid], memory_order_relaxed));
        const float vgm = as_type<float>(atomic_load_explicit(&s_gm[tid], memory_order_relaxed));
        if (vom != 0.0f) dev_atomic_add(&g_om_mix[tid],  vom);
        if (vgm != 0.0f) dev_atomic_add(&g_gam_mix[tid], vgm);
    }
}

// =============================================================================
// 2-Level Kadanoff Multigrid V-Cycle Kernels (64 -> 17 -> 64)
// =============================================================================
kernel void k_v4_vcycle_restrict(device const float*          S        [[buffer(0)]],
                                 device const float*          P        [[buffer(1)]],
                                 device const float*          ded_feat [[buffer(2)]],
                                 device const TrainGeoTables& geo      [[buffer(3)]],
                                 device float*                M_vc     [[buffer(4)]],
                                 constant TrainSpecOff&       sp       [[buffer(5)]],
                                 constant DispatchParams&     p        [[buffer(6)]],
                                 uint tg_id [[threadgroup_position_in_grid]],
                                 uint tid   [[thread_index_in_threadgroup]]) {
    const int b = int(tg_id), h = int(tid), B = p.a, H = sp.H, D = sp.D;
    if (b >= B || h >= H) return;
    device const float* Sb = S + ulong(b) * 64 * D;
    device const float* dfb = ded_feat + ulong(b) * 64 * kHopfFeats;
    device const float* V_rot_vc_cor = P + sp.off_vrot_vc;
    device const float* V_rot        = P + sp.off_vrot;

    for (int reg = 0; reg < kNumRegs; ++reg) {
        const int len = geo.reg_len[reg];
        const float inv = 1.0f / float(len);
        float acc[3] = {0.0f, 0.0f, 0.0f};
        for (int k = 0; k < len; ++k) {
            const int sq = geo.reg_sq[reg][k];
            const int sl = geo.reg_slot[reg][k];
            device const float* sp_ptr = Sb + sq * D + h * 3;
            device const float* vp_ptr = (sl < kVcCorSlots) ? (V_rot_vc_cor + (sl * H + h) * 3) : (V_rot + (sl * H + h) * 3);
            const float s[3] = {sp_ptr[0], sp_ptr[1], sp_ptr[2]};
            const float v[3] = {vp_ptr[0], vp_ptr[1], vp_ptr[2]};
            float y[3];
            m_rot3_fwd(v, s, y);
            acc[0] += y[0]; acc[1] += y[1]; acc[2] += y[2];
        }
        device float* dst = M_vc + (ulong(b) * kVcNodes + reg) * D + h * 3;
        dst[0] = acc[0] * inv; dst[1] = acc[1] * inv; dst[2] = acc[2] * inv;
    }

    float ml[3] = {0.0f, 0.0f, 0.0f}, mg[3] = {0.0f, 0.0f, 0.0f};
    int nl = 0;
    for (int sq = 0; sq < 64; ++sq) {
        device const float* s = Sb + sq * D + h * 3;
        mg[0] += s[0]; mg[1] += s[1]; mg[2] += s[2];
        if (dfb[sq * kHopfFeats + 0] > 0.5f) { ml[0] += s[0]; ml[1] += s[1]; ml[2] += s[2]; ++nl; }
    }
    const float inv_l = (nl > 0) ? (1.0f / float(nl)) : 0.0f;
    device float* d15 = M_vc + (ulong(b) * kVcNodes + 15) * D + h * 3;
    device float* d16 = M_vc + (ulong(b) * kVcNodes + 16) * D + h * 3;
    d15[0] = ml[0] * inv_l; d15[1] = ml[1] * inv_l; d15[2] = ml[2] * inv_l;
    d16[0] = mg[0] * (1.0f / 64.0f); d16[1] = mg[1] * (1.0f / 64.0f); d16[2] = mg[2] * (1.0f / 64.0f);
}

kernel void k_v4_vcycle_prolong(device const float*          S_in     [[buffer(0)]],
                                device const float*          M_vc     [[buffer(1)]],
                                device const float*          P        [[buffer(2)]],
                                device const TrainGeoTables& geo      [[buffer(3)]],
                                device float*                S_out    [[buffer(4)]],
                                device float*                B_vc_out [[buffer(5)]],
                                constant TrainSpecOff&       sp       [[buffer(6)]],
                                constant DispatchParams&     p        [[buffer(7)]],
                                uint tg_id [[threadgroup_position_in_grid]],
                                uint tid   [[thread_index_in_threadgroup]]) {
    const int B = p.a, H = sp.H, D = sp.D, bh = int(tg_id), b = bh / H, h = bh % H, i = int(tid);
    if (b >= B) return;
    device const float* w_vc       = P + sp.off_wvc;
    device const float* om_vc_raw  = P + sp.off_omvc;
    device const float* gam_vc_raw = P + sp.off_gamvc;

    threadgroup float s_M[kVcNodes][3], s_w[kVcChans];
    if (i < kVcNodes) {
        device const float* src = M_vc + (ulong(b) * kVcNodes + i) * D + h * 3;
        s_M[i][0] = src[0]; s_M[i][1] = src[1]; s_M[i][2] = src[2];
    }
    if (i < kVcChans) s_w[i] = w_vc[h * kVcChans + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float Bi[3] = {0.0f, 0.0f, 0.0f};
    for (int c = 0; c < kVcChans; ++c) {
        const float wc = s_w[c];
        const int n0 = geo.vc_idx[i][c][0], n1 = geo.vc_idx[i][c][1];
        const float w0 = geo.vc_wt[i][c][0], w1 = geo.vc_wt[i][c][1];
        Bi[0] += wc * (w0 * s_M[n0][0] + w1 * s_M[n1][0]);
        Bi[1] += wc * (w0 * s_M[n0][1] + w1 * s_M[n1][1]);
        Bi[2] += wc * (w0 * s_M[n0][2] + w1 * s_M[n1][2]);
    }
    const int off = (b * 64 + i) * D + h * 3;
    if (p.flags != 0) { B_vc_out[off + 0] = Bi[0]; B_vc_out[off + 1] = Bi[1]; B_vc_out[off + 2] = Bi[2]; }
    const float c_om  = 0.5f * m_sp(om_vc_raw[h]);
    const float gamma = 0.8f * m_sig(gam_vc_raw[h]);
    const float s_in[3] = {S_in[off], S_in[off + 1], S_in[off + 2]};
    float so[3];
    m_s2_llg_fwd(s_in, Bi, c_om, gamma, so);
    S_out[off + 0] = so[0]; S_out[off + 1] = so[1]; S_out[off + 2] = so[2];
}

kernel void k_v4_vcycle_prolong_bwd(device const float*          S_in    [[buffer(0)]],
                                    device const float*          B_vc    [[buffer(1)]],
                                    device const float*          M_vc    [[buffer(2)]],
                                    device const float*          P       [[buffer(3)]],
                                    device const TrainGeoTables& geo     [[buffer(4)]],
                                    device const float*          g_S_out [[buffer(5)]],
                                    device float*                g_S_llg [[buffer(6)]],
                                    device float*                g_M_vc  [[buffer(7)]],
                                    device atomic<float>*        G       [[buffer(8)]],
                                    constant TrainSpecOff&       sp      [[buffer(9)]],
                                    constant DispatchParams&     p       [[buffer(10)]],
                                    uint tg_id [[threadgroup_position_in_grid]],
                                    uint tid   [[thread_index_in_threadgroup]]) {
    const int B = p.a, H = sp.H, D = sp.D, bh = int(tg_id), b = bh / H, h = bh % H, i = int(tid);
    if (b >= B) return;
    device const float* w_vc       = P + sp.off_wvc;
    device const float* om_vc_raw  = P + sp.off_omvc;
    device const float* gam_vc_raw = P + sp.off_gamvc;

    threadgroup float s_M[kVcNodes][3], s_w[kVcChans], s_red[2][kVcChans + 2];
    threadgroup atomic<uint> s_gM[kVcNodes][3];
    const uint zbits = as_type<uint>(0.0f);
    if (i < kVcNodes) {
        device const float* src = M_vc + (ulong(b) * kVcNodes + i) * D + h * 3;
        s_M[i][0] = src[0]; s_M[i][1] = src[1]; s_M[i][2] = src[2];
        atomic_store_explicit(&s_gM[i][0], zbits, memory_order_relaxed);
        atomic_store_explicit(&s_gM[i][1], zbits, memory_order_relaxed);
        atomic_store_explicit(&s_gM[i][2], zbits, memory_order_relaxed);
    }
    if (i < kVcChans) s_w[i] = w_vc[h * kVcChans + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float c_om  = 0.5f * m_sp(om_vc_raw[h]), dcom = 0.5f * m_sig(om_vc_raw[h]);
    const float sg    = m_sig(gam_vc_raw[h]), gamma = 0.8f * sg, dgam = 0.8f * sg * (1.0f - sg);
    const int off = (b * 64 + i) * D + h * 3;
    const float s_in[3] = {S_in[off], S_in[off + 1], S_in[off + 2]};
    const float b_in[3] = {B_vc[off], B_vc[off + 1], B_vc[off + 2]};
    const float g_in[3] = {g_S_out[off], g_S_out[off + 1], g_S_out[off + 2]};
    float gs_llg[3], gBi[3] = {0.0f, 0.0f, 0.0f}, gcom_i = 0.0f, ggam_i = 0.0f;
    m_s2_llg_bwd(s_in, b_in, c_om, gamma, g_in, gs_llg, gBi, gcom_i, ggam_i);
    g_S_llg[off + 0] = gs_llg[0]; g_S_llg[off + 1] = gs_llg[1]; g_S_llg[off + 2] = gs_llg[2];

    float gw_loc[kVcChans];
    for (int c = 0; c < kVcChans; ++c) {
        const int n0 = geo.vc_idx[i][c][0], n1 = geo.vc_idx[i][c][1];
        const float w0 = geo.vc_wt[i][c][0], w1 = geo.vc_wt[i][c][1];
        const float mc0 = w0 * s_M[n0][0] + w1 * s_M[n1][0];
        const float mc1 = w0 * s_M[n0][1] + w1 * s_M[n1][1];
        const float mc2 = w0 * s_M[n0][2] + w1 * s_M[n1][2];
        gw_loc[c] = gBi[0] * mc0 + gBi[1] * mc1 + gBi[2] * mc2;
        const float sc0 = s_w[c] * w0;
        if (sc0 != 0.0f) {
            tg_atomic_add(&s_gM[n0][0], sc0 * gBi[0]);
            tg_atomic_add(&s_gM[n0][1], sc0 * gBi[1]);
            tg_atomic_add(&s_gM[n0][2], sc0 * gBi[2]);
        }
        const float sc1 = s_w[c] * w1;
        if (sc1 != 0.0f) {
            tg_atomic_add(&s_gM[n1][0], sc1 * gBi[0]);
            tg_atomic_add(&s_gM[n1][1], sc1 * gBi[1]);
            tg_atomic_add(&s_gM[n1][2], sc1 * gBi[2]);
        }
    }

    const int wid = i >> 5, wlane = i & 31;
    float rv[kVcChans + 2];
    for (int c = 0; c < kVcChans; ++c) rv[c] = simd_sum(gw_loc[c]);
    rv[kVcChans + 0] = simd_sum(gcom_i * dcom);
    rv[kVcChans + 1] = simd_sum(ggam_i * dgam);
    if (wlane == 0) {
        for (int t = 0; t < kVcChans + 2; ++t) s_red[wid][t] = rv[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (i < kVcChans + 2) {
        const float tot = s_red[0][i] + s_red[1][i];
        if (tot != 0.0f) {
            if (i < kVcChans)       dev_atomic_add(&G[sp.off_wvc + h * kVcChans + i], tot);
            else if (i == kVcChans) dev_atomic_add(&G[sp.off_omvc + h],  tot);
            else                    dev_atomic_add(&G[sp.off_gamvc + h], tot);
        }
    }
    if (i < kVcNodes) {
        device float* dst = g_M_vc + (ulong(b) * kVcNodes + i) * D + h * 3;
        dst[0] = as_type<float>(atomic_load_explicit(&s_gM[i][0], memory_order_relaxed));
        dst[1] = as_type<float>(atomic_load_explicit(&s_gM[i][1], memory_order_relaxed));
        dst[2] = as_type<float>(atomic_load_explicit(&s_gM[i][2], memory_order_relaxed));
    }
}

kernel void k_v4_vcycle_restrict_bwd(device const float*          S        [[buffer(0)]],
                                     device const float*          P        [[buffer(1)]],
                                     device const float*          ded_feat [[buffer(2)]],
                                     device const TrainGeoTables& geo      [[buffer(3)]],
                                     device const float*          g_M_vc   [[buffer(4)]],
                                     device const float*          g_S_llg  [[buffer(5)]],
                                     device float*                g_S_out  [[buffer(6)]],
                                     device atomic<float>*        G        [[buffer(7)]],
                                     constant TrainSpecOff&       sp       [[buffer(8)]],
                                     constant DispatchParams&     p        [[buffer(9)]],
                                     uint tg_id [[threadgroup_position_in_grid]],
                                     uint tid   [[thread_index_in_threadgroup]]) {
    const int b = int(tg_id), h = int(tid), B = p.a, H = sp.H, D = sp.D;
    if (b >= B || h >= H) return;
    device const float* Sb  = S + ulong(b) * 64 * D;
    device const float* dfb = ded_feat + ulong(b) * 64 * kHopfFeats;
    device const float* gSi = g_S_llg + ulong(b) * 64 * D;
    device float* gSo       = g_S_out + ulong(b) * 64 * D;
    device const float* V_rot_vc_cor = P + sp.off_vrot_vc;
    device const float* V_rot        = P + sp.off_vrot;

    int nl = 0;
    for (int sq = 0; sq < 64; ++sq) if (dfb[sq * kHopfFeats + 0] > 0.5f) ++nl;
    const float inv_l = (nl > 0) ? (1.0f / float(nl)) : 0.0f;
    device const float* gm15 = g_M_vc + (ulong(b) * kVcNodes + 15) * D + h * 3;
    device const float* gm16 = g_M_vc + (ulong(b) * kVcNodes + 16) * D + h * 3;
    const float gl0 = gm15[0] * inv_l, gl1 = gm15[1] * inv_l, gl2 = gm15[2] * inv_l;
    const float gg0 = gm16[0] * (1.0f / 64.0f), gg1 = gm16[1] * (1.0f / 64.0f), gg2 = gm16[2] * (1.0f / 64.0f);

    for (int sq = 0; sq < 64; ++sq) {
        const int off = sq * D + h * 3;
        float s0 = gSi[off + 0] + gg0, s1 = gSi[off + 1] + gg1, s2 = gSi[off + 2] + gg2;
        if (dfb[sq * kHopfFeats + 0] > 0.5f) { s0 += gl0; s1 += gl1; s2 += gl2; }
        gSo[off + 0] = s0; gSo[off + 1] = s1; gSo[off + 2] = s2;
    }

    float gv_loc[kNumSlots][3];
    for (int sl = 0; sl < kNumSlots; ++sl) { gv_loc[sl][0] = 0.0f; gv_loc[sl][1] = 0.0f; gv_loc[sl][2] = 0.0f; }

    for (int reg = 0; reg < kNumRegs; ++reg) {
        const int len = geo.reg_len[reg];
        const float inv = 1.0f / float(len);
        device const float* gmr = g_M_vc + (ulong(b) * kVcNodes + reg) * D + h * 3;
        const float gy[3] = {gmr[0] * inv, gmr[1] * inv, gmr[2] * inv};
        for (int k = 0; k < len; ++k) {
            const int sq = geo.reg_sq[reg][k];
            const int sl = geo.reg_slot[reg][k];
            device const float* sp_ptr = Sb + sq * D + h * 3;
            device const float* vp_ptr = (sl < kVcCorSlots) ? (V_rot_vc_cor + (sl * H + h) * 3) : (V_rot + (sl * H + h) * 3);
            const float s[3] = {sp_ptr[0], sp_ptr[1], sp_ptr[2]};
            const float v[3] = {vp_ptr[0], vp_ptr[1], vp_ptr[2]};
            float gs_tmp[3] = {0.0f, 0.0f, 0.0f};
            m_rot3_bwd_add(v, s, gy, gv_loc[sl], gs_tmp);
            gSo[sq * D + h * 3 + 0] += gs_tmp[0];
            gSo[sq * D + h * 3 + 1] += gs_tmp[1];
            gSo[sq * D + h * 3 + 2] += gs_tmp[2];
        }
    }
    for (int sl = 0; sl < kNumSlots; ++sl) {
        device atomic<float>* gv = (sl < kVcCorSlots) ? (G + sp.off_vrot_vc + (sl * H + h) * 3) : (G + sp.off_vrot + (sl * H + h) * 3);
        if (gv_loc[sl][0] != 0.0f) dev_atomic_add(&gv[0], gv_loc[sl][0]);
        if (gv_loc[sl][1] != 0.0f) dev_atomic_add(&gv[1], gv_loc[sl][1]);
        if (gv_loc[sl][2] != 0.0f) dev_atomic_add(&gv[2], gv_loc[sl][2]);
    }
}

// =============================================================================
// 15-Region Kadanoff Restriction, M_norm & Factorized E_macro
// =============================================================================
kernel void k_v4_kadanoff_fwd(device const float*          S     [[buffer(0)]],
                              device const float*          P     [[buffer(1)]],
                              device const TrainGeoTables& geo   [[buffer(2)]],
                              device float*                M_reg [[buffer(3)]],
                              device float*                M_glb [[buffer(4)]],
                              constant TrainSpecOff&       sp    [[buffer(5)]],
                              constant DispatchParams&     p     [[buffer(6)]],
                              uint tg_id [[threadgroup_position_in_grid]],
                              uint tid   [[thread_index_in_threadgroup]]) {
    const int b = int(tg_id), h = int(tid), B = p.a, H = sp.H, D = sp.D;
    if (b >= B || h >= H) return;
    device const float* Sb    = S + ulong(b) * 64 * D;
    device const float* V_rot = P + sp.off_vrot;

    float gm[3] = {0.0f, 0.0f, 0.0f};
    for (int sq = 0; sq < 64; ++sq) {
        device const float* s = Sb + sq * D + h * 3;
        gm[0] += s[0]; gm[1] += s[1]; gm[2] += s[2];
    }
    M_glb[b * D + h * 3 + 0] = gm[0] * (1.0f / 64.0f);
    M_glb[b * D + h * 3 + 1] = gm[1] * (1.0f / 64.0f);
    M_glb[b * D + h * 3 + 2] = gm[2] * (1.0f / 64.0f);

    for (int reg = 0; reg < kNumRegs; ++reg) {
        const int len = geo.reg_len[reg];
        const float inv = 1.0f / float(len);
        float acc[3] = {0.0f, 0.0f, 0.0f};
        for (int k = 0; k < len; ++k) {
            const int sq = geo.reg_sq[reg][k];
            const int sl = geo.reg_slot[reg][k];
            device const float* sp_ptr = Sb + sq * D + h * 3;
            device const float* vp_ptr = V_rot + (sl * H + h) * 3;
            const float s[3] = {sp_ptr[0], sp_ptr[1], sp_ptr[2]};
            const float v[3] = {vp_ptr[0], vp_ptr[1], vp_ptr[2]};
            float y[3];
            m_rot3_fwd(v, s, y);
            acc[0] += y[0]; acc[1] += y[1]; acc[2] += y[2];
        }
        device float* dst = M_reg + (ulong(b) * kNumRegs + reg) * D + h * 3;
        dst[0] = acc[0] * inv; dst[1] = acc[1] * inv; dst[2] = acc[2] * inv;
    }
}

kernel void k_v4_kadanoff_bwd(device const float*          S          [[buffer(0)]],
                              device const float*          P          [[buffer(1)]],
                              device const TrainGeoTables& geo        [[buffer(2)]],
                              device const float*          g_M_reg_in [[buffer(3)]],
                              device const float*          g_M_glb    [[buffer(4)]],
                              device float*                g_S_add    [[buffer(5)]],
                              device atomic<float>*        G          [[buffer(6)]],
                              constant TrainSpecOff&       sp         [[buffer(7)]],
                              constant DispatchParams&     p          [[buffer(8)]],
                              uint tg_id [[threadgroup_position_in_grid]],
                              uint tid   [[thread_index_in_threadgroup]]) {
    const int b = int(tg_id), h = int(tid), B = p.a, H = sp.H, D = sp.D;
    if (b >= B || h >= H) return;
    device const float* Sb    = S + ulong(b) * 64 * D;
    device const float* V_rot = P + sp.off_vrot;
    device float* gSb         = g_S_add + ulong(b) * 64 * D;

    const float ggl[3] = {
        g_M_glb[b * D + h * 3 + 0] * (1.0f / 64.0f),
        g_M_glb[b * D + h * 3 + 1] * (1.0f / 64.0f),
        g_M_glb[b * D + h * 3 + 2] * (1.0f / 64.0f),
    };
    for (int sq = 0; sq < 64; ++sq) {
        gSb[sq * D + h * 3 + 0] += ggl[0];
        gSb[sq * D + h * 3 + 1] += ggl[1];
        gSb[sq * D + h * 3 + 2] += ggl[2];
    }

    float gv_loc[kNumSlots][3];
    for (int sl = 0; sl < kNumSlots; ++sl) { gv_loc[sl][0] = 0.0f; gv_loc[sl][1] = 0.0f; gv_loc[sl][2] = 0.0f; }

    for (int reg = 0; reg < kNumRegs; ++reg) {
        const int len = geo.reg_len[reg];
        const float inv = 1.0f / float(len);
        device const float* gsrc = g_M_reg_in + (ulong(b) * kNumRegs + reg) * D + h * 3;
        const float gy[3] = {gsrc[0] * inv, gsrc[1] * inv, gsrc[2] * inv};
        for (int k = 0; k < len; ++k) {
            const int sq = geo.reg_sq[reg][k];
            const int sl = geo.reg_slot[reg][k];
            device const float* sp_ptr = Sb + sq * D + h * 3;
            device const float* vp_ptr = V_rot + (sl * H + h) * 3;
            const float s[3] = {sp_ptr[0], sp_ptr[1], sp_ptr[2]};
            const float v[3] = {vp_ptr[0], vp_ptr[1], vp_ptr[2]};
            float gs_tmp[3] = {0.0f, 0.0f, 0.0f};
            m_rot3_bwd_add(v, s, gy, gv_loc[sl], gs_tmp);
            gSb[sq * D + h * 3 + 0] += gs_tmp[0];
            gSb[sq * D + h * 3 + 1] += gs_tmp[1];
            gSb[sq * D + h * 3 + 2] += gs_tmp[2];
        }
    }
    for (int sl = 0; sl < kNumSlots; ++sl) {
        for (int q = 0; q < 3; ++q) {
            if (gv_loc[sl][q] != 0.0f) dev_atomic_add(&G[sp.off_vrot + (sl * H + h) * 3 + q], gv_loc[sl][q]);
        }
    }
}

kernel void k_v4_mnorm_fwd(device const float*      M_raw  [[buffer(0)]],
                           device float*            M_norm [[buffer(1)]],
                           constant TrainSpecOff&   sp     [[buffer(2)]],
                           constant DispatchParams& p      [[buffer(3)]],
                           uint tg_id [[threadgroup_position_in_grid]],
                           uint tid   [[thread_index_in_threadgroup]]) {
    const int b = int(tg_id), h = int(tid), B = p.a, H = sp.H, mnorm_grp = sp.mnorm_grp;
    if (b >= B) return;
    threadgroup float s_mn[4][kMaxH];
    if (h < H) {
        const int D = sp.D;
        float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f;
        for (int c = 0; c < 4; ++c) {
            device const float* p0 = M_raw + (ulong(b) * kNumRegs + c) * D + h * 3;
            device const float* p1 = M_raw + (ulong(b) * kNumRegs + (4 + c)) * D + h * 3;
            device const float* p2 = M_raw + (ulong(b) * kNumRegs + (8 + c)) * D + h * 3;
            n0 += sqrt(p0[0]*p0[0] + p0[1]*p0[1] + p0[2]*p0[2] + 1e-8f);
            n1 += sqrt(p1[0]*p1[0] + p1[1]*p1[1] + p1[2]*p1[2] + 1e-8f);
            n2 += sqrt(p2[0]*p2[0] + p2[1]*p2[1] + p2[2]*p2[2] + 1e-8f);
        }
        device const float* p12 = M_raw + (ulong(b) * kNumRegs + 12) * D + h * 3;
        device const float* p13 = M_raw + (ulong(b) * kNumRegs + 13) * D + h * 3;
        const float n3 = sqrt(p12[0]*p12[0] + p12[1]*p12[1] + p12[2]*p12[2] + 1e-8f)
                       + sqrt(p13[0]*p13[0] + p13[1]*p13[1] + p13[2]*p13[2] + 1e-8f);
        s_mn[0][h] = n0 * 0.25f;
        s_mn[1][h] = n1 * 0.25f;
        s_mn[2][h] = n2 * 0.25f;
        s_mn[3][h] = n3 * 0.50f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (h < mnorm_grp) {
        const int gsize = H / mnorm_grp;
        const float inv_g = 1.0f / float(gsize);
        device float* dst = M_norm + ulong(b) * (4 * mnorm_grp);
        for (int t = 0; t < 4; ++t) {
            float acc = 0.0f;
            for (int k = 0; k < gsize; ++k) acc += s_mn[t][h * gsize + k];
            dst[t * mnorm_grp + h] = acc * inv_g;
        }
    }
}

kernel void k_v4_mnorm_bwd(device const float*      M_raw       [[buffer(0)]],
                           device const float*      g_M_norm    [[buffer(1)]],
                           device float*            g_M_raw_add [[buffer(2)]],
                           constant TrainSpecOff&   sp          [[buffer(3)]],
                           constant DispatchParams& p           [[buffer(4)]],
                           uint tg_id [[threadgroup_position_in_grid]],
                           uint tid   [[thread_index_in_threadgroup]]) {
    const int b = int(tg_id), h = int(tid), B = p.a, H = sp.H, mnorm_grp = sp.mnorm_grp;
    if (b >= B || h >= H) return;
    const int D = sp.D, gsize = H / mnorm_grp, grp = h / gsize;
    const float inv_g = 1.0f / float(gsize);
    device const float* gmn = g_M_norm + ulong(b) * (4 * mnorm_grp);
    const float gs[4] = {
        gmn[0 * mnorm_grp + grp] * (0.25f * inv_g),
        gmn[1 * mnorm_grp + grp] * (0.25f * inv_g),
        gmn[2 * mnorm_grp + grp] * (0.25f * inv_g),
        gmn[3 * mnorm_grp + grp] * (0.50f * inv_g)
    };
    for (int reg = 0; reg < 14; ++reg) {
        const int gt = (reg < 4) ? 0 : ((reg < 8) ? 1 : ((reg < 12) ? 2 : 3));
        const ulong off = (ulong(b) * kNumRegs + reg) * D + h * 3;
        device const float* ptr = M_raw + off;
        const float inv = rsqrt(ptr[0]*ptr[0] + ptr[1]*ptr[1] + ptr[2]*ptr[2] + 1e-8f) * gs[gt];
        device float* dst = g_M_raw_add + off;
        dst[0] += ptr[0] * inv; dst[1] += ptr[1] * inv; dst[2] += ptr[2] * inv;
    }
}

kernel void k_v4_emacro_factor_fwd(device const float*      P     [[buffer(0)]],
                                   device float*            E_out [[buffer(1)]],
                                   constant TrainSpecOff&   sp    [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
    const int H = sp.H, R = sp.emacro_rank, idx = int(gid);
    if (idx >= H * kMacroOrbs) return;
    const int h = idx / kMacroOrbs, o = idx % kMacroOrbs;
    device const float* b = P + sp.off_m_ebias;
    device const float* U = P + sp.off_m_eu;
    device const float* V = P + sp.off_m_ev;
    float s = b[o];
    for (int r = 0; r < R; ++r) s += U[h * R + r] * V[r * kMacroOrbs + o];
    E_out[idx] = s;
}

kernel void k_v4_emacro_factor_bwd(device const float*    gE [[buffer(0)]],
                                   device const float*    P  [[buffer(1)]],
                                   device float*          G  [[buffer(2)]],
                                   constant TrainSpecOff& sp [[buffer(3)]],
                                   uint gid [[thread_position_in_grid]]) {
    const int H = sp.H, R = sp.emacro_rank, idx = int(gid);
    device const float* U = P + sp.off_m_eu;
    device const float* V = P + sp.off_m_ev;
    if (idx < kMacroOrbs) {
        float s = 0.0f;
        for (int h = 0; h < H; ++h) s += gE[h * kMacroOrbs + idx];
        G[sp.off_m_ebias + idx] += s;
    }
    if (idx < H * R) {
        const int h = idx / R, r = idx % R;
        float s = 0.0f;
        for (int o = 0; o < kMacroOrbs; ++o) s += gE[h * kMacroOrbs + o] * V[r * kMacroOrbs + o];
        G[sp.off_m_eu + idx] += s;
    }
    if (idx < R * kMacroOrbs) {
        const int r = idx / kMacroOrbs, o = idx % kMacroOrbs;
        float s = 0.0f;
        for (int h = 0; h < H; ++h) s += U[h * R + r] * gE[h * kMacroOrbs + o];
        G[sp.off_m_ev + idx] += s;
    }
}

// =============================================================================
// 15-Region Front Macro-Spinor LLG PDE Kernels
// =============================================================================
kernel void k_v3_macro_init_fwd(device const float*          M_raw  [[buffer(0)]],
                                device const float*          P      [[buffer(1)]],
                                device const TrainGeoTables& geo    [[buffer(2)]],
                                device float*                M0_out [[buffer(3)]],
                                constant TrainSpecOff&       sp     [[buffer(4)]],
                                constant DispatchParams&     p      [[buffer(5)]],
                                uint tg_id [[threadgroup_position_in_grid]],
                                uint tid   [[thread_index_in_threadgroup]]) {
    const int b = int(tg_id), h = int(tid), B = p.a, H = sp.H, D = sp.D;
    if (b >= B || h >= H) return;
    device const float* M_type = P + sp.off_mtype;
    for (int r = 0; r < kNumRegs; ++r) {
        const int rt = geo.reg_type[r];
        device const float* src = M_raw + (ulong(b) * kNumRegs + r) * D + h * 3;
        device const float* tb  = M_type + (rt * H + h) * 3;
        const float x = src[0] + tb[0], y = src[1] + tb[1], z = src[2] + tb[2];
        const float inv = rsqrt(x*x + y*y + z*z + 1e-10f);
        device float* dst = M0_out + (ulong(b) * kNumRegs + r) * D + h * 3;
        dst[0] = x * inv; dst[1] = y * inv; dst[2] = z * inv;
    }
}

kernel void k_v3_macro_init_bwd(device const float*          M_raw       [[buffer(0)]],
                                device const float*          P           [[buffer(1)]],
                                device const TrainGeoTables& geo         [[buffer(2)]],
                                device const float*          M0          [[buffer(3)]],
                                device const float*          g_M0        [[buffer(4)]],
                                device float*                g_M_raw_add [[buffer(5)]],
                                device atomic<float>*        G           [[buffer(6)]],
                                constant TrainSpecOff&       sp          [[buffer(7)]],
                                constant DispatchParams&     p           [[buffer(8)]],
                                uint tg_id [[threadgroup_position_in_grid]],
                                uint tid   [[thread_index_in_threadgroup]]) {
    const int b = int(tg_id), h = int(tid), B = p.a, H = sp.H, D = sp.D;
    if (b >= B || h >= H) return;
    device const float* M_type = P + sp.off_mtype;
    float gtb[kRegTypes][3];
    for (int rt = 0; rt < kRegTypes; ++rt) { gtb[rt][0] = 0.0f; gtb[rt][1] = 0.0f; gtb[rt][2] = 0.0f; }
    for (int r = 0; r < kNumRegs; ++r) {
        const int rt = geo.reg_type[r];
        const ulong off = (ulong(b) * kNumRegs + r) * D + h * 3;
        device const float* src = M_raw + off;
        device const float* tb  = M_type + (rt * H + h) * 3;
        const float x = src[0] + tb[0], y = src[1] + tb[1], z = src[2] + tb[2];
        const float inv = rsqrt(x*x + y*y + z*z + 1e-10f);
        const float m0 = M0[off], m1 = M0[off + 1], m2 = M0[off + 2];
        const float g0 = g_M0[off], g1 = g_M0[off + 1], g2 = g_M0[off + 2];
        const float dt = g0*m0 + g1*m1 + g2*m2;
        const float gr0 = (g0 - dt * m0) * inv;
        const float gr1 = (g1 - dt * m1) * inv;
        const float gr2 = (g2 - dt * m2) * inv;
        g_M_raw_add[off] += gr0; g_M_raw_add[off + 1] += gr1; g_M_raw_add[off + 2] += gr2;
        gtb[rt][0] += gr0; gtb[rt][1] += gr1; gtb[rt][2] += gr2;
    }
    for (int rt = 0; rt < kRegTypes; ++rt) {
        dev_atomic_add(&G[sp.off_mtype + (rt * H + h) * 3 + 0], gtb[rt][0]);
        dev_atomic_add(&G[sp.off_mtype + (rt * H + h) * 3 + 1], gtb[rt][1]);
        dev_atomic_add(&G[sp.off_mtype + (rt * H + h) * 3 + 2], gtb[rt][2]);
    }
}

kernel void k_v3_macro_attn_fwd(device const float*          M_in    [[buffer(0)]],
                                device const float*          M_qk    [[buffer(1)]],
                                device const float*          P       [[buffer(2)]],
                                device const float*          E_macro [[buffer(3)]],
                                device const TrainGeoTables& geo     [[buffer(4)]],
                                device float*                M_mid   [[buffer(5)]],
                                device float*                B_attn  [[buffer(6)]],
                                constant TrainSpecOff&       sp      [[buffer(7)]],
                                constant DispatchParams&     p       [[buffer(8)]],
                                uint tg_id [[threadgroup_position_in_grid]],
                                uint tid   [[thread_index_in_threadgroup]]) {
    const int B = p.a, H = sp.H, D = sp.D, bh = int(tg_id), b = bh / H, h = bh % H, i = int(tid);
    if (b >= B) return;
    device const float* V_scale   = P + sp.off_m_vscale;
    device const float* r_V       = P + sp.off_m_rv;
    device const float* beta_raw  = P + sp.off_m_beta;
    device const float* omega_raw = P + sp.off_m_omega;
    device const float* gamma_raw = P + sp.off_m_gamma;

    threadgroup float s_M[kNumRegs][3], s_mq[9], s_vm[9];
    if (i < kNumRegs) {
        device const float* src = M_in + (ulong(b) * kNumRegs + i) * D + h * 3;
        s_M[i][0] = src[0]; s_M[i][1] = src[1]; s_M[i][2] = src[2];
    }
    if (i < 9) s_mq[i] = M_qk[h * 9 + i];
    if (i == 0) {
        const float vs = V_scale[h];
        const float vx = r_V[h*3+0], vy = r_V[h*3+1], vz = r_V[h*3+2];
        const float td = 2.0f / (1.0f + vx*vx + vy*vy + vz*vz);
        s_vm[0] = vs*(1.0f - td*(vy*vy+vz*vz)); s_vm[1] = vs*td*(vx*vy - vz);          s_vm[2] = vs*td*(vx*vz + vy);
        s_vm[3] = vs*td*(vx*vy + vz);           s_vm[4] = vs*(1.0f - td*(vx*vx+vz*vz)); s_vm[5] = vs*td*(vy*vz - vx);
        s_vm[6] = vs*td*(vx*vz - vy);           s_vm[7] = vs*td*(vy*vz + vx);          s_vm[8] = vs*(1.0f - td*(vx*vx+vy*vy));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i >= kNumRegs) return;

    const float beta  = 0.1f + 9.9f * m_sig(beta_raw[h]);
    const float c_om  = 0.5f * m_sp(omega_raw[h]);
    const float gamma = 0.8f * m_sig(gamma_raw[h]);
    const float mi0 = s_M[i][0], mi1 = s_M[i][1], mi2 = s_M[i][2];
    const float qi0 = s_mq[0]*mi0 + s_mq[1]*mi1 + s_mq[2]*mi2;
    const float qi1 = s_mq[3]*mi0 + s_mq[4]*mi1 + s_mq[5]*mi2;
    const float qi2 = s_mq[6]*mi0 + s_mq[7]*mi1 + s_mq[8]*mi2;
    device const float* eh = E_macro + h * kMacroOrbs;

    float z[kNumRegs], mx = -1e30f;
    for (int j = 0; j < kNumRegs; ++j) {
        const float v = beta * (qi0*s_M[j][0] + qi1*s_M[j][1] + qi2*s_M[j][2]) + eh[geo.macro_orb[i][j]];
        z[j] = v;
        if (v > mx) mx = v;
    }
    float sm = 0.0f, u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
    for (int j = 0; j < kNumRegs; ++j) {
        const float w = exp(z[j] - mx);
        sm += w;
        u0 += w * s_M[j][0]; u1 += w * s_M[j][1]; u2 += w * s_M[j][2];
    }
    const float inv_sm = 1.0f / sm;
    u0 *= inv_sm; u1 *= inv_sm; u2 *= inv_sm;
    const float Bi[3] = {
        s_vm[0]*u0 + s_vm[1]*u1 + s_vm[2]*u2,
        s_vm[3]*u0 + s_vm[4]*u1 + s_vm[5]*u2,
        s_vm[6]*u0 + s_vm[7]*u1 + s_vm[8]*u2
    };
    const ulong off = (ulong(b) * kNumRegs + i) * D + h * 3;
    if (p.flags != 0) { B_attn[off] = Bi[0]; B_attn[off + 1] = Bi[1]; B_attn[off + 2] = Bi[2]; }
    const float s_in[3] = {mi0, mi1, mi2};
    float so[3];
    m_s2_llg_fwd(s_in, Bi, c_om, gamma, so);
    M_mid[off] = so[0]; M_mid[off + 1] = so[1]; M_mid[off + 2] = so[2];
}

kernel void k_v3_macro_attn_bwd(device const float*          M_in     [[buffer(0)]],
                                device const float*          B_attn   [[buffer(1)]],
                                device const float*          M_qk     [[buffer(2)]],
                                device const float*          P        [[buffer(3)]],
                                device const float*          E_macro  [[buffer(4)]],
                                device const TrainGeoTables& geo      [[buffer(5)]],
                                device const float*          g_M_mid  [[buffer(6)]],
                                device float*                g_M_in   [[buffer(7)]],
                                device atomic<float>*        g_Mqk    [[buffer(8)]],
                                device atomic<float>*        g_Emacro [[buffer(9)]],
                                device atomic<float>*        G        [[buffer(10)]],
                                constant TrainSpecOff&       sp       [[buffer(11)]],
                                constant DispatchParams&     p        [[buffer(12)]],
                                uint tg_id [[threadgroup_position_in_grid]],
                                uint tid   [[thread_index_in_threadgroup]]) {
    const int B = p.a, H = sp.H, D = sp.D, bh = int(tg_id), b = bh / H, h = bh % H, i = int(tid);
    if (b >= B) return;
    device const float* V_scale   = P + sp.off_m_vscale;
    device const float* r_V       = P + sp.off_m_rv;
    device const float* beta_raw  = P + sp.off_m_beta;
    device const float* omega_raw = P + sp.off_m_omega;
    device const float* gamma_raw = P + sp.off_m_gamma;

    threadgroup float s_M[kNumRegs][3], s_Q[kNumRegs][3], s_gU[kNumRegs][3], s_P[kNumRegs][kNumRegs], s_gS[kNumRegs][kNumRegs];
    threadgroup float s_mq[9], s_rv[3];

    if (i < 9) s_mq[i] = M_qk[h * 9 + i];
    if (i < 3) s_rv[i] = r_V[h * 3 + i];
    if (i < kNumRegs) {
        device const float* src = M_in + (ulong(b) * kNumRegs + i) * D + h * 3;
        s_M[i][0] = src[0]; s_M[i][1] = src[1]; s_M[i][2] = src[2];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sig_b = m_sig(beta_raw[h]), beta = 0.1f + 9.9f * sig_b, db_dr = 9.9f * sig_b * (1.0f - sig_b);
    const float c_om  = 0.5f * m_sp(omega_raw[h]), dcom_dr = 0.5f * m_sig(omega_raw[h]);
    const float sig_g = m_sig(gamma_raw[h]), gamma = 0.8f * sig_g, dg_dr = 0.8f * sig_g * (1.0f - sig_g);
    const float vs    = V_scale[h];
    device const float* eh = E_macro + h * kMacroOrbs;

    float gs_llg[3] = {0.0f, 0.0f, 0.0f};
    float g_om_loc = 0.0f, g_gam_loc = 0.0f, g_vs_loc = 0.0f, g_rv_loc[3] = {0.0f, 0.0f, 0.0f};
    float g_beta_loc = 0.0f, g_mq_loc[9];
    for (int q = 0; q < 9; ++q) g_mq_loc[q] = 0.0f;

    if (i < kNumRegs) {
        const ulong off = (ulong(b) * kNumRegs + i) * D + h * 3;
        const float mi[3] = {s_M[i][0], s_M[i][1], s_M[i][2]};
        const float Bi[3] = {B_attn[off], B_attn[off + 1], B_attn[off + 2]};
        const float gm[3] = {g_M_mid[off], g_M_mid[off + 1], g_M_mid[off + 2]};
        float gB[3] = {0.0f, 0.0f, 0.0f}, gcom_i = 0.0f, ggam_i = 0.0f;
        m_s2_llg_bwd(mi, Bi, c_om, gamma, gm, gs_llg, gB, gcom_i, ggam_i);
        g_om_loc  = gcom_i * dcom_dr;
        g_gam_loc = ggam_i * dg_dr;

        const float qi0 = s_mq[0]*mi[0] + s_mq[1]*mi[1] + s_mq[2]*mi[2];
        const float qi1 = s_mq[3]*mi[0] + s_mq[4]*mi[1] + s_mq[5]*mi[2];
        const float qi2 = s_mq[6]*mi[0] + s_mq[7]*mi[1] + s_mq[8]*mi[2];
        s_Q[i][0] = qi0; s_Q[i][1] = qi1; s_Q[i][2] = qi2;

        float z[kNumRegs], mx = -1e30f;
        for (int j = 0; j < kNumRegs; ++j) {
            const float v = beta * (qi0*s_M[j][0] + qi1*s_M[j][1] + qi2*s_M[j][2]) + eh[geo.macro_orb[i][j]];
            z[j] = v; if (v > mx) mx = v;
        }
        float sm = 0.0f, u[3] = {0.0f, 0.0f, 0.0f};
        for (int j = 0; j < kNumRegs; ++j) {
            const float w = exp(z[j] - mx);
            s_P[i][j] = w; sm += w;
        }
        const float inv_sm = 1.0f / sm;
        for (int j = 0; j < kNumRegs; ++j) {
            s_P[i][j] *= inv_sm;
            u[0] += s_P[i][j] * s_M[j][0]; u[1] += s_P[i][j] * s_M[j][1]; u[2] += s_P[i][j] * s_M[j][2];
        }
        const float rv_l[3] = {s_rv[0], s_rv[1], s_rv[2]};
        float ru[3];
        m_rot3_fwd(rv_l, u, ru);
        g_vs_loc = gB[0]*ru[0] + gB[1]*ru[1] + gB[2]*ru[2];
        const float gB_vs[3] = {gB[0] * vs, gB[1] * vs, gB[2] * vs};
        float gU[3] = {0.0f, 0.0f, 0.0f};
        m_rot3_bwd_add(rv_l, u, gB_vs, g_rv_loc, gU);
        s_gU[i][0] = gU[0]; s_gU[i][1] = gU[1]; s_gU[i][2] = gU[2];

        float s_dp = 0.0f, dots[kNumRegs];
        for (int j = 0; j < kNumRegs; ++j) {
            dots[j] = gU[0]*s_M[j][0] + gU[1]*s_M[j][1] + gU[2]*s_M[j][2];
            s_dp += s_P[i][j] * dots[j];
        }
        for (int j = 0; j < kNumRegs; ++j) {
            const float gs = s_P[i][j] * (dots[j] - s_dp);
            s_gS[i][j] = gs;
            dev_atomic_add(&g_Emacro[h * kMacroOrbs + geo.macro_orb[i][j]], gs);
            const float qdot = qi0*s_M[j][0] + qi1*s_M[j][1] + qi2*s_M[j][2];
            g_beta_loc += gs * qdot * db_dr;
            const float gsb = gs * beta;
            for (int a = 0; a < 3; ++a)
                for (int c = 0; c < 3; ++c)
                    g_mq_loc[a * 3 + c] += gsb * s_M[j][a] * mi[c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (i < kNumRegs) {
        float gmi0 = gs_llg[0], gmi1 = gs_llg[1], gmi2 = gs_llg[2];
        for (int j = 0; j < kNumRegs; ++j) {
            const float pji = s_P[j][i];
            gmi0 += pji * s_gU[j][0]; gmi1 += pji * s_gU[j][1]; gmi2 += pji * s_gU[j][2];
            const float gsij_b = s_gS[i][j] * beta;
            const float mj0 = s_M[j][0], mj1 = s_M[j][1], mj2 = s_M[j][2];
            gmi0 += gsij_b * (s_mq[0]*mj0 + s_mq[3]*mj1 + s_mq[6]*mj2);
            gmi1 += gsij_b * (s_mq[1]*mj0 + s_mq[4]*mj1 + s_mq[7]*mj2);
            gmi2 += gsij_b * (s_mq[2]*mj0 + s_mq[5]*mj1 + s_mq[8]*mj2);
            const float gsji_b = s_gS[j][i] * beta;
            gmi0 += gsji_b * s_Q[j][0]; gmi1 += gsji_b * s_Q[j][1]; gmi2 += gsji_b * s_Q[j][2];
        }
        const ulong off = (ulong(b) * kNumRegs + i) * D + h * 3;
        g_M_in[off] = gmi0; g_M_in[off + 1] = gmi1; g_M_in[off + 2] = gmi2;
    }

    g_om_loc   = simd_sum(g_om_loc);
    g_gam_loc  = simd_sum(g_gam_loc);
    g_vs_loc   = simd_sum(g_vs_loc);
    g_beta_loc = simd_sum(g_beta_loc);
    for (int q = 0; q < 3; ++q) g_rv_loc[q] = simd_sum(g_rv_loc[q]);
    for (int q = 0; q < 9; ++q) g_mq_loc[q] = simd_sum(g_mq_loc[q]);
    if (i == 0) {
        dev_atomic_add(&G[sp.off_m_omega + h],  g_om_loc);
        dev_atomic_add(&G[sp.off_m_gamma + h],  g_gam_loc);
        dev_atomic_add(&G[sp.off_m_vscale + h], g_vs_loc);
        dev_atomic_add(&G[sp.off_m_beta + h],   g_beta_loc);
        for (int q = 0; q < 3; ++q) dev_atomic_add(&G[sp.off_m_rv + h * 3 + q], g_rv_loc[q]);
        for (int q = 0; q < 9; ++q) dev_atomic_add(&g_Mqk[h * 9 + q], g_mq_loc[q]);
    }
}

kernel void k_v3_macro_add_phi_fwd(device float*            ax     [[buffer(0)]],
                                   device const float*      ax_phi [[buffer(1)]],
                                   constant DispatchParams& p      [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
    const int B = p.a, R_ax_m = p.b, idx = int(gid);
    if (idx >= B * kNumRegs * R_ax_m) return;
    const int r = idx % R_ax_m;
    const int b = idx / (kNumRegs * R_ax_m);
    ax[idx] += ax_phi[b * R_ax_m + r];
}

kernel void k_v3_macro_add_phi_bwd(device const float*      g_ax     [[buffer(0)]],
                                   device float*            g_ax_phi [[buffer(1)]],
                                   constant DispatchParams& p        [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
    const int B = p.a, R_ax_m = p.b, idx = int(gid);
    if (idx >= B * R_ax_m) return;
    const int b = idx / R_ax_m, r = idx % R_ax_m;
    float sm = 0.0f;
    for (int reg = 0; reg < kNumRegs; ++reg) sm += g_ax[(b * kNumRegs + reg) * R_ax_m + r];
    g_ax_phi[idx] += sm;
}

kernel void k_v3_macro_mix_llg_fwd(device const float*      M_mid [[buffer(0)]],
                                   device const float*      B_mix [[buffer(1)]],
                                   device const float*      P     [[buffer(2)]],
                                   device float*            M_out [[buffer(3)]],
                                   constant TrainSpecOff&   sp    [[buffer(4)]],
                                   constant DispatchParams& p     [[buffer(5)]],
                                   uint gid [[thread_position_in_grid]]) {
    const int B = p.a, H = sp.H, idx = int(gid);
    if (idx >= B * kNumRegs * H) return;
    const int h = idx % H;
    const float c_om  = 0.5f * m_sp(P[sp.off_m_omega_mix + h]);
    const float gamma = 0.8f * m_sig(P[sp.off_m_gamma_mix + h]);
    const ulong off = ulong(idx) * 3;
    const float s_in[3] = {M_mid[off], M_mid[off + 1], M_mid[off + 2]};
    const float bm[3]   = {B_mix[off], B_mix[off + 1], B_mix[off + 2]};
    float so[3];
    m_s2_llg_fwd(s_in, bm, c_om, gamma, so);
    M_out[off] = so[0]; M_out[off + 1] = so[1]; M_out[off + 2] = so[2];
}

kernel void k_v3_macro_mix_llg_bwd(device const float*      M_mid   [[buffer(0)]],
                                   device const float*      B_mix   [[buffer(1)]],
                                   device const float*      P       [[buffer(2)]],
                                   device const float*      g_M_out [[buffer(3)]],
                                   device float*            g_M_mid [[buffer(4)]],
                                   device float*            g_B_mix [[buffer(5)]],
                                   device atomic<float>*    G       [[buffer(6)]],
                                   constant TrainSpecOff&   sp      [[buffer(7)]],
                                   constant DispatchParams& p       [[buffer(8)]],
                                   uint gid [[thread_position_in_grid]]) {
    const int B = p.a, H = sp.H, idx = int(gid);
    if (idx >= B * kNumRegs * H) return;
    const int h = idx % H;
    const float om_r = P[sp.off_m_omega_mix + h], gm_r = P[sp.off_m_gamma_mix + h];
    const float c_om = 0.5f * m_sp(om_r), dcom_dr = 0.5f * m_sig(om_r);
    const float sig_g = m_sig(gm_r), gamma = 0.8f * sig_g, dg_dr = 0.8f * sig_g * (1.0f - sig_g);
    const ulong off = ulong(idx) * 3;
    const float s_in[3] = {M_mid[off], M_mid[off + 1], M_mid[off + 2]};
    const float bm[3]   = {B_mix[off], B_mix[off + 1], B_mix[off + 2]};
    const float go[3]   = {g_M_out[off], g_M_out[off + 1], g_M_out[off + 2]};
    float gsm[3] = {0.0f, 0.0f, 0.0f}, gbm[3] = {0.0f, 0.0f, 0.0f}, gcom = 0.0f, ggam = 0.0f;
    m_s2_llg_bwd(s_in, bm, c_om, gamma, go, gsm, gbm, gcom, ggam);
    g_M_mid[off] = gsm[0]; g_M_mid[off + 1] = gsm[1]; g_M_mid[off + 2] = gsm[2];
    g_B_mix[off] = gbm[0]; g_B_mix[off + 1] = gbm[1]; g_B_mix[off + 2] = gbm[2];
    dev_atomic_add(&G[sp.off_m_omega_mix + h], gcom * dcom_dr);
    dev_atomic_add(&G[sp.off_m_gamma_mix + h], ggam * dg_dr);
}

// =============================================================================
// Thin Value & Disc-Margin Readout Head (Forward & Backward)
// =============================================================================
kernel void k_v4_val_head_fwd(device const float*      M_fin     [[buffer(0)]],
                              device const float*      M_glb     [[buffer(1)]],
                              device const float*      M_norm    [[buffer(2)]],
                              device const float*      phase_phi [[buffer(3)]],
                              device const float*      P         [[buffer(4)]],
                              device float*            val_out   [[buffer(5)]],
                              device float*            mar_out   [[buffer(6)]],
                              device float*            u_val_out [[buffer(7)]],
                              constant TrainSpecOff&   sp        [[buffer(8)]],
                              constant DispatchParams& p         [[buffer(9)]],
                              uint tg_id [[threadgroup_position_in_grid]],
                              uint tid   [[thread_index_in_threadgroup]]) {
    const int b = int(tg_id), i = int(tid);
    if (b >= p.a) return;
    const int D = sp.D, val_mode = sp.val_mode, R_v = sp.R_v, R_m = sp.R_m, mnorm_dim = sp.mnorm_dim;
    const bool has_std   = (val_mode == 2 || val_mode == 3);
    const bool has_mnorm = (val_mode != 2);
    const bool has_vmar  = (val_mode == 0 || val_mode == 3);
    const bool has_vfilm = (val_mode == 1 || val_mode == 3);
    const bool has_mfilm = (val_mode == 1);
    const bool has_uval  = (sp.pol_ctx_mode == 1 || sp.pol_ctx_mode == 3);
    const int mnorm_off  = has_std ? (9 * D) : (6 * D);
    const int val_feat   = sp.val_feat;

    threadgroup float s_z[kMaxValFeat], s_uv[kMaxRv], s_um[kMaxRv], s_phi[kPhaseDim];
    if (i < kPhaseDim) s_phi[i] = phase_phi[b * kPhaseDim + i];
    for (int d = i; d < D; d += 64) {
        device const float* mb = M_fin + ulong(b) * kNumRegs * D;
        const float mu0 = 0.25f * (mb[0*D+d] + mb[1*D+d] + mb[2*D+d] + mb[3*D+d]);
        const float mu1 = 0.25f * (mb[4*D+d] + mb[5*D+d] + mb[6*D+d] + mb[7*D+d]);
        const float mu2 = 0.25f * (mb[8*D+d] + mb[9*D+d] + mb[10*D+d] + mb[11*D+d]);
        s_z[0 * D + d] = mu0;
        s_z[1 * D + d] = mu1;
        s_z[2 * D + d] = mu2;
        s_z[3 * D + d] = 0.50f * (mb[12*D+d] + mb[13*D+d]);
        s_z[4 * D + d] = mb[14*D+d];
        s_z[5 * D + d] = M_glb[b * D + d];
        if (has_std) {
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
            for (int c = 0; c < 4; ++c) {
                const float d0 = mb[c*D + d] - mu0;     v0 += d0 * d0;
                const float d1 = mb[(4+c)*D + d] - mu1; v1 += d1 * d1;
                const float d2 = mb[(8+c)*D + d] - mu2; v2 += d2 * d2;
            }
            s_z[6 * D + d] = sqrt(0.25f * v0 + 1e-6f);
            s_z[7 * D + d] = sqrt(0.25f * v1 + 1e-6f);
            s_z[8 * D + d] = sqrt(0.25f * v2 + 1e-6f);
        }
    }
    if (has_mnorm) {
        for (int k = i; k < mnorm_dim; k += 64) s_z[mnorm_off + k] = M_norm[b * mnorm_dim + k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (i < R_v) {
        float av = 0.0f;
        device const float* vr_row = P + sp.off_vthin + i * val_feat;
        for (int f = 0; f < val_feat; ++f) av += vr_row[f] * s_z[f];
        s_uv[i] = av;
        if (has_uval) u_val_out[b * R_v + i] = av;
        if (!has_vmar) s_um[i] = av;
    }
    if (has_vmar && i < R_m) {
        float am = 0.0f;
        device const float* mr_row = P + sp.off_vmar + i * val_feat;
        for (int f = 0; f < val_feat; ++f) am += mr_row[f] * s_z[f];
        s_um[i] = am;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (i == 0) {
        float vr = P[sp.off_bv2], mr = P[sp.off_bm2];
        for (int ph = 0; ph < kPhaseDim; ++ph) {
            vr += P[sp.off_wvphi + ph] * s_phi[ph];
            mr += P[sp.off_wmphi + ph] * s_phi[ph];
        }
        for (int r = 0; r < R_v; ++r) {
            device const float* vp = P + sp.off_wvp + r * (1 + kPhaseDim);
            float wv = vp[0];
            for (int ph = 0; ph < kPhaseDim; ++ph) wv += vp[1 + ph] * s_phi[ph];
            vr += wv * s_uv[r];
            if (has_vfilm) {
                float fg = 0.0f, fb = 0.0f;
                device const float* wfgr = P + sp.off_wvfg + r * kPhaseDim;
                device const float* wfbr = P + sp.off_wvfb + r * kPhaseDim;
                for (int ph = 0; ph < kPhaseDim; ++ph) { fg += wfgr[ph] * s_phi[ph]; fb += wfbr[ph] * s_phi[ph]; }
                const float zr = (1.0f + m_tanh(fg)) * s_uv[r] + fb;
                const float hr = zr * m_sig(zr);
                vr += P[sp.off_wv2r + r] * hr;
                if (has_mfilm) mr += P[sp.off_wm2r + r] * hr;
            }
        }
        for (int r = 0; r < R_m; ++r) {
            device const float* mp = P + sp.off_wmp + r * (1 + kPhaseDim);
            float wm = mp[0];
            for (int ph = 0; ph < kPhaseDim; ++ph) wm += mp[1 + ph] * s_phi[ph];
            mr += wm * s_um[r];
        }
        val_out[b] = m_tanh(vr);
        mar_out[b] = m_tanh(mr);
    }
}

kernel void k_v4_val_head_bwd(device const float*      M_fin        [[buffer(0)]],
                              device const float*      M_glb        [[buffer(1)]],
                              device const float*      M_norm       [[buffer(2)]],
                              device const float*      phase_phi    [[buffer(3)]],
                              device const float*      P            [[buffer(4)]],
                              device const float*      g_u_val_in   [[buffer(5)]],
                              device const float*      target_v     [[buffer(6)]],
                              device const float*      target_m     [[buffer(7)]],
                              device const float*      val_w        [[buffer(8)]],
                              device const float*      mar_w        [[buffer(9)]],
                              device float*            g_M_fin_add  [[buffer(10)]],
                              device float*            g_M_glb_add  [[buffer(11)]],
                              device float*            g_M_norm_out [[buffer(12)]],
                              device atomic<float>*    G            [[buffer(13)]],
                              device atomic<float>*    loss_accum   [[buffer(14)]],
                              constant TrainSpecOff&   sp           [[buffer(15)]],
                              constant DispatchParams& p            [[buffer(16)]],
                              uint tg_id [[threadgroup_position_in_grid]],
                              uint tid   [[thread_index_in_threadgroup]]) {
    const int b = int(tg_id), i = int(tid), B = p.a;
    if (b >= B) return;
    const int D = sp.D, val_mode = sp.val_mode, R_v = sp.R_v, R_m = sp.R_m, mnorm_dim = sp.mnorm_dim;
    const bool has_std   = (val_mode == 2 || val_mode == 3);
    const bool has_mnorm = (val_mode != 2);
    const bool has_vmar  = (val_mode == 0 || val_mode == 3);
    const bool has_vfilm = (val_mode == 1 || val_mode == 3);
    const bool has_mfilm = (val_mode == 1);
    const bool has_uval  = (sp.pol_ctx_mode == 1 || sp.pol_ctx_mode == 3);
    const bool has_vw    = (p.flags & 1) != 0;
    const bool has_mw    = (p.flags & 2) != 0;
    const float lam_val  = p.f0, lam_mar = p.f1;
    const int mnorm_off  = has_std ? (9 * D) : (6 * D);
    const int val_feat   = sp.val_feat;

    threadgroup float s_z[kMaxValFeat], s_uv[kMaxRv], s_um[kMaxRv], s_guv[kMaxRv], s_gum[kMaxRv], s_phi[kPhaseDim], s_gz[kMaxValFeat];
    if (i < kPhaseDim) s_phi[i] = phase_phi[b * kPhaseDim + i];
    for (int d = i; d < D; d += 64) {
        device const float* mb = M_fin + ulong(b) * kNumRegs * D;
        const float mu0 = 0.25f * (mb[0*D+d] + mb[1*D+d] + mb[2*D+d] + mb[3*D+d]);
        const float mu1 = 0.25f * (mb[4*D+d] + mb[5*D+d] + mb[6*D+d] + mb[7*D+d]);
        const float mu2 = 0.25f * (mb[8*D+d] + mb[9*D+d] + mb[10*D+d] + mb[11*D+d]);
        s_z[0 * D + d] = mu0;
        s_z[1 * D + d] = mu1;
        s_z[2 * D + d] = mu2;
        s_z[3 * D + d] = 0.50f * (mb[12*D+d] + mb[13*D+d]);
        s_z[4 * D + d] = mb[14*D+d];
        s_z[5 * D + d] = M_glb[b * D + d];
        if (has_std) {
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
            for (int c = 0; c < 4; ++c) {
                const float d0 = mb[c*D + d] - mu0;     v0 += d0 * d0;
                const float d1 = mb[(4+c)*D + d] - mu1; v1 += d1 * d1;
                const float d2 = mb[(8+c)*D + d] - mu2; v2 += d2 * d2;
            }
            s_z[6 * D + d] = sqrt(0.25f * v0 + 1e-6f);
            s_z[7 * D + d] = sqrt(0.25f * v1 + 1e-6f);
            s_z[8 * D + d] = sqrt(0.25f * v2 + 1e-6f);
        }
    }
    if (has_mnorm) {
        for (int k = i; k < mnorm_dim; k += 64) s_z[mnorm_off + k] = M_norm[b * mnorm_dim + k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (i < R_v) {
        float av = 0.0f;
        device const float* vr_row = P + sp.off_vthin + i * val_feat;
        for (int f = 0; f < val_feat; ++f) av += vr_row[f] * s_z[f];
        s_uv[i] = av;
        if (!has_vmar) s_um[i] = av;
    }
    if (has_vmar && i < R_m) {
        float am = 0.0f;
        device const float* mr_row = P + sp.off_vmar + i * val_feat;
        for (int f = 0; f < val_feat; ++f) am += mr_row[f] * s_z[f];
        s_um[i] = am;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (i == 0) {
        float vr = P[sp.off_bv2], mr = P[sp.off_bm2];
        for (int ph = 0; ph < kPhaseDim; ++ph) {
            vr += P[sp.off_wvphi + ph] * s_phi[ph];
            mr += P[sp.off_wmphi + ph] * s_phi[ph];
        }
        float wv_a[kMaxRv], wm_a[kMaxRv], fg_a[kMaxRv], zr_a[kMaxRv], hr_a[kMaxRv];
        for (int r = 0; r < R_v; ++r) {
            device const float* vp = P + sp.off_wvp + r * (1 + kPhaseDim);
            float wv = vp[0];
            for (int ph = 0; ph < kPhaseDim; ++ph) wv += vp[1 + ph] * s_phi[ph];
            wv_a[r] = wv;
            vr += wv * s_uv[r];
            if (has_vfilm) {
                float fg = 0.0f, fb = 0.0f;
                device const float* wfgr = P + sp.off_wvfg + r * kPhaseDim;
                device const float* wfbr = P + sp.off_wvfb + r * kPhaseDim;
                for (int ph = 0; ph < kPhaseDim; ++ph) { fg += wfgr[ph] * s_phi[ph]; fb += wfbr[ph] * s_phi[ph]; }
                const float zr = (1.0f + m_tanh(fg)) * s_uv[r] + fb;
                const float hr = zr * m_sig(zr);
                fg_a[r] = fg; zr_a[r] = zr; hr_a[r] = hr;
                vr += P[sp.off_wv2r + r] * hr;
                if (has_mfilm) mr += P[sp.off_wm2r + r] * hr;
            }
        }
        for (int r = 0; r < R_m; ++r) {
            device const float* mp = P + sp.off_wmp + r * (1 + kPhaseDim);
            float wm = mp[0];
            for (int ph = 0; ph < kPhaseDim; ++ph) wm += mp[1 + ph] * s_phi[ph];
            wm_a[r] = wm;
            mr += wm * s_um[r];
        }
        const float val = m_tanh(vr), mar = m_tanh(mr);
        const float dv = val - target_v[b], dm = mar - target_m[b];
        const float vw = has_vw ? val_w[b] : 1.0f;
        const float mw = has_mw ? mar_w[b] : 1.0f;
        const float invB = 1.0f / float(B);
        dev_atomic_add(&loss_accum[0], invB * (lam_val * vw * dv * dv + lam_mar * mw * dm * dm));
        dev_atomic_add(&loss_accum[3], invB * vw * dv * dv);
        dev_atomic_add(&loss_accum[4], invB * mw * dm * dm);
        const float gvr = invB * (2.0f * lam_val * vw * dv) * (1.0f - val * val);
        const float gmr = invB * (2.0f * lam_mar * mw * dm) * (1.0f - mar * mar);
        dev_atomic_add(&G[sp.off_bv2], gvr);
        dev_atomic_add(&G[sp.off_bm2], gmr);
        for (int ph = 0; ph < kPhaseDim; ++ph) {
            dev_atomic_add(&G[sp.off_wvphi + ph], gvr * s_phi[ph]);
            dev_atomic_add(&G[sp.off_wmphi + ph], gmr * s_phi[ph]);
        }
        for (int r = 0; r < R_v; ++r) {
            device atomic<float>* gvp = G + sp.off_wvp + r * (1 + kPhaseDim);
            dev_atomic_add(&gvp[0], gvr * s_uv[r]);
            for (int ph = 0; ph < kPhaseDim; ++ph) dev_atomic_add(&gvp[1 + ph], gvr * s_uv[r] * s_phi[ph]);
        }
        for (int r = 0; r < R_m; ++r) {
            device atomic<float>* gmp = G + sp.off_wmp + r * (1 + kPhaseDim);
            dev_atomic_add(&gmp[0], gmr * s_um[r]);
            for (int ph = 0; ph < kPhaseDim; ++ph) dev_atomic_add(&gmp[1 + ph], gmr * s_um[r] * s_phi[ph]);
        }
        if (has_vmar) {
            for (int r = 0; r < R_v; ++r) {
                float gu = gvr * wv_a[r] + (has_uval ? g_u_val_in[b * R_v + r] : 0.0f);
                if (has_vfilm) {
                    const float gh = gvr * P[sp.off_wv2r + r];
                    dev_atomic_add(&G[sp.off_wv2r + r], gvr * hr_a[r]);
                    const float zr = zr_a[r], sg = m_sig(zr);
                    const float gzr = gh * (sg * (1.0f + zr * (1.0f - sg)));
                    const float th = m_tanh(fg_a[r]);
                    gu += gzr * (1.0f + th);
                    const float gfg = gzr * s_uv[r] * (1.0f - th * th);
                    for (int ph = 0; ph < kPhaseDim; ++ph) {
                        dev_atomic_add(&G[sp.off_wvfg + r * kPhaseDim + ph], gfg * s_phi[ph]);
                        dev_atomic_add(&G[sp.off_wvfb + r * kPhaseDim + ph], gzr * s_phi[ph]);
                    }
                }
                s_guv[r] = gu;
            }
            for (int r = 0; r < R_m; ++r) s_gum[r] = gmr * wm_a[r];
        } else {
            for (int r = 0; r < R_v; ++r) {
                float gu = gvr * wv_a[r] + gmr * wm_a[r] + (has_uval ? g_u_val_in[b * R_v + r] : 0.0f);
                if (has_vfilm) {
                    const float gh = gvr * P[sp.off_wv2r + r] + (has_mfilm ? (gmr * P[sp.off_wm2r + r]) : 0.0f);
                    dev_atomic_add(&G[sp.off_wv2r + r], gvr * hr_a[r]);
                    if (has_mfilm) dev_atomic_add(&G[sp.off_wm2r + r], gmr * hr_a[r]);
                    const float zr = zr_a[r], sg = m_sig(zr);
                    const float gzr = gh * (sg * (1.0f + zr * (1.0f - sg)));
                    const float th = m_tanh(fg_a[r]);
                    gu += gzr * (1.0f + th);
                    const float gfg = gzr * s_uv[r] * (1.0f - th * th);
                    for (int ph = 0; ph < kPhaseDim; ++ph) {
                        dev_atomic_add(&G[sp.off_wvfg + r * kPhaseDim + ph], gfg * s_phi[ph]);
                        dev_atomic_add(&G[sp.off_wvfb + r * kPhaseDim + ph], gzr * s_phi[ph]);
                    }
                }
                s_guv[r] = gu;
                s_gum[r] = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int f = i; f < val_feat; f += 64) {
        float acc = 0.0f;
        for (int r = 0; r < R_v; ++r) {
            acc += s_guv[r] * P[sp.off_vthin + r * val_feat + f];
            dev_atomic_add(&G[sp.off_vthin + r * val_feat + f], s_guv[r] * s_z[f]);
        }
        if (has_vmar) {
            for (int r = 0; r < R_m; ++r) {
                acc += s_gum[r] * P[sp.off_vmar + r * val_feat + f];
                dev_atomic_add(&G[sp.off_vmar + r * val_feat + f], s_gum[r] * s_z[f]);
            }
        }
        s_gz[f] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int d = i; d < D; d += 64) {
        device const float* mb = M_fin + ulong(b) * kNumRegs * D;
        device float* gmb = g_M_fin_add + ulong(b) * kNumRegs * D;
        const float g0 = 0.25f * s_gz[0 * D + d];
        const float g1 = 0.25f * s_gz[1 * D + d];
        const float g2 = 0.25f * s_gz[2 * D + d];
        const float g3 = 0.50f * s_gz[3 * D + d];
        if (has_std) {
            const float mu0 = s_z[0 * D + d], mu1 = s_z[1 * D + d], mu2 = s_z[2 * D + d];
            const float gs0 = 0.25f * s_gz[6 * D + d] / s_z[6 * D + d];
            const float gs1 = 0.25f * s_gz[7 * D + d] / s_z[7 * D + d];
            const float gs2 = 0.25f * s_gz[8 * D + d] / s_z[8 * D + d];
            for (int c = 0; c < 4; ++c) {
                gmb[c * D + d]       += g0 + gs0 * (mb[c * D + d]       - mu0);
                gmb[(4 + c) * D + d] += g1 + gs1 * (mb[(4 + c) * D + d] - mu1);
                gmb[(8 + c) * D + d] += g2 + gs2 * (mb[(8 + c) * D + d] - mu2);
            }
        } else {
            for (int c = 0; c < 4; ++c) {
                gmb[c * D + d]       += g0;
                gmb[(4 + c) * D + d] += g1;
                gmb[(8 + c) * D + d] += g2;
            }
        }
        gmb[12 * D + d] += g3; gmb[13 * D + d] += g3;
        gmb[14 * D + d] += s_gz[4 * D + d];
        g_M_glb_add[b * D + d] += s_gz[5 * D + d];
    }
    if (has_mnorm) {
        for (int k = i; k < mnorm_dim; k += 64) g_M_norm_out[b * mnorm_dim + k] = s_gz[mnorm_off + k];
    }
}

// =============================================================================
// Policy & Unmasked Legality Readout Head (Forward & Backward, < 19 KB TG mem)
// W_pol_bank layout: [0:W_pself | 1:W_pqin | 2:W_pqout | 3:W_pe | 4:W_pdc], each [pol_hid * D]
// =============================================================================
kernel void k_v4_pol_fwd(device const float*          S          [[buffer(0)]],
                         device const float*          pself      [[buffer(1)]],
                         device const float*          M_raw      [[buffer(2)]],
                         device const float*          M_fin      [[buffer(3)]],
                         device const float*          M_glb      [[buffer(4)]],
                         device const float*          ded_feat   [[buffer(5)]],
                         device const float*          phase_phi  [[buffer(6)]],
                         device const float*          u_val      [[buffer(7)]],
                         device const float*          W_pol_bank [[buffer(8)]],
                         device const float*          W_pfg      [[buffer(9)]],
                         device const float*          P          [[buffer(10)]],
                         device const TrainGeoTables& geo        [[buffer(11)]],
                         device float*                logits_out [[buffer(12)]],
                         constant TrainSpecOff&       sp         [[buffer(13)]],
                         constant DispatchParams&     p          [[buffer(14)]],
                         uint tg_id [[threadgroup_position_in_grid]],
                         uint tid   [[thread_index_in_threadgroup]]) {
    const int b = int(tg_id), i = int(tid);
    if (b >= p.a) return;
    const int D = sp.D, pol_hid = sp.pol_hid, R_v = sp.R_v, pol_ctx_mode = sp.pol_ctx_mode;
    const int wstride = pol_hid * D;
    device const float* W_qin  = W_pol_bank + 1 * wstride;
    device const float* W_qout = W_pol_bank + 2 * wstride;
    device const float* W_e    = W_pol_bank + 3 * wstride;
    device const float* W_dc   = W_pol_bank + 4 * wstride;

    threadgroup float s_phi[kPhaseDim], s_sc[kMaxPolHid], s_alpha[4][kMaxPolHid], s_pmfin[kMaxPolHid];
    threadgroup float s_pq[4][kMaxPolHid], s_pe[4][kMaxPolHid], s_pdc[3][kMaxPolHid];
    if (i < kPhaseDim) s_phi[i] = phase_phi[b * kPhaseDim + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (i < pol_hid) {
        float fg = 0.0f;
        for (int ph = 0; ph < kPhaseDim; ++ph) fg += W_pfg[i * kPhaseDim + ph] * s_phi[ph];
        s_sc[i] = 1.0f + m_tanh(fg);
        if (pol_ctx_mode == 0) {
            s_alpha[0][i] = s_alpha[1][i] = s_alpha[2][i] = s_alpha[3][i] = 0.0f;
            s_pmfin[i] = 0.0f;
        } else {
            if (pol_ctx_mode == 1) {
                const float a = m_sig(P[sp.off_greg + i]);
                s_alpha[0][i] = s_alpha[1][i] = s_alpha[2][i] = s_alpha[3][i] = a;
            } else {
                for (int t = 0; t < 4; ++t) s_alpha[t][i] = m_sig(P[sp.off_greg + t * pol_hid + i]);
            }
            if (pol_ctx_mode == 1 || pol_ctx_mode == 3) {
                float uv = 0.0f;
                for (int r = 0; r < R_v; ++r) uv += P[sp.off_wpmfin + i * R_v + r] * u_val[b * R_v + r];
                s_pmfin[i] = uv;
            } else {
                s_pmfin[i] = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* mrb = M_raw + ulong(b) * kNumRegs * D;
    device const float* mfb = M_fin + ulong(b) * kNumRegs * D;
    for (int idx = i; idx < 4 * pol_hid; idx += 64) {
        const int q = idx / pol_hid, j = idx % pol_hid;
        const float a0 = s_alpha[0][j], a1 = s_alpha[1][j], a2 = s_alpha[2][j], a3 = s_alpha[3][j];
        float aq = 0.0f, ae = 0.0f;
        device const float* wqi = W_qin + j * D;
        device const float* wqo = W_qout + j * D;
        device const float* we  = W_e + j * D;
        device const float* mr0 = mrb + q * D;
        device const float* mf0 = mfb + q * D;
        device const float* mr1 = mrb + (4 + q) * D;
        device const float* mf1 = mfb + (4 + q) * D;
        device const float* mr2 = mrb + (8 + q) * D;
        device const float* mf2 = mfb + (8 + q) * D;
        for (int d = 0; d < D; ++d) {
            const float m0 = (pol_ctx_mode == 0) ? mr0[d] : ((1.0f - a0) * mr0[d] + a0 * mf0[d]);
            const float m1 = (pol_ctx_mode == 0) ? mr1[d] : ((1.0f - a1) * mr1[d] + a1 * mf1[d]);
            const float m2 = (pol_ctx_mode == 0) ? mr2[d] : ((1.0f - a2) * mr2[d] + a2 * mf2[d]);
            aq += wqi[d] * m0 + wqo[d] * m1;
            ae += we[d]  * m2;
        }
        s_pq[q][j] = aq; s_pe[q][j] = ae;
        if (q < 3) {
            float adc = 0.0f;
            device const float* wdc = W_dc + j * D;
            device const float* mr3 = mrb + (12 + q) * D;
            device const float* mf3 = mfb + (12 + q) * D;
            for (int d = 0; d < D; ++d) {
                const float m3 = (pol_ctx_mode == 0) ? mr3[d] : ((1.0f - a3) * mr3[d] + a3 * mf3[d]);
                adc += wdc[d] * m3;
            }
            s_pdc[q][j] = adc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* Si  = S + (ulong(b) * 64 + i) * D;
    device const float* psi = pself + ulong(b * 64 + i) * pol_hid;
    device const float* dfi = ded_feat + ulong(b * 64 + i) * kHopfFeats;
    const float sk0 = dfi[8], sk1 = dfi[11], sk2 = dfi[14], sk3 = dfi[15], sk4 = dfi[17];
    const int qi = int(geo.sq_q_idx[i]);
    const int ec = int(geo.sq_e_cnt[i]), e0 = int(geo.sq_e_idx[i][0]) - 8, e1 = int(geo.sq_e_idx[i][1]) - 8;
    const int dc = int(geo.sq_dc_cnt[i]), d0 = int(geo.sq_dc_idx[i][0]) - 12, d1 = int(geo.sq_dc_idx[i][1]) - 12;

    float lg = P[sp.off_bp2];
    for (int j = 0; j < pol_hid; ++j) {
        device const float* wps = P + sp.off_wpskip + j * kPolSkip;
        float u = P[sp.off_bp1 + j] + psi[j] + s_pmfin[j]
                + wps[0]*sk0 + wps[1]*sk1 + wps[2]*sk2 + wps[3]*sk3 + wps[4]*sk4;
        if (qi >= 0) u += s_pq[qi][j];
        if (ec == 1) u += s_pe[e0][j];
        else if (ec == 2) u += 0.5f * (s_pe[e0][j] + s_pe[e1][j]);
        if (dc == 1) u += s_pdc[d0][j];
        else if (dc == 2) u += 0.5f * (s_pdc[d0][j] + s_pdc[d1][j]);
        const float z = s_sc[j] * u;
        lg += P[sp.off_wp2 + j] * (z * m_sig(z));
    }
    float z_leg = P[sp.off_cleg + 0] * s_phi[0] + P[sp.off_cleg + 1] * s_phi[1] + P[sp.off_cleg + 2] * s_phi[2];
    device const float* w_leg = P + sp.off_wleg;
    for (int d = 0; d < D; ++d) z_leg += w_leg[d] * Si[d];
    logits_out[b * 65 + i] = lg - m_sp(P[sp.off_aleg]) * m_sp(-z_leg);

    if (i == 0) {
        float plg = P[sp.off_bpass];
        device const float* mg = M_glb + b * D;
        device const float* w_pass = P + sp.off_wpass;
        for (int d = 0; d < D; ++d) plg += w_pass[d] * mg[d];
        logits_out[b * 65 + 64] = plg;
    }
}

kernel void k_v4_pol_bwd(device const float*          S            [[buffer(0)]],
                         device const float*          pself        [[buffer(1)]],
                         device const float*          M_raw        [[buffer(2)]],
                         device const float*          M_fin        [[buffer(3)]],
                         device const float*          M_glb        [[buffer(4)]],
                         device const float*          ded_feat     [[buffer(5)]],
                         device const float*          phase_phi    [[buffer(6)]],
                         device const float*          u_val        [[buffer(7)]],
                         device const float*          W_pol_bank   [[buffer(8)]],
                         device const float*          W_pfg        [[buffer(9)]],
                         device const float*          P            [[buffer(10)]],
                         device const TrainGeoTables& geo          [[buffer(11)]],
                         device const float*          target_pi    [[buffer(12)]],
                         device const float*          legal_m      [[buffer(13)]],
                         device const float*          pol_w        [[buffer(14)]],
                         device float*                d_pol_gu_out [[buffer(15)]],
                         device float*                g_S_add      [[buffer(16)]],
                         device float*                g_M_raw_add  [[buffer(17)]],
                         device float*                g_M_fin_add  [[buffer(18)]],
                         device float*                g_M_glb_add  [[buffer(19)]],
                         device float*                g_u_val_out  [[buffer(20)]],
                         device atomic<float>*        gW_pol_bank  [[buffer(21)]],
                         device atomic<float>*        gW_pfg       [[buffer(22)]],
                         device atomic<float>*        G            [[buffer(23)]],
                         device atomic<float>*        loss_accum   [[buffer(24)]],
                         constant TrainSpecOff&       sp           [[buffer(25)]],
                         constant DispatchParams&     p            [[buffer(26)]],
                         uint tg_id [[threadgroup_position_in_grid]],
                         uint tid   [[thread_index_in_threadgroup]]) {
    const int B = p.a;
    const int b0 = int(tg_id) * kPolBwdChunk;
    const int b1 = min(B, b0 + kPolBwdChunk);
    if (b0 >= B) return;
    const int i = int(tid);
    const int D = sp.D, pol_hid = sp.pol_hid, R_v = sp.R_v, pol_ctx_mode = sp.pol_ctx_mode;
    const bool has_pw  = (p.flags & 1) != 0;
    const float lam_leg = p.f0;
    const int wstride = pol_hid * D;
    device const float* W_qin  = W_pol_bank + 1 * wstride;
    device const float* W_qout = W_pol_bank + 2 * wstride;
    device const float* W_e    = W_pol_bank + 3 * wstride;
    device const float* W_dc   = W_pol_bank + 4 * wstride;
    device atomic<float>* g_Wqin  = gW_pol_bank + 1 * wstride;
    device atomic<float>* g_Wqout = gW_pol_bank + 2 * wstride;
    device atomic<float>* g_We    = gW_pol_bank + 3 * wstride;
    device atomic<float>* g_Wdc   = gW_pol_bank + 4 * wstride;

    // Total threadgroup memory ~18.1 KB (strictly <= 32 KB Apple Silicon ceiling!)
    threadgroup float s_phi[kPhaseDim], s_fg[kMaxPolHid], s_sc[kMaxPolHid];
    threadgroup float s_alpha[4][kMaxPolHid], s_pmfin[kMaxPolHid], s_uval[kMaxRv], s_ab1_b[kMaxPolHid];
    threadgroup float s_pq[4][kMaxPolHid], s_pe[4][kMaxPolHid], s_pdc[3][kMaxPolHid];
    threadgroup float s_pqi_d[4][kMaxPolHid], s_pqo_d[4][kMaxPolHid], s_pe_d[4][kMaxPolHid], s_pdc_d[3][kMaxPolHid];
    threadgroup float s_gu_q[4][kMaxPolHid], s_gu_e[4][kMaxPolHid], s_gu_dc[3][kMaxPolHid];
    threadgroup float s_lg[65], s_glg[65], s_zleg[64], s_gzleg[64];
    threadgroup float s_gu[64][kMaxPolHid], s_pu[64][kMaxPolHid];
    threadgroup float s_awleg[kPolMaxD], s_awpass[kPolMaxD];
    threadgroup float s_awp2[kMaxPolHid], s_abp1[kMaxPolHid], s_awskip[kMaxPolHid * kPolSkip], s_awpfg[kMaxPolHid * kPhaseDim];
    threadgroup float s_ag_dual[4][kMaxPolHid], s_awpmfin[kMaxPolHid * kMaxRv];
    threadgroup float s_loss[3], s_acleg[kQuadDim], s_aaleg, s_abpass, s_abp2;

    for (int d = i; d < D; d += 64) { s_awleg[d] = 0.0f; s_awpass[d] = 0.0f; }
    if (i < pol_hid) {
        s_awp2[i] = 0.0f; s_abp1[i] = 0.0f;
        for (int t = 0; t < 4; ++t) s_ag_dual[t][i] = 0.0f;
        for (int r = 0; r < kMaxRv; ++r) s_awpmfin[i * kMaxRv + r] = 0.0f;
        for (int k = 0; k < kPolSkip; ++k) s_awskip[i * kPolSkip + k] = 0.0f;
        for (int ph = 0; ph < kPhaseDim; ++ph) s_awpfg[i * kPhaseDim + ph] = 0.0f;
    }
    if (i == 0) {
        s_loss[0] = s_loss[1] = s_loss[2] = 0.0f; s_aaleg = 0.0f; s_abpass = 0.0f; s_abp2 = 0.0f;
        for (int ph = 0; ph < kQuadDim; ++ph) s_acleg[ph] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int qi = int(geo.sq_q_idx[i]);
    const int ec = int(geo.sq_e_cnt[i]), e0 = int(geo.sq_e_idx[i][0]) - 8, e1 = int(geo.sq_e_idx[i][1]) - 8;
    const int dc = int(geo.sq_dc_cnt[i]), d0 = int(geo.sq_dc_idx[i][0]) - 12, d1 = int(geo.sq_dc_idx[i][1]) - 12;

    for (int b = b0; b < b1; ++b) {
        const bool has_uval = (pol_ctx_mode == 1 || pol_ctx_mode == 3);
        if (i < kPhaseDim) s_phi[i] = phase_phi[b * kPhaseDim + i];
        if (has_uval && i < R_v) s_uval[i] = u_val[b * R_v + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i < pol_hid) {
            float fg = 0.0f;
            for (int ph = 0; ph < kPhaseDim; ++ph) fg += W_pfg[i * kPhaseDim + ph] * s_phi[ph];
            s_fg[i] = fg; s_sc[i] = 1.0f + m_tanh(fg);
            if (pol_ctx_mode == 0) {
                s_alpha[0][i] = s_alpha[1][i] = s_alpha[2][i] = s_alpha[3][i] = 0.0f;
                s_pmfin[i] = 0.0f;
            } else {
                if (pol_ctx_mode == 1) {
                    const float a = m_sig(P[sp.off_greg + i]);
                    s_alpha[0][i] = s_alpha[1][i] = s_alpha[2][i] = s_alpha[3][i] = a;
                } else {
                    for (int t = 0; t < 4; ++t) s_alpha[t][i] = m_sig(P[sp.off_greg + t * pol_hid + i]);
                }
                if (has_uval) {
                    float uv = 0.0f;
                    for (int r = 0; r < R_v; ++r) uv += P[sp.off_wpmfin + i * R_v + r] * s_uval[r];
                    s_pmfin[i] = uv;
                } else {
                    s_pmfin[i] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float* mrb = M_raw + ulong(b) * kNumRegs * D;
        device const float* mfb = M_fin + ulong(b) * kNumRegs * D;
        for (int idx = i; idx < 4 * pol_hid; idx += 64) {
            const int q = idx / pol_hid, j = idx % pol_hid;
            const float a0 = s_alpha[0][j], a1 = s_alpha[1][j], a2 = s_alpha[2][j], a3 = s_alpha[3][j];
            float aqi_r = 0.0f, aqi_f = 0.0f, aqo_r = 0.0f, aqo_f = 0.0f, ae_r = 0.0f, ae_f = 0.0f;
            device const float* wqi = W_qin + j * D;
            device const float* wqo = W_qout + j * D;
            device const float* we  = W_e + j * D;
            device const float* mr0 = mrb + q * D;
            device const float* mf0 = mfb + q * D;
            device const float* mr1 = mrb + (4 + q) * D;
            device const float* mf1 = mfb + (4 + q) * D;
            device const float* mr2 = mrb + (8 + q) * D;
            device const float* mf2 = mfb + (8 + q) * D;
            for (int d = 0; d < D; ++d) {
                const float r0 = mr0[d], r1 = mr1[d], r2 = mr2[d];
                aqi_r += wqi[d] * r0; aqo_r += wqo[d] * r1; ae_r += we[d] * r2;
                if (pol_ctx_mode != 0) {
                    aqi_f += wqi[d] * mf0[d];
                    aqo_f += wqo[d] * mf1[d];
                    ae_f  += we[d]  * mf2[d];
                }
            }
            if (pol_ctx_mode == 0) {
                s_pq[q][j] = aqi_r + aqo_r;
                s_pe[q][j] = ae_r;
            } else {
                s_pq[q][j] = ((1.0f - a0) * aqi_r + a0 * aqi_f) + ((1.0f - a1) * aqo_r + a1 * aqo_f);
                s_pe[q][j] = (1.0f - a2) * ae_r + a2 * ae_f;
                s_pqi_d[q][j] = aqi_f - aqi_r;
                s_pqo_d[q][j] = aqo_f - aqo_r;
                s_pe_d[q][j]  = ae_f  - ae_r;
            }
            if (q < 3) {
                float adc_r = 0.0f, adc_f = 0.0f;
                device const float* wdc = W_dc + j * D;
                device const float* mr3 = mrb + (12 + q) * D;
                device const float* mf3 = mfb + (12 + q) * D;
                for (int d = 0; d < D; ++d) {
                    adc_r += wdc[d] * mr3[d];
                    if (pol_ctx_mode != 0) adc_f += wdc[d] * mf3[d];
                }
                if (pol_ctx_mode == 0) {
                    s_pdc[q][j] = adc_r;
                } else {
                    s_pdc[q][j]   = (1.0f - a3) * adc_r + a3 * adc_f;
                    s_pdc_d[q][j] = adc_f - adc_r;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float* Si  = S + (ulong(b) * 64 + i) * D;
        device const float* psi = pself + ulong(b * 64 + i) * pol_hid;
        device const float* dfi = ded_feat + ulong(b * 64 + i) * kHopfFeats;
        const float sk0 = dfi[8], sk1 = dfi[11], sk2 = dfi[14], sk3 = dfi[15], sk4 = dfi[17];

        float lg = P[sp.off_bp2];
        for (int j = 0; j < pol_hid; ++j) {
            device const float* wps = P + sp.off_wpskip + j * kPolSkip;
            float u = P[sp.off_bp1 + j] + psi[j] + s_pmfin[j]
                    + wps[0]*sk0 + wps[1]*sk1 + wps[2]*sk2 + wps[3]*sk3 + wps[4]*sk4;
            if (qi >= 0) u += s_pq[qi][j];
            if (ec == 1) u += s_pe[e0][j];
            else if (ec == 2) u += 0.5f * (s_pe[e0][j] + s_pe[e1][j]);
            if (dc == 1) u += s_pdc[d0][j];
            else if (dc == 2) u += 0.5f * (s_pdc[d0][j] + s_pdc[d1][j]);
            const float z = s_sc[j] * u;
            const float a = z * m_sig(z);
            s_pu[i][j] = u;
            lg += P[sp.off_wp2 + j] * a;
        }
        float z_leg = P[sp.off_cleg + 0] * s_phi[0] + P[sp.off_cleg + 1] * s_phi[1] + P[sp.off_cleg + 2] * s_phi[2];
        device const float* w_leg = P + sp.off_wleg;
        for (int d = 0; d < D; ++d) z_leg += w_leg[d] * Si[d];
        s_zleg[i] = z_leg;
        s_lg[i]   = lg - m_sp(P[sp.off_aleg]) * m_sp(-z_leg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (i == 0) {
            float plg = P[sp.off_bpass];
            device const float* mg = M_glb + b * D;
            device const float* w_pass = P + sp.off_wpass;
            for (int d = 0; d < D; ++d) plg += w_pass[d] * mg[d];
            s_lg[64] = plg;

            float mx = s_lg[0]; for (int j = 1; j < 65; ++j) mx = max(mx, s_lg[j]);
            float sm = 0.0f, ex[65];
            for (int j = 0; j < 65; ++j) { ex[j] = exp(s_lg[j] - mx); sm += ex[j]; }
            const float lse = mx + log(sm), inv_sm = 1.0f / sm;
            device const float* tpi = target_pi + b * 65;
            device const float* lm  = legal_m + b * 65;
            const float pw = has_pw ? pol_w[b] : 1.0f;
            const float invB = 1.0f / float(B);
            float kl = 0.0f;
            for (int j = 0; j < 65; ++j) {
                const float prob = ex[j] * inv_sm, pi = tpi[j];
                if (pi > 1e-12f) kl += pi * (log(pi) - (s_lg[j] - lse));
                s_glg[j] = invB * pw * (prob - pi);
            }
            const float alpha_leg = m_sp(P[sp.off_aleg]);
            const float dalpha_da = m_sig(P[sp.off_aleg]);
            float bce_z = 0.0f, ga_leg_b = 0.0f, sum_gz = 0.0f;
            for (int j = 0; j < 64; ++j) {
                const float z = s_zleg[j];
                const float spz = (z > 0.0f) ? (z + m_sp(-z)) : m_sp(z);
                bce_z += spz - lm[j] * z;
                const float gz_bce = invB * (lam_leg / 64.0f) * (m_sig(z) - lm[j]);
                const float gz = gz_bce + s_glg[j] * alpha_leg * m_sig(-z);
                s_gzleg[j] = gz;
                sum_gz += gz;
                ga_leg_b += -s_glg[j] * dalpha_da * m_sp(-z);
            }
            const float bce_tot = bce_z / 64.0f;
            s_loss[0] += invB * (pw * kl + lam_leg * bce_tot);
            s_loss[1] += invB * pw * kl;
            s_loss[2] += invB * bce_tot;
            s_aaleg   += ga_leg_b;
            for (int ph = 0; ph < kQuadDim; ++ph) s_acleg[ph] += sum_gz * s_phi[ph];
            s_abpass  += s_glg[64];
            for (int d = 0; d < D; ++d) {
                s_awpass[d] += s_glg[64] * mg[d];
                g_M_glb_add[b * D + d] += s_glg[64] * w_pass[d];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float glg_i = s_glg[i];
        device float* gu_dst = d_pol_gu_out + ulong(b * 64 + i) * pol_hid;
        for (int j = 0; j < pol_hid; ++j) {
            const float z = s_sc[j] * s_pu[i][j];
            const float s = m_sig(z);
            const float gz = glg_i * P[sp.off_wp2 + j] * (s * (1.0f + z * (1.0f - s)));
            const float gu = gz * s_sc[j];
            s_gu[i][j] = gu;
            gu_dst[j]  = gu;
        }
        device float* gSi = g_S_add + (ulong(b) * 64 + i) * D;
        const float gzleg_i = s_gzleg[i];
        for (int d = 0; d < D; ++d) gSi[d] = gzleg_i * w_leg[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (i < pol_hid) {
            float gq[4] = {0, 0, 0, 0}, ge[4] = {0, 0, 0, 0}, gdc[3] = {0, 0, 0};
            float aw2 = 0.0f, ab1 = 0.0f, agfg = 0.0f;
            float ask0 = 0.0f, ask1 = 0.0f, ask2 = 0.0f, ask3 = 0.0f, ask4 = 0.0f;
            const float th = m_tanh(s_fg[i]), dth = 1.0f - th * th;
            for (int sq = 0; sq < 64; ++sq) {
                const float gu = s_gu[sq][i];
                const int qk = int(geo.sq_q_idx[sq]);
                if (qk >= 0) gq[qk] += gu;
                const int ek = int(geo.sq_e_cnt[sq]);
                if (ek == 1) ge[int(geo.sq_e_idx[sq][0]) - 8] += gu;
                else if (ek == 2) {
                    ge[int(geo.sq_e_idx[sq][0]) - 8] += 0.5f * gu;
                    ge[int(geo.sq_e_idx[sq][1]) - 8] += 0.5f * gu;
                }
                const int dk = int(geo.sq_dc_cnt[sq]);
                if (dk == 1) gdc[int(geo.sq_dc_idx[sq][0]) - 12] += gu;
                else if (dk == 2) {
                    gdc[int(geo.sq_dc_idx[sq][0]) - 12] += 0.5f * gu;
                    gdc[int(geo.sq_dc_idx[sq][1]) - 12] += 0.5f * gu;
                }

                device const float* dfsq = ded_feat + ulong(b * 64 + sq) * kHopfFeats;
                const float pu_sq = s_pu[sq][i];
                const float z_sq  = s_sc[i] * pu_sq;
                const float s_sq  = m_sig(z_sq);
                const float gz_sq = s_glg[sq] * P[sp.off_wp2 + i] * (s_sq * (1.0f + z_sq * (1.0f - s_sq)));
                aw2  += s_glg[sq] * (z_sq * s_sq);
                ab1  += gu;
                ask0 += gu * dfsq[8];  ask1 += gu * dfsq[11]; ask2 += gu * dfsq[14];
                ask3 += gu * dfsq[15]; ask4 += gu * dfsq[17];
                agfg += gz_sq * pu_sq * dth;
            }
            for (int q = 0; q < 4; ++q) s_gu_q[q][i] = gq[q];
            for (int e = 0; e < 4; ++e) s_gu_e[e][i] = ge[e];
            for (int c = 0; c < 3; ++c) s_gu_dc[c][i] = gdc[c];
            s_ab1_b[i] = ab1;
            s_awp2[i] += aw2; s_abp1[i] += ab1;
            s_awskip[i * kPolSkip + 0] += ask0; s_awskip[i * kPolSkip + 1] += ask1;
            s_awskip[i * kPolSkip + 2] += ask2; s_awskip[i * kPolSkip + 3] += ask3;
            s_awskip[i * kPolSkip + 4] += ask4;
            for (int ph = 0; ph < kPhaseDim; ++ph) s_awpfg[i * kPhaseDim + ph] += agfg * s_phi[ph];
            if (pol_ctx_mode != 0) {
                float ga0 = 0.0f, ga1 = 0.0f, ga2 = 0.0f, ga3 = 0.0f;
                for (int q = 0; q < 4; ++q) { ga0 += gq[q] * s_pqi_d[q][i]; ga1 += gq[q] * s_pqo_d[q][i]; }
                for (int e = 0; e < 4; ++e) ga2 += ge[e] * s_pe_d[e][i];
                for (int c = 0; c < 3; ++c) ga3 += gdc[c] * s_pdc_d[c][i];
                if (pol_ctx_mode == 1) {
                    const float a = s_alpha[0][i];
                    s_ag_dual[0][i] += (ga0 + ga1 + ga2 + ga3) * a * (1.0f - a);
                } else {
                    s_ag_dual[0][i] += ga0 * s_alpha[0][i] * (1.0f - s_alpha[0][i]);
                    s_ag_dual[1][i] += ga1 * s_alpha[1][i] * (1.0f - s_alpha[1][i]);
                    s_ag_dual[2][i] += ga2 * s_alpha[2][i] * (1.0f - s_alpha[2][i]);
                    s_ag_dual[3][i] += ga3 * s_alpha[3][i] * (1.0f - s_alpha[3][i]);
                }
                if (has_uval) {
                    for (int r = 0; r < R_v; ++r) s_awpmfin[i * kMaxRv + r] += ab1 * s_uval[r];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_uval && i < R_v) {
            float guv = 0.0f;
            for (int j = 0; j < pol_hid; ++j) guv += s_ab1_b[j] * P[sp.off_wpmfin + j * R_v + i];
            g_u_val_out[b * R_v + i] = guv;
        }
        for (int idx = i; idx < kNumRegs * D; idx += 64) {
            const int reg = idx / D, d = idx % D;
            float acc_r = 0.0f, acc_f = 0.0f;
            if (reg < 4) {
                for (int j = 0; j < pol_hid; ++j) {
                    const float g = s_gu_q[reg][j] * W_qin[j * D + d];
                    const float a = s_alpha[0][j];
                    acc_r += (1.0f - a) * g; acc_f += a * g;
                }
            } else if (reg < 8) {
                for (int j = 0; j < pol_hid; ++j) {
                    const float g = s_gu_q[reg - 4][j] * W_qout[j * D + d];
                    const float a = s_alpha[1][j];
                    acc_r += (1.0f - a) * g; acc_f += a * g;
                }
            } else if (reg < 12) {
                for (int j = 0; j < pol_hid; ++j) {
                    const float g = s_gu_e[reg - 8][j] * W_e[j * D + d];
                    const float a = s_alpha[2][j];
                    acc_r += (1.0f - a) * g; acc_f += a * g;
                }
            } else {
                for (int j = 0; j < pol_hid; ++j) {
                    const float g = s_gu_dc[reg - 12][j] * W_dc[j * D + d];
                    const float a = s_alpha[3][j];
                    acc_r += (1.0f - a) * g; acc_f += a * g;
                }
            }
            g_M_raw_add[ulong(b) * kNumRegs * D + idx] += acc_r;
            if (pol_ctx_mode != 0) g_M_fin_add[ulong(b) * kNumRegs * D + idx] += acc_f;
        }
        for (int idx = i; idx < pol_hid * D; idx += 64) {
            const int j = idx / D, d = idx % D;
            const float a0 = s_alpha[0][j], a1 = s_alpha[1][j], a2 = s_alpha[2][j], a3 = s_alpha[3][j];
            float aqi = 0.0f, aqo = 0.0f, ae = 0.0f, adc = 0.0f;
            for (int q = 0; q < 4; ++q) {
                const float m0 = (pol_ctx_mode == 0) ? mrb[q*D + d] : ((1.0f - a0)*mrb[q*D + d] + a0*mfb[q*D + d]);
                const float m1 = (pol_ctx_mode == 0) ? mrb[(4+q)*D + d] : ((1.0f - a1)*mrb[(4+q)*D + d] + a1*mfb[(4+q)*D + d]);
                aqi += s_gu_q[q][j] * m0;
                aqo += s_gu_q[q][j] * m1;
            }
            for (int e = 0; e < 4; ++e) {
                const float m2 = (pol_ctx_mode == 0) ? mrb[(8+e)*D + d] : ((1.0f - a2)*mrb[(8+e)*D + d] + a2*mfb[(8+e)*D + d]);
                ae += s_gu_e[e][j] * m2;
            }
            for (int c = 0; c < 3; ++c) {
                const float m3 = (pol_ctx_mode == 0) ? mrb[(12+c)*D + d] : ((1.0f - a3)*mrb[(12+c)*D + d] + a3*mfb[(12+c)*D + d]);
                adc += s_gu_dc[c][j] * m3;
            }
            if (aqi != 0.0f) dev_atomic_add(&g_Wqin[idx],  aqi);
            if (aqo != 0.0f) dev_atomic_add(&g_Wqout[idx], aqo);
            if (ae  != 0.0f) dev_atomic_add(&g_We[idx],    ae);
            if (adc != 0.0f) dev_atomic_add(&g_Wdc[idx],   adc);
        }
        for (int d = i; d < D; d += 64) {
            float awl = 0.0f;
            for (int sq = 0; sq < 64; ++sq) awl += s_gzleg[sq] * S[(ulong(b) * 64 + sq) * D + d];
            s_awleg[d] += awl;
        }
        if (i == 0) {
            float ab2 = 0.0f;
            for (int sq = 0; sq < 64; ++sq) ab2 += s_glg[sq];
            s_abp2 += ab2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int d = i; d < D; d += 64) {
        if (s_awleg[d]  != 0.0f) dev_atomic_add(&G[sp.off_wleg + d],  s_awleg[d]);
        if (s_awpass[d] != 0.0f) dev_atomic_add(&G[sp.off_wpass + d], s_awpass[d]);
    }
    if (i < pol_hid) {
        dev_atomic_add(&G[sp.off_wp2 + i], s_awp2[i]);
        dev_atomic_add(&G[sp.off_bp1 + i], s_abp1[i]);
        for (int k = 0; k < kPolSkip; ++k)  dev_atomic_add(&G[sp.off_wpskip + i * kPolSkip + k], s_awskip[i * kPolSkip + k]);
        for (int ph = 0; ph < kPhaseDim; ++ph) dev_atomic_add(&gW_pfg[i * kPhaseDim + ph], s_awpfg[i * kPhaseDim + ph]);
        if (pol_ctx_mode == 1) {
            dev_atomic_add(&G[sp.off_greg + i], s_ag_dual[0][i]);
            for (int r = 0; r < R_v; ++r) dev_atomic_add(&G[sp.off_wpmfin + i * R_v + r], s_awpmfin[i * kMaxRv + r]);
        } else if (pol_ctx_mode == 2 || pol_ctx_mode == 3) {
            for (int t = 0; t < 4; ++t) dev_atomic_add(&G[sp.off_greg + t * pol_hid + i], s_ag_dual[t][i]);
            if (pol_ctx_mode == 3) {
                for (int r = 0; r < R_v; ++r) dev_atomic_add(&G[sp.off_wpmfin + i * R_v + r], s_awpmfin[i * kMaxRv + r]);
            }
        }
    }
    if (i == 0) {
        dev_atomic_add(&loss_accum[0], s_loss[0]);
        dev_atomic_add(&loss_accum[1], s_loss[1]);
        dev_atomic_add(&loss_accum[2], s_loss[2]);
        dev_atomic_add(&G[sp.off_aleg],  s_aaleg);
        dev_atomic_add(&G[sp.off_bpass], s_abpass);
        dev_atomic_add(&G[sp.off_bp2],   s_abp2);
        for (int ph = 0; ph < kQuadDim; ++ph) dev_atomic_add(&G[sp.off_cleg + ph], s_acleg[ph]);
    }
}
