// =============================================================================
// Mars v4 — Apple Silicon Metal GPU Shaders (MSL 3.0/3.1; macOS 13+ required)
//   - 6 fused neural forward kernels (simdgroup_matrix 8x8 FP16/FP32 hardware MMA)
//   - 7 GPU-resident unified-memory MCTS kernels
//   - Zero-branch specialization via Metal function constants (H1/H2/H3/H4 specs)
//   - Neural states/weights are stored in FP16 between kernels with FP32
//     accumulators; this is a bounded-tolerance path, not bit-exact FP32.
//   - MCTS synchronization protocol (MSL atomics are relaxed-only):
//       * Node payloads are written, then fenced with
//         simdgroup_barrier(mem_flags::mem_device), then published via relaxed
//         atomic stores of t_child / t_node_state=2. Readers perform a relaxed
//         load followed by simdgroup_barrier(mem_flags::mem_device) before
//         touching node payload fields or edge priors.
//       * Cache-hit expansion is never performed inside select; select enqueues
//         immutable cache hits into ce_* queues and k_mcts_cache_expand_mtl
//         mutates node payloads in a later, barrier-separated dispatch. Thus
//         no simdgroup concurrently mutates plain t_node/t_edges payloads that
//         another simdgroup can read.
//       * Evaluation cache uses cache_lock states 0=empty, 1=writing,
//         2=ready-published; writers fence before publishing 2 and readers fence
//         between loading the lock and reading the immutable payload.
//       * Host inserts memoryBarrierWithScope(MTLBarrierScopeBuffers) between
//         the prep/select/forward/expand/cache-expand dispatches in one encoder.
// =============================================================================
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant int kSpecId   [[function_constant(0)]];
constant int kDhidFC   [[function_constant(1)]];

// Architecture constants (exact match to src/marsv4.cu "LOMG" v11)
constant float kUMaxS2    = 1.25f;
constant float kLog2E     = 1.44269504088896341f;
constant int   kOrbits    = 10;
constant int   kHopfFeats = 18;
constant int   kPhaseDim  = 13;
constant int   kPolSkip   = 5;
constant int   kNumRegs   = 15;
constant int   kVcNodes   = 17;
constant int   kVcChans   = 7;
constant int   kVcCorSlots = 6;
constant int   kNumSlots  = 17;
constant int   kH         = 24;
constant int   kD         = 72;
constant int   kRax       = 16;
constant int   kMacroOrbs = 44;
constant int   kRaxM      = 12;
constant int   kDhidMPad  = 32;
constant int   kRpbPad    = 32;
constant int   kMnormGrp  = 4;
constant int   kMnormDim  = 16;
constant int   kMaxMoves  = 36;
constant int   kMaxNodes  = 4194304;
constant int   kMaxDepth  = 80;
constant int   kMaxBatch  = 256;
constant int   kCacheSize = (1 << 21);
constant int   kCacheMask = kCacheSize - 1;

// Packed geometry tables (~4.6 KB constant buffer)
struct GeoTables {
    uchar  sq_orbit[64];
    uchar  reg_len[15];
    uchar  reg_sq[15][16];
    uchar  reg_slot[15][16];
    char   sq_q_idx[64];
    uchar  sq_e_cnt[64];
    uchar  sq_e_idx[64][2];
    uchar  sq_dc_cnt[64];
    uchar  sq_dc_idx[64][2];
    uchar  vc_idx[64][7][2];
    float  vc_wt[64][7][2];
    uchar  reg_type[15];
    uchar  macro_orb[15][15];
};

// Offsets into the unified FP32 (`wf`) and FP16 (`wh`) pre-folded weight buffers
struct WeightOffsets {
    int spec_id;
    int K1, K2, Km;
    int d_hid, d_hid_m, pol_ctx_mode, val_mode, R_v, R_m, pol_hid, R_pb, val_feat;
    float alpha_leg;
    float mar_blend;
    float mar_scale;

    // FP32 offsets (in elements of float)
    int f_tile_orb;
    int f_hopf;
    int f_mqk_log2[2];
    int f_vmat[2];
    int f_wg_log2[2];
    int f_com_a[2];
    int f_gam_a[2];
    int f_com_m[2];
    int f_gam_m[2];
    int f_bup[2];
    int f_bdn[2];
    int f_bout[2];
    int f_rmat_vc;
    int f_rmat;
    int f_wvc;
    int f_com_vc;
    int f_gam_vc;
    int f_m_type;
    int f_m_mqk_log2;
    int f_m_vmat;
    int f_m_emacro_log2;
    int f_m_com_a;
    int f_m_gam_a;
    int f_m_com_m;
    int f_m_gam_m;
    int f_m_pphi;
    int f_m_bup;
    int f_m_bdn;
    int f_m_bout;
    int f_vthin;
    int f_vmar;
    int f_wvp;
    int f_wvphi;
    int f_bv2;
    int f_wmp;
    int f_wmphi;
    int f_bm2;
    int f_wvfg;
    int f_wvfb;
    int f_wv2r;
    int f_wm2r;
    int f_cp_qin;
    int f_cp_qout;
    int f_cp_e;
    int f_cp_dc;
    int f_alpha_reg;
    int f_wpmfin;
    int f_wpskip;
    int f_bp1;
    int f_wpfg;
    int f_wp2;
    int f_bp2;
    int f_wpass;
    int f_bpass;
    int f_wleg;
    int f_cleg;

    // FP16 offsets (in elements of half)
    int h_efull_log2[2];   // [24][16][64][4] coalesced half4 tiles!
    int h_pin_s0[2];       // [16][72]
    int h_pin_mid[2];      // [16][72]
    int h_wup[2];          // [d_hid][16]
    int h_wdn[2];          // [16][d_hid]
    int h_qout[2];         // [72][16]
    int h_m_pin_mid;       // [16][72]
    int h_m_pin_s0;        // [16][72]
    int h_m_wup;           // [32][16]
    int h_m_wdn;           // [16][32]
    int h_m_qout;          // [72][16]
    int h_wp_self;         // [pol_hid_pad][72]
    int h_bpol;            // [32][72]
};

struct StageParam {
    int stage;
};

struct MctsRootSnap {
    int   top1_n, top2_n, root_n, total_sims;
    float top1_q, top2_q;
};

struct MctsEdge {
    float prior;
    atomic<float> w;
    atomic<int>   n;
    atomic<int>   vl;
};

struct MctsEvalCacheEntry {
    ulong my, opp;
    float val;
    float logits[65];
};

struct MctsCtrl {
    int          root_id;
    atomic<int>  node_cnt;
    atomic<int>  total_sims;
    atomic<int>  cache_hits;
    atomic<int>  batch_n;
    int          batch_cnt;
    int          batch_sum;
    atomic<int>  done_flag;
    atomic<int>  sel_tries;
    int          max_sims;
    int          best_move;
    float        root_q;
    int          pv_len;
    int          pv_moves[8];
    MctsRootSnap snap;
    atomic<int>  ce_n;      // queued cache-hit expansions for cache_expand dispatch
};

struct MctsSelectParams {
    int   B_target;
    float c_puct;
    float vl_weight;
    float fpu_red;
    float inv_pol_temp;
};

struct MctsResetParams {
    ulong my;
    ulong opp;
    int   max_sims;
    int   reuse_if_match;
};

// =============================================================================
// Device Math & Bitboard Helpers
// =============================================================================
inline float mtl_silu(float x) {
    return x / (1.0f + exp2(-x * kLog2E));
}

inline float mtl_sp(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp2(x * kLog2E));
}

inline void d_s2_llg(
    float s0, float s1, float s2,
    float b0, float b1, float b2,
    float c_om, float gam,
    thread float& o0, thread float& o1, thread float& o2)
{
    const float kInvU2 = 1.0f / (kUMaxS2 * kUMaxS2);
    const float bsq = b0 * b0 + b1 * b1 + b2 * b2;
    const float alpha = c_om * rsqrt(1.0f + c_om * c_om * bsq * kInvU2);
    const float rx = alpha * b0, ry = alpha * b1, rz = alpha * b2;
    const float td = 2.0f / (1.0f + rx * rx + ry * ry + rz * rz);
    const float ax = ry * s2 - rz * s1, ay = rz * s0 - rx * s2, az = rx * s1 - ry * s0;
    const float cx = ry * az - rz * ay, cy = rz * ax - rx * az, cz = rx * ay - ry * ax;
    const float sr0 = s0 + td * (ax + cx);
    const float sr1 = s1 + td * (ay + cy);
    const float sr2 = s2 + td * (az + cz);

    const float sig = 0.5f * gam * rsqrt(1.0f + bsq);
    const float px = sig * b0, py = sig * b1, pz = sig * b2;
    const float p2 = px * px + py * py + pz * pz;
    const float p0 = 1.0f + 0.25f * p2;
    const float ps = px * sr0 + py * sr1 + pz * sr2;
    const float p02 = p0 * p0;
    const float c1 = p02 - p2;
    const float c2 = 2.0f * (ps + p0);
    const float inv_den = 1.0f / ((p02 + p2) + 2.0f * p0 * ps);
    o0 = (c1 * sr0 + c2 * px) * inv_den;
    o1 = (c1 * sr1 + c2 * py) * inv_den;
    o2 = (c1 * sr2 + c2 * pz) * inv_den;
}

inline ulong d_sh_bb(ulong x, int d) {
    const ulong kNA = 0xFEFEFEFEFEFEFEFEUL, kNH = 0x7F7F7F7F7F7F7F7FUL;
    switch (d) {
        case 0: return (x & kNH) << 1;
        case 1: return (x & kNA) >> 1;
        case 2: return x << 8;
        case 3: return x >> 8;
        case 4: return (x & kNH) << 9;
        case 5: return (x & kNA) << 7;
        case 6: return (x & kNH) >> 7;
        default: return (x & kNA) >> 9;
    }
}

inline ulong d_legal_bb(ulong my, ulong opp) {
    const ulong kNA = 0xFEFEFEFEFEFEFEFEUL, kNH = 0x7F7F7F7F7F7F7F7FUL;
    const ulong dm[8] = {kNA, kNH, ~0UL, ~0UL, kNA, kNH, kNA, kNH};
    const ulong em = ~(my | opp);
    ulong lg = 0UL;
    for (int d = 0; d < 8; ++d) {
        ulong mo = opp & dm[d], f = mo & d_sh_bb(my, d);
        for (int s = 0; s < 5; ++s) f |= mo & d_sh_bb(f, d);
        lg |= em & d_sh_bb(f, d);
    }
    return lg;
}

inline ulong d_flips_and_rays(ulong my, ulong opp, int sq, thread int& rays_out) {
    const ulong kNA = 0xFEFEFEFEFEFEFEFEUL, kNH = 0x7F7F7F7F7F7F7F7FUL;
    const ulong dm[8] = {kNA, kNH, ~0UL, ~0UL, kNA, kNH, kNA, kNH};
    const ulong p = 1UL << sq;
    ulong fl = 0UL;
    int rays = 0;
    for (int d = 0; d < 8; ++d) {
        ulong mo = opp & dm[d], f = mo & d_sh_bb(p, d);
        for (int s = 0; s < 5; ++s) f |= mo & d_sh_bb(f, d);
        if (d_sh_bb(f, d) & my) { fl |= f; ++rays; }
    }
    rays_out = rays;
    return fl;
}

inline ulong d_flips_only(ulong my, ulong opp, int sq) {
    int dummy;
    return d_flips_and_rays(my, opp, sq, dummy);
}

inline ulong d_neighbors8(ulong x) {
    const ulong kNA = 0xFEFEFEFEFEFEFEFEUL, kNH = 0x7F7F7F7F7F7F7F7FUL;
    const ulong lr = ((x & kNH) << 1) | ((x & kNA) >> 1);
    const ulong xlr = x | lr;
    return lr | (xlr << 8) | (xlr >> 8);
}

inline ulong d_edge_wedge(ulong leg, ulong other) {
    const ulong kHE = 0x7E0000000000007EUL, kVE = 0x0081818181818100UL;
    return leg & ((((other << 1) & (other >> 1)) & kHE) | (((other << 8) & (other >> 8)) & kVE));
}

inline int d_cor_edge_chain(ulong bb) {
    const int kC[4]  = {0, 7, 56, 63};
    const int kD1[4] = {1, -1, 1, -1};
    const int kD2[4] = {8, 8, -8, -8};
    int cnt = 0;
    for (int c = 0; c < 4; ++c) if ((bb >> kC[c]) & 1UL) {
        for (int k = 1; k <= 6; ++k) { if ((bb >> (kC[c] + k * kD1[c])) & 1UL) ++cnt; else break; }
        for (int k = 1; k <= 6; ++k) { if ((bb >> (kC[c] + k * kD2[c])) & 1UL) ++cnt; else break; }
    }
    return cnt;
}

inline ulong d_stab2d_bb(ulong mine) {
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

inline void d_gauge_links(ulong my_bb, ulong opp_bb, int sq,
                          thread ulong& lo, thread ulong& lm, thread ulong& lb) {
    const char kDR[8] = {-1, -1, -1,  0, 0,  1, 1, 1};
    const char kDC[8] = {-1,  0,  1, -1, 1, -1, 0, 1};
    const int r0 = sq >> 3, c0 = sq & 7;
    lo = 0UL; lm = 0UL; lb = 0UL;
    for (int d = 0; d < 8; ++d) {
        const int dr = int(kDR[d]), dc = int(kDC[d]);
        int r = r0 + dr, c = c0 + dc;
        if ((r | c) & ~7) continue;
        const ulong b1 = 1UL << ((r << 3) | c);
        bool sm = (my_bb & b1) != 0UL, so = (opp_bb & b1) != 0UL;
        if (!(sm | so)) continue;
        for (;;) {
            r += dr; c += dc;
            if ((r | c) & ~7) break;
            const ulong bj = 1UL << ((r << 3) | c);
            if (sm && so) lb |= bj; else if (so) lo |= bj; else lm |= bj;
            const bool jm = (my_bb & bj) != 0UL, jo = (opp_bb & bj) != 0UL;
            if (!(jm | jo)) break;
            sm |= jm; so |= jo;
        }
    }
}

// MSL only exposes memory_order_relaxed. Callers order payload publication and
// consumption with simdgroup/threadgroup barriers flagged mem_device.
inline int mtl_cas_int(device atomic<int>* addr, int cmp, int val) {
    int expected = cmp;
    while (!atomic_compare_exchange_weak_explicit(addr, &expected, val,
                                                  memory_order_relaxed, memory_order_relaxed)) {
        if (expected != cmp) return expected;
    }
    return cmp;
}

inline uint mtl_cas_uint(device atomic<uint>* addr, uint cmp, uint val) {
    uint expected = cmp;
    while (!atomic_compare_exchange_weak_explicit(addr, &expected, val,
                                                  memory_order_relaxed, memory_order_relaxed)) {
        if (expected != cmp) return expected;
    }
    return cmp;
}

inline ulong simd_bcast_u64(ulong v, ushort lane_src) {
    uint lo = simd_shuffle(uint(v & 0xFFFFFFFFUL), lane_src);
    uint hi = simd_shuffle(uint(v >> 32), lane_src);
    return (ulong(hi) << 32) | ulong(lo);
}

inline void d_load_hm_to_tg_72(device const half4* S_hm_b, threadgroup half* s_S, uint tid) {
    for (uint idx = tid; idx < kH * 64; idx += 128) {
        const half4 u = S_hm_b[idx];
        const uint h = idx >> 6, sq = idx & 63;
        threadgroup half* dst = s_S + sq * kD + h * 3;
        dst[0] = u.x; dst[1] = u.y; dst[2] = u.z;
    }
}

// =============================================================================
// Kernel 1: Layer-0 SWAR + Packed 2-Bit Gauge Codes + Head-Major FP16 S0!
// Launch: grid = B, tg = 128 (~10.3 KB threadgroup memory)
// =============================================================================
kernel void k_mars_l0_embed_mtl(
    device const ulong*         bb_my       [[buffer(0)]],
    device const ulong*         bb_opp      [[buffer(1)]],
    device const MctsCtrl*      ctrl        [[buffer(2)]],
    constant GeoTables&         geo         [[buffer(3)]],
    constant WeightOffsets&     wo          [[buffer(4)]],
    device const float*         wf          [[buffer(5)]],
    device float*               ded_feat    [[buffer(6)]],
    device float*               phase_phi   [[buffer(7)]],
    device uint*                gcode_out   [[buffer(8)]],
    device ulong*               leg_my_out  [[buffer(9)]],
    device ulong*               leg_opp_out [[buffer(10)]],
    device half4*               S0_out      [[buffer(11)]],
    device half4*               Scur_out    [[buffer(12)]],
    uint b   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const int bn = atomic_load_explicit(&ctrl->batch_n, memory_order_relaxed);
    if (int(b) >= bn) return;

    const ulong my_bb = bb_my[b], opp_bb = bb_opp[b], em_bb = ~(my_bb | opp_bb);
    device const float* tile_orb = wf + wo.f_tile_orb;
    device const float* hopf_w   = wf + wo.f_hopf;

    threadgroup ulong s_leg_m, s_leg_o, s_st_m, s_st_o, s_wdg_m, s_wdg_o;
    threadgroup uchar s_csz[64], s_raw[64];
    threadgroup int   s_cur_st, s_cur_fr_m, s_cur_pm_diff;
    threadgroup float s_hopf[kHopfFeats * kD];   // 5.18 KB
    threadgroup float s_df[64][kHopfFeats + 1];  // 4.86 KB

    device const float4* hw4 = reinterpret_cast<device const float4*>(hopf_w);
    threadgroup float4* shw4 = reinterpret_cast<threadgroup float4*>(s_hopf);
    for (uint idx = tid; idx < (kHopfFeats * kD) / 4; idx += 128) shw4[idx] = hw4[idx];

    if (tid < 64) {
        s_csz[tid] = 0;
        const ulong bit = 1UL << tid;
        s_raw[tid] = (my_bb & bit) ? 1u : ((opp_bb & bit) ? 2u : 0u);
        if (tid == 0) {
            const ulong lm0 = d_legal_bb(my_bb, opp_bb);
            s_leg_m = lm0;
            leg_my_out[b] = lm0;
            const int emp = int(popcount(em_bb));
            const float u = clamp(float(emp) / 60.0f, 0.0f, 1.0f);
            device float* ph = phase_phi + b * kPhaseDim;
            ph[0] = 1.0f; ph[1] = u; ph[2] = u * u;
            ph[3] = (emp & 1) ? 1.0f : -1.0f;
        } else if (tid == 1) {
            const ulong lo0 = d_legal_bb(opp_bb, my_bb);
            s_leg_o = lo0;
            leg_opp_out[b] = lo0;
        } else if (tid == 2) {
            ulong stm = d_stab2d_bb(my_bb);
            s_st_m = stm; s_cur_st = int(popcount(stm));
        } else if (tid == 3) {
            s_st_o = d_stab2d_bb(opp_bb);
        } else if (tid == 5) {
            s_cur_fr_m    = int(popcount(my_bb & d_neighbors8(em_bb)));
            s_cur_pm_diff = int(popcount(em_bb & d_neighbors8(opp_bb))) - int(popcount(em_bb & d_neighbors8(my_bb)));
        } else if (tid == 6) {
            phase_phi[b * kPhaseDim + 6] = clamp(float(d_cor_edge_chain(my_bb) - d_cor_edge_chain(opp_bb)) * (1.0f / 16.0f), -1.0f, 1.0f);
        }
    } else {
        const int sq = int(tid) - 64;
        ulong lo, lm, lb;
        d_gauge_links(my_bb, opp_bb, sq, lo, lm, lb);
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
            gcode_out[(size_t(b) * 4 + ln) * 64 + sq] = gc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 4) {
        const ulong kNA = 0xFEFEFEFEFEFEFEFEUL, kNH = 0x7F7F7F7F7F7F7F7FUL;
        int odd_r = 0, even_r = 0, my_only = 0, opp_only = 0, shr = 0, my_odd = 0, opp_odd = 0;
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
            const bool hm = (comp & s_leg_m) != 0UL, ho = (comp & s_leg_o) != 0UL;
            if (is_odd) ++odd_r; else ++even_r;
            if (hm && !ho) { ++my_only; if (is_odd) ++my_odd; }
            else if (ho && !hm) { ++opp_only; if (is_odd) ++opp_odd; }
            else if (hm && ho) { ++shr; }
            rem ^= comp;
            ulong c = comp;
            while (c) { const int sq = int(ctz(c)); c &= c - 1UL; s_csz[sq] = sz; }
        }
        device float* ph = phase_phi + b * kPhaseDim;
        ph[4]  = min(float(odd_r), 8.0f) * 0.125f;
        ph[7]  = min(float(even_r), 8.0f) * 0.125f;
        ph[8]  = clamp(float(my_only - opp_only) * (1.0f / 6.0f), -1.0f, 1.0f);
        ph[9]  = min(float(shr), 6.0f) * (1.0f / 6.0f);
        ph[10] = clamp(float(my_odd - opp_odd) * 0.25f, -1.0f, 1.0f);
    } else if (tid == 0) {
        device float* ph = phase_phi + b * kPhaseDim;
        ph[5]  = clamp(float(int(popcount(s_leg_m & ~s_leg_o)) - int(popcount(s_leg_o & ~s_leg_m))) * (1.0f / 12.0f), -1.0f, 1.0f);
        ph[11] = ((s_leg_m & 0x8100000000000081UL) != 0UL) ? 1.0f : 0.0f;
        ph[12] = ((s_leg_o & 0x8100000000000081UL) != 0UL) ? 1.0f : 0.0f;
        s_wdg_m = d_edge_wedge(s_leg_m, opp_bb);
        s_wdg_o = d_edge_wedge(s_leg_o, my_bb);
    } else if (tid >= 64) {
        const int sq = int(tid) - 64;
        const ulong bit = 1UL << sq;
        const int leg_my = (s_leg_m & bit) ? 1 : 0, leg_opp = (s_leg_o & bit) ? 1 : 0;
        int rm = 0, fm = 0, ro = 0, fo = 0;
        float cf0 = 0, cf1 = 0, cf2 = 0, cf3 = 0, cf4 = 0, cf5 = 0, cf6 = 0;
        if (leg_my) {
            const ulong fl = d_flips_and_rays(my_bb, opp_bb, sq, rm);
            fm = int(popcount(fl));
            const ulong n_my = my_bb | bit | fl, n_opp = opp_bb & ~fl, n_emp = ~(n_my | n_opp);
            const ulong oleg = d_legal_bb(n_opp, n_my);
            const int om = int(popcount(oleg));
            cf0 = min(float(om), 16.0f) * (1.0f / 16.0f);
            cf1 = (om == 0) ? 1.0f : 0.0f;
            cf2 = ((oleg & 0x8100000000000081UL) != 0UL) ? 1.0f : 0.0f;
            int mxo = 0; ulong m = oleg;
            while (m) { int osq = int(ctz(m)); m &= m - 1UL; mxo = max(mxo, int(popcount(d_flips_only(n_opp, n_my, osq)))); }
            cf3 = min(float(mxo), 18.0f) * (1.0f / 18.0f);
            cf4 = min(float(max(0, int(popcount(d_stab2d_bb(n_my))) - s_cur_st)), 8.0f) * 0.125f;
            cf5 = clamp(float(int(popcount(n_my & d_neighbors8(n_emp))) - s_cur_fr_m) * 0.125f, -1.0f, 1.0f);
            cf6 = clamp(float((int(popcount(n_emp & d_neighbors8(n_opp))) - int(popcount(n_emp & d_neighbors8(n_my)))) - s_cur_pm_diff) * (1.0f / 12.0f), -1.0f, 1.0f);
        }
        if (leg_opp) fo = int(popcount(d_flips_and_rays(opp_bb, my_bb, sq, ro)));
        s_df[sq][0]  = float(leg_my); s_df[sq][1] = float(leg_opp);
        s_df[sq][2]  = min(float(fm), 18.0f) * (1.0f / 18.0f);
        s_df[sq][3]  = min(float(fo), 18.0f) * (1.0f / 18.0f);
        s_df[sq][4]  = min(float(rm), 4.0f) * 0.25f;
        s_df[sq][5]  = min(float(ro), 4.0f) * 0.25f;
        s_df[sq][9]  = cf0; s_df[sq][10] = cf1; s_df[sq][11] = cf2; s_df[sq][12] = cf3;
        s_df[sq][13] = cf4; s_df[sq][14] = cf5; s_df[sq][15] = cf6;
        s_df[sq][16] = float(leg_my && !leg_opp) - float(leg_opp && !leg_my);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64) {
        const ulong bit = 1UL << tid;
        const uchar raw = s_raw[tid];
        s_df[tid][6]  = (raw == 1u) ? float((s_st_m & bit) != 0UL) : ((raw == 2u) ? float((s_st_o & bit) != 0UL) : 0.0f);
        s_df[tid][7]  = (raw == 0u && (s_csz[tid] & 1u)) ? 1.0f : 0.0f;
        s_df[tid][8]  = (raw == 0u) ? (log(1.0f + float(s_csz[tid])) * (1.0f / 4.2f)) : 0.0f;
        s_df[tid][17] = float((s_wdg_m & bit) != 0UL) - float((s_wdg_o & bit) != 0UL);
        device float* df_dst = ded_feat + size_t(b * 64 + tid) * kHopfFeats;
        for (int k = 0; k < kHopfFeats; ++k) df_dst[k] = s_df[tid][k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sq = int(tid & 63);
    const int h0 = int(tid >> 6) * 12;
    float f[kHopfFeats];
    for (int k = 0; k < kHopfFeats; ++k) f[k] = s_df[sq][k];
    device const float* base = tile_orb + (int(s_raw[sq]) * kOrbits + int(geo.sq_orbit[sq])) * kD;
    device half4* s0_b = S0_out   + size_t(b) * kH * 64;
    device half4* sc_b = Scur_out + size_t(b) * kH * 64;
    for (int h = h0; h < h0 + 12; ++h) {
        const int d0 = h * 3;
        float e0 = base[d0], e1 = base[d0 + 1], e2 = base[d0 + 2];
        for (int k = 0; k < kHopfFeats; ++k) {
            const float fk = f[k];
            if (fk != 0.0f) {
                const int hidx = k * kD + d0;
                e0 += s_hopf[hidx] * fk; e1 += s_hopf[hidx + 1] * fk; e2 += s_hopf[hidx + 2] * fk;
            }
        }
        const float inv = rsqrt(e0 * e0 + e1 * e1 + e2 * e2 + 1e-8f);
        const half4 sp = half4(half(e0 * inv), half(e1 * inv), half(e2 * inv), half(0.0h));
        s0_b[h * 64 + sq] = sp;
        sc_b[h * 64 + sq] = sp;
    }
}

// =============================================================================
// Kernel 2: Dual-Stage AxS0 = S0 @ P_in_s0^T via simdgroup_matrix 8x8 MMA!
// Launch: grid = B, tg = 128 (~9.2 KB threadgroup memory)
// =============================================================================
kernel void k_mars_axs0_both_mtl(
    device const half4*     S0        [[buffer(0)]],
    device const MctsCtrl*  ctrl      [[buffer(1)]],
    constant WeightOffsets& wo        [[buffer(2)]],
    device const half*      wh        [[buffer(3)]],
    device float*           ax_s0_0   [[buffer(4)]],
    device float*           ax_s0_1   [[buffer(5)]],
    uint b   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint wid [[simdgroup_index_in_threadgroup]])
{
    const int bn = atomic_load_explicit(&ctrl->batch_n, memory_order_relaxed);
    if (int(b) >= bn) return;

    threadgroup half s_S[64 * kD];  // 9.2 KB
    d_load_hm_to_tg_72(S0 + size_t(b) * kH * 64, s_S, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const half* W0 = wh + wo.h_pin_s0[0];
    device const half* W1 = wh + wo.h_pin_s0[1];
    const uint sq0 = wid * 16;

    simdgroup_float8x8 c0[2][2], c1[2][2];
    for (int rt = 0; rt < 2; ++rt) {
        for (int nb = 0; nb < 2; ++nb) {
            c0[rt][nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            c1[rt][nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0; k0 < kD; k0 += 8) {
        simdgroup_half8x8 ma0, ma1;
        simdgroup_load(ma0, s_S + (sq0 + 0) * kD + k0, kD);
        simdgroup_load(ma1, s_S + (sq0 + 8) * kD + k0, kD);
        for (uint nb = 0; nb < 2; ++nb) {
            simdgroup_half8x8 mb0, mb1;
            simdgroup_load(mb0, W0 + (nb * 8) * kD + k0, kD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c0[0][nb], ma0, mb0, c0[0][nb]);
            simdgroup_multiply_accumulate(c0[1][nb], ma1, mb0, c0[1][nb]);
            simdgroup_load(mb1, W1 + (nb * 8) * kD + k0, kD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c1[0][nb], ma0, mb1, c1[0][nb]);
            simdgroup_multiply_accumulate(c1[1][nb], ma1, mb1, c1[1][nb]);
        }
    }

    device float* dst0 = ax_s0_0 + size_t(b) * 64 * kRax;
    device float* dst1 = ax_s0_1 + size_t(b) * 64 * kRax;
    for (uint rt = 0; rt < 2; ++rt) {
        for (uint nb = 0; nb < 2; ++nb) {
            simdgroup_store(c0[rt][nb], dst0 + (sq0 + rt * 8) * kRax + nb * 8, kRax);
            simdgroup_store(c1[rt][nb], dst1 + (sq0 + rt * 8) * kRax + nb * 8, kRax);
        }
    }
}

// =============================================================================
// Kernel 3: Board-Outer Ultra-Low-Register Native half4 Flash-Attention!
//   - Board-outer grid (b = bid / 24, h = bid % 24) -> coalesced S_in/gcode + constant div!
//   - Native half4 FMA + native hardware half4 exp2 + minimal registers (<20 regs/thread!)
//   - Streaming half4 SMEM loads from 384B s_Sx/y/z + 64B half2 s_wg2[16] = 448 B!
// Launch: grid = B * 24, tg = 64 (448 bytes threadgroup memory -> MAX occupancy!)
// =============================================================================
kernel void k_mars_attn_mtl(
    device const half4*     S_in      [[buffer(0)]],
    device const MctsCtrl*  ctrl      [[buffer(1)]],
    constant WeightOffsets& wo        [[buffer(2)]],
    constant StageParam&    sp        [[buffer(3)]],
    device const float*     wf        [[buffer(4)]],
    device const half4*     wh4       [[buffer(5)]],
    device const uint*      gcode     [[buffer(6)]],
    device half4*           S_mid_out [[buffer(7)]],
    uint bid [[threadgroup_position_in_grid]],
    uint i   [[thread_index_in_threadgroup]])
{
    const int bn = atomic_load_explicit(&ctrl->batch_n, memory_order_relaxed);
    const uint b = bid / kH, h = bid % kH;
    if (int(b) >= bn) return;

    const int st = sp.stage;
    device const float* mq  = wf + wo.f_mqk_log2[st] + h * 9;
    device const float* vm  = wf + wo.f_vmat[st]     + h * 9;
    device const float* wgp = wf + wo.f_wg_log2[st]  + h * 3;

    threadgroup half  s_Sx[64], s_Sy[64], s_Sz[64]; // 384 B
    threadgroup half2 s_wg2[16];                    //  64 B

    if (i < 16) {
        const half w[4] = {half(0.0h), half(wgp[0]), half(wgp[1]), half(wgp[2])};
        s_wg2[i] = half2(w[i & 3u], w[(i >> 2) & 3u]);
    }
    const half4 s = S_in[size_t(bid) * 64 + i];
    s_Sx[i] = s.x; s_Sy[i] = s.y; s_Sz[i] = s.z;
    const float sx_i = float(s.x), sy_i = float(s.y), sz_i = float(s.z);
    const half q0 = half(mq[0] * sx_i + mq[1] * sy_i + mq[2] * sz_i);
    const half q1 = half(mq[3] * sx_i + mq[4] * sy_i + mq[5] * sz_i);
    const half q2 = half(mq[6] * sx_i + mq[7] * sy_i + mq[8] * sz_i);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const half4* ef4 = wh4 + (wo.h_efull_log2[st] >> 2) + h * (16 * 64);
    threadgroup const half4* sx4 = reinterpret_cast<threadgroup const half4*>(s_Sx);
    threadgroup const half4* sy4 = reinterpret_cast<threadgroup const half4*>(s_Sy);
    threadgroup const half4* sz4 = reinterpret_cast<threadgroup const half4*>(s_Sz);

    half  hmx = half(-65000.0h);
    half4 hsm = half4(0.0h), hu0 = half4(0.0h), hu1 = half4(0.0h), hu2 = half4(0.0h);

    for (uint t = 0; t < 4; ++t) {
        const uint gc = gcode[(size_t(b) * 4 + t) * 64 + i];
        const uint t4 = t * 4;
        half4 z[4];
        for (uint k = 0; k < 4; ++k) {
            const uint tk = t4 + k;
            const uint g8 = gc >> (k * 8);
            half4 zk = ef4[tk * 64 + i] + half4(s_wg2[g8 & 15u], s_wg2[(g8 >> 4) & 15u]);
            zk = fma(q0, sx4[tk], zk);
            zk = fma(q1, sy4[tk], zk);
            zk = fma(q2, sz4[tk], zk);
            z[k] = zk;
        }
        const half4 m4 = max(max(z[0], z[1]), max(z[2], z[3]));
        const half tmx = max(max(m4.x, m4.y), max(m4.z, m4.w));
        if (t > 0) {
            const half nmx = max(hmx, tmx);
            const half4 sc = half4(exp2(hmx - nmx));
            hsm *= sc; hu0 *= sc; hu1 *= sc; hu2 *= sc;
            hmx = nmx;
        } else {
            hmx = tmx;
        }
        for (uint k = 0; k < 4; ++k) {
            const uint tk = t4 + k;
            const half4 pk = exp2(z[k] - hmx);
            hsm += pk;
            hu0 = fma(pk, sx4[tk], hu0);
            hu1 = fma(pk, sy4[tk], hu1);
            hu2 = fma(pk, sz4[tk], hu2);
        }
    }

    const float sm  = float(hsm.x + hsm.y) + float(hsm.z + hsm.w);
    const float inv = 1.0f / sm;
    const float u0  = (float(hu0.x + hu0.y) + float(hu0.z + hu0.w)) * inv;
    const float u1  = (float(hu1.x + hu1.y) + float(hu1.z + hu1.w)) * inv;
    const float u2  = (float(hu2.x + hu2.y) + float(hu2.z + hu2.w)) * inv;
    const float bx  = vm[0] * u0 + vm[1] * u1 + vm[2] * u2;
    const float by  = vm[3] * u0 + vm[4] * u1 + vm[5] * u2;
    const float bz  = vm[6] * u0 + vm[7] * u1 + vm[8] * u2;
    const float ca  = wf[wo.f_com_a[st] + h];
    const float ga  = wf[wo.f_gam_a[st] + h];
    float o0, o1, o2;
    d_s2_llg(sx_i, sy_i, sz_i, bx, by, bz, ca, ga, o0, o1, o2);
    S_mid_out[size_t(bid) * 64 + i] = half4(half(o0), half(o1), half(o2), half(0.0h));
}

// =============================================================================
// Kernel 4: <=15.75 KB SMEM (2x Occupancy!) + 16-Col Batched FP16 MMA Reaction MLP + S^2 LLG!
// Launch: grid = B, tg = 128 (~15.75 KB threadgroup memory -> 2 TGs/core!)
// =============================================================================
kernel void k_mars_react_llg_mtl(
    device const half4*     S_mid     [[buffer(0)]],
    device const float*     ax_s0     [[buffer(1)]],
    device const MctsCtrl*  ctrl      [[buffer(2)]],
    constant WeightOffsets& wo        [[buffer(3)]],
    constant StageParam&    sp        [[buffer(4)]],
    device const float*     wf        [[buffer(5)]],
    device const half*      wh        [[buffer(6)]],
    device half4*           S_out     [[buffer(7)]],
    uint b    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int bn = atomic_load_explicit(&ctrl->batch_n, memory_order_relaxed);
    if (int(b) >= bn) return;

    const int st = sp.stage;
    const int d_hid = kDhidFC;
    device const half*  pin_mid_h = wh + wo.h_pin_mid[st];
    device const half*  wup_h     = wh + wo.h_wup[st];
    device const half*  wdn_h     = wh + wo.h_wdn[st];
    device const half*  qout_h    = wh + wo.h_qout[st];
    device const float* b_up      = wf + wo.f_bup[st];
    device const float* b_dn      = wf + wo.f_bdn[st];
    device const float* b_out     = wf + wo.f_bout[st];
    device const float* com_m     = wf + wo.f_com_m[st];
    device const float* gam_m     = wf + wo.f_gam_m[st];

    // Total threadgroup memory = 9216 + 2048 + 4096 + 768 = 16,128 B (15.75 KiB -> 2x occupancy!)
    threadgroup half  s_Sm[64 * kD];       //  9.22 KB
    threadgroup half  s_ax_h[4][16 * 16];  //  2.05 KB
    union ReactWork {
        float f[4][16 * 16];               //  4.10 KB (1024 B/simdgroup)
        half  h[4][16 * 32];               //  4.10 KB (1024 B/simdgroup)
    };
    threadgroup ReactWork s_work;
    threadgroup float s_bup[56], s_bdn[16], s_bout[kD], s_cm[kH], s_gm[kH]; // 0.77 KB

    d_load_hm_to_tg_72(S_mid + size_t(b) * kH * 64, s_Sm, tid);
    if (int(tid) < d_hid) s_bup[tid]  = b_up[tid];
    if (tid < kRax)       s_bdn[tid]  = b_dn[tid];
    if (tid < kD)         s_bout[tid] = b_out[tid];
    if (tid < kH)         { s_cm[tid] = com_m[tid]; s_gm[tid] = gam_m[tid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sq0 = wid * 16;
    device const float* ax0_p = ax_s0 + size_t(b) * 64 * kRax;

    // 1) ax[16, 16] = ax_s0 + S_mid @ pin_mid^T (FP16-acc MMA -> add FP32 ax0 + bdn!)
    {
        simdgroup_half8x8 c_ax[2][2];
        for (uint rt = 0; rt < 2; ++rt)
            for (uint nb = 0; nb < 2; ++nb)
                c_ax[rt][nb] = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));

        for (uint k0 = 0; k0 < kD; k0 += 8) {
            simdgroup_half8x8 ma0, ma1;
            simdgroup_load(ma0, s_Sm + (sq0 + 0) * kD + k0, kD);
            simdgroup_load(ma1, s_Sm + (sq0 + 8) * kD + k0, kD);
            for (uint nb = 0; nb < 2; ++nb) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, pin_mid_h + (nb * 8) * kD + k0, kD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c_ax[0][nb], ma0, mb, c_ax[0][nb]);
                simdgroup_multiply_accumulate(c_ax[1][nb], ma1, mb, c_ax[1][nb]);
            }
        }
        for (uint rt = 0; rt < 2; ++rt)
            for (uint nb = 0; nb < 2; ++nb)
                simdgroup_store(c_ax[rt][nb], &s_work.h[wid][rt * 8 * 16 + nb * 8], 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = lane; idx < 16 * 16; idx += 32) {
            const float v = ax0_p[sq0 * kRax + idx] + float(s_work.h[wid][idx]);
            s_ax_h[wid][idx]       = half(v);
            s_work.h[wid][256 + idx] = half(v + s_bdn[idx & 15]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_half8x8 c_dn[2][2];
    for (uint rt = 0; rt < 2; ++rt)
        for (uint nb = 0; nb < 2; ++nb)
            simdgroup_load(c_dn[rt][nb], &s_work.h[wid][256 + rt * 8 * 16 + nb * 8], 16);

    // 2) Hidden SiLU + Down-projection in 16-col batches (half the barriers + 2x FP16 MMA!)
    simdgroup_half8x8 ax00, ax01, ax10, ax11;
    simdgroup_load(ax00, &s_ax_h[wid][0 * 16 + 0], 16);
    simdgroup_load(ax01, &s_ax_h[wid][0 * 16 + 8], 16);
    simdgroup_load(ax10, &s_ax_h[wid][8 * 16 + 0], 16);
    simdgroup_load(ax11, &s_ax_h[wid][8 * 16 + 8], 16);

    for (int n0 = 0; n0 < d_hid; n0 += 16) {
        const bool has_hi = (n0 + 8 < d_hid);
        simdgroup_half8x8 ch00 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
        simdgroup_half8x8 ch10 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
        simdgroup_half8x8 wu0, wu1;
        simdgroup_load(wu0, wup_h + n0 * kRax + 0, kRax, ulong2(0, 0), true);
        simdgroup_load(wu1, wup_h + n0 * kRax + 8, kRax, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(ch00, ax00, wu0, ch00);
        simdgroup_multiply_accumulate(ch00, ax01, wu1, ch00);
        simdgroup_multiply_accumulate(ch10, ax10, wu0, ch10);
        simdgroup_multiply_accumulate(ch10, ax11, wu1, ch10);
        simdgroup_store(ch00, &s_work.h[wid][0 * 16 + 0], 16);
        simdgroup_store(ch10, &s_work.h[wid][8 * 16 + 0], 16);

        if (has_hi) {
            simdgroup_half8x8 ch01 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
            simdgroup_half8x8 ch11 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
            simdgroup_load(wu0, wup_h + (n0 + 8) * kRax + 0, kRax, ulong2(0, 0), true);
            simdgroup_load(wu1, wup_h + (n0 + 8) * kRax + 8, kRax, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(ch01, ax00, wu0, ch01);
            simdgroup_multiply_accumulate(ch01, ax01, wu1, ch01);
            simdgroup_multiply_accumulate(ch11, ax10, wu0, ch11);
            simdgroup_multiply_accumulate(ch11, ax11, wu1, ch11);
            simdgroup_store(ch01, &s_work.h[wid][0 * 16 + 8], 16);
            simdgroup_store(ch11, &s_work.h[wid][8 * 16 + 8], 16);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (has_hi) {
            for (uint idx = lane; idx < 16 * 16; idx += 32) {
                const float z = float(s_work.h[wid][idx]) + s_bup[n0 + (idx & 15)];
                s_work.h[wid][idx] = half(mtl_silu(z));
            }
        } else {
            for (uint idx = lane; idx < 16 * 8; idx += 32) {
                const uint r = idx >> 3, c = idx & 7;
                const float z = float(s_work.h[wid][r * 16 + c]) + s_bup[n0 + c];
                s_work.h[wid][r * 16 + c] = half(mtl_silu(z));
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 mh00, mh10;
        simdgroup_load(mh00, &s_work.h[wid][0 * 16 + 0], 16);
        simdgroup_load(mh10, &s_work.h[wid][8 * 16 + 0], 16);
        for (uint nb = 0; nb < 2; ++nb) {
            simdgroup_half8x8 wd;
            simdgroup_load(wd, wdn_h + (nb * 8) * d_hid + n0, d_hid, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c_dn[0][nb], mh00, wd, c_dn[0][nb]);
            simdgroup_multiply_accumulate(c_dn[1][nb], mh10, wd, c_dn[1][nb]);
        }
        if (has_hi) {
            simdgroup_half8x8 mh01, mh11;
            simdgroup_load(mh01, &s_work.h[wid][0 * 16 + 8], 16);
            simdgroup_load(mh11, &s_work.h[wid][8 * 16 + 8], 16);
            for (uint nb = 0; nb < 2; ++nb) {
                simdgroup_half8x8 wd;
                simdgroup_load(wd, wdn_h + (nb * 8) * d_hid + (n0 + 8), d_hid, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c_dn[0][nb], mh01, wd, c_dn[0][nb]);
                simdgroup_multiply_accumulate(c_dn[1][nb], mh11, wd, c_dn[1][nb]);
            }
        }
    }

    // 3) Output projection bm[16, 72] directly from c_dn[2][2] (ZERO intermediate pack/reload!) + fused S^2 LLG!
    device half4* so_hm = S_out + size_t(b) * kH * 64;
    for (uint grp = 0; grp < 3; ++grp) {
        const uint d_base = grp * 24;
        for (uint nt = 0; nt < 3; ++nt) {
            const uint d0 = d_base + nt * 8;
            simdgroup_half8x8 cb0 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
            simdgroup_half8x8 cb1 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
            simdgroup_half8x8 wq0, wq1;
            simdgroup_load(wq0, qout_h + d0 * kRax + 0, kRax, ulong2(0, 0), true);
            simdgroup_load(wq1, qout_h + d0 * kRax + 8, kRax, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(cb0, c_dn[0][0], wq0, cb0);
            simdgroup_multiply_accumulate(cb0, c_dn[0][1], wq1, cb0);
            simdgroup_multiply_accumulate(cb1, c_dn[1][0], wq0, cb1);
            simdgroup_multiply_accumulate(cb1, c_dn[1][1], wq1, cb1);
            simdgroup_store(cb0, &s_work.h[wid][0 * 24 + nt * 8], 24);
            simdgroup_store(cb1, &s_work.h[wid][8 * 24 + nt * 8], 24);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint sq_l = lane & 15;
        const uint sq   = sq0 + sq_l;
        const uint h_sub0 = (lane >> 4) * 4;
        const uint h_base = grp * 8 + h_sub0;
        threadgroup const half* sm_p = s_Sm + sq * kD;
        for (uint k = 0; k < 4; ++k) {
            const uint h  = h_base + k;
            const uint hd = h * 3;
            const uint ld = (h_sub0 + k) * 3;
            const float bm0 = float(s_work.h[wid][sq_l * 24 + ld + 0]) + s_bout[hd + 0];
            const float bm1 = float(s_work.h[wid][sq_l * 24 + ld + 1]) + s_bout[hd + 1];
            const float bm2 = float(s_work.h[wid][sq_l * 24 + ld + 2]) + s_bout[hd + 2];
            float o0, o1, o2;
            d_s2_llg(float(sm_p[hd]), float(sm_p[hd + 1]), float(sm_p[hd + 2]),
                     bm0, bm1, bm2, s_cm[h], s_gm[h], o0, o1, o2);
            so_hm[h * 64 + sq] = half4(half(o0), half(o1), half(o2), half(0.0h));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =============================================================================
// Kernel 5: 4-Board Parallel (256 threads/TG) Fused 2-Level Kadanoff V-Cycle!
// Launch: grid = ((B + 3) / 4) * 24, tg = 256 (~4.6 KB threadgroup memory)
// =============================================================================
constant int kVcBpg = 4;

kernel void k_mars_vcycle_fused_mtl(
    device const half4*     S_in      [[buffer(0)]],
    device const ulong*     leg_my_bb [[buffer(1)]],
    device const MctsCtrl*  ctrl      [[buffer(2)]],
    constant GeoTables&     geo       [[buffer(3)]],
    constant WeightOffsets& wo        [[buffer(4)]],
    device const float*     wf        [[buffer(5)]],
    device half4*           S_out     [[buffer(6)]],
    uint bid  [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int bn = atomic_load_explicit(&ctrl->batch_n, memory_order_relaxed);
    const uint grp = bid / kH, h = bid % kH;
    const uint db  = tid >> 6;
    const uint i   = tid & 63;
    const uint sub_w = wid & 1;
    const int  b   = int(grp * kVcBpg + db);
    if (int(grp * kVcBpg) >= bn) return;
    const bool act = (b < bn);

    device const float* Rmat_vc = wf + wo.f_rmat_vc;
    device const float* Rmat    = wf + wo.f_rmat;
    device const float* w_vc    = wf + wo.f_wvc;
    const float cvc = wf[wo.f_com_vc + h];
    const float gvc = wf[wo.f_gam_vc + h];

    threadgroup float s_S[kVcBpg][64][3];      // 3.07 KB
    threadgroup float s_M[kVcBpg][kVcNodes][3];// 0.82 KB
    threadgroup float s_w[kVcChans];           // 0.03 KB
    threadgroup float s_rm[kNumSlots][9];      // 0.61 KB
    threadgroup float s_red[kVcBpg][2][6];     // 0.19 KB

    if (tid < kVcChans) s_w[tid] = w_vc[h * kVcChans + tid];
    if (tid < kNumSlots * 9) {
        const uint sl = tid / 9, k = tid % 9;
        s_rm[sl][k] = (sl < kVcCorSlots) ? Rmat_vc[(sl * kH + h) * 9 + k] : Rmat[(sl * kH + h) * 9 + k];
    }

    float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f;
    ulong lm = 0UL;
    if (act) {
        const uint bh = uint(b) * kH + h;
        const half4 hs = S_in[size_t(bh) * 64 + i];
        x0 = float(hs.x); x1 = float(hs.y); x2 = float(hs.z);
        s_S[db][i][0] = x0; s_S[db][i][1] = x1; s_S[db][i][2] = x2;
        lm = leg_my_bb[b];
        const float fm = ((lm >> i) & 1UL) ? 1.0f : 0.0f;
        const float gx0 = simd_sum(x0), gx1 = simd_sum(x1), gx2 = simd_sum(x2);
        const float mx0 = simd_sum(fm * x0), mx1 = simd_sum(fm * x1), mx2 = simd_sum(fm * x2);
        if (lane == 0) {
            s_red[db][sub_w][0] = mx0; s_red[db][sub_w][1] = mx1; s_red[db][sub_w][2] = mx2;
            s_red[db][sub_w][3] = gx0; s_red[db][sub_w][4] = gx1; s_red[db][sub_w][5] = gx2;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (act) {
        if (i < kNumRegs) {
            const uint len = uint(geo.reg_len[i]);
            const float inv = 1.0f / float(len);
            float a0 = 0, a1 = 0, a2 = 0;
            for (uint k = 0; k < len; ++k) {
                const uint sq = uint(geo.reg_sq[i][k]), sl = uint(geo.reg_slot[i][k]);
                threadgroup const float* m = s_rm[sl];
                const float sx0 = s_S[db][sq][0], sx1 = s_S[db][sq][1], sx2 = s_S[db][sq][2];
                a0 += m[0] * sx0 + m[1] * sx1 + m[2] * sx2;
                a1 += m[3] * sx0 + m[4] * sx1 + m[5] * sx2;
                a2 += m[6] * sx0 + m[7] * sx1 + m[8] * sx2;
            }
            s_M[db][i][0] = a0 * inv; s_M[db][i][1] = a1 * inv; s_M[db][i][2] = a2 * inv;
        } else if (i == 15) {
            const uint n = uint(popcount(lm));
            const float inv = (n > 0) ? (1.0f / float(n)) : 0.0f;
            s_M[db][15][0] = (s_red[db][0][0] + s_red[db][1][0]) * inv;
            s_M[db][15][1] = (s_red[db][0][1] + s_red[db][1][1]) * inv;
            s_M[db][15][2] = (s_red[db][0][2] + s_red[db][1][2]) * inv;
        } else if (i == 16) {
            s_M[db][16][0] = (s_red[db][0][3] + s_red[db][1][3]) * (1.0f / 64.0f);
            s_M[db][16][1] = (s_red[db][0][4] + s_red[db][1][4]) * (1.0f / 64.0f);
            s_M[db][16][2] = (s_red[db][0][5] + s_red[db][1][5]) * (1.0f / 64.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!act) return;

    float b0_f = 0, b1_f = 0, b2_f = 0;
    for (int c = 0; c < kVcChans; ++c) {
        const float wc = s_w[c];
        const uint n0 = uint(geo.vc_idx[i][c][0]), n1 = uint(geo.vc_idx[i][c][1]);
        const float w0 = geo.vc_wt[i][c][0], w1 = geo.vc_wt[i][c][1];
        b0_f += wc * (w0 * s_M[db][n0][0] + w1 * s_M[db][n1][0]);
        b1_f += wc * (w0 * s_M[db][n0][1] + w1 * s_M[db][n1][1]);
        b2_f += wc * (w0 * s_M[db][n0][2] + w1 * s_M[db][n1][2]);
    }
    float o0, o1, o2;
    d_s2_llg(x0, x1, x2, b0_f, b1_f, b2_f, cvc, gvc, o0, o1, o2);
    S_out[size_t(uint(b) * kH + h) * 64 + i] = half4(half(o0), half(o1), half(o2), half(0.0h));
}

// =============================================================================
// Kernel 6: <=15.7 KB SMEM (2x Occupancy!) Unified Kadanoff + Macro PDE + Open Readout!
// Launch: grid = B, tg = 128 (~15.7 KB threadgroup memory -> 2 TGs/core!)
// =============================================================================
kernel void k_mars_v4_macro_readout_mtl(
    device const half4*     S          [[buffer(0)]],
    device const float*     ded_feat   [[buffer(1)]],
    device const float*     phase_phi  [[buffer(2)]],
    device const MctsCtrl*  ctrl       [[buffer(3)]],
    constant GeoTables&     geo        [[buffer(4)]],
    constant WeightOffsets& wo         [[buffer(5)]],
    device const float*     wf         [[buffer(6)]],
    device const half*      wh         [[buffer(7)]],
    device float*           logits_out [[buffer(8)]],
    device float*           val_out    [[buffer(9)]],
    uint b    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int bn = atomic_load_explicit(&ctrl->batch_n, memory_order_relaxed);
    if (int(b) >= bn) return;

    const int pol_hid      = (kSpecId == 3) ? 20 : 16;
    const int pol_hid_pad  = (kSpecId == 3) ? 24 : 16;
    const int pol_ntiles   = pol_hid_pad / 8;
    const int val_mode     = (kSpecId == 4) ? 3 : ((kSpecId == 3) ? 2 : ((kSpecId == 2) ? 1 : 0));
    const int pol_ctx_mode = val_mode;
    const int R_v          = (kSpecId == 2 || kSpecId == 3) ? 6 : 4;
    const int R_m          = (kSpecId == 4) ? 2 : ((kSpecId == 1) ? 4 : 6);
    const bool has_std     = (val_mode == 2 || val_mode == 3);
    const bool has_mnorm   = (val_mode != 2);
    const bool has_vmar    = (val_mode == 0 || val_mode == 3);
    const bool has_vfilm   = (val_mode == 1 || val_mode == 3);
    const bool has_mfilm   = (val_mode == 1);
    const bool has_uval    = (pol_ctx_mode == 1 || pol_ctx_mode == 3);
    const int mnorm_off    = has_std ? (9 * kD) : (6 * kD);
    const int val_feat     = mnorm_off + (has_mnorm ? kMnormDim : 0);

    // Ultra-compact <= 15.8 KiB threadgroup memory layout (2x GPU occupancy vs 30.6 KB!)
    // Total: stA(9216) + s_pself(2568) + s_mreg_h(2304) + s_mraw_b(1024) + scalars(932) = 16,044 B (15.67 KiB)
    union StageA {
        half s_S[64 * kD];                               // 9,216 B (Phase 0..1a)
        struct {
            float mreg[15][kD];                          // 4,320 B (0..4319)
            float mmid[15][kD];                          // 4,320 B (4320..8639)
            half  m_ax0[16 * 16];                        //   512 B (8640..9151)
        } macro;                                         // 9,152 B (Phase 1b..2)
        struct {
            float pq[4][20];                             //   320 B (0..319, written in 3c after mreg dead)
            float pe[4][20];                             //   320 B
            float pdc[3][20];                            //   240 B
            float _pad[15 * kD - 220];                   // aligns z/mfin_b to offset 4320 (disjoint from macro.mreg!)
            float z[9 * kD + kMnormDim];                 // 2,656 B (4320..6975)
            float mfin_b[16][kRpbPad];                   // 2,048 B (6976..9023)
        } ro;                                            // 9,024 B (Phase 3)
    };
    threadgroup StageA stA;                              // 9,216 B
    threadgroup half  s_pself[64 * 20 + 4];              // 2,568 B (stride 20, +4 safe pad for H3 nt=2)
    threadgroup half  s_mreg_h[16 * kD];                 // 2,304 B (also scratch for macro hid/ax/dn!)
    threadgroup half  s_mraw_b[16 * kRpbPad];            // 1,024 B
    threadgroup float s_zleg[64];                        //   256 B
    threadgroup float s_mglb[kD];                        //   288 B
    threadgroup float s_mnorm[kMnormDim];                //    64 B
    threadgroup float s_phi[kPhaseDim];                  //    52 B
    threadgroup float s_ax_phi[16];                      //    64 B
    threadgroup float s_u_val[6], s_u_mar[6];            //    48 B
    threadgroup float s_sc[20], s_pmfin[20];             //   160 B

    d_load_hm_to_tg_72(S + size_t(b) * kH * 64, stA.s_S, tid);
    if (tid < kPhaseDim) s_phi[tid] = phase_phi[b * kPhaseDim + tid];
    if (tid < kD)        s_mreg_h[15 * kD + tid] = half(0.0h);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 0a: s_pself[64][pol_hid] = S[64, 72] @ W_self^T via FP16-acc simdgroup_half8x8!
    {
        device const half* W_self_h = wh + wo.h_wp_self;
        const uint sq0 = wid * 16;
        simdgroup_half8x8 c[2][3];
        for (int rt = 0; rt < 2; ++rt)
            for (int nt = 0; nt < pol_ntiles; ++nt)
                c[rt][nt] = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
        for (uint k0 = 0; k0 < kD; k0 += 8) {
            simdgroup_half8x8 ma0, ma1;
            simdgroup_load(ma0, stA.s_S + (sq0 + 0) * kD + k0, kD);
            simdgroup_load(ma1, stA.s_S + (sq0 + 8) * kD + k0, kD);
            for (int nt = 0; nt < pol_ntiles; ++nt) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, W_self_h + (nt * 8) * kD + k0, kD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c[0][nt], ma0, mb, c[0][nt]);
                simdgroup_multiply_accumulate(c[1][nt], ma1, mb, c[1][nt]);
            }
        }
        // Store nt=2 first (with barrier) only if H3 (20 cols) so its 4-col tail doesn't clobber next row's col 0..3
        if (kSpecId == 3) {
            for (int rt = 0; rt < 2; ++rt) {
                simdgroup_store(c[rt][2], &s_pself[(sq0 + rt * 8) * 20 + 16], 20);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (int rt = 0; rt < 2; ++rt) {
            simdgroup_store(c[rt][0], &s_pself[(sq0 + rt * 8) * 20 + 0], 20);
            simdgroup_store(c[rt][1], &s_pself[(sq0 + rt * 8) * 20 + 8], 20);
        }
    }

    // Step 0b: Precompute z_leg[0..63] and M_glb[0..71] from stA.s_S
    if (tid < 64) {
        device const float* w_leg = wf + wo.f_wleg;
        device const float* c_leg = wf + wo.f_cleg;
        float zl = c_leg[0] * s_phi[0] + c_leg[1] * s_phi[1] + c_leg[2] * s_phi[2];
        threadgroup const half* sp = stA.s_S + tid * kD;
        for (int d = 0; d < kD; ++d) zl += w_leg[d] * float(sp[d]);
        s_zleg[tid] = zl;
    } else if (tid < 64 + kD) {
        const uint d = tid - 64;
        float g = 0.0f;
        for (int sq = 0; sq < 64; ++sq) g += float(stA.s_S[sq * kD + d]);
        s_mglb[d] = g * (1.0f / 64.0f);
    }
    if (tid < 8) {
        const uint d = 64 + tid;
        float g = 0.0f;
        for (int sq = 0; sq < 64; ++sq) g += float(stA.s_S[sq * kD + d]);
        s_mglb[d] = g * (1.0f / 64.0f);
    }

    // Step 1a: Kadanoff 64->15 restriction into RAW M_raw -> s_mreg_h[15 * 72] + ax_phi!
    device const float* Rmat = wf + wo.f_rmat;
    for (uint idx = tid; idx < 360; idx += 128) {
        const uint reg = idx / kH, h = idx % kH;
        const uint len = uint(geo.reg_len[reg]);
        const float inv_l = 1.0f / float(len);
        float a0 = 0, a1 = 0, a2 = 0;
        for (uint k = 0; k < len; ++k) {
            const uint sq = uint(geo.reg_sq[reg][k]), sl = uint(geo.reg_slot[reg][k]);
            device const float* m = Rmat + (sl * kH + h) * 9;
            threadgroup const half* sh = stA.s_S + sq * kD + h * 3;
            const float s0 = float(sh[0]), s1 = float(sh[1]), s2 = float(sh[2]);
            a0 += m[0] * s0 + m[1] * s1 + m[2] * s2;
            a1 += m[3] * s0 + m[4] * s1 + m[5] * s2;
            a2 += m[6] * s0 + m[7] * s1 + m[8] * s2;
        }
        threadgroup half* mh = s_mreg_h + reg * kD + h * 3;
        mh[0] = half(a0 * inv_l); mh[1] = half(a1 * inv_l); mh[2] = half(a2 * inv_l);
    }
    if (tid < 16) {
        if (tid < kRaxM) {
            float ap = 0.0f;
            device const float* pp = wf + wo.f_m_pphi + tid * kPhaseDim;
            for (int p = 0; p < kPhaseDim; ++p) ap += pp[p] * s_phi[p];
            s_ax_phi[tid] = ap;
        } else {
            s_ax_phi[tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // stA.s_S is now DEAD -> switch stA to stA.macro!

    // Step 1b: Project M_raw @ B_pol^T -> s_mraw_b[16*32] (half) + pre-macro ||M_raw|| norms (using stA.macro.mmid as scratch)!
    {
        device const half* B_pol_h = wh + wo.h_bpol;
        const uint n0 = wid * 8;
        simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
        simdgroup_half8x8 c1 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
        for (uint k0 = 0; k0 < kD; k0 += 8) {
            simdgroup_half8x8 ma0, ma1, mb;
            simdgroup_load(ma0, s_mreg_h + 0 * kD + k0, kD);
            simdgroup_load(ma1, s_mreg_h + 8 * kD + k0, kD);
            simdgroup_load(mb,  B_pol_h + n0 * kD + k0, kD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c0, ma0, mb, c0);
            simdgroup_multiply_accumulate(c1, ma1, mb, c1);
        }
        simdgroup_store(c0, &s_mraw_b[0 * kRpbPad + n0], kRpbPad);
        simdgroup_store(c1, &s_mraw_b[8 * kRpbPad + n0], kRpbPad);
    }
    if (has_mnorm && tid < kH) {
        const uint h = tid, d0 = h * 3;
        float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f;
        for (int c = 0; c < 4; ++c) {
            float x, y, z;
            x = float(s_mreg_h[c*kD+d0]);     y = float(s_mreg_h[c*kD+d0+1]);     z = float(s_mreg_h[c*kD+d0+2]);     n0 += sqrt(x*x+y*y+z*z+1e-8f);
            x = float(s_mreg_h[(4+c)*kD+d0]); y = float(s_mreg_h[(4+c)*kD+d0+1]); z = float(s_mreg_h[(4+c)*kD+d0+2]); n1 += sqrt(x*x+y*y+z*z+1e-8f);
            x = float(s_mreg_h[(8+c)*kD+d0]); y = float(s_mreg_h[(8+c)*kD+d0+1]); z = float(s_mreg_h[(8+c)*kD+d0+2]); n2 += sqrt(x*x+y*y+z*z+1e-8f);
        }
        float x12 = float(s_mreg_h[12*kD+d0]), y12 = float(s_mreg_h[12*kD+d0+1]), z12 = float(s_mreg_h[12*kD+d0+2]);
        float x13 = float(s_mreg_h[13*kD+d0]), y13 = float(s_mreg_h[13*kD+d0+1]), z13 = float(s_mreg_h[13*kD+d0+2]);
        stA.macro.mmid[0][h] = n0 * 0.25f;
        stA.macro.mmid[1][h] = n1 * 0.25f;
        stA.macro.mmid[2][h] = n2 * 0.25f;
        stA.macro.mmid[3][h] = (sqrt(x12*x12+y12*y12+z12*z12+1e-8f) + sqrt(x13*x13+y13*y13+z13*z13+1e-8f)) * 0.50f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 1c: Finish s_mnorm[16] + Transform M_raw -> M_0 on S^2 into stA.macro.mreg + s_mreg_h!
    if (has_mnorm && tid < kMnormGrp) {
        const int gsize = kH / kMnormGrp;
        for (int t = 0; t < 4; ++t) {
            float acc = 0.0f;
            for (int k = 0; k < gsize; ++k) acc += stA.macro.mmid[t][tid * gsize + k];
            s_mnorm[t * kMnormGrp + tid] = acc * (1.0f / float(gsize));
        }
    }
    device const float* m_type = wf + wo.f_m_type;
    for (uint idx = tid; idx < 360; idx += 128) {
        const uint reg = idx / kH, h = idx % kH, d0 = h * 3;
        const uint rt = uint(geo.reg_type[reg]);
        device const float* tb = m_type + (rt * kH + h) * 3;
        threadgroup half* mh = s_mreg_h + reg * kD + d0;
        const float x = float(mh[0]) + tb[0], y = float(mh[1]) + tb[1], z = float(mh[2]) + tb[2];
        const float inv_n = rsqrt(x * x + y * y + z * z + 1e-10f);
        const float m0 = x * inv_n, m1 = y * inv_n, m2 = z * inv_n;
        stA.macro.mreg[reg][d0] = m0; stA.macro.mreg[reg][d0 + 1] = m1; stA.macro.mreg[reg][d0 + 2] = m2;
        mh[0] = half(m0); mh[1] = half(m1); mh[2] = half(m2);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 1d: ax0[16*16] = M0_h[16x72] @ pin_s0_h[16x72]^T + ax_phi -> stA.macro.m_ax0!
    if (wid < 2) {
        device const half* m_pin_s0_h = wh + wo.h_m_pin_s0;
        const uint n0 = wid * 8;
        simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
        simdgroup_half8x8 c1 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
        for (uint k0 = 0; k0 < kD; k0 += 8) {
            simdgroup_half8x8 ma0, ma1, mb;
            simdgroup_load(ma0, s_mreg_h + 0 * kD + k0, kD);
            simdgroup_load(ma1, s_mreg_h + 8 * kD + k0, kD);
            simdgroup_load(mb,  m_pin_s0_h + n0 * kD + k0, kD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c0, ma0, mb, c0);
            simdgroup_multiply_accumulate(c1, ma1, mb, c1);
        }
        simdgroup_store(c0, &stA.macro.m_ax0[0 * 16 + n0], 16);
        simdgroup_store(c1, &stA.macro.m_ax0[8 * 16 + n0], 16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 16 * 16; idx += 128) stA.macro.m_ax0[idx] = half(float(stA.macro.m_ax0[idx]) + s_ax_phi[idx & 15]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Open 15-Region Macro-Spinor LLG PDE (Km ticks!)
    device const float* m_mqk_l2    = wf + wo.f_m_mqk_log2;
    device const float* m_vmat      = wf + wo.f_m_vmat;
    device const float* m_em_l2     = wf + wo.f_m_emacro_log2;
    device const float* m_com_a     = wf + wo.f_m_com_a;
    device const float* m_gam_a     = wf + wo.f_m_gam_a;
    device const float* m_com_m     = wf + wo.f_m_com_m;
    device const float* m_gam_m     = wf + wo.f_m_gam_m;
    device const half*  m_pin_mid_h = wh + wo.h_m_pin_mid;
    device const half*  m_wup_h     = wh + wo.h_m_wup;
    device const half*  m_wdn_h     = wh + wo.h_m_wdn;
    device const half*  m_qout_h    = wh + wo.h_m_qout;
    device const float* m_bup       = wf + wo.f_m_bup;
    device const float* m_bdn       = wf + wo.f_m_bdn;
    device const float* m_bout      = wf + wo.f_m_bout;

    const uint hw = lane >> 4, i_reg = lane & 15, base_lane = hw * 16;
    for (int km = 0; km < wo.Km; ++km) {
        // 2a: Half-SIMDgroup shuffle macro attention (3 passes x 8 heads = 24 heads)
        for (uint pass = 0; pass < 3; ++pass) {
            const uint h = (wid * 2 + hw) + pass * 8, d0 = h * 3;
            device const float* mq = m_mqk_l2 + h * 9;
            device const float* vm = m_vmat   + h * 9;
            device const float* eh = m_em_l2  + h * kMacroOrbs;
            const float mi0 = (i_reg < kNumRegs) ? stA.macro.mreg[i_reg][d0]     : 0.0f;
            const float mi1 = (i_reg < kNumRegs) ? stA.macro.mreg[i_reg][d0 + 1] : 0.0f;
            const float mi2 = (i_reg < kNumRegs) ? stA.macro.mreg[i_reg][d0 + 2] : 0.0f;
            const float qi0 = mq[0] * mi0 + mq[1] * mi1 + mq[2] * mi2;
            const float qi1 = mq[3] * mi0 + mq[4] * mi1 + mq[5] * mi2;
            const float qi2 = mq[6] * mi0 + mq[7] * mi1 + mq[8] * mi2;
            float z[kNumRegs], mx = -1e30f;
            for (int j = 0; j < kNumRegs; ++j) {
                const ushort src_l = ushort(base_lane + uint(j));
                const float mj0 = simd_shuffle(mi0, src_l);
                const float mj1 = simd_shuffle(mi1, src_l);
                const float mj2 = simd_shuffle(mi2, src_l);
                if (i_reg < kNumRegs) {
                    const float v = qi0 * mj0 + qi1 * mj1 + qi2 * mj2 + eh[geo.macro_orb[i_reg][j]];
                    z[j] = v;
                    mx = max(mx, v);
                }
            }
            float sm = 0.0f, u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
            for (int j = 0; j < kNumRegs; ++j) {
                const ushort src_l = ushort(base_lane + uint(j));
                const float mj0 = simd_shuffle(mi0, src_l);
                const float mj1 = simd_shuffle(mi1, src_l);
                const float mj2 = simd_shuffle(mi2, src_l);
                if (i_reg < kNumRegs) {
                    const float w = exp2(z[j] - mx);
                    sm += w;
                    u0 += w * mj0; u1 += w * mj1; u2 += w * mj2;
                }
            }
            if (i_reg < kNumRegs) {
                const float ism = 1.0f / sm;
                u0 *= ism; u1 *= ism; u2 *= ism;
                const float b0 = vm[0] * u0 + vm[1] * u1 + vm[2] * u2;
                const float b1 = vm[3] * u0 + vm[4] * u1 + vm[5] * u2;
                const float b2 = vm[6] * u0 + vm[7] * u1 + vm[8] * u2;
                float o0, o1, o2;
                d_s2_llg(mi0, mi1, mi2, b0, b1, b2, m_com_a[h], m_gam_a[h], o0, o1, o2);
                stA.macro.mmid[i_reg][d0] = o0; stA.macro.mmid[i_reg][d0 + 1] = o1; stA.macro.mmid[i_reg][d0 + 2] = o2;
                threadgroup half* mh = s_mreg_h + i_reg * kD + d0;
                mh[0] = half(o0); mh[1] = half(o1); mh[2] = half(o2);
            }
        }
        if (tid < kD) s_mreg_h[15 * kD + tid] = half(0.0h);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2b: Macro reaction pin_mid (FP16-acc MMA!) -> store into stA.macro.mreg half view
        if (wid < 2) {
            const uint n0 = wid * 8;
            simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
            simdgroup_half8x8 c1 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
            for (uint k0 = 0; k0 < kD; k0 += 8) {
                simdgroup_half8x8 ma0, ma1, mb;
                simdgroup_load(ma0, s_mreg_h + 0 * kD + k0, kD);
                simdgroup_load(ma1, s_mreg_h + 8 * kD + k0, kD);
                simdgroup_load(mb,  m_pin_mid_h + n0 * kD + k0, kD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c0, ma0, mb, c0);
                simdgroup_multiply_accumulate(c1, ma1, mb, c1);
            }
            threadgroup half* flat_mh = reinterpret_cast<threadgroup half*>(&stA.macro.mreg[0][0]);
            simdgroup_store(c0, flat_mh + 0 * 16 + n0, 16);
            simdgroup_store(c1, flat_mh + 8 * 16 + n0, 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            threadgroup const half* flat_mh = reinterpret_cast<threadgroup const half*>(&stA.macro.mreg[0][0]);
            for (uint idx = tid; idx < 16 * 16; idx += 128) {
                const uint c = idx & 15;
                const float v = (int(c) < kRaxM) ? (float(flat_mh[idx]) + float(stA.macro.m_ax0[idx])) : 0.0f;
                s_mreg_h[512 + idx] = half(v);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2c: Macro wup + SiLU (FP16-acc MMA!) -> write s_mreg_h[0..511] (16x32 half)!
        {
            const uint n0 = wid * 8;
            simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
            simdgroup_half8x8 c1 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
            for (uint k0 = 0; k0 < 16; k0 += 8) {
                simdgroup_half8x8 ma0, ma1, mb;
                simdgroup_load(ma0, s_mreg_h + 512 + 0 * 16 + k0, 16);
                simdgroup_load(ma1, s_mreg_h + 512 + 8 * 16 + k0, 16);
                simdgroup_load(mb,  m_wup_h + n0 * 16 + k0, 16, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c0, ma0, mb, c0);
                simdgroup_multiply_accumulate(c1, ma1, mb, c1);
            }
            simdgroup_store(c0, s_mreg_h + 0 * 32 + n0, 32);
            simdgroup_store(c1, s_mreg_h + 8 * 32 + n0, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 16 * 32; idx += 128) {
            s_mreg_h[idx] = half(mtl_silu(float(s_mreg_h[idx]) + m_bup[idx & 31]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2d: Macro wdn + residual (FP16-acc MMA!) -> write s_mreg_h[768..1023] (16x16 half)!
        if (wid < 2) {
            const uint n0 = wid * 8;
            simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
            simdgroup_half8x8 c1 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
            for (uint k0 = 0; k0 < kDhidMPad; k0 += 8) {
                simdgroup_half8x8 ma0, ma1, mb;
                simdgroup_load(ma0, s_mreg_h + 0 * 32 + k0, 32);
                simdgroup_load(ma1, s_mreg_h + 8 * 32 + k0, 32);
                simdgroup_load(mb,  m_wdn_h + n0 * kDhidMPad + k0, kDhidMPad, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c0, ma0, mb, c0);
                simdgroup_multiply_accumulate(c1, ma1, mb, c1);
            }
            simdgroup_store(c0, s_mreg_h + 768 + 0 * 16 + n0, 16);
            simdgroup_store(c1, s_mreg_h + 768 + 8 * 16 + n0, 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 16 * 16; idx += 128) {
            const uint c = idx & 15;
            const float v = (int(c) < kRaxM) ? (float(s_mreg_h[768 + idx]) + float(s_mreg_h[512 + idx]) + m_bdn[c]) : 0.0f;
            s_mreg_h[768 + idx] = half(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2e: Macro qout (9 x 8-col tiles = 72 dims) -> write FP16 into s_mreg_h[0..1151]? No, 768..1023 is live!
        //     Store into stA.macro.mreg[0..14][0..71] (rows 0..14) using flat_mreg[15*72] -> row 15 skipped via half8x8 into temp!
        //     Wait: flat_mreg has 15*72 = 1080 floats, whereas 16*72 = 1152 floats (72 floats more -> spills 72 floats into mmid[0]!).
        //     To avoid touching mmid[0], store row 8..15 into s_mreg_h[0..575] (half!) and row 0..7 into stA.macro.mreg[0..7][0..71] (float)!
        for (uint nt = wid; nt < 9; nt += 4) {
            const uint n0 = nt * 8;
            simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
            simdgroup_half8x8 c1 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
            for (uint k0 = 0; k0 < 16; k0 += 8) {
                simdgroup_half8x8 ma0, ma1, mb;
                simdgroup_load(ma0, s_mreg_h + 768 + 0 * 16 + k0, 16);
                simdgroup_load(ma1, s_mreg_h + 768 + 8 * 16 + k0, 16);
                simdgroup_load(mb,  m_qout_h + n0 * 16 + k0, 16, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c0, ma0, mb, c0);
                simdgroup_multiply_accumulate(c1, ma1, mb, c1);
            }
            // Store rows 0..7 in s_mreg_h[0..575] (disjoint from 768..1023!) and rows 8..15 in stA.macro.mreg (7*72 = 504 floats? wait 8*72 halfs = 288 floats!)
            // Wait: 8*72 halfs = 576 halfs -> rows 0..7 fit in s_mreg_h[0..575] AND rows 8..15 fit in flat_mreg as half[576] (only 1152 B << 4320 B)!
            simdgroup_store(c0, s_mreg_h + n0, kD);
            simdgroup_store(c1, reinterpret_cast<threadgroup half*>(&stA.macro.mreg[0][0]) + n0, kD);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2f: Macro Mix-LLG step -> read rows 0..7 from s_mreg_h, rows 8..14 from half-view of mreg (copy to regs before writing mreg!)
        // Wait: if threads read half-view of mreg while other threads write float mreg[reg], they could race unless we finish reading or store rows 8..14 at the END of mreg!
        // Put rows 8..15 halfs at byte offset 3168..4319 of mreg? Even cleaner: store rows 8..15 into s_mreg_h[576..1151] AFTER barrier? No, 768..1023 was read in 2e!
        // Simply read into registers BEFORE barrier, or copy halfs[0..503] from mreg[0..251] -> wait, just copy in a loop into s_mreg_h[576..1151] after 2e barrier!
        for (uint idx = tid; idx < 7 * kD; idx += 128) {
            s_mreg_h[8 * kD + idx] = reinterpret_cast<threadgroup half*>(&stA.macro.mreg[0][0])[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < kNumRegs * kH; idx += 128) {
            const uint reg = idx / kH, h = idx % kH, d0 = h * 3;
            threadgroup const half* bm = s_mreg_h + reg * kD + d0;
            float o0, o1, o2;
            d_s2_llg(stA.macro.mmid[reg][d0], stA.macro.mmid[reg][d0 + 1], stA.macro.mmid[reg][d0 + 2],
                     float(bm[0]) + m_bout[d0], float(bm[1]) + m_bout[d0 + 1], float(bm[2]) + m_bout[d0 + 2],
                     m_com_m[h], m_gam_m[h], o0, o1, o2);
            stA.macro.mreg[reg][d0] = o0; stA.macro.mreg[reg][d0 + 1] = o1; stA.macro.mreg[reg][d0 + 2] = o2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step 3a: Build Value Feature Vector stA.ro.z (offset 4320..6975, DISJOINT from stA.macro.mreg 0..4319!) + M_fin_h!
    if (pol_ctx_mode != 0) {
        for (uint idx = tid; idx < kNumRegs * kD; idx += 128) {
            const uint reg = idx / kD, d = idx % kD;
            s_mreg_h[reg * kD + d] = half(stA.macro.mreg[reg][d]);
        }
        if (tid < kD) s_mreg_h[15 * kD + tid] = half(0.0h);
    }
    if (tid < kD) {
        const float mu0 = 0.25f * (stA.macro.mreg[0][tid] + stA.macro.mreg[1][tid] + stA.macro.mreg[2][tid] + stA.macro.mreg[3][tid]);
        const float mu1 = 0.25f * (stA.macro.mreg[4][tid] + stA.macro.mreg[5][tid] + stA.macro.mreg[6][tid] + stA.macro.mreg[7][tid]);
        const float mu2 = 0.25f * (stA.macro.mreg[8][tid] + stA.macro.mreg[9][tid] + stA.macro.mreg[10][tid] + stA.macro.mreg[11][tid]);
        stA.ro.z[0 * kD + tid] = mu0;
        stA.ro.z[1 * kD + tid] = mu1;
        stA.ro.z[2 * kD + tid] = mu2;
        stA.ro.z[3 * kD + tid] = 0.50f * (stA.macro.mreg[12][tid] + stA.macro.mreg[13][tid]);
        stA.ro.z[4 * kD + tid] = stA.macro.mreg[14][tid];
        stA.ro.z[5 * kD + tid] = s_mglb[tid];
        if (has_std) {
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
            for (int c = 0; c < 4; ++c) {
                const float d0 = stA.macro.mreg[c][tid] - mu0;     v0 += d0 * d0;
                const float d1 = stA.macro.mreg[4 + c][tid] - mu1; v1 += d1 * d1;
                const float d2 = stA.macro.mreg[8 + c][tid] - mu2; v2 += d2 * d2;
            }
            stA.ro.z[6 * kD + tid] = sqrt(0.25f * v0 + 1e-6f);
            stA.ro.z[7 * kD + tid] = sqrt(0.25f * v1 + 1e-6f);
            stA.ro.z[8 * kD + tid] = sqrt(0.25f * v2 + 1e-6f);
        }
    }
    if (has_mnorm && tid < kMnormDim) stA.ro.z[mnorm_off + tid] = s_mnorm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // stA.macro.mreg (0..4319) is now DEAD!

    // Step 3b: M_fin @ B_pol^T + float4-Vectorized Value Projection V_thin @ z!
    if (pol_ctx_mode != 0) {
        device const half* B_pol_h = wh + wo.h_bpol;
        const uint n0 = wid * 8;
        simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0; k0 < kD; k0 += 8) {
            simdgroup_half8x8 ma0, ma1, mb;
            simdgroup_load(ma0, s_mreg_h + 0 * kD + k0, kD);
            simdgroup_load(ma1, s_mreg_h + 8 * kD + k0, kD);
            simdgroup_load(mb,  B_pol_h + n0 * kD + k0, kD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c0, ma0, mb, c0);
            simdgroup_multiply_accumulate(c1, ma1, mb, c1);
        }
        simdgroup_store(c0, &stA.ro.mfin_b[0][n0], kRpbPad);
        simdgroup_store(c1, &stA.ro.mfin_b[8][n0], kRpbPad);
    }
    {
        const int vf4 = val_feat >> 2;
        threadgroup const float4* z4 = reinterpret_cast<threadgroup const float4*>(stA.ro.z);
        device const float* V_thin = wf + wo.f_vthin;
        for (int r = int(wid); r < R_v; r += 4) {
            float acc = 0.0f;
            device const float4* vr4 = reinterpret_cast<device const float4*>(V_thin + r * val_feat);
            for (int f4 = int(lane); f4 < vf4; f4 += 32) acc += dot(vr4[f4], z4[f4]);
            acc = simd_sum(acc);
            if (lane == 0) s_u_val[r] = acc;
        }
        if (has_vmar && wo.mar_blend > 0.0f) {
            device const float* V_mar = wf + wo.f_vmar;
            for (int r = int(wid); r < R_m; r += 4) {
                float am = 0.0f;
                device const float4* mr4 = reinterpret_cast<device const float4*>(V_mar + r * val_feat);
                for (int f4 = int(lane); f4 < vf4; f4 += 32) am += dot(mr4[f4], z4[f4]);
                am = simd_sum(am);
                if (lane == 0) s_u_mar[r] = am;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3c: Policy Region Projections + Phase Gain s_sc + Global u_val s_pmfin!
    device const float* Cp_qin    = wf + wo.f_cp_qin;
    device const float* Cp_qout   = wf + wo.f_cp_qout;
    device const float* Cp_e      = wf + wo.f_cp_e;
    device const float* Cp_dc     = wf + wo.f_cp_dc;
    device const float* alpha_reg = wf + wo.f_alpha_reg;
    for (int idx = int(tid); idx < 4 * pol_hid; idx += 128) {
        const int q = idx / pol_hid, j = idx % pol_hid;
        device const float4* cqi4 = reinterpret_cast<device const float4*>(Cp_qin  + j * kRpbPad);
        device const float4* cqo4 = reinterpret_cast<device const float4*>(Cp_qout + j * kRpbPad);
        device const float4* ce4  = reinterpret_cast<device const float4*>(Cp_e    + j * kRpbPad);
        device const float4* cdc4 = reinterpret_cast<device const float4*>(Cp_dc   + j * kRpbPad);
        threadgroup const half4* raw_q  = reinterpret_cast<threadgroup const half4*>(s_mraw_b + q * kRpbPad);
        threadgroup const half4* raw_qo = reinterpret_cast<threadgroup const half4*>(s_mraw_b + (4 + q) * kRpbPad);
        threadgroup const half4* raw_e  = reinterpret_cast<threadgroup const half4*>(s_mraw_b + (8 + q) * kRpbPad);
        threadgroup const half4* raw_dc = reinterpret_cast<threadgroup const half4*>(s_mraw_b + (12 + q) * kRpbPad);
        const int rpb4 = wo.R_pb >> 2;
        float aq = 0.0f, ae = 0.0f, adc = 0.0f;
        if (pol_ctx_mode == 0) {
            for (int r4 = 0; r4 < rpb4; ++r4) {
                aq += dot(cqi4[r4], float4(raw_q[r4])) + dot(cqo4[r4], float4(raw_qo[r4]));
                ae += dot(ce4[r4],  float4(raw_e[r4]));
                if (q < 3) adc += dot(cdc4[r4], float4(raw_dc[r4]));
            }
        } else {
            threadgroup const float4* fin_q  = reinterpret_cast<threadgroup const float4*>(stA.ro.mfin_b[q]);
            threadgroup const float4* fin_qo = reinterpret_cast<threadgroup const float4*>(stA.ro.mfin_b[4 + q]);
            threadgroup const float4* fin_e  = reinterpret_cast<threadgroup const float4*>(stA.ro.mfin_b[8 + q]);
            threadgroup const float4* fin_dc = reinterpret_cast<threadgroup const float4*>(stA.ro.mfin_b[12 + q]);
            const float a0 = alpha_reg[0 * pol_hid + j];
            const float a1 = alpha_reg[1 * pol_hid + j];
            const float a2 = alpha_reg[2 * pol_hid + j];
            const float a3 = alpha_reg[3 * pol_hid + j];
            const float o0 = 1.0f - a0, o1 = 1.0f - a1, o2 = 1.0f - a2, o3 = 1.0f - a3;
            for (int r4 = 0; r4 < rpb4; ++r4) {
                aq += dot(cqi4[r4], o0 * float4(raw_q[r4])  + a0 * fin_q[r4])
                    + dot(cqo4[r4], o1 * float4(raw_qo[r4]) + a1 * fin_qo[r4]);
                ae += dot(ce4[r4],  o2 * float4(raw_e[r4])  + a2 * fin_e[r4]);
                if (q < 3) adc += dot(cdc4[r4], o3 * float4(raw_dc[r4]) + a3 * fin_dc[r4]);
            }
        }
        stA.ro.pq[q][j] = aq;
        stA.ro.pe[q][j] = ae;
        if (q < 3) stA.ro.pdc[q][j] = adc;
    }
    if (int(tid) < pol_hid) {
        device const float* W_pfg = wf + wo.f_wpfg;
        float fg = 0.0f;
        for (int p = 0; p < kPhaseDim; ++p) fg += W_pfg[tid * kPhaseDim + p] * s_phi[p];
        s_sc[tid] = 1.0f + tanh(fg);
        if (has_uval) {
            device const float* W_pmfin = wf + wo.f_wpmfin;
            float uv = 0.0f;
            for (int r = 0; r < R_v; ++r) uv += W_pmfin[tid * R_v + r] * s_u_val[r];
            s_pmfin[tid] = uv;
        } else {
            s_pmfin[tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 4: Threads 0..63 compute 64 square logits while Thread 64 computes Value + Pass Logit!
    if (tid < 64) {
        device const float* dfi     = ded_feat + size_t(b * 64 + tid) * kHopfFeats;
        device const float* W_pskip = wf + wo.f_wpskip;
        device const float* b_p1    = wf + wo.f_bp1;
        device const float* W_p2    = wf + wo.f_wp2;
        const float sk0 = dfi[8], sk1 = dfi[11], sk2 = dfi[14], sk3 = dfi[15], sk4 = dfi[17];
        const int qi = int(geo.sq_q_idx[tid]);
        const int ec = int(geo.sq_e_cnt[tid]),  e0 = int(geo.sq_e_idx[tid][0]) - 8,   e1 = int(geo.sq_e_idx[tid][1]) - 8;
        const int dc = int(geo.sq_dc_cnt[tid]), d0 = int(geo.sq_dc_idx[tid][0]) - 12, d1 = int(geo.sq_dc_idx[tid][1]) - 12;

        float lg = wf[wo.f_bp2];
        for (int j = 0; j < pol_hid; ++j) {
            device const float* wps = W_pskip + j * kPolSkip;
            float u = b_p1[j] + float(s_pself[tid * 20 + j]) + s_pmfin[j]
                    + wps[0] * sk0 + wps[1] * sk1 + wps[2] * sk2 + wps[3] * sk3 + wps[4] * sk4;
            if (qi >= 0) u += stA.ro.pq[qi][j];
            if (ec == 1) u += stA.ro.pe[e0][j];
            else if (ec == 2) u += 0.5f * (stA.ro.pe[e0][j] + stA.ro.pe[e1][j]);
            if (dc == 1) u += stA.ro.pdc[d0][j];
            else if (dc == 2) u += 0.5f * (stA.ro.pdc[d0][j] + stA.ro.pdc[d1][j]);
            const float z = s_sc[j] * u;
            lg += W_p2[j] * mtl_silu(z);
        }
        logits_out[b * 65 + tid] = lg - wo.alpha_leg * mtl_sp(-s_zleg[tid]);
    } else if (tid == 64) {
        device const float* W_vp   = wf + wo.f_wvp;
        device const float* W_vphi = wf + wo.f_wvphi;
        device const float* W_mp   = wf + wo.f_wmp;
        device const float* W_mphi = wf + wo.f_wmphi;
        float vr = wf[wo.f_bv2];
        for (int p = 0; p < kPhaseDim; ++p) vr += W_vphi[p] * s_phi[p];
        float mr = wf[wo.f_bm2];
        if (wo.mar_blend > 0.0f) {
            for (int p = 0; p < kPhaseDim; ++p) mr += W_mphi[p] * s_phi[p];
        }
        for (int r = 0; r < R_v; ++r) {
            device const float* vp = W_vp + r * (1 + kPhaseDim);
            float wv = vp[0];
            for (int p = 0; p < kPhaseDim; ++p) wv += vp[1 + p] * s_phi[p];
            vr += wv * s_u_val[r];
            if (has_vfilm) {
                device const float* wfgr = wf + wo.f_wvfg + r * kPhaseDim;
                device const float* wfbr = wf + wo.f_wvfb + r * kPhaseDim;
                float fg = 0.0f, fb = 0.0f;
                for (int p = 0; p < kPhaseDim; ++p) { fg += wfgr[p] * s_phi[p]; fb += wfbr[p] * s_phi[p]; }
                const float zr = (1.0f + tanh(fg)) * s_u_val[r] + fb;
                const float hr = mtl_silu(zr);
                vr += wf[wo.f_wv2r + r] * hr;
                if (has_mfilm && wo.mar_blend > 0.0f) mr += wf[wo.f_wm2r + r] * hr;
            }
        }
        if (wo.mar_blend > 0.0f) {
            for (int r = 0; r < R_m; ++r) {
                device const float* mp = W_mp + r * (1 + kPhaseDim);
                float wm = mp[0];
                for (int p = 0; p < kPhaseDim; ++p) wm += mp[1 + p] * s_phi[p];
                const float um = has_vmar ? s_u_mar[r] : s_u_val[r];
                mr += wm * um;
            }
        }
        float v_out = tanh(vr);
        if (wo.mar_blend > 0.0f) {
            const float m_val = tanh(tanh(mr) * (64.0f / wo.mar_scale));
            v_out = (1.0f - wo.mar_blend) * v_out + wo.mar_blend * m_val;
        }
        val_out[b] = v_out;
        device const float* w_pass = wf + wo.f_wpass;
        float plg = wf[wo.f_bpass];
        for (int d = 0; d < kD; ++d) plg += w_pass[d] * s_mglb[d];
        logits_out[b * 65 + 64] = plg;
    }
}

// =============================================================================
// GPU-Resident Single-Tree MCTS Kernels (Unified Memory, Zero Copy Overhead!)
// =============================================================================
inline uint d_hash_board(ulong my, ulong opp) {
    ulong h = my * 0x9e3779b97f4a7c15UL ^ (opp * 0xbf58476d1ce4e5b9UL);
    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9UL;
    h ^= h >> 27; h *= 0x94d049bb133111ebUL;
    h ^= h >> 31;
    return uint(h) & uint(kCacheMask);
}

inline void d_init_node_simd(
    device ulong* t_my, device ulong* t_opp, device uchar* t_num_moves, device uchar* t_is_term,
    device atomic<int>* t_node_state, device uchar* t_moves, device atomic<int>* t_child,
    device MctsEdge* t_edges, device atomic<int>* t_node_n, device atomic<int>* t_node_done,
    device atomic<float>* t_node_w, device float* t_node_v, device float* t_term_val,
    int nid, ulong m, ulong o, uint lane)
{
    const size_t base = size_t(nid) * kMaxMoves;
    int nm = 0;
    int state_init = 0;
    if (lane == 0) {
        t_my[nid] = m; t_opp[nid] = o;
        atomic_store_explicit(&t_node_n[nid], 0, memory_order_relaxed);
        atomic_store_explicit(&t_node_done[nid], 0, memory_order_relaxed);
        atomic_store_explicit(&t_node_w[nid], 0.0f, memory_order_relaxed);
        t_node_v[nid] = 0.0f;
        const ulong leg = d_legal_bb(m, o);
        if (leg != 0UL) {
            t_is_term[nid] = 0;
            int cnt = 0;
            ulong rem = leg;
            while (rem && cnt < kMaxMoves) {
                const int sq = int(ctz(rem)); rem &= rem - 1UL;
                t_moves[base + cnt] = uchar(sq);
                ++cnt;
            }
            t_num_moves[nid] = uchar(cnt);
            nm = cnt;
        } else if (d_legal_bb(o, m) != 0UL) {
            t_is_term[nid] = 0;
            t_num_moves[nid] = 1;
            t_moves[base] = 64;
            nm = 1;
        } else {
            t_is_term[nid] = 1;
            state_init = 2;
            t_num_moves[nid] = 0;
            const int diff = int(popcount(m)) - int(popcount(o));
            t_term_val[nid] = (diff > 0) ? 1.0f : ((diff < 0) ? -1.0f : 0.0f);
            t_node_v[nid]   = t_term_val[nid];
            nm = 0;
        }
    }
    nm = simd_shuffle(nm, 0);
    if (int(lane) < nm) {
        atomic_store_explicit(&t_child[base + lane], -1, memory_order_relaxed);
        t_edges[base + lane].prior = 0.0f;
        atomic_store_explicit(&t_edges[base + lane].w, 0.0f, memory_order_relaxed);
        atomic_store_explicit(&t_edges[base + lane].n, 0, memory_order_relaxed);
        atomic_store_explicit(&t_edges[base + lane].vl, 0, memory_order_relaxed);
    }
    if (int(lane) + 32 < nm) {
        atomic_store_explicit(&t_child[base + lane + 32], -1, memory_order_relaxed);
        t_edges[base + lane + 32].prior = 0.0f;
        atomic_store_explicit(&t_edges[base + lane + 32].w, 0.0f, memory_order_relaxed);
        atomic_store_explicit(&t_edges[base + lane + 32].n, 0, memory_order_relaxed);
        atomic_store_explicit(&t_edges[base + lane + 32].vl, 0, memory_order_relaxed);
    }
    // All node fields/edges are written by this simdgroup before the barrier;
    // the relaxed state store (and the caller's relaxed child-pointer store for
    // non-root nodes) is published after the device fence and consumed after a
    // matching simdgroup_barrier(mem_flags::mem_device) in the reader.
    simdgroup_barrier(mem_flags::mem_device);
    if (lane == 0) atomic_store_explicit(&t_node_state[nid], state_init, memory_order_relaxed);
    // Fence the relaxed state store before callers publish t_child / t_parent.
    simdgroup_barrier(mem_flags::mem_device);
}

inline void d_expand_from_logits_simd(
    device const uchar* t_num_moves, device const uchar* t_moves,
    device MctsEdge* t_edges, device float* t_node_v, device atomic<int>* t_node_state,
    int nid, device const float* lg, float val, uint lane, float inv_pol_temp)
{
    const int nm = int(t_num_moves[nid]);
    const size_t base = size_t(nid) * kMaxMoves;
    if (nm <= 0) {
        if (lane == 0) t_node_v[nid] = val;
        simdgroup_barrier(mem_flags::mem_device);
        if (lane == 0) atomic_store_explicit(&t_node_state[nid], 2, memory_order_relaxed);
        simdgroup_barrier(mem_flags::mem_device);
        return;
    }
    if (lane == 0) t_node_v[nid] = val;
    if (nm == 1) {
        if (lane == 0) t_edges[base].prior = 1.0f;
        simdgroup_barrier(mem_flags::mem_device);
        if (lane == 0) atomic_store_explicit(&t_node_state[nid], 2, memory_order_relaxed);
        simdgroup_barrier(mem_flags::mem_device);
        return;
    }
    float v0 = -1e30f, v1 = -1e30f;
    if (int(lane) < nm)      v0 = lg[t_moves[base + lane]];
    if (int(lane) + 32 < nm) v1 = lg[t_moves[base + lane + 32]];
    const float mx = simd_max(max(v0, v1));
    const float sc = kLog2E * inv_pol_temp;
    const float e0 = (int(lane) < nm)      ? exp2((v0 - mx) * sc) : 0.0f;
    const float e1 = (int(lane) + 32 < nm) ? exp2((v1 - mx) * sc) : 0.0f;
    const float sm = simd_sum(e0 + e1);
    const float inv = 1.0f / max(sm, 1e-12f);
    if (int(lane) < nm)      t_edges[base + lane].prior      = e0 * inv;
    if (int(lane) + 32 < nm) t_edges[base + lane + 32].prior = e1 * inv;
    simdgroup_barrier(mem_flags::mem_device);
    // Publish state=2 only after the device fence so any simdgroup that loads
    // state==2 and fences with mem_device sees t_node_v and all edge priors.
    if (lane == 0) atomic_store_explicit(&t_node_state[nid], 2, memory_order_relaxed);
    simdgroup_barrier(mem_flags::mem_device);
}

kernel void k_mcts_reset_root_mtl(
    device MctsCtrl*      ctrl        [[buffer(0)]],
    constant MctsResetParams& rp      [[buffer(1)]],
    device ulong*         t_my        [[buffer(2)]],
    device ulong*         t_opp       [[buffer(3)]],
    device uchar*         t_num_moves [[buffer(4)]],
    device uchar*         t_is_term   [[buffer(5)]],
    device atomic<int>*   t_node_state[[buffer(6)]],
    device uchar*         t_moves     [[buffer(7)]],
    device atomic<int>*   t_child     [[buffer(8)]],
    device MctsEdge*      t_edges     [[buffer(9)]],
    device atomic<int>*   t_node_n    [[buffer(10)]],
    device atomic<int>*   t_node_done [[buffer(11)]],
    device atomic<float>* t_node_w    [[buffer(12)]],
    device float*         t_node_v    [[buffer(13)]],
    device float*         t_term_val  [[buffer(14)]],
    uint lane [[thread_index_in_threadgroup]])
{
    int need_init = 0;
    if (lane == 0) {
        ctrl->max_sims  = rp.max_sims;
        atomic_store_explicit(&ctrl->total_sims, 0, memory_order_relaxed);
        atomic_store_explicit(&ctrl->cache_hits, 0, memory_order_relaxed);
        atomic_store_explicit(&ctrl->batch_n, 0, memory_order_relaxed);
        atomic_store_explicit(&ctrl->ce_n, 0, memory_order_relaxed);
        ctrl->batch_cnt = 0;
        ctrl->batch_sum = 0;
        atomic_store_explicit(&ctrl->done_flag, 0, memory_order_relaxed);

        bool reused = false;
        const int used = atomic_load_explicit(&ctrl->node_cnt, memory_order_relaxed);
        if (rp.reuse_if_match && used > 0 && used < (kMaxNodes * 7) / 8) {
            const int r = ctrl->root_id;
            if (r >= 0 && r < kMaxNodes) {
                if (t_my[r] == rp.my && t_opp[r] == rp.opp) reused = true;
                else {
                    const int nm = int(t_num_moves[r]);
                    for (int k = 0; k < nm && !reused; ++k) {
                        const int c1 = atomic_load_explicit(&t_child[size_t(r) * kMaxMoves + k], memory_order_relaxed);
                        if (c1 < 0 || c1 >= kMaxNodes) continue;
                        if (t_my[c1] == rp.my && t_opp[c1] == rp.opp) { ctrl->root_id = c1; reused = true; break; }
                        const int nm2 = int(t_num_moves[c1]);
                        for (int j = 0; j < nm2 && !reused; ++j) {
                            const int c2 = atomic_load_explicit(&t_child[size_t(c1) * kMaxMoves + j], memory_order_relaxed);
                            if (c2 < 0 || c2 >= kMaxNodes) continue;
                            if (t_my[c2] == rp.my && t_opp[c2] == rp.opp) { ctrl->root_id = c2; reused = true; break; }
                        }
                    }
                }
            }
        }
        if (!reused) {
            ctrl->root_id = 0;
            atomic_store_explicit(&ctrl->node_cnt, 1, memory_order_relaxed);
            need_init = 1;
        }
    }
    need_init = simd_shuffle(need_init, 0);
    if (need_init) {
        d_init_node_simd(t_my, t_opp, t_num_moves, t_is_term, t_node_state, t_moves, t_child,
                         t_edges, t_node_n, t_node_done, t_node_w, t_node_v, t_term_val,
                         0, rp.my, rp.opp, lane);
    }
}

kernel void k_mcts_prep_batch_mtl(device MctsCtrl* ctrl [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    if (tid != 0) return;
    // Host inserts memoryBarrierWithScope(MTLBarrierScopeBuffers) between the
    // prep, select, forward, expand, and cache-expand dispatches in one encoder.
    atomic_store_explicit(&ctrl->batch_n, 0, memory_order_relaxed);
    atomic_store_explicit(&ctrl->ce_n, 0, memory_order_relaxed);
    atomic_store_explicit(&ctrl->sel_tries, 0, memory_order_relaxed);
    if (atomic_load_explicit(&ctrl->done_flag, memory_order_relaxed)) return;
    const int ms = ctrl->max_sims;
    if (ms > 0 && atomic_load_explicit(&ctrl->total_sims, memory_order_relaxed) >= ms) {
        atomic_store_explicit(&ctrl->done_flag, 1, memory_order_relaxed);
        return;
    }
    if (atomic_load_explicit(&ctrl->node_cnt, memory_order_relaxed) >= kMaxNodes - kMaxBatch - 16) {
        atomic_store_explicit(&ctrl->done_flag, 1, memory_order_relaxed);
    }
}

// Single-Threadgroup Multi-SIMDgroup Coherent PUCT Selection
// (host launches up to 16 simdgroups = 512 threads; s_pn/s_pe are sized for 16).
// Cross-simdgroup visibility uses relaxed atomics + explicit device fences:
//   - t_child / t_node_state stores occur after simdgroup_barrier(mem_device)
//   - readers fence with simdgroup_barrier(mem_device) after the relaxed load
//     and before touching node payload fields or edge priors
//   - select never mutates tree payloads for cache hits; it only enqueues them
//     into ce_* buffers for k_mcts_cache_expand_mtl in a later dispatch.
kernel void k_mcts_select_mtl(
    device MctsCtrl*           ctrl        [[buffer(0)]],
    constant MctsSelectParams& sp          [[buffer(1)]],
    device ulong*              t_my        [[buffer(2)]],
    device ulong*              t_opp       [[buffer(3)]],
    device uchar*              t_num_moves [[buffer(4)]],
    device uchar*              t_is_term   [[buffer(5)]],
    device atomic<int>*        t_node_state[[buffer(6)]],
    device uchar*              t_moves     [[buffer(7)]],
    device atomic<int>*        t_child     [[buffer(8)]],
    device MctsEdge*           t_edges     [[buffer(9)]],
    device atomic<int>*        t_node_n    [[buffer(10)]],
    device atomic<int>*        t_node_done [[buffer(11)]],
    device atomic<float>*      t_node_w    [[buffer(12)]],
    device float*              t_node_v    [[buffer(13)]],
    device float*              t_term_val  [[buffer(14)]],
    device int*                leaf_node   [[buffer(15)]],
    device int*                path_len    [[buffer(16)]],
    device int*                path_node   [[buffer(17)]],
    device uchar*              path_edge   [[buffer(18)]],
    device ulong*              batch_my    [[buffer(19)]],
    device ulong*              batch_opp   [[buffer(20)]],
    device const MctsEvalCacheEntry* cache [[buffer(21)]],
    device atomic<uint>*       cache_lock  [[buffer(22)]],
    device int*                ce_node     [[buffer(23)]],
    device int*                ce_h        [[buffer(24)]],
    device int*                ce_path_len [[buffer(25)]],
    device int*                ce_path_node[[buffer(26)]],
    device uchar*              ce_path_edge[[buffer(27)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (atomic_load_explicit(&ctrl->done_flag, memory_order_relaxed)) return;
    const int root = ctrl->root_id;
    const int max_sims = ctrl->max_sims;

    threadgroup int   s_root_unexp;
    threadgroup int   s_pn[16][kMaxDepth];   // 5.12 KB (supports up to 16 simdgroups = 512 threads)
    threadgroup uchar s_pe[16][kMaxDepth];   // 1.28 KB
    if (tid == 0) {
        s_root_unexp = (atomic_load_explicit(&t_node_state[root], memory_order_relaxed) == 0 && t_is_term[root] == 0) ? 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_root_unexp) {
        if (tid == 0) {
            if (mtl_cas_int(&t_node_state[root], 0, 1) == 0) {
                const int slot = atomic_fetch_add_explicit(&ctrl->batch_n, 1, memory_order_relaxed);
                leaf_node[slot] = root; path_len[slot] = 0;
                batch_my[slot] = t_my[root]; batch_opp[slot] = t_opp[root];
            }
        }
        return;
    }

    threadgroup int*   p_nodes = s_pn[wid];
    threadgroup uchar* p_edges = s_pe[wid];
    const int root_done = atomic_load_explicit(&t_node_done[root], memory_order_relaxed);
    const int eff_B     = min(sp.B_target, max(12, (root_done >> 2) + 12));
    const int max_tries = eff_B * 5 + 48;

    for (;;) {
        int go = 0;
        if (lane == 0) {
            const int bn = atomic_load_explicit(&ctrl->batch_n, memory_order_relaxed);
            const int ts = atomic_load_explicit(&ctrl->total_sims, memory_order_relaxed);
            if (bn < eff_B && (max_sims <= 0 || (ts + bn) < max_sims)) {
                if (atomic_fetch_add_explicit(&ctrl->sel_tries, 1, memory_order_relaxed) < max_tries) go = 1;
            }
        }
        go = simd_shuffle(go, 0);
        if (!go) break;

        int cur = root;
        int depth = 0;
        int abort_flag = 0;

        while (depth < kMaxDepth) {
            // Uniform state load (lane 0 broadcasts) followed by a device fence so
            // all lanes agree on loop control and see published payload/priors.
            int st = 0;
            if (lane == 0) st = atomic_load_explicit(&t_node_state[cur], memory_order_relaxed);
            st = simd_shuffle(st, 0);
            simdgroup_barrier(mem_flags::mem_device);
            if (st != 2 || t_is_term[cur]) break;

            const int nm     = int(t_num_moves[cur]);
            const int tot_n  = atomic_load_explicit(&t_node_n[cur], memory_order_relaxed);
            const int done_n = atomic_load_explicit(&t_node_done[cur], memory_order_relaxed);
            const float pq   = (done_n > 0) ? (atomic_load_explicit(&t_node_w[cur], memory_order_relaxed) / float(done_n))
                                            : t_node_v[cur];
            const float fpu    = clamp(pq - sp.fpu_red, -1.0f, 1.0f);
            const float sqrt_n = sqrt(float(max(1, tot_n)));
            const size_t base  = size_t(cur) * kMaxMoves;

            float best_sc = -1e30f;
            int   best_k  = -1;
            if (int(lane) < nm) {
                const float pr = t_edges[base + lane].prior;
                const float ew = atomic_load_explicit(&t_edges[base + lane].w, memory_order_relaxed);
                const int   en = atomic_load_explicit(&t_edges[base + lane].n, memory_order_relaxed);
                const int  evl = atomic_load_explicit(&t_edges[base + lane].vl, memory_order_relaxed);
                const int   nv = en + evl;
                const float q  = (en > 0) ? ((ew - sp.vl_weight * float(evl)) / float(nv)) : ((evl > 0) ? -1.0f : fpu);
                best_sc = q + sp.c_puct * pr * sqrt_n / (1.0f + float(nv));
                best_k  = int(lane);
            }
            if (int(lane) + 32 < nm) {
                const int k2 = int(lane) + 32;
                const float pr = t_edges[base + k2].prior;
                const float ew = atomic_load_explicit(&t_edges[base + k2].w, memory_order_relaxed);
                const int   en = atomic_load_explicit(&t_edges[base + k2].n, memory_order_relaxed);
                const int  evl = atomic_load_explicit(&t_edges[base + k2].vl, memory_order_relaxed);
                const int   nv = en + evl;
                const float q  = (en > 0) ? ((ew - sp.vl_weight * float(evl)) / float(nv)) : ((evl > 0) ? -1.0f : fpu);
                const float sc2 = q + sp.c_puct * pr * sqrt_n / (1.0f + float(nv));
                if (sc2 > best_sc) { best_sc = sc2; best_k = k2; }
            }
            for (ushort off = 16; off > 0; off >>= 1) {
                const float o_sc = simd_shuffle_xor(best_sc, off);
                const int   o_k  = simd_shuffle_xor(best_k,  off);
                if (o_sc > best_sc || (o_sc == best_sc && o_k < best_k)) { best_sc = o_sc; best_k = o_k; }
            }
            const int chosen = simd_shuffle(best_k, 0);
            if (chosen < 0) { abort_flag = 1; break; }

            int nxt = -1;
            int init_child = 0;
            ulong nm_bb = 0UL, no_bb = 0UL;
            if (lane == 0) {
                p_nodes[depth] = cur;
                p_edges[depth] = uchar(chosen);
                const size_t eidx = base + chosen;
                atomic_fetch_add_explicit(&t_edges[eidx].vl, 1, memory_order_relaxed);
                atomic_fetch_add_explicit(&t_node_n[cur], 1, memory_order_relaxed);

                nxt = atomic_load_explicit(&t_child[eidx], memory_order_relaxed);
                if (nxt == -1) {
                    const int prev = mtl_cas_int(&t_child[eidx], -1, -2);
                    if (prev == -1) {
                        const int nc = atomic_fetch_add_explicit(&ctrl->node_cnt, 1, memory_order_relaxed);
                        if (nc < kMaxNodes) {
                            nxt = nc;
                            init_child = 1;
                            const ulong cm = t_my[cur], co = t_opp[cur];
                            const int mv = int(t_moves[eidx]);
                            if (mv == 64) { nm_bb = co; no_bb = cm; }
                            else {
                                const ulong fl = d_flips_only(cm, co, mv);
                                nm_bb = co & ~fl;
                                no_bb = cm | (1UL << mv) | fl;
                            }
                        } else {
                            atomic_store_explicit(&t_child[eidx], -1, memory_order_relaxed);
                            abort_flag = 1;
                        }
                    } else if (prev >= 0) {
                        nxt = prev;
                    } else {
                        abort_flag = 1;
                    }
                } else if (nxt == -2) {
                    abort_flag = 1;
                }
            }
            abort_flag = simd_shuffle(abort_flag, 0);
            if (abort_flag) { ++depth; break; }
            init_child = simd_shuffle(init_child, 0);
            nxt        = simd_shuffle(nxt, 0);
            if (init_child) {
                nm_bb = simd_bcast_u64(nm_bb, 0);
                no_bb = simd_bcast_u64(no_bb, 0);
                d_init_node_simd(t_my, t_opp, t_num_moves, t_is_term, t_node_state, t_moves, t_child,
                                 t_edges, t_node_n, t_node_done, t_node_w, t_node_v, t_term_val,
                                 nxt, nm_bb, no_bb, lane);
                // Publish the fully initialized child node after d_init's device barrier.
                if (lane == 0) atomic_store_explicit(&t_child[base + chosen], nxt, memory_order_relaxed);
            }
            // Fence after loading/publishing nxt from t_child and before the next
            // traversal iteration reads t_node_state[cur].
            simdgroup_barrier(mem_flags::mem_device);
            cur = nxt;
            ++depth;
        }

        int cache_probe = 0;
        uint cache_probe_h = 0u;
        uint cache_probe_lk = 0u;
        // Device fence after traversal: orders relaxed child/state loads before
        // reading terminal fields or the cache lock/payload below.
        simdgroup_barrier(mem_flags::mem_device);
        if (lane == 0) {
            if (abort_flag) {
                for (int d = depth - 1; d >= 0; --d) {
                    const size_t eidx = size_t(p_nodes[d]) * kMaxMoves + p_edges[d];
                    atomic_fetch_add_explicit(&t_edges[eidx].vl, -1, memory_order_relaxed);
                    atomic_fetch_add_explicit(&t_node_n[p_nodes[d]], -1, memory_order_relaxed);
                }
            } else if (t_is_term[cur]) {
                float v = t_term_val[cur];
                atomic_fetch_add_explicit(&t_node_done[cur], 1, memory_order_relaxed);
                atomic_fetch_add_explicit(&t_node_w[cur], v, memory_order_relaxed);
                for (int d = depth - 1; d >= 0; --d) {
                    v = -v;
                    const int pn = p_nodes[d];
                    const size_t eidx = size_t(pn) * kMaxMoves + p_edges[d];
                    atomic_fetch_add_explicit(&t_edges[eidx].vl, -1, memory_order_relaxed);
                    atomic_fetch_add_explicit(&t_edges[eidx].n,   1, memory_order_relaxed);
                    atomic_fetch_add_explicit(&t_edges[eidx].w,   v, memory_order_relaxed);
                    atomic_fetch_add_explicit(&t_node_done[pn],   1, memory_order_relaxed);
                    atomic_fetch_add_explicit(&t_node_w[pn],      v, memory_order_relaxed);
                }
                atomic_fetch_add_explicit(&ctrl->total_sims, 1, memory_order_relaxed);
            } else {
                const int prev = mtl_cas_int(&t_node_state[cur], 0, 1);
                if (prev == 0) {
                    const ulong lm = t_my[cur], lo = t_opp[cur];
                    const uint h = d_hash_board(lm, lo);
                    // Phase 1: load the cache lock state only; payload is read after
                    // a simdgroup device fence executed by every lane.
                    cache_probe = 1;
                    cache_probe_h = h;
                    cache_probe_lk = atomic_load_explicit(&cache_lock[h], memory_order_relaxed);
                } else {
                    for (int d = depth - 1; d >= 0; --d) {
                        const size_t eidx = size_t(p_nodes[d]) * kMaxMoves + p_edges[d];
                        atomic_fetch_add_explicit(&t_edges[eidx].vl, -1, memory_order_relaxed);
                        atomic_fetch_add_explicit(&t_node_n[p_nodes[d]], -1, memory_order_relaxed);
                    }
                }
            }
        }
        cache_probe = simd_shuffle(cache_probe, 0);
        cache_probe_h = simd_shuffle(cache_probe_h, 0);
        cache_probe_lk = simd_shuffle(cache_probe_lk, 0);
        // Fence between the relaxed cache-lock load and the immutable cache metadata
        // read (cache-hit expansion itself is deferred to k_mcts_cache_expand_mtl).
        simdgroup_barrier(mem_flags::mem_device);
        if (lane == 0 && cache_probe) {
            const ulong lm = t_my[cur], lo = t_opp[cur];
            const uint h = cache_probe_h;
            bool queued = false;
            if (cache_probe_lk == 2u && cache[h].my == lm && cache[h].opp == lo && (lm | lo) != 0UL) {
                const int ce_slot = atomic_fetch_add_explicit(&ctrl->ce_n, 1, memory_order_relaxed);
                if (ce_slot < eff_B) {
                    ce_node[ce_slot] = cur;
                    ce_h[ce_slot] = int(h);
                    ce_path_len[ce_slot] = depth;
                    for (int d = 0; d < depth; ++d) {
                        ce_path_node[ce_slot * kMaxDepth + d] = p_nodes[d];
                        ce_path_edge[ce_slot * kMaxDepth + d] = p_edges[d];
                    }
                    queued = true;
                } else {
                    atomic_fetch_add_explicit(&ctrl->ce_n, -1, memory_order_relaxed);
                }
            }
            if (!queued) {
                const int slot = atomic_fetch_add_explicit(&ctrl->batch_n, 1, memory_order_relaxed);
                if (slot < eff_B) {
                    leaf_node[slot] = cur;
                    path_len[slot]  = depth;
                    for (int d = 0; d < depth; ++d) {
                        path_node[slot * kMaxDepth + d] = p_nodes[d];
                        path_edge[slot * kMaxDepth + d] = p_edges[d];
                    }
                    batch_my[slot]  = lm;
                    batch_opp[slot] = lo;
                } else {
                    atomic_fetch_add_explicit(&ctrl->batch_n, -1, memory_order_relaxed);
                    atomic_store_explicit(&t_node_state[cur], 0, memory_order_relaxed);
                    for (int d = depth - 1; d >= 0; --d) {
                        const size_t eidx = size_t(p_nodes[d]) * kMaxMoves + p_edges[d];
                        atomic_fetch_add_explicit(&t_edges[eidx].vl, -1, memory_order_relaxed);
                        atomic_fetch_add_explicit(&t_node_n[p_nodes[d]], -1, memory_order_relaxed);
                    }
                }
            }
        }
    }
}

kernel void k_mcts_expand_backprop_mtl(
    device MctsCtrl*           ctrl        [[buffer(0)]],
    constant MctsSelectParams& sp          [[buffer(1)]],
    device const ulong*        t_my        [[buffer(2)]],
    device const ulong*        t_opp       [[buffer(3)]],
    device const uchar*        t_num_moves [[buffer(4)]],
    device const uchar*        t_is_term   [[buffer(5)]],
    device atomic<int>*        t_node_state[[buffer(6)]],
    device const uchar*        t_moves     [[buffer(7)]],
    device MctsEdge*           t_edges     [[buffer(8)]],
    device atomic<int>*        t_node_done [[buffer(9)]],
    device atomic<float>*      t_node_w    [[buffer(10)]],
    device float*              t_node_v    [[buffer(11)]],
    device const int*          leaf_node   [[buffer(12)]],
    device const int*          path_len    [[buffer(13)]],
    device const int*          path_node   [[buffer(14)]],
    device const uchar*        path_edge   [[buffer(15)]],
    device const float*        d_logits    [[buffer(16)]],
    device const float*        d_val       [[buffer(17)]],
    device MctsEvalCacheEntry* cache       [[buffer(18)]],
    device atomic<uint>*       cache_lock  [[buffer(19)]],
    uint b   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const int bn = atomic_load_explicit(&ctrl->batch_n, memory_order_relaxed);
    if (b == 0 && tid == 0 && bn > 0) {
        ctrl->batch_cnt += 1;
        ctrl->batch_sum += bn;
    }
    if (int(b) >= bn) return;
    const int nid = leaf_node[b];
    device const float* lg = d_logits + b * 65;
    const float val = d_val[b];

    threadgroup int s_got_lock;
    threadgroup int s_nid_state;
    // Uniform state consume: lane 0 loads relaxed node_state, both barriers are
    // executed by all 64 threads before reading t_is_term or node payload.
    if (tid == 0) s_nid_state = atomic_load_explicit(&t_node_state[nid], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup_barrier(mem_flags::mem_device);
    const int nid_state = s_nid_state;
    const bool need_exp = (nid_state == 1) && !t_is_term[nid];
    if (need_exp) {
        const ulong lm = t_my[nid], lo = t_opp[nid];
        const uint h = d_hash_board(lm, lo);
        // cache_lock: 0=empty, 1=writing (writer owns), 2=ready/immutable.
        if (tid == 0) s_got_lock = (mtl_cas_uint(&cache_lock[h], 0u, 1u) == 0u) ? 1 : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s_got_lock) {
            if (tid < 64) cache[h].logits[tid] = lg[tid];
            if (tid == 0) {
                cache[h].logits[64] = lg[64];
                cache[h].val = val;
                cache[h].my = lm;
                cache[h].opp = lo;
            }
            threadgroup_barrier(mem_flags::mem_device);
            // Publish the complete immutable entry only after all writers finish.
            if (tid == 0) atomic_store_explicit(&cache_lock[h], 2u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_device);
        }
        if (tid < 32) {
            d_expand_from_logits_simd(t_num_moves, t_moves, t_edges, t_node_v, t_node_state,
                                      nid, lg, val, tid, sp.inv_pol_temp);
        }
    }
    if (tid == 32) {
        const int plen = path_len[b];
        float v = val;
        atomic_fetch_add_explicit(&t_node_done[nid], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&t_node_w[nid], v, memory_order_relaxed);
        for (int d = plen - 1; d >= 0; --d) {
            v = -v;
            const int pn = path_node[b * kMaxDepth + d];
            const int pe = int(path_edge[b * kMaxDepth + d]);
            const size_t eidx = size_t(pn) * kMaxMoves + pe;
            atomic_fetch_add_explicit(&t_edges[eidx].vl, -1, memory_order_relaxed);
            atomic_fetch_add_explicit(&t_edges[eidx].n,   1, memory_order_relaxed);
            atomic_fetch_add_explicit(&t_edges[eidx].w,   v, memory_order_relaxed);
            atomic_fetch_add_explicit(&t_node_done[pn],   1, memory_order_relaxed);
            atomic_fetch_add_explicit(&t_node_w[pn],      v, memory_order_relaxed);
        }
        atomic_fetch_add_explicit(&ctrl->total_sims, 1, memory_order_relaxed);
    }
}

// Deferred cache-hit expansion/backprop dispatch. Select only enqueues cache hits
// into ce_* arrays; this separate barrier-separated dispatch mutates the node's
// priors/node_v and backprops, so a node's plain payload is never concurrently
// written while selectors can observe it.
kernel void k_mcts_cache_expand_mtl(
    device MctsCtrl* ctrl [[buffer(0)]],
    constant MctsSelectParams& sp [[buffer(1)]],
    device const uchar* t_num_moves [[buffer(2)]],
    device const uchar* t_moves [[buffer(3)]],
    device MctsEdge* t_edges [[buffer(4)]],
    device atomic<int>* t_node_state [[buffer(5)]],
    device atomic<int>* t_node_done [[buffer(6)]],
    device atomic<float>* t_node_w [[buffer(7)]],
    device float* t_node_v [[buffer(8)]],
    device const int* ce_node [[buffer(9)]],
    device const int* ce_h [[buffer(10)]],
    device const int* ce_path_len [[buffer(11)]],
    device const int* ce_path_node [[buffer(12)]],
    device const uchar* ce_path_edge [[buffer(13)]],
    device const MctsEvalCacheEntry* cache [[buffer(14)]],
    device atomic<uint>* cache_lock [[buffer(15)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const int n = atomic_load_explicit(&ctrl->ce_n, memory_order_relaxed);
    if (int(b) >= n) return;
    const int nid = ce_node[b];
    const int h = ce_h[b];
    threadgroup uint s_lk;
    threadgroup int s_nid_state;
    if (tid == 0) {
        s_lk = atomic_load_explicit(&cache_lock[h], memory_order_relaxed);
        s_nid_state = atomic_load_explicit(&t_node_state[nid], memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup_barrier(mem_flags::mem_device);
    if (s_lk != 2u || s_nid_state != 1) return;
    const float val = cache[h].val;
    if (tid < 32) {
        d_expand_from_logits_simd(t_num_moves, t_moves, t_edges, t_node_v, t_node_state,
                                  nid, cache[h].logits, val, tid, sp.inv_pol_temp);
    }
    if (tid == 32) {
        const int plen = ce_path_len[b];
        float v = val;
        atomic_fetch_add_explicit(&t_node_done[nid], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&t_node_w[nid], v, memory_order_relaxed);
        for (int d = plen - 1; d >= 0; --d) {
            v = -v;
            const int pn = ce_path_node[b * kMaxDepth + d];
            const int pe = int(ce_path_edge[b * kMaxDepth + d]);
            const size_t eidx = size_t(pn) * kMaxMoves + pe;
            atomic_fetch_add_explicit(&t_edges[eidx].vl, -1, memory_order_relaxed);
            atomic_fetch_add_explicit(&t_edges[eidx].n,   1, memory_order_relaxed);
            atomic_fetch_add_explicit(&t_edges[eidx].w,   v, memory_order_relaxed);
            atomic_fetch_add_explicit(&t_node_done[pn],   1, memory_order_relaxed);
            atomic_fetch_add_explicit(&t_node_w[pn],      v, memory_order_relaxed);
        }
        atomic_fetch_add_explicit(&ctrl->total_sims, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&ctrl->cache_hits, 1, memory_order_relaxed);
    }
}

kernel void k_mcts_root_snap_mtl(
    device MctsCtrl*        ctrl        [[buffer(0)]],
    device const uchar*     t_num_moves [[buffer(1)]],
    device MctsEdge*        t_edges     [[buffer(2)]],
    device atomic<int>*     t_node_done [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid != 0) return;
    const int root0 = ctrl->root_id;
    const int nm = int(t_num_moves[root0]);
    int n1 = -1, n2 = -1;
    float q1 = 0.0f, q2 = 0.0f;
    const int r_done = atomic_load_explicit(&t_node_done[root0], memory_order_relaxed);
    for (int k = 0; k < nm; ++k) {
        const size_t idx = size_t(root0) * kMaxMoves + k;
        const int en = atomic_load_explicit(&t_edges[idx].n, memory_order_relaxed);
        const float ew = atomic_load_explicit(&t_edges[idx].w, memory_order_relaxed);
        const float q = (en > 0) ? (ew / float(en)) : -2.0f;
        if (en > n1 || (en == n1 && q > q1)) { n2 = n1; q2 = q1; n1 = en; q1 = q; }
        else if (en > n2 || (en == n2 && q > q2)) { n2 = en; q2 = q; }
    }
    ctrl->snap.top1_n     = max(0, n1);
    ctrl->snap.top2_n     = max(0, n2);
    ctrl->snap.root_n     = r_done;
    ctrl->snap.total_sims = atomic_load_explicit(&ctrl->total_sims, memory_order_relaxed);
    ctrl->snap.top1_q     = q1;
    ctrl->snap.top2_q     = q2;
}

kernel void k_mcts_pick_best_mtl(
    device MctsCtrl*          ctrl        [[buffer(0)]],
    constant int&             use_lcb     [[buffer(1)]],
    device const uchar*       t_num_moves [[buffer(2)]],
    device const uchar*       t_moves     [[buffer(3)]],
    device const atomic<int>* t_child     [[buffer(4)]],
    device MctsEdge*          t_edges     [[buffer(5)]],
    device const float*       t_node_v    [[buffer(6)]],
    device const float*       t_term_val  [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid != 0) return;
    const int root0 = ctrl->root_id;
    const int nm = int(t_num_moves[root0]);
    if (nm <= 0) { ctrl->best_move = -1; ctrl->root_q = t_term_val[root0]; ctrl->pv_len = 0; return; }
    int tot_n[kMaxMoves];
    float tot_w[kMaxMoves];
    int max_n = 0;
    for (int k = 0; k < nm; ++k) {
        const size_t idx = size_t(root0) * kMaxMoves + k;
        tot_n[k] = atomic_load_explicit(&t_edges[idx].n, memory_order_relaxed);
        tot_w[k] = atomic_load_explicit(&t_edges[idx].w, memory_order_relaxed);
        max_n = max(max_n, tot_n[k]);
    }
    int best_k = 0, best_n = -1;
    float best_q = -1e30f;
    if (max_n <= 0) {
        float best_p = -1e30f;
        for (int k = 0; k < nm; ++k) {
            const float pr = t_edges[size_t(root0) * kMaxMoves + k].prior;
            if (pr > best_p) { best_p = pr; best_k = k; }
        }
        best_q = t_node_v[root0];
    } else if (use_lcb) {
        const int min_n = max(1, max_n >> 2);
        float best_lcb = -1e30f;
        for (int k = 0; k < nm; ++k) {
            if (tot_n[k] < min_n) continue;
            const float q = tot_w[k] / float(tot_n[k]);
            const float lcb = q - 1.25f * rsqrt(float(tot_n[k]));
            if (lcb > best_lcb || (lcb == best_lcb && tot_n[k] > best_n)) {
                best_lcb = lcb; best_q = q; best_n = tot_n[k]; best_k = k;
            }
        }
    } else {
        for (int k = 0; k < nm; ++k) {
            const float pr = t_edges[size_t(root0) * kMaxMoves + k].prior;
            const float q = (tot_n[k] > 0) ? (tot_w[k] / float(tot_n[k])) : (-1e6f + pr);
            if (tot_n[k] > best_n || (tot_n[k] == best_n && q > best_q)) { best_n = tot_n[k]; best_q = q; best_k = k; }
        }
    }
    const int mv = int(t_moves[size_t(root0) * kMaxMoves + best_k]);
    ctrl->best_move = (mv == 64) ? -1 : mv;
    ctrl->root_q    = best_q;

    int pvl = 0;
    ctrl->pv_moves[pvl++] = (mv == 64) ? -1 : mv;
    int cur = atomic_load_explicit(&t_child[size_t(root0) * kMaxMoves + best_k], memory_order_relaxed);
    while (cur >= 0 && cur < kMaxNodes && pvl < 8) {
        const int cnm = int(t_num_moves[cur]);
        if (cnm <= 0) break;
        int ck = -1, cn = 0;
        for (int k = 0; k < cnm; ++k) {
            const int en = atomic_load_explicit(&t_edges[size_t(cur) * kMaxMoves + k].n, memory_order_relaxed);
            if (en > cn) { cn = en; ck = k; }
        }
        if (ck < 0) break;
        const int cmv = int(t_moves[size_t(cur) * kMaxMoves + ck]);
        ctrl->pv_moves[pvl++] = (cmv == 64) ? -1 : cmv;
        cur = atomic_load_explicit(&t_child[size_t(cur) * kMaxMoves + ck], memory_order_relaxed);
    }
    ctrl->pv_len = pvl;
}
