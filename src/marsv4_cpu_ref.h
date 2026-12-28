// =============================================================================
// Mars v4 — Pure C++20 CPU Reference Evaluator (FP32 AVX2 + Exact FP64/Q1.15/INT8)
// Zero CUDA dependencies. Bit-exact LOMG v11 loader for Mars v4 H1/H2/H3/H4.
// =============================================================================
#pragma once

#include "othello8.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace marsv4::cpu {

using namespace marsv4::othello8;

constexpr float kUMaxS2    = 1.25f;  // Single-step Cayley SO(3) max |r| -> 2*atan(1.25) = 1.79 rad
constexpr int   kRayBins    = 36;
constexpr int   kAnaOps     = 11;    // 11 exact unprojected 64x64 UV/IR D4-equivariant operators (0 magic numbers!)
constexpr int   kGaugeLinks = 3;     // 3 pairwise-disjoint d>=2 matter-screened ray gauge links (opp, my, bichrome)
constexpr int   kOrbits     = 10;
constexpr int   kDedTiles  = 3;
constexpr int   kHopfFeats = 18;     // 18 Omega v1.1 feats (MarsV4 drops dead reg_owner & reg_shared_parity!)
constexpr int   kStages    = 2;
constexpr int   kQuadDim      = 3;   // Deg-2 quadratic empty-count basis [1, u, u^2]
constexpr int   kDiscPhaseDim = 10;  // 8 discrete channels phi[3..10] + can_grab_cor(11) + opp_grab_cor(12)!
constexpr int   kPhaseDim     = 13;  // 3 deg-2 quadratic + 10 discrete channels
constexpr int   kPolPhaseDim  = 12;  // Policy FiLM scale drops parity phi[3] -> phi[0,1,2,4..12]
constexpr int   kPolSkip      = 5;   // Direct skip into policy: df[8,11,14,15,17] (trimmed dead df[7,16]!)
constexpr int   kNumRegs      = 15;  // 4 Q_in + 4 Q_out + 4 edges + 2 diags + 1 center
constexpr int   kRegTypes     = 5;   // 0=Q_in, 1=Q_out, 2=Edge, 3=Diag, 4=Center
constexpr int   kMacroOrbs    = 44;  // 44 exact D4-equivariant directed pair orbits on the 15 Kadanoff regions!
constexpr int   kMaxKm        = 8;
constexpr int   kMaxK         = 16;  // Matches GPU engine max_K; checkpoint K1/K2 must be in [1, kMaxK]
constexpr int   kMaxPolHid    = 20;  // Supports pol_hid up to 20 (H3)
constexpr int   kMaxRv        = 8;
constexpr int   kMaxValFeat   = 672; // Supports up to 9*72 + 16 = 664 (H4 mean+std+mnorm)
constexpr int   kVcNodes      = 17;  // 15 Kadanoff regions + M_leg(15) + M_glb(16) (STACK-2 drops M_opp_leg!)
constexpr int   kVcChans      = 7;   // Q_in, Q_out, adj_Q_in, opp_Q_in, own_E, M_leg, M_glb (STACK-2 drops DC & M_opp_leg!)
constexpr int   kVcCorSlots = 6;     // Untied corner subring slots 0..5 (Q_in 0..2 + Q_out 3..5) for V-Cycle restrict
constexpr int   kNumSlots   = 17;    // 6 corner (3 inner + 3 outer!) + 4 edge + 4 diag + 3 center canonical slots
constexpr int   kMaxH      = 32;
constexpr int   kMaxD      = 96;


static uint8_t  h_sq_orbit[64];
static uint8_t  h_rel_bin[225];
static float    h_ana64[kAnaOps][4096];
static double   h_ana64_f64[kAnaOps][4096];
alignas(32) static float h_byte_mask_ps[256][8];  // 8 KB L1-resident LUT for branchless AVX2 gauge-link expansion!
static uint8_t  h_vc_idx[64][kVcChans][2];
static float    h_vc_wt[64][kVcChans][2];
static uint16_t h_bin_off[kRayBins + 1];
static uint16_t h_bin_pairs[4096];
static uint16_t h_orb_off[101];
static uint16_t h_orb_pairs[4096];
static uint8_t  h_reg_len[kNumRegs];
static uint8_t h_reg_sq[kNumRegs][16];
static uint8_t h_reg_slot[kNumRegs][16];
static uint8_t h_reg_type[kNumRegs];
static uint8_t h_macro_orb[kNumRegs][kNumRegs];
static int8_t  h_sq_q_idx[64];
static uint8_t h_sq_e_cnt[64];
static uint8_t h_sq_e_idx[64][2];
static uint8_t h_sq_dc_cnt[64];
static uint8_t h_sq_dc_idx[64][2];
// Per-TU once flag (internal linkage) matching the per-TU static geometry tables above.
static std::once_flag h_geo_init_flag;

static inline void InitHostGeoTables() {
    // Thread-safe one-time initialization (std::call_once retries if an exception is thrown).
    std::call_once(h_geo_init_flag, []() {
    for (int sq = 0; sq < 64; ++sq) {
        int r = sq >> 3, c = sq & 7;
        int a = std::min(r, 7 - r), b = std::min(c, 7 - c);
        if (a > b) std::swap(a, b);
        static constexpr int kRowOff[4] = {0, 4, 7, 9};
        h_sq_orbit[sq] = uint8_t(kRowOff[a] + (b - a));
    }
    bool bin_seen[kRayBins]{};
    int bin_ab[kRayBins][2];
    for (int k = 0; k < kRayBins; ++k) { bin_ab[k][0] = -1; bin_ab[k][1] = -1; }
    for (int dr = -7; dr <= 7; ++dr) {
        for (int dc = -7; dc <= 7; ++dc) {
            int a = std::abs(dr), b = std::abs(dc);
            if (a > b) std::swap(a, b);
            const int bin = a * (17 - a) / 2 + (b - a);
            if (bin < 0 || bin >= kRayBins) throw std::runtime_error("h_rel_bin out of range");
            if (bin_seen[bin] && (bin_ab[bin][0] != a || bin_ab[bin][1] != b)) {
                throw std::runtime_error("h_rel_bin collision detected!");
            }
            bin_seen[bin] = true; bin_ab[bin][0] = a; bin_ab[bin][1] = b;
            h_rel_bin[(dr + 7) * 15 + (dc + 7)] = uint8_t(bin);
        }
    }
    for (int k = 0; k < kRayBins; ++k) {
        if (!bin_seen[k]) throw std::runtime_error("h_rel_bin dead bin detected!");
    }

    // Build exact reverse lookup tables for zero-atomic E_bin & E_orb backward reduction
    std::vector<uint16_t> b_vec[kRayBins], o_vec[100];
    for (int i = 0; i < 64; ++i) {
        const int ri = i >> 3, ci = i & 7, oi = h_sq_orbit[i];
        for (int j = 0; j < 64; ++j) {
            const int rj = j >> 3, cj = j & 7, oj = h_sq_orbit[j];
            const int bin = h_rel_bin[(ri - rj + 7) * 15 + (ci - cj + 7)];
            const uint16_t ij = uint16_t((i << 6) | j);
            b_vec[bin].push_back(ij);
            o_vec[oi * 10 + oj].push_back(ij);
        }
    }
    uint16_t cur_p = 0;
    for (int g = 0; g < kRayBins; ++g) {
        h_bin_off[g] = cur_p;
        for (uint16_t ij : b_vec[g]) h_bin_pairs[cur_p++] = ij;
    }
    h_bin_off[kRayBins] = cur_p;
    if (cur_p != 4096) throw std::runtime_error("h_bin_pairs count mismatch!");
    cur_p = 0;
    for (int k = 0; k < 100; ++k) {
        h_orb_off[k] = cur_p;
        for (uint16_t ij : o_vec[k]) h_orb_pairs[cur_p++] = ij;
    }
    h_orb_off[100] = cur_p;
    if (cur_p != 4096) throw std::runtime_error("h_orb_pairs count mismatch!");

    std::memset(h_reg_len, 0, sizeof(h_reg_len));
    std::memset(h_reg_sq, 0, sizeof(h_reg_sq));
    std::memset(h_reg_slot, 0, sizeof(h_reg_slot));
    std::memset(h_sq_q_idx, -1, sizeof(h_sq_q_idx));
    std::memset(h_sq_e_cnt, 0, sizeof(h_sq_e_cnt));
    std::memset(h_sq_e_idx, 0, sizeof(h_sq_e_idx));
    std::memset(h_sq_dc_cnt, 0, sizeof(h_sq_dc_cnt));
    std::memset(h_sq_dc_idx, 0, sizeof(h_sq_dc_idx));

    // 4 De-Crowded 2-Subring Corners Q0..Q3 (clockwise TL, TR, BR, BL):
    //   reg 0..3: Q_in  (4 squares, EXACTLY 3 canonical slots: 0=Corner, 1=C-sq, 2=X-sq -> orthogonal in R^3!)
    //   reg 4..7: Q_out (5 squares, EXACTLY 3 canonical slots: 3=A-edge, 4=C-in, 5=Sw16-cor -> orthogonal in R^3!)
    static constexpr int kCr[4] = {0, 0, 7, 7};
    static constexpr int kCc[4] = {0, 7, 7, 0};
    static constexpr int kDr[4] = {1, 1, -1, -1};
    static constexpr int kDc[4] = {1, -1, -1, 1};
    static constexpr int kCornerSlot[3][3] = {
        {0, 1, 3},
        {1, 2, 4},
        {3, 4, 5},
    };
    for (int q = 0; q < 4; ++q) {
        int idx_in = 0, idx_out = 0;
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                int r = kCr[q] + kDr[q] * a;
                int c = kCc[q] + kDc[q] * b;
                int sq = r * 8 + c;
                const uint8_t sl = uint8_t(kCornerSlot[a][b]);
                if (a <= 1 && b <= 1) {
                    h_reg_sq[q][idx_in] = uint8_t(sq);
                    h_reg_slot[q][idx_in] = sl;
                    ++idx_in;
                } else {
                    h_reg_sq[4 + q][idx_out] = uint8_t(sq);
                    h_reg_slot[4 + q][idx_out] = sl;
                    ++idx_out;
                }
                h_sq_q_idx[sq] = int8_t(q);
            }
        }
        h_reg_len[q]     = uint8_t(idx_in);   // 4
        h_reg_len[4 + q] = uint8_t(idx_out);  // 5
    }

    // 4 Edges E0..E3 (reg 8..11: top r=0, right c=7, bottom r=7, left c=0)
    for (int t = 0; t < 8; ++t) {
        const uint8_t sl = uint8_t(6 + std::min(t, 7 - t));
        int sqs[4] = {0 * 8 + t, t * 8 + 7, 7 * 8 + (7 - t), (7 - t) * 8 + 0};
        for (int e = 0; e < 4; ++e) {
            const int reg = 8 + e;
            h_reg_sq[reg][t] = uint8_t(sqs[e]);
            h_reg_slot[reg][t] = sl;
            h_reg_len[reg] = 8;
            int cnt = h_sq_e_cnt[sqs[e]];
            h_sq_e_idx[sqs[e]][cnt] = uint8_t(reg);
            h_sq_e_cnt[sqs[e]] = uint8_t(cnt + 1);
        }
    }

    // 2 Main Diagonals D0(reg 12: r==c), D1(reg 13: r+c==7)
    for (int t = 0; t < 8; ++t) {
        const uint8_t sl = uint8_t(10 + std::min(t, 7 - t));
        int sq0 = t * 8 + t;
        int sq1 = t * 8 + (7 - t);
        h_reg_sq[12][t] = uint8_t(sq0); h_reg_slot[12][t] = sl; h_reg_len[12] = 8;
        h_reg_sq[13][t] = uint8_t(sq1); h_reg_slot[13][t] = sl; h_reg_len[13] = 8;
        h_sq_dc_idx[sq0][h_sq_dc_cnt[sq0]++] = 12;
        h_sq_dc_idx[sq1][h_sq_dc_cnt[sq1]++] = 13;
    }

    // 1 Center 4x4 C0 (reg 14: r in 2..5, c in 2..5)
    int ci = 0;
    for (int r = 2; r <= 5; ++r) {
        for (int c = 2; c <= 5; ++c) {
            int sq = r * 8 + c;
            int a = std::min(r, 7 - r) - 2, b = std::min(c, 7 - c) - 2;
            if (a > b) std::swap(a, b);
            const uint8_t sl = uint8_t(14 + (a == 0 ? b : 2));
            h_reg_sq[14][ci] = uint8_t(sq);
            h_reg_slot[14][ci] = sl;
            ++ci;
            h_sq_dc_idx[sq][h_sq_dc_cnt[sq]++] = 14;
        }
    }
    h_reg_len[14] = 16;


    // Exact 44 D4-equivariant directed region-pair orbits on the 15 Kadanoff regions (ZERO magic numbers!)
    for (int r = 0; r < kNumRegs; ++r) {
        h_reg_type[r] = uint8_t((r < 4) ? 0 : ((r < 8) ? 1 : ((r < 12) ? 2 : ((r < 14) ? 3 : 4))));
    }
    uint64_t reg_mask[kNumRegs]{};
    for (int r = 0; r < kNumRegs; ++r)
        for (int k = 0; k < h_reg_len[r]; ++k) reg_mask[r] |= (1ULL << h_reg_sq[r][k]);
    int reg_perm[8][kNumRegs]{};
    for (int sym = 0; sym < 8; ++sym) {
        for (int r = 0; r < kNumRegs; ++r) {
            uint64_t mapped = 0ULL;
            for (int k = 0; k < h_reg_len[r]; ++k) {
                int sq = h_reg_sq[r][k];
                int rr = sq >> 3, cc = sq & 7;
                if (sym & 1) cc = 7 - cc;
                if (sym & 2) rr = 7 - rr;
                if (sym & 4) std::swap(rr, cc);
                mapped |= (1ULL << ((rr << 3) | cc));
            }
            int found = -1;
            for (int r2 = 0; r2 < kNumRegs; ++r2) if (reg_mask[r2] == mapped) { found = r2; break; }
            if (found < 0) throw std::runtime_error("D4 region perm failed");
            reg_perm[sym][r] = found;
        }
    }
    std::memset(h_macro_orb, 255, sizeof(h_macro_orb));
    int n_morb = 0;
    for (int i = 0; i < kNumRegs; ++i) {
        for (int j = 0; j < kNumRegs; ++j) {
            if (h_macro_orb[i][j] != 255) continue;
            for (int sym = 0; sym < 8; ++sym)
                h_macro_orb[reg_perm[sym][i]][reg_perm[sym][j]] = uint8_t(n_morb);
            ++n_morb;
        }
    }
    if (n_morb != kMacroOrbs) throw std::runtime_error("Expected 44 D4 macro region orbits, got " + std::to_string(n_morb));

    // Build exact D4-equivariant 2-Level Kadanoff V-Cycle Prolongation Table (64 squares x 9 coarse channels -> 18 coarse nodes!)
    std::memset(h_vc_idx, 0, sizeof(h_vc_idx));
    std::memset(h_vc_wt,  0, sizeof(h_vc_wt));
    for (int i = 0; i < 64; ++i) {
        const int r = i >> 3, c = i & 7;
        // Exact D4-equivariant 4x4 quadrant index: 0=TL, 1=TR, 2=BR, 3=BL (matches Q_in[0..3]!)
        const int q = (r < 4) ? ((c < 4) ? 0 : 1) : ((c >= 4) ? 2 : 3);
        auto set1 = [&](int ch, int n0) {
            h_vc_idx[i][ch][0] = uint8_t(n0); h_vc_wt[i][ch][0] = 1.0f;
            h_vc_idx[i][ch][1] = 0;           h_vc_wt[i][ch][1] = 0.0f;
        };
        auto set2 = [&](int ch, int n0, int n1) {
            h_vc_idx[i][ch][0] = uint8_t(n0); h_vc_wt[i][ch][0] = 0.5f;
            h_vc_idx[i][ch][1] = uint8_t(n1); h_vc_wt[i][ch][1] = 0.5f;
        };
        set1(0, q);                                // 0: Own Inner Corner Q_in[q]
        set1(1, 4 + q);                            // 1: Own Outer Corner Q_out[q]
        set2(2, (q + 1) & 3, (q + 3) & 3);         // 2: Both Same-Edge Adjacent Corners (0,7)
        set1(3, (q + 2) & 3);                      // 3: Opposite Diagonal Corner (7,7)
        if (h_sq_e_cnt[i] == 1)      set1(4, h_sq_e_idx[i][0]);
        else if (h_sq_e_cnt[i] == 2) set2(4, h_sq_e_idx[i][0], h_sq_e_idx[i][1]);
        else                         set2(4, 8 + q, 8 + ((q + 3) & 3));  // 4: Own or quadrant-bordering Edge(s)
        set1(5, 15);                               // 5: Global My Legal-Move Pool M_leg
        set1(6, 16);                               // 6: Global Board Magnetization M_glb
    }

    // Build zero-atomic reverse CSR tables for V-Cycle backward (nodes 0..14, channels 0..4!)
    uint16_t h_vc_rev_off[kNumRegs + 1]{};
    uint8_t  h_vc_rev_sq[768]{}, h_vc_rev_ch[768]{};
    float    h_vc_rev_wt[768]{};
    int cur_vc = 0;
    for (int n = 0; n < kNumRegs; ++n) {
        h_vc_rev_off[n] = uint16_t(cur_vc);
        for (int sq = 0; sq < 64; ++sq) {
            for (int c = 0; c < 5; ++c) {
                for (int k = 0; k < 2; ++k) {
                    if (h_vc_wt[sq][c][k] != 0.0f && h_vc_idx[sq][c][k] == n) {
                        if (cur_vc >= 768) throw std::runtime_error("h_vc_rev overflow");
                        h_vc_rev_sq[cur_vc] = uint8_t(sq);
                        h_vc_rev_ch[cur_vc] = uint8_t(c);
                        h_vc_rev_wt[cur_vc] = h_vc_wt[sq][c][k];
                        ++cur_vc;
                    }
                }
            }
        }
    }
    h_vc_rev_off[kNumRegs] = uint16_t(cur_vc);

    uint8_t h_sq_rev_cnt[64]{}, h_sq_rev_reg[64][4]{}, h_sq_rev_sl[64][4]{};
    for (int reg = 0; reg < kNumRegs; ++reg) {
        for (int k = 0; k < h_reg_len[reg]; ++k) {
            const int sq = h_reg_sq[reg][k], sl = h_reg_slot[reg][k];
            const int c = h_sq_rev_cnt[sq]++;
            if (c >= 4) throw std::runtime_error("h_sq_rev overflow");
            h_sq_rev_reg[sq][c] = uint8_t(reg);
            h_sq_rev_sl[sq][c]  = uint8_t(sl);
        }
    }

    uint16_t h_sl_rev_off[kNumSlots + 1]{};
    uint8_t  h_sl_rev_sq[128]{}, h_sl_rev_reg[128]{};
    int cur_sl = 0;
    for (int sl = 0; sl < kNumSlots; ++sl) {
        h_sl_rev_off[sl] = uint16_t(cur_sl);
        for (int reg = 0; reg < kNumRegs; ++reg) {
            for (int k = 0; k < h_reg_len[reg]; ++k) {
                if (h_reg_slot[reg][k] == sl) {
                    if (cur_sl >= 128) throw std::runtime_error("h_sl_rev overflow");
                    h_sl_rev_sq[cur_sl]  = h_reg_sq[reg][k];
                    h_sl_rev_reg[cur_sl] = uint8_t(reg);
                    ++cur_sl;
                }
            }
        }
    }
    h_sl_rev_off[kNumSlots] = uint16_t(cur_sl);


    // =========================================================================
    // Generate the 11 Pure Zero-Magic-Number Unprojected 64x64 D4-Equivariant
    // UV/IR Analytical Lattice-PDE Operators (ONLY exact powers of 2: 1, 1/2, 1/4, 1/16!):
    //   0: I       (self-square delta)
    //   1: A_orth  (exact 1-hop orthogonal adjacency)
    //   2: A_diag  (exact 1-hop diagonal adjacency)
    //   3: D_02    (exact 2-hop orthogonal stencil)
    //   4: D_22    (exact 2-hop diagonal stencil)
    //   5: A_kn    (exact knight (2,1) stencil)
    //   6: G_Neum  = (0.5 I + L_orth_N + 0.25 L_diag_N)^{-1}   [O(h^4) Mehrstellen Neumann box]
    //   7: G_Dir   = (0.5 I + L_orth_D + 0.25 L_diag_D)^{-1}   [O(h^4) Mehrstellen Dirichlet box]
    //   8: G_Mix   = Re[(0.25 + 0.0625i)I + L_orth_N - 0.5 L_diag_N]^{-1} [Mixed-partial dx^2*dy^2]
    //   9: G_AFMo  = (I + 0.25 A_orth)^{-1}                    [Finite-box orth AFM, cond=32.16]
    //  10: G_AFMd  = (I + 0.25 A_diag)^{-1}                    [Finite-box diag AFM, cond=16.09]
    // Row-centered (exact softmax quotient space) + Symmetric Lowdin Orthonormalization (kappa == 1.000)!
    // =========================================================================
    double Ao[64][64]{}, Ad[64][64]{}, D02[64][64]{}, D22[64][64]{}, Akn[64][64]{};
    double LoN[64][64]{}, LdN[64][64]{}, LoD[64][64]{}, LdD[64][64]{};
    for (int i = 0; i < 64; ++i) {
        const int ri = i >> 3, ci = i & 7;
        double do_sum = 0.0, dd_sum = 0.0;
        for (int j = 0; j < 64; ++j) {
            const int rj = j >> 3, cj = j & 7;
            const int dr = std::abs(ri - rj), dc = std::abs(ci - cj);
            if (dr + dc == 1)                                      { Ao[i][j] = 1.0; do_sum += 1.0; }
            else if (dr == 1 && dc == 1)                           { Ad[i][j] = 1.0; dd_sum += 1.0; }
            else if ((dr == 2 && dc == 0) || (dr == 0 && dc == 2)) { D02[i][j] = 1.0; }
            else if (dr == 2 && dc == 2)                           { D22[i][j] = 1.0; }
            else if ((dr == 2 && dc == 1) || (dr == 1 && dc == 2)) { Akn[i][j] = 1.0; }
        }
        for (int j = 0; j < 64; ++j) {
            LoN[i][j] = (i == j ? do_sum : 0.0) - Ao[i][j];
            LdN[i][j] = (i == j ? dd_sum : 0.0) - Ad[i][j];
            LoD[i][j] = (i == j ? 4.0    : 0.0) - Ao[i][j];
            LdD[i][j] = (i == j ? 4.0    : 0.0) - Ad[i][j];
        }
    }
    auto invert_real64 = [](const double A_in[64][64], double inv_out[64][64]) {
        double aug[64][128]{};
        for (int i = 0; i < 64; ++i) {
            for (int j = 0; j < 64; ++j) aug[i][j] = A_in[i][j];
            aug[i][64 + i] = 1.0;
        }
        for (int c = 0; c < 64; ++c) {
            int piv = c;
            for (int r = c + 1; r < 64; ++r)
                if (std::fabs(aug[r][c]) > std::fabs(aug[piv][c])) piv = r;
            if (piv != c) for (int k = 0; k < 128; ++k) std::swap(aug[c][k], aug[piv][k]);
            const double inv_p = 1.0 / aug[c][c];
            for (int k = c; k < 128; ++k) aug[c][k] *= inv_p;
            for (int r = 0; r < 64; ++r) {
                if (r == c) continue;
                const double f = aug[r][c];
                if (f != 0.0) for (int k = c; k < 128; ++k) aug[r][k] -= f * aug[c][k];
            }
        }
        for (int i = 0; i < 64; ++i)
            for (int j = 0; j < 64; ++j) inv_out[i][j] = aug[i][64 + j];
    };
    auto invert_cplx_real64 = [](const double Ar[64][64], double om, double real_out[64][64]) {
        double M[64][64]{}, Minv[64][64]{};
        for (int i = 0; i < 64; ++i) {
            for (int j = 0; j < 64; ++j) {
                double s = (i == j) ? (om * om) : 0.0;
                for (int k = 0; k < 64; ++k) s += Ar[i][k] * Ar[k][j];
                M[i][j] = s;
            }
        }
        double aug[64][128]{};
        for (int i = 0; i < 64; ++i) {
            for (int j = 0; j < 64; ++j) aug[i][j] = M[i][j];
            aug[i][64 + i] = 1.0;
        }
        for (int c = 0; c < 64; ++c) {
            int piv = c;
            for (int r = c + 1; r < 64; ++r)
                if (std::fabs(aug[r][c]) > std::fabs(aug[piv][c])) piv = r;
            if (piv != c) for (int k = 0; k < 128; ++k) std::swap(aug[c][k], aug[piv][k]);
            const double inv_p = 1.0 / aug[c][c];
            for (int k = c; k < 128; ++k) aug[c][k] *= inv_p;
            for (int r = 0; r < 64; ++r) {
                if (r == c) continue;
                const double f = aug[r][c];
                if (f != 0.0) for (int k = c; k < 128; ++k) aug[r][k] -= f * aug[c][k];
            }
        }
        for (int i = 0; i < 64; ++i)
            for (int j = 0; j < 64; ++j) Minv[i][j] = aug[i][64 + j];
        for (int i = 0; i < 64; ++i) {
            for (int j = 0; j < 64; ++j) {
                double s = 0.0;
                for (int k = 0; k < 64; ++k) s += Minv[i][k] * Ar[k][j];
                real_out[i][j] = s;
            }
        }
    };
    auto store64 = [](const double G[64][64], double out[4096]) {
        for (int i = 0; i < 64; ++i)
            for (int j = 0; j < 64; ++j)
                out[i * 64 + j] = G[i][j];
    };

    static double raw_ops[kAnaOps][4096];
    std::memset(raw_ops, 0, sizeof(raw_ops));
    double M[64][64], G[64][64];
    // Op 0..5: 6 Exact 2-hop UV discrete graph stencils
    for (int i = 0; i < 64; ++i) raw_ops[0][i * 64 + i] = 1.0;
    store64(Ao,  raw_ops[1]);
    store64(Ad,  raw_ops[2]);
    store64(D02, raw_ops[3]);
    store64(D22, raw_ops[4]);
    store64(Akn, raw_ops[5]);
    // Op 6: G_Neum = (0.5 I + LoN + 0.25 LdN)^{-1}
    for (int i = 0; i < 64; ++i) for (int j = 0; j < 64; ++j) M[i][j] = (i==j?0.5:0.0) + LoN[i][j] + 0.25*LdN[i][j];
    invert_real64(M, G); store64(G, raw_ops[6]);
    // Op 7: G_Dir  = (0.5 I + LoD + 0.25 LdD)^{-1}
    for (int i = 0; i < 64; ++i) for (int j = 0; j < 64; ++j) M[i][j] = (i==j?0.5:0.0) + LoD[i][j] + 0.25*LdD[i][j];
    invert_real64(M, G); store64(G, raw_ops[7]);
    // Op 8: G_Mix  = Re[(0.25 + 0.0625i)I + LoN - 0.5 LdN]^{-1}
    for (int i = 0; i < 64; ++i) for (int j = 0; j < 64; ++j) M[i][j] = (i==j?0.25:0.0) + LoN[i][j] - 0.5*LdN[i][j];
    invert_cplx_real64(M, 0.0625, G); store64(G, raw_ops[8]);
    // Op 9: G_AFMo = (I + 0.25 A_orth)^{-1}
    for (int i = 0; i < 64; ++i) for (int j = 0; j < 64; ++j) M[i][j] = (i==j?1.0:0.0) + 0.25*Ao[i][j];
    invert_real64(M, G); store64(G, raw_ops[9]);
    // Op 10: G_AFMd = (I + 0.25 A_diag)^{-1}
    for (int i = 0; i < 64; ++i) for (int j = 0; j < 64; ++j) M[i][j] = (i==j?1.0:0.0) + 0.25*Ad[i][j];
    invert_real64(M, G); store64(G, raw_ops[10]);

    // Exact Softmax-Gauge Row-Centering (preserves 100% D4 equivariance!) + Unit-RMS + Lowdin Orthonormalization!
    for (int r = 0; r < kAnaOps; ++r) {
        for (int i = 0; i < 64; ++i) {
            double mu = 0.0;
            for (int j = 0; j < 64; ++j) mu += raw_ops[r][i * 64 + j];
            mu /= 64.0;
            for (int j = 0; j < 64; ++j) raw_ops[r][i * 64 + j] -= mu;
        }
        double v2 = 0.0;
        for (int p = 0; p < 4096; ++p) v2 += raw_ops[r][p] * raw_ops[r][p];
        const double inv = 1.0 / std::sqrt(v2 / 4096.0);
        for (int p = 0; p < 4096; ++p) raw_ops[r][p] *= inv;
    }
    double Sgram[kAnaOps][kAnaOps]{}, Vev[kAnaOps][kAnaOps]{};
    for (int i = 0; i < kAnaOps; ++i) {
        Vev[i][i] = 1.0;
        for (int j = 0; j < kAnaOps; ++j) {
            double s = 0.0;
            for (int p = 0; p < 4096; ++p) s += raw_ops[i][p] * raw_ops[j][p];
            Sgram[i][j] = s / 4096.0;
        }
    }
    // Exact cyclic Jacobi eigendecomposition of 11x11 symmetric Gram matrix Sgram
    for (int sweep = 0; sweep < 60; ++sweep) {
        for (int p = 0; p < kAnaOps; ++p) {
            for (int q = p + 1; q < kAnaOps; ++q) {
                const double apq = Sgram[p][q];
                if (std::fabs(apq) < 1e-15) continue;
                const double tau = (Sgram[q][q] - Sgram[p][p]) / (2.0 * apq);
                const double t   = (tau >= 0.0 ? 1.0 : -1.0) / (std::fabs(tau) + std::sqrt(1.0 + tau * tau));
                const double c   = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
                const double app = Sgram[p][p] - t * apq, aqq = Sgram[q][q] + t * apq;
                Sgram[p][p] = app; Sgram[q][q] = aqq; Sgram[p][q] = Sgram[q][p] = 0.0;
                for (int k = 0; k < kAnaOps; ++k) {
                    if (k != p && k != q) {
                        const double akp = Sgram[k][p], akq = Sgram[k][q];
                        Sgram[k][p] = Sgram[p][k] = c * akp - s * akq;
                        Sgram[k][q] = Sgram[q][k] = s * akp + c * akq;
                    }
                    const double vkp = Vev[k][p], vkq = Vev[k][q];
                    Vev[k][p] = c * vkp - s * vkq;
                    Vev[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    double Sinv_half[kAnaOps][kAnaOps]{};
    for (int i = 0; i < kAnaOps; ++i)
        for (int j = 0; j < kAnaOps; ++j)
            for (int k = 0; k < kAnaOps; ++k)
                Sinv_half[i][j] += Vev[i][k] * (1.0 / std::sqrt(std::max(1e-12, Sgram[k][k]))) * Vev[j][k];
    for (int r = 0; r < kAnaOps; ++r) {
        for (int p = 0; p < 4096; ++p) {
            double v = 0.0;
            for (int k = 0; k < kAnaOps; ++k) v += Sinv_half[r][k] * raw_ops[k][p];
            h_ana64_f64[r][p] = v;
            h_ana64[r][p]     = float(v);
        }
    }
    // Sanity check exact D4 equivariance & unit orthonormality of h_ana64_f64 at startup
    for (int r = 0; r < kAnaOps; ++r) {
        for (int s = 0; s < kAnaOps; ++s) {
            double dot = 0.0;
            for (int p = 0; p < 4096; ++p) dot += h_ana64_f64[r][p] * h_ana64_f64[s][p];
            if (std::fabs(dot / 4096.0 - (r == s ? 1.0 : 0.0)) > 1e-10)
                throw std::runtime_error("h_ana64_f64 orthonormality failure!");
        }
        auto d4_map = [](int sq, int sym) {
            int r = sq >> 3, c = sq & 7;
            if (sym & 4) std::swap(r, c);
            if (sym & 1) r = 7 - r;
            if (sym & 2) c = 7 - c;
            return (r << 3) | c;
        };
        for (int sym = 1; sym < 8; ++sym) {
            for (int i = 0; i < 64; ++i) {
                const int ti = d4_map(i, sym);
                for (int j = 0; j < 64; ++j) {
                    const int tj = d4_map(j, sym);
                    if (std::fabs(h_ana64_f64[r][ti * 64 + tj] - h_ana64_f64[r][i * 64 + j]) > 1e-10)
                        throw std::runtime_error("h_ana64_f64 D4 equivariance failure!");
                }
            }
        }
    }
    for (int b = 0; b < 256; ++b)
        for (int k = 0; k < 8; ++k)
            h_byte_mask_ps[b][k] = ((b >> k) & 1) ? 1.0f : 0.0f;
    });
}


struct V4BlockOff {
    int mqk_abw = 0, mqk_ang = 0, vscale = 0, rv = 0;  // Uniaxial+DM M_qk (5+2=7p/head!), v_scale*R(r_V)
    int ue = 0;
    int uoq = 0, uok = 0;
    int wg = 0;  // Matter-screened dynamical gauge-link couplings [H * kGaugeLinks]
    int beta = 0, omega = 0, gamma = 0, omega_mix = 0, gamma_mix = 0;
    int pin = 0, wup = 0, bup = 0, wdn = 0, bdn = 0, qout = 0, bout = 0;
};

struct V4Spec {
    int id = 1;  // 0=Tiny_H1, 1=H1_PureLin, 2=H2_FiLMRes, 3=H3_DualStd, 4=H4_Synthesis, 12..14=Tiny_H2..H4
    std::string name;
    int H = 24, D = 72;
    int mnorm_grp = 4, mnorm_dim = 16;   // Pre-macro ||M_raw|| coherence norms (4 grps x {Q_in,Q_out,E,D})
    int R_e = kAnaOps, R_o = 2, R_ax = 16, d_hid = 56;
    // Open 15-Region Macro-Spinor LLG PDE (naked right before razor-thin head!)
    int Km = 3, R_ax_m = 12, d_hid_m = 28;
    int emacro_rank = 0;   // 0=full [H x 44] (H1, H2, H4), >0=factorized b[44]+U[H x r]@V[r x 44] (H3)
    int pol_ctx_mode = 0;  // 0=pure M_raw (H1), 1=gated M_raw/M_fin+u_val (H2), 2=4-type gated (H3), 3=4-type gated+u_val (H4)
    int val_mode = 0;      // 0=ZERO-MLP decoup (H1), 1=V_thin+FiLM-SiLU (H2), 2=ZERO-MLP mean+std (H3), 3=H4 mean+std+mnorm decoup+val-FiLM
    int val_feat = 0;      // 6*D+mnorm (0,1), 9*D (2), 9*D+mnorm (3)
    int R_v = 4, R_m = 4, pol_hid = 16;
    int R_pb = 24, R_pfg = 2;
    int K1 = 3, K2 = 6;

    int off_tile = 0, off_hopf = 0, off_orbit = 0;
    V4BlockOff blk[kStages];
    // 2-Level Kadanoff Multigrid V-Cycle (7ch!) + Untied Corner Subring V_rot_vc_cor[0..5]
    int off_wvc = 0, off_omvc = 0, off_gamvc = 0, off_vrot_vc = 0;
    // Kadanoff Parallel-Transport Restrict (64 -> 15) + Open 15-Region Macro-Spinor LLG PDE!
    int off_vrot = 0;
    int off_mtype = 0;
    int off_m_mqk_abw = 0, off_m_mqk_ang = 0, off_m_vscale = 0, off_m_rv = 0;
    int off_m_emacro = 0;                           // Used when emacro_rank == 0
    int off_m_ebias = 0, off_m_eu = 0, off_m_ev = 0; // Used when emacro_rank > 0
    int off_m_beta = 0, off_m_omega = 0, off_m_gamma = 0, off_m_omega_mix = 0, off_m_gamma_mix = 0;
    int off_m_pin = 0, off_m_pphi = 0, off_m_wup = 0, off_m_bup = 0;
    int off_m_wdn = 0, off_m_bdn = 0, off_m_qout = 0, off_m_bout = 0;
    // Value Readout on M_final:
    int off_vthin = 0;   // [R_v * val_feat] (val_mode 1, 2) OR V_val (val_mode 0)
    int off_vmar  = 0;   // [R_v * val_feat] decoupled V_mar (val_mode 0 only!)
    int off_wvp = 0;     // [R_v * (1 + kPhaseDim)]
    int off_wmp = 0;     // [R_v * (1 + kPhaseDim)]
    int off_wvphi = 0, off_bv2 = 0;
    int off_wmphi = 0, off_bm2 = 0;
    // Optional FiLM-SiLU residual on R_v linear coordinates (val_mode == 1 only!)
    int off_wvfg = 0, off_wvfb = 0, off_wv2r = 0, off_wm2r = 0;
    // Policy Head (reads S2 + M_raw / gated M_fin!)
    int off_bpol = 0;
    int off_cp_self = 0, off_cp_qin = 0, off_cp_qout = 0, off_cp_e = 0, off_cp_dc = 0;
    int off_greg = 0;    // [pol_hid] (mode 1) OR [4 * pol_hid] (mode 2)
    int off_wpmfin = 0;  // [pol_hid * R_v] (mode 1 only!)
    int off_wpskip = 0, off_bp1 = 0;
    int off_upfg = 0, off_vpfg = 0;
    int off_wp2 = 0, off_bp2 = 0, off_wpass = 0, off_bpass = 0;
    int off_wleg = 0, off_cleg = 0, off_aleg = 0;

    int total_params = 0;
    struct Span { std::string name; int off, sz; bool decay; };
    std::vector<Span> spans;

    static V4Spec Build(int id) {
        V4Spec s;
        s.id = id;
        if (id == 0) {
            s.name = "L2_MarsV4_Tiny_H1";
            s.H = 6; s.R_e = kAnaOps; s.R_o = 2; s.R_ax = 8; s.d_hid = 16;
            s.Km = 2; s.R_ax_m = 6; s.d_hid_m = 12; s.emacro_rank = 0;
            s.pol_ctx_mode = 0; s.val_mode = 0; s.R_v = 3; s.pol_hid = 6;
            s.R_pb = 8; s.R_pfg = 2; s.K1 = 2; s.K2 = 2;
        } else if (id == 12) {
            s.name = "L2_MarsV4_Tiny_H2";
            s.H = 6; s.R_e = kAnaOps; s.R_o = 2; s.R_ax = 8; s.d_hid = 16;
            s.Km = 2; s.R_ax_m = 6; s.d_hid_m = 12; s.emacro_rank = 0;
            s.pol_ctx_mode = 1; s.val_mode = 1; s.R_v = 3; s.pol_hid = 6;
            s.R_pb = 8; s.R_pfg = 2; s.K1 = 2; s.K2 = 2;
        } else if (id == 13) {
            s.name = "L2_MarsV4_Tiny_H3";
            s.H = 6; s.R_e = kAnaOps; s.R_o = 2; s.R_ax = 8; s.d_hid = 16;
            s.Km = 2; s.R_ax_m = 6; s.d_hid_m = 12; s.emacro_rank = 4;
            s.pol_ctx_mode = 2; s.val_mode = 2; s.R_v = 3; s.R_m = 3; s.pol_hid = 6;
            s.R_pb = 8; s.R_pfg = 1; s.K1 = 2; s.K2 = 2;
        } else if (id == 14) {
            s.name = "L2_MarsV4_Tiny_H4";
            s.H = 6; s.R_e = kAnaOps; s.R_o = 2; s.R_ax = 8; s.d_hid = 16;
            s.Km = 2; s.R_ax_m = 6; s.d_hid_m = 12; s.emacro_rank = 0;
            s.pol_ctx_mode = 3; s.val_mode = 3; s.R_v = 3; s.R_m = 2; s.pol_hid = 6;
            s.R_pb = 8; s.R_pfg = 2; s.K1 = 2; s.K2 = 2;
        } else if (id == 2) {
            // Blueprint H2: d_hid=48 fast 3x16 tile + Km=4 + open V_thin(6) w/ tiny FiLM-SiLU res + gated M_raw/M_fin + u_val!
            s.name = "L2_MarsV4_H2_FiLMRes";
            s.H = 24; s.R_e = kAnaOps; s.R_o = 2; s.R_ax = 16; s.d_hid = 48;
            s.Km = 4; s.R_ax_m = 12; s.d_hid_m = 32; s.emacro_rank = 0;
            s.pol_ctx_mode = 1; s.val_mode = 1; s.R_v = 6; s.R_m = 6; s.pol_hid = 16;
            s.R_pb = 32; s.R_pfg = 2; s.K1 = 3; s.K2 = 6;
        } else if (id == 3) {
            // Blueprint H3: 100% ZERO-MLP mean+std Value + factorized m_E_macro(r=8) + pol_hid=20 per-type dual M_raw/M_fin!
            s.name = "L2_MarsV4_H3_DualStd";
            s.H = 24; s.R_e = kAnaOps; s.R_o = 2; s.R_ax = 16; s.d_hid = 56;
            s.Km = 3; s.R_ax_m = 12; s.d_hid_m = 32; s.emacro_rank = 8;
            s.pol_ctx_mode = 2; s.val_mode = 2; s.R_v = 6; s.R_m = 6; s.pol_hid = 20;
            s.R_pb = 28; s.R_pfg = 1; s.K1 = 3; s.K2 = 6;
        } else if (id == 4) {
            // H4 Synthesis (32,666p; derived 63.80 KiB Q1.15): H2 fast d_hid=48 + Km=4 full m_E_macro + H3 mean+std + H1 decoupled V_val(4)/V_mar(2) + H2 val-only 1D FiLM-SiLU + H3 4-type g_dual + H2 u_val!
            s.name = "L2_MarsV4_H4_Synthesis";
            s.H = 24; s.R_e = kAnaOps; s.R_o = 2; s.R_ax = 16; s.d_hid = 48;
            s.Km = 4; s.R_ax_m = 12; s.d_hid_m = 32; s.emacro_rank = 0;
            s.pol_ctx_mode = 3; s.val_mode = 3; s.R_v = 4; s.R_m = 2; s.pol_hid = 16;
            s.R_pb = 32; s.R_pfg = 2; s.K1 = 3; s.K2 = 6;
        } else if (id == 1) {
            // Blueprint H1: 100% ZERO-MLP decoupled V_val(4)+V_mar(4) on M_fin+||M_raw|| + pure M_raw Policy!
            s.name = "L2_MarsV4_H1_PureLin";
            s.H = 24; s.R_e = kAnaOps; s.R_o = 2; s.R_ax = 16; s.d_hid = 56;
            s.Km = 3; s.R_ax_m = 12; s.d_hid_m = 28; s.emacro_rank = 0;
            s.pol_ctx_mode = 0; s.val_mode = 0; s.R_v = 4; s.R_m = 4; s.pol_hid = 16;
            s.R_pb = 24; s.R_pfg = 2; s.K1 = 3; s.K2 = 6;
        } else {
            throw std::runtime_error("Unknown Mars v4 spec id: " + std::to_string(id));
        }
        if (id == 0 || id == 12) s.R_m = s.R_v;
        s.D = 3 * s.H;
        s.mnorm_grp = (s.H >= 16) ? 4 : 2;
        s.mnorm_dim = (s.val_mode == 2) ? 0 : (4 * s.mnorm_grp);
        s.val_feat  = (s.val_mode == 2) ? (9 * s.D) : ((s.val_mode == 3) ? (9 * s.D + s.mnorm_dim) : (6 * s.D + s.mnorm_dim));

        int cur = 0;
        auto add = [&](const std::string& nm, int sz, bool dec) {
            int o = cur; s.spans.push_back({nm, o, sz, dec}); cur += sz; return o;
        };
        s.off_tile  = add("tile_emb",  kDedTiles  * s.D, true);
        s.off_hopf  = add("hopf_w",    kHopfFeats * s.D, true);
        s.off_orbit = add("orbit_emb", kOrbits    * s.D, true);

        for (int st = 0; st < kStages; ++st) {
            const std::string p = "b" + std::to_string(st) + "_";
            auto& b = s.blk[st];
            b.mqk_abw   = add(p + "mqk_abw",   s.H * 5,            true);
            b.mqk_ang   = add(p + "mqk_ang",   s.H * 2,            false);
            b.vscale    = add(p + "v_scale",   s.H,                false);
            b.rv        = add(p + "r_V",       s.H * 3,            true);
            b.ue        = add(p + "U_e",       s.H * s.R_e,        false);
            b.uoq       = add(p + "U_oq",      s.H * s.R_o * kOrbits, false);
            b.uok       = add(p + "U_ok",      s.H * s.R_o * kOrbits, false);
            b.wg        = add(p + "w_gauge",   s.H * kGaugeLinks,  false);
            b.beta      = add(p + "beta",      s.H,                false);
            b.omega     = add(p + "omega",     s.H,                false);
            b.gamma     = add(p + "gamma",     s.H,                false);
            b.omega_mix = add(p + "omega_mix", s.H,                false);
            b.gamma_mix = add(p + "gamma_mix", s.H,                false);
            b.pin       = add(p + "P_in",      s.R_ax * (2 * s.D), true);
            b.wup       = add(p + "W_up",      s.d_hid * s.R_ax,   true);
            b.bup       = add(p + "b_up",      s.d_hid,            false);
            b.wdn       = add(p + "W_dn",      s.R_ax * s.d_hid,   true);
            b.bdn       = add(p + "b_dn",      s.R_ax,             false);
            b.qout      = add(p + "Q_out",     s.D * s.R_ax,       true);
            b.bout      = add(p + "b_out",     s.D,                false);
        }

        s.off_wvc     = add("w_vcycle",     s.H * kVcChans,      false);
        s.off_omvc    = add("omega_vc",     s.H,                 false);
        s.off_gamvc   = add("gamma_vc",     s.H,                 false);
        s.off_vrot_vc = add("V_rot_vc_cor", kVcCorSlots * s.H * 3, true);

        s.off_vrot = add("V_rot", kNumSlots * s.H * 3, true);

        // Open 15-Region Macro-Spinor LLG PDE (naked right before thin readout!)
        s.off_mtype       = add("m_type_bias", kRegTypes * s.D,        true);
        s.off_m_mqk_abw   = add("m_mqk_abw",   s.H * 5,                true);
        s.off_m_mqk_ang   = add("m_mqk_ang",   s.H * 2,                false);
        s.off_m_vscale    = add("m_v_scale",   s.H,                    false);
        s.off_m_rv        = add("m_r_V",       s.H * 3,                true);
        if (s.emacro_rank == 0) {
            s.off_m_emacro = add("m_E_macro",  s.H * kMacroOrbs,       true);  // H3 fix: decay=true!
        } else {
            s.off_m_ebias  = add("m_E_bias",   kMacroOrbs,                   true);
            s.off_m_eu     = add("m_E_U",      s.H * s.emacro_rank,          true);
            s.off_m_ev     = add("m_E_V",      s.emacro_rank * kMacroOrbs,   true);
        }
        s.off_m_beta      = add("m_beta",      s.H,                    false);
        s.off_m_omega     = add("m_omega",     s.H,                    false);
        s.off_m_gamma     = add("m_gamma",     s.H,                    false);
        s.off_m_omega_mix = add("m_omega_mix", s.H,                    false);
        s.off_m_gamma_mix = add("m_gamma_mix", s.H,                    false);
        s.off_m_pin       = add("m_P_in",      s.R_ax_m * (2 * s.D),   true);
        s.off_m_pphi      = add("m_P_phi",     s.R_ax_m * kPhaseDim,   true);
        s.off_m_wup       = add("m_W_up",      s.d_hid_m * s.R_ax_m,   true);
        s.off_m_bup       = add("m_b_up",      s.d_hid_m,              false);
        s.off_m_wdn       = add("m_W_dn",      s.R_ax_m * s.d_hid_m,   true);
        s.off_m_bdn       = add("m_b_dn",      s.R_ax_m,               false);
        s.off_m_qout      = add("m_Q_out",     s.D * s.R_ax_m,         true);
        s.off_m_bout      = add("m_b_out",     s.D,                    false);

        // Thin Open Value Readout on M_final
        if (s.val_mode == 0 || s.val_mode == 3) {
            s.off_vthin = add("V_val",   s.R_v * s.val_feat,         true);
            s.off_vmar  = add("V_mar",   s.R_m * s.val_feat,         true);
        } else {
            s.off_vthin = add("V_thin",  s.R_v * s.val_feat,         true);
        }
        s.off_wvp   = add("W_vp",    s.R_v * (1 + kPhaseDim),    true);
        s.off_wmp   = add("W_mp",    s.R_m * (1 + kPhaseDim),    true);
        s.off_wvphi = add("W_vphi",  kPhaseDim,                  true);
        s.off_bv2   = add("b_v2",    1,                          false);
        s.off_wmphi = add("W_mphi",  kPhaseDim,                  true);
        s.off_bm2   = add("b_m2",    1,                          false);
        if (s.val_mode == 1 || s.val_mode == 3) {
            s.off_wvfg = add("W_vfg", s.R_v * kPhaseDim, true);
            s.off_wvfb = add("W_vfb", s.R_v * kPhaseDim, true);
            s.off_wv2r = add("W_v2r", s.R_v,             true);
            if (s.val_mode == 1) s.off_wm2r = add("W_m2r", s.R_v, true);
        }

        s.off_bpol    = add("B_pol",    s.R_pb * s.D,               true);
        s.off_cp_self = add("C_p_self", s.pol_hid * s.R_pb,         true);
        s.off_cp_qin  = add("C_p_Qin",  s.pol_hid * s.R_pb,         true);
        s.off_cp_qout = add("C_p_Qout", s.pol_hid * s.R_pb,         true);
        s.off_cp_e    = add("C_p_E",    s.pol_hid * s.R_pb,         true);
        s.off_cp_dc   = add("C_p_DC",   s.pol_hid * s.R_pb,         true);
        if (s.pol_ctx_mode == 1) {
            s.off_greg   = add("g_reg",   s.pol_hid,           false);
            s.off_wpmfin = add("W_pmfin", s.pol_hid * s.R_v,   true);
        } else if (s.pol_ctx_mode == 2) {
            s.off_greg   = add("g_dual",  4 * s.pol_hid,       false);
        } else if (s.pol_ctx_mode == 3) {
            s.off_greg   = add("g_dual",  4 * s.pol_hid,       false);
            s.off_wpmfin = add("W_pmfin", s.pol_hid * s.R_v,   true);
        }
        s.off_wpskip  = add("W_p_skip", s.pol_hid * kPolSkip,       true);
        s.off_bp1     = add("b_p1",     s.pol_hid,                  false);
        s.off_upfg    = add("U_pfg",    s.pol_hid * s.R_pfg,        true);
        s.off_vpfg    = add("V_pfg",    s.R_pfg * kPolPhaseDim,     true);
        s.off_wp2     = add("W_p2",     s.pol_hid,                  true);
        s.off_bp2     = add("b_p2",     1,                          false);
        s.off_wpass   = add("w_pass",   s.D,                        true);
        s.off_bpass   = add("b_pass",   1,                          false);
        s.off_wleg    = add("w_leg",    s.D,                        true);
        s.off_cleg    = add("c_leg",    kQuadDim,                   false);
        s.off_aleg    = add("a_leg",    1,                          false);

        s.total_params = cur;
        return s;
    }

    std::vector<float> InitParams(uint32_t seed) const {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::vector<float> p(size_t(total_params), 0.0f);
        auto fn = [&](int o, int n, float sd) { for (int i = 0; i < n; ++i) p[o + i] = nd(rng) * sd; };

        static constexpr float kPole3[3][3] = {
            { 1.0f, 0.0f,  0.0f },  // 0: Empty (+X)
            { 0.0f, 0.0f,  1.0f },  // 1: Mine  (+Z)
            { 0.0f, 0.0f, -1.0f },  // 2: Opp   (-Z)
        };
        for (int t = 0; t < kDedTiles; ++t)
            for (int h = 0; h < H; ++h)
                for (int q = 0; q < 3; ++q)
                    p[off_tile + t * D + h * 3 + q] = kPole3[t][q] + 0.08f * nd(rng);
        fn(off_hopf,  kHopfFeats * D, 0.15f);
        fn(off_orbit, kOrbits    * D, 0.15f);

        for (int st = 0; st < kStages; ++st) {
            const auto& b = blk[st];
            for (int h = 0; h < H; ++h) {
                p[b.mqk_abw + h * 5 + 0] = 0.85f + 0.08f * nd(rng);  // a (Heisenberg iso)
                p[b.mqk_abw + h * 5 + 1] = 0.20f * nd(rng);          // b (uniaxial)
                p[b.mqk_abw + h * 5 + 2] = 0.12f * nd(rng);          // wx (DM)
                p[b.mqk_abw + h * 5 + 3] = 0.12f * nd(rng);          // wy (DM)
                p[b.mqk_abw + h * 5 + 4] = 0.12f * nd(rng);          // wz (DM)
                p[b.mqk_ang + h * 2 + 0] = 0.5f + 2.14f * ud(rng);   // theta away from poles
                p[b.mqk_ang + h * 2 + 1] = 6.2831853f * ud(rng);     // phi
                p[b.vscale + h]    = 1.0f + 0.05f * nd(rng);
                for (int q = 0; q < 3; ++q) p[b.rv + h * 3 + q] = 0.06f * nd(rng);
                p[b.beta + h]      = -1.80f;
                p[b.omega + h]     = std::log(std::expm1(0.35f + 0.45f * ud(rng)));
                p[b.gamma + h]     = -2.4f;
                p[b.omega_mix + h] = std::log(std::expm1(0.45f));
                p[b.gamma_mix + h] = -2.6f;
            }
            fn(b.ue,   H * R_e,           0.12f);
            fn(b.uoq,  H * R_o * kOrbits, 0.15f);
            fn(b.uok,  H * R_o * kOrbits, 0.15f);
            fn(b.wg,   H * kGaugeLinks,   0.05f);
            fn(b.pin,  R_ax * (2 * D),    1.0f / std::sqrt(float(2 * D)));
            fn(b.wup,  d_hid * R_ax,      1.0f / std::sqrt(float(R_ax)));
            fn(b.wdn,  R_ax * d_hid,      1.0f / std::sqrt(float(d_hid)));
            fn(b.qout, D * R_ax,          0.02f / std::sqrt(float(R_ax)));
        }

        fn(off_wvc,     H * kVcChans,      0.05f);
        fn(off_vrot_vc, kVcCorSlots * H * 3, 0.25f);
        for (int h = 0; h < H; ++h) {
            p[off_omvc + h]  = std::log(std::expm1(0.45f));
            p[off_gamvc + h] = -2.4f;
        }

        fn(off_vrot, kNumSlots * H * 3, 0.25f);
        // Open 15-Region Macro-Spinor LLG PDE init (anchor on S^2 + clean small couplings)
        for (int rt = 0; rt < kRegTypes; ++rt)
            for (int h = 0; h < H; ++h) {
                p[off_mtype + (rt * H + h) * 3 + 0] = 0.05f * nd(rng);
                p[off_mtype + (rt * H + h) * 3 + 1] = 0.05f * nd(rng);
                p[off_mtype + (rt * H + h) * 3 + 2] = 0.35f + 0.05f * nd(rng);
            }
        for (int h = 0; h < H; ++h) {
            p[off_m_mqk_abw + h * 5 + 0] = 0.85f + 0.08f * nd(rng);
            p[off_m_mqk_abw + h * 5 + 1] = 0.20f * nd(rng);
            p[off_m_mqk_abw + h * 5 + 2] = 0.12f * nd(rng);
            p[off_m_mqk_abw + h * 5 + 3] = 0.12f * nd(rng);
            p[off_m_mqk_abw + h * 5 + 4] = 0.12f * nd(rng);
            p[off_m_mqk_ang + h * 2 + 0] = 0.5f + 2.14f * ud(rng);
            p[off_m_mqk_ang + h * 2 + 1] = 6.2831853f * ud(rng);
            p[off_m_vscale + h]    = 1.0f + 0.05f * nd(rng);
            for (int q = 0; q < 3; ++q) p[off_m_rv + h * 3 + q] = 0.06f * nd(rng);
            p[off_m_beta + h]      = -1.50f;
            p[off_m_omega + h]     = std::log(std::expm1(0.35f + 0.40f * ud(rng)));
            p[off_m_gamma + h]     = -2.2f;
            p[off_m_omega_mix + h] = std::log(std::expm1(0.45f));
            p[off_m_gamma_mix + h] = -2.4f;
        }
        if (emacro_rank == 0) {
            fn(off_m_emacro, H * kMacroOrbs, 0.15f);
        } else {
            fn(off_m_ebias, kMacroOrbs, 0.05f);
            fn(off_m_eu,    H * emacro_rank, 0.18f / std::sqrt(float(emacro_rank)));
            fn(off_m_ev,    emacro_rank * kMacroOrbs, 0.18f);
        }
        fn(off_m_pin,    R_ax_m * (2 * D),      1.0f / std::sqrt(float(2 * D)));
        fn(off_m_pphi,   R_ax_m * kPhaseDim,    0.20f);
        fn(off_m_wup,    d_hid_m * R_ax_m,      1.0f / std::sqrt(float(R_ax_m)));
        fn(off_m_wdn,    R_ax_m * d_hid_m,      1.0f / std::sqrt(float(d_hid_m)));
        fn(off_m_qout,   D * R_ax_m,            0.03f / std::sqrt(float(R_ax_m)));

        // Thin Open Value Readout init
        fn(off_vthin, R_v * val_feat,        1.0f / std::sqrt(float(val_feat)));
        if (val_mode == 0 || val_mode == 3) fn(off_vmar, R_m * val_feat, 1.0f / std::sqrt(float(val_feat)));
        fn(off_wvp,   R_v * (1 + kPhaseDim), 0.15f);
        fn(off_wmp,   R_m * (1 + kPhaseDim), 0.15f);
        for (int r = 0; r < R_v; ++r) {
            p[off_wvp + r * (1 + kPhaseDim)] = 0.35f / std::sqrt(float(R_v)) * (r & 1 ? -1.0f : 1.0f);
        }
        for (int r = 0; r < R_m; ++r) {
            p[off_wmp + r * (1 + kPhaseDim)] = 0.35f / std::sqrt(float(R_m)) * (r & 1 ? -1.0f : 1.0f);
        }
        fn(off_wvphi, kPhaseDim, 0.05f);
        fn(off_wmphi, kPhaseDim, 0.05f);
        if (val_mode == 1 || val_mode == 3) {
            fn(off_wvfg, R_v * kPhaseDim, 0.10f);
            fn(off_wvfb, R_v * kPhaseDim, 0.10f);
            fn(off_wv2r, R_v, 0.03f);
            if (val_mode == 1) fn(off_wm2r, R_v, 0.03f);
        }

        const float pb_sd = 1.0f / std::sqrt(float(D));
        const float cp_sd = 0.5f / std::sqrt(float(R_pb));
        fn(off_bpol,    R_pb * D,               pb_sd);
        fn(off_cp_self, pol_hid * R_pb,         cp_sd);
        fn(off_cp_qin,  pol_hid * R_pb,         cp_sd * 0.5f);
        fn(off_cp_qout, pol_hid * R_pb,         cp_sd * 0.5f);
        fn(off_cp_e,    pol_hid * R_pb,         cp_sd * 0.5f);
        fn(off_cp_dc,   pol_hid * R_pb,         cp_sd * 0.5f);
        if (pol_ctx_mode == 1) {
            for (int j = 0; j < pol_hid; ++j) p[off_greg + j] = -1.5f;  // sig(-1.5) ~= 0.18 -> starts near M_raw!
            fn(off_wpmfin, pol_hid * R_v, 0.05f / std::sqrt(float(R_v)));
        } else if (pol_ctx_mode == 2) {
            for (int j = 0; j < 4 * pol_hid; ++j) p[off_greg + j] = -1.5f;
        } else if (pol_ctx_mode == 3) {
            for (int j = 0; j < 4 * pol_hid; ++j) p[off_greg + j] = -1.5f;
            fn(off_wpmfin, pol_hid * R_v, 0.05f / std::sqrt(float(R_v)));
        }
        fn(off_wpskip,  pol_hid * kPolSkip,     0.10f);
        fn(off_upfg,    pol_hid * R_pfg,        0.25f / std::sqrt(float(R_pfg)));
        fn(off_vpfg,    R_pfg * kPolPhaseDim,   0.20f);
        fn(off_wp2,     pol_hid,                1.0f / std::sqrt(float(pol_hid)));
        fn(off_wpass,   D,                      1.0f / std::sqrt(float(D)));
        fn(off_wleg,    D,                      1.0f / std::sqrt(float(D)));
        p[off_aleg] = 1.5f;  // alpha_leg = softplus(1.5) ~= 1.701
        return p;
    }

    std::vector<uint8_t> DecayMask() const {
        std::vector<uint8_t> m(size_t(total_params), 0);
        for (const auto& sp : spans) if (sp.decay) std::memset(m.data() + sp.off, 1, size_t(sp.sz));
        return m;
    }

    // Two-speed RL LR multipliers: 1.0 (readout heads), trunk_mult (trunk/macro), loop_mult (loop dynamics beta/omega/gamma)
    std::vector<float> BuildLrMult(float trunk_mult, float loop_mult) const {
        std::vector<float> m(size_t(total_params), trunk_mult);
        auto ends_with = [](const std::string& s, const char* suf) {
            const size_t n = std::strlen(suf);
            return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
        };
        for (const auto& sp : spans) {
            float mult = trunk_mult;
            if (sp.off >= off_vthin) {
                mult = 1.0f;  // All value + policy readout heads stay fast!
            } else if (ends_with(sp.name, "_beta") || ends_with(sp.name, "_omega") || ends_with(sp.name, "_gamma") ||
                       ends_with(sp.name, "_omega_mix") || ends_with(sp.name, "_gamma_mix") ||
                       sp.name == "omega_vc" || sp.name == "gamma_vc") {
                mult = loop_mult;  // Looped PDE rates stay consolidated!
            }
            for (int i = 0; i < sp.sz; ++i) m[size_t(sp.off + i)] = mult;
        }
        return m;
    }
};

static inline bool IsKnownV4SpecId(int id) {
    switch (id) {
        case 0: case 1: case 2: case 3: case 4: case 12: case 13: case 14: return true;
        default: return false;
    }
}

// Returns an empty string when spec geometry/layout/K bounds are valid; otherwise a reason.
// All fixed stack bounds used by CpuV4Model::InitFromSpecParams / Eval are enforced here.
static inline std::string ValidateV4Spec(const V4Spec& sp) {
    if (!IsKnownV4SpecId(sp.id)) return "unknown spec id " + std::to_string(sp.id);
    if (sp.H < 1 || sp.H > kMaxH) return "H out of range [1," + std::to_string(kMaxH) + "]";
    if (sp.D != 3 * sp.H || sp.D <= 0 || sp.D > kMaxD) return "D must equal 3*H and be <= kMaxD";
    if (sp.R_e < 1 || sp.R_e > kAnaOps) return "R_e out of range";
    if (sp.R_o < 1 || sp.R_o > 64) return "R_o out of range";
    if (sp.R_ax < 1 || sp.R_ax > 32) return "R_ax out of range";
    if (sp.d_hid < 1 || sp.d_hid > 128) return "d_hid out of range";
    if (sp.Km < 1 || sp.Km > kMaxKm) return "Km out of range [1," + std::to_string(kMaxKm) + "]";
    if (sp.K1 < 1 || sp.K1 > kMaxK || sp.K2 < 1 || sp.K2 > kMaxK)
        return "K1/K2 out of range [1," + std::to_string(kMaxK) + "]";
    if (sp.R_ax_m < 1 || sp.R_ax_m > 32) return "R_ax_m out of range";
    if (sp.d_hid_m < 1 || sp.d_hid_m > 64) return "d_hid_m out of range";
    if (sp.emacro_rank < 0 || sp.emacro_rank > kMacroOrbs) return "emacro_rank out of range";
    if (sp.pol_ctx_mode < 0 || sp.pol_ctx_mode > 3) return "pol_ctx_mode out of range";
    if (sp.val_mode < 0 || sp.val_mode > 3) return "val_mode out of range";
    if (sp.R_v < 1 || sp.R_v > kMaxRv) return "R_v out of range";
    if (sp.R_m < 1 || sp.R_m > kMaxRv) return "R_m out of range";
    if (sp.pol_hid < 1 || sp.pol_hid > kMaxPolHid) return "pol_hid out of range";
    if (sp.R_pb < 1 || sp.R_pb > 1024) return "R_pb out of range";
    if (sp.R_pfg < 1 || sp.R_pfg > 1024) return "R_pfg out of range";

    if (sp.mnorm_grp < 1 || sp.mnorm_grp > sp.H || (sp.H % sp.mnorm_grp) != 0)
        return "mnorm_grp must divide H";
    const int expected_mnorm_dim = (sp.val_mode == 2) ? 0 : (4 * sp.mnorm_grp);
    if (sp.mnorm_dim != expected_mnorm_dim || sp.mnorm_dim < 0 || sp.mnorm_dim > 32)
        return "mnorm_dim inconsistent with mnorm_grp/val_mode";
    const int expected_val_feat = (sp.val_mode == 2) ? (9 * sp.D)
                                : ((sp.val_mode == 3) ? (9 * sp.D + sp.mnorm_dim) : (6 * sp.D + sp.mnorm_dim));
    if (sp.val_feat != expected_val_feat || sp.val_feat < 1 || sp.val_feat > kMaxValFeat)
        return "val_feat inconsistent with val_mode/D";

    if (sp.total_params <= 0) return "total_params must be positive";
    int cursor = 0;
    for (const auto& span : sp.spans) {
        if (span.off != cursor) return "span layout offset mismatch for " + span.name;
        if (span.sz < 0 || int64_t(cursor) + int64_t(span.sz) > int64_t(sp.total_params))
            return "span size out of range for " + span.name;
        cursor += span.sz;
    }
    if (cursor != sp.total_params) return "spans do not cover total_params";

    std::string err;
    auto chk = [&](int off, long long sz, const char* nm) {
        if (!err.empty()) return;
        if (off < 0 || sz < 0 || int64_t(off) + sz > int64_t(sp.total_params))
            err = std::string(nm) + " offset/size out of range";
    };
    chk(sp.off_tile, 1LL * kDedTiles * sp.D, "tile_emb");
    chk(sp.off_hopf, 1LL * kHopfFeats * sp.D, "hopf_w");
    chk(sp.off_orbit, 1LL * kOrbits * sp.D, "orbit_emb");
    for (int st = 0; st < kStages; ++st) {
        const auto& b = sp.blk[st];
        chk(b.mqk_abw, 1LL * sp.H * 5, "mqk_abw");
        chk(b.mqk_ang, 1LL * sp.H * 2, "mqk_ang");
        chk(b.vscale, 1LL * sp.H, "v_scale");
        chk(b.rv, 1LL * sp.H * 3, "r_V");
        chk(b.ue, 1LL * sp.H * sp.R_e, "U_e");
        chk(b.uoq, 1LL * sp.H * sp.R_o * kOrbits, "U_oq");
        chk(b.uok, 1LL * sp.H * sp.R_o * kOrbits, "U_ok");
        chk(b.wg, 1LL * sp.H * kGaugeLinks, "w_gauge");
        chk(b.beta, sp.H, "beta");
        chk(b.omega, sp.H, "omega");
        chk(b.gamma, sp.H, "gamma");
        chk(b.omega_mix, sp.H, "omega_mix");
        chk(b.gamma_mix, sp.H, "gamma_mix");
        chk(b.pin, 1LL * sp.R_ax * 2 * sp.D, "P_in");
        chk(b.wup, 1LL * sp.d_hid * sp.R_ax, "W_up");
        chk(b.bup, sp.d_hid, "b_up");
        chk(b.wdn, 1LL * sp.R_ax * sp.d_hid, "W_dn");
        chk(b.bdn, sp.R_ax, "b_dn");
        chk(b.qout, 1LL * sp.D * sp.R_ax, "Q_out");
        chk(b.bout, sp.D, "b_out");
    }
    chk(sp.off_wvc, 1LL * sp.H * kVcChans, "w_vcycle");
    chk(sp.off_omvc, sp.H, "omega_vc");
    chk(sp.off_gamvc, sp.H, "gamma_vc");
    chk(sp.off_vrot_vc, 1LL * kVcCorSlots * sp.H * 3, "V_rot_vc_cor");
    chk(sp.off_vrot, 1LL * kNumSlots * sp.H * 3, "V_rot");
    chk(sp.off_mtype, 1LL * kRegTypes * sp.D, "m_type_bias");
    chk(sp.off_m_mqk_abw, 1LL * sp.H * 5, "m_mqk_abw");
    chk(sp.off_m_mqk_ang, 1LL * sp.H * 2, "m_mqk_ang");
    chk(sp.off_m_vscale, sp.H, "m_v_scale");
    chk(sp.off_m_rv, 1LL * sp.H * 3, "m_r_V");
    if (sp.emacro_rank == 0) {
        chk(sp.off_m_emacro, 1LL * sp.H * kMacroOrbs, "m_E_macro");
    } else {
        chk(sp.off_m_ebias, kMacroOrbs, "m_E_bias");
        chk(sp.off_m_eu, 1LL * sp.H * sp.emacro_rank, "m_E_U");
        chk(sp.off_m_ev, 1LL * sp.emacro_rank * kMacroOrbs, "m_E_V");
    }
    chk(sp.off_m_beta, sp.H, "m_beta");
    chk(sp.off_m_omega, sp.H, "m_omega");
    chk(sp.off_m_gamma, sp.H, "m_gamma");
    chk(sp.off_m_omega_mix, sp.H, "m_omega_mix");
    chk(sp.off_m_gamma_mix, sp.H, "m_gamma_mix");
    chk(sp.off_m_pin, 1LL * sp.R_ax_m * 2 * sp.D, "m_P_in");
    chk(sp.off_m_pphi, 1LL * sp.R_ax_m * kPhaseDim, "m_P_phi");
    chk(sp.off_m_wup, 1LL * sp.d_hid_m * sp.R_ax_m, "m_W_up");
    chk(sp.off_m_bup, sp.d_hid_m, "m_b_up");
    chk(sp.off_m_wdn, 1LL * sp.R_ax_m * sp.d_hid_m, "m_W_dn");
    chk(sp.off_m_bdn, sp.R_ax_m, "m_b_dn");
    chk(sp.off_m_qout, 1LL * sp.D * sp.R_ax_m, "m_Q_out");
    chk(sp.off_m_bout, sp.D, "m_b_out");
    chk(sp.off_vthin, 1LL * sp.R_v * sp.val_feat, "V_thin/V_val");
    if (sp.val_mode == 0 || sp.val_mode == 3) chk(sp.off_vmar, 1LL * sp.R_m * sp.val_feat, "V_mar");
    chk(sp.off_wvp, 1LL * sp.R_v * (1 + kPhaseDim), "W_vp");
    chk(sp.off_wmp, 1LL * sp.R_m * (1 + kPhaseDim), "W_mp");
    chk(sp.off_wvphi, kPhaseDim, "W_vphi");
    chk(sp.off_bv2, 1, "b_v2");
    chk(sp.off_wmphi, kPhaseDim, "W_mphi");
    chk(sp.off_bm2, 1, "b_m2");
    if (sp.val_mode == 1 || sp.val_mode == 3) {
        chk(sp.off_wvfg, 1LL * sp.R_v * kPhaseDim, "W_vfg");
        chk(sp.off_wvfb, 1LL * sp.R_v * kPhaseDim, "W_vfb");
        chk(sp.off_wv2r, sp.R_v, "W_v2r");
        if (sp.val_mode == 1) chk(sp.off_wm2r, sp.R_v, "W_m2r");
    }
    chk(sp.off_bpol, 1LL * sp.R_pb * sp.D, "B_pol");
    chk(sp.off_cp_self, 1LL * sp.pol_hid * sp.R_pb, "C_p_self");
    chk(sp.off_cp_qin, 1LL * sp.pol_hid * sp.R_pb, "C_p_Qin");
    chk(sp.off_cp_qout, 1LL * sp.pol_hid * sp.R_pb, "C_p_Qout");
    chk(sp.off_cp_e, 1LL * sp.pol_hid * sp.R_pb, "C_p_E");
    chk(sp.off_cp_dc, 1LL * sp.pol_hid * sp.R_pb, "C_p_DC");
    if (sp.pol_ctx_mode == 1) {
        chk(sp.off_greg, sp.pol_hid, "g_reg");
        chk(sp.off_wpmfin, 1LL * sp.pol_hid * sp.R_v, "W_pmfin");
    } else if (sp.pol_ctx_mode == 2) {
        chk(sp.off_greg, 4LL * sp.pol_hid, "g_dual");
    } else if (sp.pol_ctx_mode == 3) {
        chk(sp.off_greg, 4LL * sp.pol_hid, "g_dual");
        chk(sp.off_wpmfin, 1LL * sp.pol_hid * sp.R_v, "W_pmfin");
    }
    chk(sp.off_wpskip, 1LL * sp.pol_hid * kPolSkip, "W_p_skip");
    chk(sp.off_bp1, sp.pol_hid, "b_p1");
    chk(sp.off_upfg, 1LL * sp.pol_hid * sp.R_pfg, "U_pfg");
    chk(sp.off_vpfg, 1LL * sp.R_pfg * kPolPhaseDim, "V_pfg");
    chk(sp.off_wp2, sp.pol_hid, "W_p2");
    chk(sp.off_bp2, 1, "b_p2");
    chk(sp.off_wpass, sp.D, "w_pass");
    chk(sp.off_bpass, 1, "b_pass");
    chk(sp.off_wleg, sp.D, "w_leg");
    chk(sp.off_cleg, kQuadDim, "c_leg");
    chk(sp.off_aleg, 1, "a_leg");
    return err;
}

static inline void SaveV4Ckpt(const std::string& path, const V4Spec& sp, const std::vector<float>& P) {
    if (!IsKnownV4SpecId(sp.id))
        throw std::runtime_error("SaveV4Ckpt: unknown spec id " + std::to_string(sp.id));
    const std::string spec_err = ValidateV4Spec(sp);
    if (!spec_err.empty()) throw std::runtime_error("SaveV4Ckpt: invalid spec (" + spec_err + ")");
    if (P.size() != size_t(sp.total_params))
        throw std::runtime_error("SaveV4Ckpt: parameter count mismatch for " + path);
    for (size_t i = 0; i < P.size(); ++i) {
        if (!std::isfinite(P[i]))
            throw std::runtime_error("SaveV4Ckpt: non-finite parameter at index " + std::to_string(i));
    }
    const uint32_t meta = 11u | (uint32_t(sp.K1) << 8) | (uint32_t(sp.K2) << 16) | (uint32_t(sp.Km) << 24);
    uint32_t hdr[4] = {0x474D4F4Cu, uint32_t(sp.id), uint32_t(sp.total_params), meta};  // "LOMG" v11

    // Atomic temp+rename in the same directory; clean up the temp file on any failure.
    static std::atomic<uint64_t> tmp_counter{0};
    const uint64_t seq = tmp_counter.fetch_add(1, std::memory_order_relaxed);
    const uint64_t stamp = uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
    const std::string tmp_path = path + ".tmp." + std::to_string(stamp) + "." + std::to_string(seq);
    auto fail = [&](const std::string& msg) -> void {
        std::remove(tmp_path.c_str());
        throw std::runtime_error(msg);
    };
    {
        std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("SaveV4Ckpt: cannot create temp file " + tmp_path + " for " + path);
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        if (!f) fail("SaveV4Ckpt: header write failed for " + path);
        if (!P.empty()) {
            f.write(reinterpret_cast<const char*>(P.data()), std::streamsize(P.size() * sizeof(float)));
            if (!f) fail("SaveV4Ckpt: payload write failed for " + path);
        }
        f.flush();
        if (!f) fail("SaveV4Ckpt: flush failed for " + path);
        f.close();
        if (f.fail()) fail("SaveV4Ckpt: close failed for " + path);
    }
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        const int err = errno;
        std::remove(tmp_path.c_str());
        throw std::runtime_error("SaveV4Ckpt: atomic rename failed for " + path + ": " + std::strerror(err));
    }
}

static inline V4Spec LoadV4Ckpt(const std::string& path, std::vector<float>& P) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot load " + path);
    const std::streamoff fsize = f.tellg();
    if (fsize < 0) throw std::runtime_error("Cannot determine size of " + path);
    if (fsize < std::streamoff(sizeof(uint32_t) * 4))
        throw std::runtime_error("Truncated LOMG v11 (Mars v4) header: " + path);
    f.seekg(0, std::ios::beg);
    uint32_t hdr[4]{};
    if (!f.read(reinterpret_cast<char*>(hdr), sizeof(hdr)))
        throw std::runtime_error("Failed to read LOMG v11 (Mars v4) header: " + path);
    if (hdr[0] != 0x474D4F4Cu || (hdr[3] & 0xFFu) != 11u)
        throw std::runtime_error("Bad LOMG v11 (Mars v4) magic/ver: " + path);
    const int spec_id = int(hdr[1]);
    if (!IsKnownV4SpecId(spec_id))
        throw std::runtime_error("Unknown Mars v4 spec id " + std::to_string(spec_id) + ": " + path);
    V4Spec sp = V4Spec::Build(spec_id);
    const int k1 = int((hdr[3] >> 8) & 0xFFu);
    const int k2 = int((hdr[3] >> 16) & 0xFFu);
    const int km = int((hdr[3] >> 24) & 0xFFu);
    if (k1 < 1 || k1 > kMaxK || k2 < 1 || k2 > kMaxK)
        throw std::runtime_error("Checkpoint K1/K2 out of range [1," + std::to_string(kMaxK) + "]: " + path);
    if (km < 1 || km > kMaxKm)
        throw std::runtime_error("Checkpoint Km out of range [1," + std::to_string(kMaxKm) + "]: " + path);
    sp.K1 = k1; sp.K2 = k2; sp.Km = km;
    const std::string spec_err = ValidateV4Spec(sp);
    if (!spec_err.empty())
        throw std::runtime_error("Invalid checkpoint spec (" + spec_err + "): " + path);
    if (uint64_t(hdr[2]) != uint64_t(sp.total_params))
        throw std::runtime_error("Param mismatch: " + path);
    const uint64_t expected_size = 16ULL + uint64_t(sp.total_params) * sizeof(float);
    if (uint64_t(fsize) != expected_size)
        throw std::runtime_error("Checkpoint size mismatch (expected " + std::to_string(expected_size) +
                                 " bytes, got " + std::to_string(uint64_t(fsize)) + "): " + path);
    std::vector<float> tmp(size_t(sp.total_params));
    const std::streamsize payload_bytes = std::streamsize(tmp.size() * sizeof(float));
    if (!f.read(reinterpret_cast<char*>(tmp.data()), payload_bytes) || f.gcount() != payload_bytes)
        throw std::runtime_error("Short read in checkpoint payload: " + path);
    for (size_t i = 0; i < tmp.size(); ++i) {
        if (!std::isfinite(tmp[i]))
            throw std::runtime_error("Non-finite checkpoint parameter at index " + std::to_string(i) + ": " + path);
    }
    P.swap(tmp);
    return sp;
}


static inline uint64_t sh_neighbors8(uint64_t x) {
    constexpr uint64_t kNA = 0xFEFEFEFEFEFEFEFEULL, kNH = 0x7F7F7F7F7F7F7F7FULL;
    const uint64_t lr = ((x & kNH) << 1) | ((x & kNA) >> 1);
    const uint64_t xlr = x | lr;
    return lr | (xlr << 8) | (xlr >> 8);
}
static inline uint64_t sh_edge_wedge(uint64_t leg, uint64_t other) {
    constexpr uint64_t kHE = 0x7E0000000000007EULL;
    constexpr uint64_t kVE = 0x0081818181818100ULL;
    return leg & ((((other << 1) & (other >> 1)) & kHE) | (((other << 8) & (other >> 8)) & kVE));
}
static inline int sh_cor_edge_chain(uint64_t bb) {
    constexpr int kC[4]  = {0, 7, 56, 63};
    constexpr int kD1[4] = {1, -1, 1, -1};
    constexpr int kD2[4] = {8, 8, -8, -8};
    int cnt = 0;
    for (int c = 0; c < 4; ++c) {
        if ((bb >> kC[c]) & 1ULL) {
            for (int k = 1; k <= 6; ++k) { if ((bb >> (kC[c] + k * kD1[c])) & 1ULL) ++cnt; else break; }
            for (int k = 1; k <= 6; ++k) { if ((bb >> (kC[c] + k * kD2[c])) & 1ULL) ++cnt; else break; }
        }
    }
    return cnt;
}

static inline void sh_compute_gauge_links(
    uint64_t my_bb, uint64_t opp_bb, int sq,
    uint64_t& m_opp, uint64_t& m_my, uint64_t& m_bi) {
    static constexpr int8_t kDR[8] = {-1, -1, -1,  0, 0,  1, 1, 1};
    static constexpr int8_t kDC[8] = {-1,  0,  1, -1, 1, -1, 0, 1};
    const int r0 = sq >> 3, c0 = sq & 7;
    uint64_t lo = 0ULL, lm = 0ULL, lb = 0ULL;
    for (int d = 0; d < 8; ++d) {
        const int dr = kDR[d], dc = kDC[d];
        int r = r0 + dr, c = c0 + dc;
        if ((r | c) & ~7) continue;
        const uint64_t b1 = 1ULL << ((r << 3) | c);
        bool sm = (my_bb  & b1) != 0ULL;
        bool so = (opp_bb & b1) != 0ULL;
        if (!(sm | so)) continue;
        for (;;) {
            r += dr; c += dc;
            if ((r | c) & ~7) break;
            const uint64_t bj = 1ULL << ((r << 3) | c);
            if (sm && so) lb |= bj;
            else if (so)  lo |= bj;
            else          lm |= bj;
            const bool jm = (my_bb  & bj) != 0ULL;
            const bool jo = (opp_bb & bj) != 0ULL;
            if (!(jm | jo)) break;
            sm |= jm; so |= jo;
        }
    }
    m_opp = lo; m_my = lm; m_bi = lb;
}

static inline double Sig64(double x) { return 1.0 / (1.0 + std::exp(-x)); }
static inline double Sp64(double x)  { return (x > 20.0) ? x : std::log1p(std::exp(x)); }
static inline void Rot3_64(const double v[3], const double s[3], double y[3]) {
    const double d = 1.0 / (1.0 + v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    const double a[3] = {v[1]*s[2]-v[2]*s[1], v[2]*s[0]-v[0]*s[2], v[0]*s[1]-v[1]*s[0]};
    const double b[3] = {v[1]*a[2]-v[2]*a[1], v[2]*a[0]-v[0]*a[2], v[0]*a[1]-v[1]*a[0]};
    y[0] = s[0] + 2.0*d*(a[0]+b[0]);
    y[1] = s[1] + 2.0*d*(a[1]+b[1]);
    y[2] = s[2] + 2.0*d*(a[2]+b[2]);
}
static inline void S2Llg64(const double s_in[3], const double B[3], double c_om, double gam, double s_out[3]) {
    const double inv_u2 = 1.0 / (double(kUMaxS2) * double(kUMaxS2));
    const double b2 = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
    const double alpha = c_om / std::sqrt(1.0 + c_om*c_om * b2 * inv_u2);
    const double r[3] = {alpha * B[0], alpha * B[1], alpha * B[2]};
    double sr[3];
    Rot3_64(r, s_in, sr);
    const double sig = 0.5 * gam / std::sqrt(1.0 + b2);
    const double px = sig*B[0], py = sig*B[1], pz = sig*B[2];
    const double p2 = px*px + py*py + pz*pz;
    const double p0 = 1.0 + 0.25 * p2;
    const double ps = px*sr[0] + py*sr[1] + pz*sr[2];
    const double c1 = p0*p0 - p2, c2 = 2.0*(ps + p0);
    const double inv_den = 1.0 / ((p0*p0 + p2) + 2.0*p0*ps);
    s_out[0] = (c1*sr[0] + c2*px) * inv_den;
    s_out[1] = (c1*sr[1] + c2*py) * inv_den;
    s_out[2] = (c1*sr[2] + c2*pz) * inv_den;
}

static inline void RunLayer0V4Cpu(const uint8_t board[64], uint8_t ded_tile[64], double ded_feat[64 * kHopfFeats],
                           double phase_phi[kPhaseDim], uint64_t gauge_links[64 * kGaugeLinks], bool q15_mode = false) {
    uint64_t my_bb = 0ULL, opp_bb = 0ULL;
    int emp = 0;
    for (int i = 0; i < 64; ++i) {
        ded_tile[i] = board[i];
        if (board[i] == 1u) my_bb |= (1ULL << i);
        else if (board[i] == 2u) opp_bb |= (1ULL << i);
        else ++emp;
    }
    const uint64_t em_bb = ~(my_bb | opp_bb);
    const double u = std::clamp(double(emp) / 60.0, 0.0, 1.0);
    phase_phi[0] = 1.0;
    phase_phi[1] = u;
    phase_phi[2] = u * u;
    phase_phi[3] = (emp & 1) ? 1.0 : -1.0;

    auto q15 = [&](double x) {
        if (!q15_mode) return x;
        return double(std::clamp(int32_t(std::llround(x * 32768.0)), -32768, 32767)) / 32768.0;
    };

    // 2D 4-axis stability
    auto stab2d = [&](uint64_t mine) -> uint64_t {
        constexpr uint64_t kNA = 0xFEFEFEFEFEFEFEFEULL, kNH = 0x7F7F7F7F7F7F7F7FULL;
        uint64_t st = 0ULL;
        for (int k = 0; k < 12; ++k) {
            const uint64_t n_ok  = 0x00000000000000FFULL | (st << 8);
            const uint64_t s_ok  = 0xFF00000000000000ULL | (st >> 8);
            const uint64_t w_ok  = 0x0101010101010101ULL | ((st & kNH) << 1);
            const uint64_t e_ok  = 0x8080808080808080ULL | ((st & kNA) >> 1);
            const uint64_t nw_ok = 0x01010101010101FFULL | ((st & kNH) << 9);
            const uint64_t se_ok = 0xFF80808080808080ULL | ((st & kNA) >> 9);
            const uint64_t ne_ok = 0x80808080808080FFULL | ((st & kNA) << 7);
            const uint64_t sw_ok = 0xFF01010101010101ULL | ((st & kNH) >> 7);
            const uint64_t nxt = mine & (n_ok | s_ok) & (w_ok | e_ok) & (nw_ok | se_ok) & (ne_ok | sw_ok);
            if (nxt == st) break;
            st = nxt;
        }
        return st;
    };
    auto count_rays = [&](uint64_t my, uint64_t opp, int sq) -> std::pair<int, int> {
        static constexpr int kDr[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
        static constexpr int kDc[8] = { 0, 0,-1, 1, -1,  1,-1, 1};
        int r0 = sq >> 3, c0 = sq & 7, fl = 0, rays = 0;
        for (int d = 0; d < 8; ++d) {
            int r = r0 + kDr[d], c = c0 + kDc[d], cnt = 0;
            while (r >= 0 && r < 8 && c >= 0 && c < 8 && (opp & (1ULL << (r * 8 + c)))) { ++cnt; r += kDr[d]; c += kDc[d]; }
            if (cnt > 0 && r >= 0 && r < 8 && c >= 0 && c < 8 && (my & (1ULL << (r * 8 + c)))) { fl += cnt; ++rays; }
        }
        return {fl, rays};
    };

    const uint64_t leg_m = LegalMovesBitboard(my_bb, opp_bb);
    const uint64_t leg_o = LegalMovesBitboard(opp_bb, my_bb);
    const uint64_t st_m  = stab2d(my_bb), st_o = stab2d(opp_bb);
    const uint64_t wdg_m = sh_edge_wedge(leg_m, opp_bb);
    const uint64_t wdg_o = sh_edge_wedge(leg_o, my_bb);
    const int cur_st     = __builtin_popcountll(st_m);
    const int cur_fr_m   = __builtin_popcountll(my_bb & sh_neighbors8(em_bb));
    const int cur_pmdiff = __builtin_popcountll(em_bb & sh_neighbors8(opp_bb)) - __builtin_popcountll(em_bb & sh_neighbors8(my_bb));

    // 4-connected empty component sizes + exact Empty-Region Access Ownership!
    int comp_sz[64]{}; bool vis[64]{};
    int odd_regs = 0, even_regs = 0, my_only = 0, opp_only = 0, shared_r = 0, my_odd = 0, opp_odd = 0;
    static constexpr int kOdr[4] = {-1, 0, 0, 1}, kOdc[4] = {0, -1, 1, 0};
    for (int i = 0; i < 64; ++i) {
        if (board[i] != 0u || vis[i]) continue;
        int q[64], qh = 0, qt = 0; q[qt++] = i; vis[i] = true;
        uint64_t comp = 0ULL;
        while (qh < qt) {
            int u0 = q[qh++], r = u0 >> 3, c = u0 & 7;
            comp |= (1ULL << u0);
            for (int d = 0; d < 4; ++d) {
                int nr = r + kOdr[d], nc = c + kOdc[d];
                if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
                    int nb = nr * 8 + nc;
                    if (board[nb] == 0u && !vis[nb]) { vis[nb] = true; q[qt++] = nb; }
                }
            }
        }
        const bool is_odd = (qt & 1) != 0;
        const bool hm = (comp & leg_m) != 0ULL;
        const bool ho = (comp & leg_o) != 0ULL;
        if (is_odd) ++odd_regs; else ++even_regs;
        if (hm && !ho) { ++my_only; if (is_odd) ++my_odd; }
        else if (ho && !hm) { ++opp_only; if (is_odd) ++opp_odd; }
        else if (hm && ho) { ++shared_r; }
        for (int k = 0; k < qt; ++k) comp_sz[q[k]] = qt;
    }
    phase_phi[4]  = std::min(double(odd_regs), 8.0) * 0.125;
    phase_phi[5]  = std::clamp(double(__builtin_popcountll(leg_m & ~leg_o) - __builtin_popcountll(leg_o & ~leg_m)) / 12.0, -1.0, 1.0);
    phase_phi[6]  = std::clamp(double(sh_cor_edge_chain(my_bb) - sh_cor_edge_chain(opp_bb)) / 16.0, -1.0, 1.0);
    phase_phi[7]  = std::min(double(even_regs), 8.0) * 0.125;
    phase_phi[8]  = std::clamp(double(my_only - opp_only) / 6.0, -1.0, 1.0);
    phase_phi[9]  = std::min(double(shared_r), 6.0) / 6.0;
    phase_phi[10] = std::clamp(double(my_odd - opp_odd) * 0.25, -1.0, 1.0);
    phase_phi[11] = ((leg_m & 0x8100000000000081ULL) != 0ULL) ? 1.0 : 0.0;
    phase_phi[12] = ((leg_o & 0x8100000000000081ULL) != 0ULL) ? 1.0 : 0.0;
    if (q15_mode) for (int p = 0; p < kPhaseDim; ++p) phase_phi[p] = q15(phase_phi[p]);

    for (int i = 0; i < 64; ++i) {
        double* df = ded_feat + i * kHopfFeats;
        const bool lm = (leg_m & (1ULL << i)) != 0ULL;
        const bool lo = (leg_o & (1ULL << i)) != 0ULL;
        auto [fm, rm] = lm ? count_rays(my_bb, opp_bb, i) : std::pair<int,int>{0, 0};
        auto [fo, ro] = lo ? count_rays(opp_bb, my_bb, i) : std::pair<int,int>{0, 0};
        double cf0 = 0, cf1 = 0, cf2 = 0, cf3 = 0, cf4 = 0, cf5 = 0, cf6 = 0;
        if (lm) {
            const uint64_t fl = FlipsBitboard(my_bb, opp_bb, i);
            const uint64_t n_my = my_bb | (1ULL << i) | fl, n_opp = opp_bb & ~fl;
            const uint64_t n_emp = ~(n_my | n_opp);
            const uint64_t oleg = LegalMovesBitboard(n_opp, n_my);
            const int om = __builtin_popcountll(oleg);
            cf0 = std::min(double(om), 16.0) / 16.0;
            cf1 = (om == 0) ? 1.0 : 0.0;
            cf2 = ((oleg & 0x8100000000000081ULL) != 0ULL) ? 1.0 : 0.0;
            int mxo = 0; uint64_t m = oleg;
            while (m) { int sq = __builtin_ctzll(m); m &= m - 1; mxo = std::max(mxo, __builtin_popcountll(FlipsBitboard(n_opp, n_my, sq))); }
            cf3 = std::min(double(mxo), 18.0) / 18.0;
            const int new_st = __builtin_popcountll(stab2d(n_my));
            cf4 = std::min(double(std::max(0, new_st - cur_st)), 8.0) * 0.125;
            const int n_fr_m   = __builtin_popcountll(n_my & sh_neighbors8(n_emp));
            const int n_pmdiff = __builtin_popcountll(n_emp & sh_neighbors8(n_opp)) - __builtin_popcountll(n_emp & sh_neighbors8(n_my));
            cf5 = std::clamp(double(n_fr_m - cur_fr_m) * 0.125, -1.0, 1.0);
            cf6 = std::clamp(double(n_pmdiff - cur_pmdiff) / 12.0, -1.0, 1.0);
        }
        df[0] = lm ? 1.0 : 0.0;
        df[1] = lo ? 1.0 : 0.0;
        df[2] = std::min(double(fm), 18.0) / 18.0;
        df[3] = std::min(double(fo), 18.0) / 18.0;
        df[4] = std::min(double(rm), 4.0) * 0.25;
        df[5] = std::min(double(ro), 4.0) * 0.25;
        df[6] = (board[i] == 1u) ? ((st_m & (1ULL << i)) ? 1.0 : 0.0) : ((board[i] == 2u) ? ((st_o & (1ULL << i)) ? 1.0 : 0.0) : 0.0);
        df[7] = (board[i] == 0u && (comp_sz[i] & 1)) ? 1.0 : 0.0;
        df[8] = (board[i] == 0u) ? (std::log1p(double(comp_sz[i])) / 4.2) : 0.0;
        df[9] = cf0; df[10] = cf1; df[11] = cf2; df[12] = cf3; df[13] = cf4;
        df[14] = cf5; df[15] = cf6;
        df[16] = (lm && !lo ? 1.0 : 0.0) - (lo && !lm ? 1.0 : 0.0);
        df[17] = ((wdg_m & (1ULL << i)) ? 1.0 : 0.0) - ((wdg_o & (1ULL << i)) ? 1.0 : 0.0);
        if (q15_mode) for (int f = 0; f < kHopfFeats; ++f) df[f] = q15(df[f]);
        uint64_t glo = 0ULL, glm = 0ULL, glb = 0ULL;
        sh_compute_gauge_links(my_bb, opp_bb, i, glo, glm, glb);
        gauge_links[i * kGaugeLinks + 0] = glo;
        gauge_links[i * kGaugeLinks + 1] = glm;
        gauge_links[i * kGaugeLinks + 2] = glb;
    }
}

static inline double ForwardLossFp64V4(const V4Spec& sp, const std::vector<double>& P, const uint8_t board[64],
                                int K1, int K2,
                                const double* tpi, const double* lm, double tv, double tm,
                                double lam_leg, double lam_val, double lam_mar,
                                double* out_lg, double* out_v, double* out_m,
                                bool q15_mode = false, double* max_norm_err = nullptr,
                                bool quantize_weights_q15 = true) {
    // NOTE: This is an FP64 reference simulation. q15_mode quantizes states/features/phase
    // (RunLayer0V4Cpu + qnorm3 + readouts) to Q1.15; when quantize_weights_q15 is true,
    // weights are additionally per-span quantized to Q1.15. quantize_weights_q15=false is
    // used by the INT8 arm to keep caller-prepared INT8 dequantized weights intact.
    InitHostGeoTables();
    const int H = sp.H, D = sp.D, Ktot = K1 + K2;
    auto q15 = [&](double x) -> double {
        if (!q15_mode) return x;
        return double(std::clamp(int32_t(std::llround(x * 32768.0)), -32768, 32767)) / 32768.0;
    };
    auto qnorm3 = [&](double s[3]) {
        if (!q15_mode) return;
        for (int q = 0; q < 3; ++q) s[q] = q15(s[q]);
        const double n2 = s[0]*s[0] + s[1]*s[1] + s[2]*s[2];
        const double ns = 0.5 * (3.0 - n2);
        for (int q = 0; q < 3; ++q) s[q] = q15(s[q] * ns);
    };

    std::vector<double> Pw = P;
    if (q15_mode && quantize_weights_q15) {
        for (const auto& span : sp.spans) {
            double amax = 1e-6;
            for (int i = 0; i < span.sz; ++i) amax = std::max(amax, std::fabs(Pw[span.off + i]));
            int sh = 0;
            while (amax > 0.9999 * std::ldexp(1.0, sh)) ++sh;
            const double sc = std::ldexp(1.0, 15 - sh);
            const double isc = 1.0 / sc;
            for (int i = 0; i < span.sz; ++i) {
                int32_t qi = std::clamp(int32_t(std::llround(Pw[span.off + i] * sc)), -32768, 32767);
                Pw[span.off + i] = double(qi) * isc;
            }
        }
    }

    uint8_t ded_tile[64];
    double ded_feat[64 * kHopfFeats], phi[kPhaseDim];
    uint64_t gauge_links[64 * kGaugeLinks];
    RunLayer0V4Cpu(board, ded_tile, ded_feat, phi, gauge_links, q15_mode);

    std::vector<double> S0(64 * D), Scur(64 * D);
    for (int sq = 0; sq < 64; ++sq) {
        const int t = ded_tile[sq], o = h_sq_orbit[sq];
        const double* df = ded_feat + sq * kHopfFeats;
        for (int h = 0; h < H; ++h) {
            double e[3], n2 = 0.0;
            for (int q = 0; q < 3; ++q) {
                int d = h * 3 + q;
                double v = Pw[sp.off_tile + t*D + d] + Pw[sp.off_orbit + o*D + d];
                for (int f = 0; f < kHopfFeats; ++f) v += Pw[sp.off_hopf + f*D + d] * df[f];
                e[q] = v; n2 += v * v;
            }
            double iv = 1.0 / std::sqrt(n2 + 1e-8);
            double s[3] = {e[0]*iv, e[1]*iv, e[2]*iv};
            qnorm3(s);
            S0[sq*D + h*3 + 0] = s[0]; S0[sq*D + h*3 + 1] = s[1]; S0[sq*D + h*3 + 2] = s[2];
        }
    }
    Scur = S0;

    std::vector<double> Erel[kStages], Eorb[kStages];
    for (int st = 0; st < kStages; ++st) {
        Erel[st].assign(size_t(H) * 4096, 0.0);
        Eorb[st].assign(H * 100, 0.0);
        for (int h = 0; h < H; ++h) {
            for (int p = 0; p < 4096; ++p)
                for (int r = 0; r < sp.R_e; ++r)
                    Erel[st][h * 4096 + p] += Pw[sp.blk[st].ue + h * sp.R_e + r] * h_ana64_f64[r][p];
            for (int oi = 0; oi < 10; ++oi)
                for (int oj = 0; oj < 10; ++oj)
                    for (int r = 0; r < sp.R_o; ++r)
                        Eorb[st][h*100 + oi*10 + oj] += Pw[sp.blk[st].uoq + (h*sp.R_o + r)*10 + oi] * Pw[sp.blk[st].uok + (h*sp.R_o + r)*10 + oj];
        }
    }

    std::vector<double> S_mid(64 * D);
    for (int k = 0; k < Ktot; ++k) {
        const int st = (k < K1) ? 0 : 1;
        const auto& blk = sp.blk[st];
        for (int h = 0; h < H; ++h) {
            const double a_m = Pw[blk.mqk_abw + h*5 + 0], b_m = Pw[blk.mqk_abw + h*5 + 1];
            const double wx  = Pw[blk.mqk_abw + h*5 + 2], wy  = Pw[blk.mqk_abw + h*5 + 3], wz = Pw[blk.mqk_abw + h*5 + 4];
            const double th  = Pw[blk.mqk_ang + h*2 + 0], ph  = Pw[blk.mqk_ang + h*2 + 1];
            const double nx = std::sin(th)*std::cos(ph), ny = std::sin(th)*std::sin(ph), nz = std::cos(th);
            const double Mh[9] = {
                a_m + b_m*nx*nx, b_m*nx*ny - wz,  b_m*nx*nz + wy,
                b_m*ny*nx + wz,  a_m + b_m*ny*ny, b_m*ny*nz - wx,
                b_m*nz*nx - wy,  b_m*nz*ny + wx,  a_m + b_m*nz*nz
            };
            double Q[64][3], S_h[64][3];
            for (int sq = 0; sq < 64; ++sq) {
                const double* s = &Scur[sq*D + h*3];
                S_h[sq][0] = s[0]; S_h[sq][1] = s[1]; S_h[sq][2] = s[2];
                for (int a = 0; a < 3; ++a) {
                    Q[sq][a] = Mh[a*3]*s[0] + Mh[a*3+1]*s[1] + Mh[a*3+2]*s[2];
                }
            }
            const double vsc  = Pw[blk.vscale + h];
            const double beta = 0.1 + 9.9 * Sig64(Pw[blk.beta + h]);
            const double c_om = 0.5 * Sp64(Pw[blk.omega + h]);
            const double gam  = 0.8 * Sig64(Pw[blk.gamma + h]);
            const double wg0 = Pw[blk.wg + h * kGaugeLinks + 0];
            const double wg1 = Pw[blk.wg + h * kGaugeLinks + 1];
            const double wg2 = Pw[blk.wg + h * kGaugeLinks + 2];
            for (int i = 0; i < 64; ++i) {
                int oi = h_sq_orbit[i];
                const uint64_t go = gauge_links[i * kGaugeLinks + 0];
                const uint64_t gm = gauge_links[i * kGaugeLinks + 1];
                const uint64_t gb = gauge_links[i * kGaugeLinks + 2];
                double z[64], mx = -1e30;
                for (int j = 0; j < 64; ++j) {
                    int oj = h_sq_orbit[j];
                    double qk = Q[i][0]*S_h[j][0] + Q[i][1]*S_h[j][1] + Q[i][2]*S_h[j][2];
                    double gadd = (((go >> j) & 1ULL) ? wg0 : 0.0)
                                + (((gm >> j) & 1ULL) ? wg1 : 0.0)
                                + (((gb >> j) & 1ULL) ? wg2 : 0.0);
                    z[j] = beta * qk + Erel[st][h * 4096 + i * 64 + j] + Eorb[st][h*100 + oi*10 + oj] + gadd;
                    mx = std::max(mx, z[j]);
                }
                double sm = 0; for (int j = 0; j < 64; ++j) { z[j] = std::exp(z[j] - mx); sm += z[j]; }
                double ui[3] = {0, 0, 0};
                for (int j = 0; j < 64; ++j) { double a = z[j]/sm; ui[0]+=a*S_h[j][0]; ui[1]+=a*S_h[j][1]; ui[2]+=a*S_h[j][2]; }
                double yi[3];
                Rot3_64(&Pw[blk.rv + h*3], ui, yi);
                double Bi[3] = {vsc * yi[0], vsc * yi[1], vsc * yi[2]};
                double smid[3];
                S2Llg64(S_h[i], Bi, c_om, gam, smid);
                qnorm3(smid);
                S_mid[i*D + h*3 + 0] = smid[0]; S_mid[i*D + h*3 + 1] = smid[1]; S_mid[i*D + h*3 + 2] = smid[2];
            }
        }
        for (int i = 0; i < 64; ++i) {
            std::vector<double> ax(sp.R_ax, 0.0), hid(sp.d_hid, 0.0), dn(sp.R_ax, 0.0), bm(D, 0.0);
            for (int r = 0; r < sp.R_ax; ++r) {
                double a = 0;
                for (int d = 0; d < D; ++d) a += Pw[blk.pin + r*(2*D) + d] * S_mid[i*D + d]
                                               + Pw[blk.pin + r*(2*D) + D + d] * S0[i*D + d];
                ax[r] = a;
            }
            for (int j = 0; j < sp.d_hid; ++j) {
                double a = Pw[blk.bup + j];
                for (int r = 0; r < sp.R_ax; ++r) a += Pw[blk.wup + j*sp.R_ax + r] * ax[r];
                hid[j] = a * Sig64(a);
            }
            for (int r = 0; r < sp.R_ax; ++r) {
                double a = ax[r] + Pw[blk.bdn + r];
                for (int j = 0; j < sp.d_hid; ++j) a += Pw[blk.wdn + r*sp.d_hid + j] * hid[j];
                dn[r] = a;
            }
            for (int d = 0; d < D; ++d) {
                double a = Pw[blk.bout + d];
                for (int r = 0; r < sp.R_ax; ++r) a += Pw[blk.qout + d*sp.R_ax + r] * dn[r];
                bm[d] = a;
            }
            for (int h = 0; h < H; ++h) {
                double cm = 0.5 * Sp64(Pw[blk.omega_mix + h]), gm = 0.8 * Sig64(Pw[blk.gamma_mix + h]);
                double so[3];
                S2Llg64(&S_mid[i*D + h*3], &bm[h*3], cm, gm, so);
                qnorm3(so);
                Scur[i*D + h*3 + 0] = so[0]; Scur[i*D + h*3 + 1] = so[1]; Scur[i*D + h*3 + 2] = so[2];
            }
        }
        // 2-Level Kadanoff Multigrid V-Cycle (FP64 reference; q15_mode models Q1.15 quantization, not runtime bit-exactness)
        if (k == K1 - 1 && K1 > 0 && K2 > 0) {
            std::vector<double> M_vc(size_t(kVcNodes) * D, 0.0);
            for (int h = 0; h < H; ++h) {
                for (int reg = 0; reg < kNumRegs; ++reg) {
                    const int len = h_reg_len[reg];
                    const double inv = 1.0 / double(len);
                    double acc[3] = {0.0, 0.0, 0.0};
                    for (int t = 0; t < len; ++t) {
                        const int sq = h_reg_sq[reg][t], sl = h_reg_slot[reg][t];
                        double y[3];
                        const double* vr = (sl < kVcCorSlots) ? &Pw[sp.off_vrot_vc + (sl * H + h) * 3]
                                                              : &Pw[sp.off_vrot    + (sl * H + h) * 3];
                        Rot3_64(vr, &Scur[sq * D + h * 3], y);
                        acc[0] += y[0]; acc[1] += y[1]; acc[2] += y[2];
                    }
                    M_vc[reg * D + h * 3 + 0] = acc[0] * inv;
                    M_vc[reg * D + h * 3 + 1] = acc[1] * inv;
                    M_vc[reg * D + h * 3 + 2] = acc[2] * inv;
                }
                double ml[3] = {0, 0, 0}, mg[3] = {0, 0, 0};
                int nl = 0;
                for (int sq = 0; sq < 64; ++sq) {
                    const double* s = &Scur[sq * D + h * 3];
                    mg[0] += s[0]; mg[1] += s[1]; mg[2] += s[2];
                    if (ded_feat[sq * kHopfFeats + 0] > 0.5) { ml[0] += s[0]; ml[1] += s[1]; ml[2] += s[2]; ++nl; }
                }
                for (int q = 0; q < 3; ++q) {
                    M_vc[15 * D + h * 3 + q] = (nl > 0) ? (ml[q] / double(nl)) : 0.0;
                    M_vc[16 * D + h * 3 + q] = mg[q] / 64.0;
                }
            }
            std::vector<double> S_vc(64 * D);
            for (int h = 0; h < H; ++h) {
                const double c_om = 0.5 * Sp64(Pw[sp.off_omvc + h]);
                const double gam  = 0.8 * Sig64(Pw[sp.off_gamvc + h]);
                for (int i = 0; i < 64; ++i) {
                    double Bi[3] = {0.0, 0.0, 0.0};
                    for (int c = 0; c < kVcChans; ++c) {
                        const double wc = Pw[sp.off_wvc + h * kVcChans + c];
                        const int n0 = h_vc_idx[i][c][0], n1 = h_vc_idx[i][c][1];
                        const double w0 = double(h_vc_wt[i][c][0]), w1 = double(h_vc_wt[i][c][1]);
                        for (int q = 0; q < 3; ++q)
                            Bi[q] += wc * (w0 * M_vc[n0 * D + h * 3 + q] + w1 * M_vc[n1 * D + h * 3 + q]);
                    }
                    double so[3];
                    S2Llg64(&Scur[i * D + h * 3], Bi, c_om, gam, so);
                    qnorm3(so);
                    S_vc[i * D + h * 3 + 0] = so[0]; S_vc[i * D + h * 3 + 1] = so[1]; S_vc[i * D + h * 3 + 2] = so[2];
                }
            }
            Scur = std::move(S_vc);
        }
    }

    if (max_norm_err) {
        double me = 0.0;
        for (int i = 0; i < 64 * H; ++i) {
            const double* s = &Scur[i * 3];
            me = std::max(me, std::fabs(std::sqrt(s[0]*s[0] + s[1]*s[1] + s[2]*s[2]) - 1.0));
        }
        *max_norm_err = me;
    }

    // Kadanoff Readout (M_raw + pre-macro ||M_raw|| spin-coherence norms!)
    std::vector<double> M_raw(kNumRegs * D, 0.0), M_glb(D, 0.0), M_norm(sp.mnorm_dim, 0.0);
    for (int d = 0; d < D; ++d) {
        double sm = 0; for (int sq = 0; sq < 64; ++sq) sm += Scur[sq * D + d];
        M_glb[d] = q15(sm / 64.0);
    }
    for (int reg = 0; reg < kNumRegs; ++reg) {
        const int len = h_reg_len[reg];
        for (int h = 0; h < H; ++h) {
            double acc[3] = {0, 0, 0};
            for (int k = 0; k < len; ++k) {
                int sq = h_reg_sq[reg][k], sl = h_reg_slot[reg][k];
                double y[3];
                Rot3_64(&Pw[sp.off_vrot + (sl*H + h)*3], &Scur[sq*D + h*3], y);
                acc[0]+=y[0]; acc[1]+=y[1]; acc[2]+=y[2];
            }
            for (int q = 0; q < 3; ++q) M_raw[reg*D + h*3 + q] = q15(acc[q] / double(len));
        }
    }
    if (sp.val_mode != 2) {
        const int gsize = H / sp.mnorm_grp;
        const double inv_g = 1.0 / double(gsize);
        auto norm3 = [&](int reg, int h) {
            const double* p = &M_raw[reg * D + h * 3];
            return std::sqrt(p[0]*p[0] + p[1]*p[1] + p[2]*p[2] + 1e-8);
        };
        for (int h = 0; h < H; ++h) {
            double n0 = 0, n1 = 0, n2 = 0;
            for (int c = 0; c < 4; ++c) { n0 += norm3(c, h); n1 += norm3(4+c, h); n2 += norm3(8+c, h); }
            const double n3 = norm3(12, h) + norm3(13, h);
            const int grp = h / gsize;
            M_norm[0 * sp.mnorm_grp + grp] += (n0 * 0.25) * inv_g;
            M_norm[1 * sp.mnorm_grp + grp] += (n1 * 0.25) * inv_g;
            M_norm[2 * sp.mnorm_grp + grp] += (n2 * 0.25) * inv_g;
            M_norm[3 * sp.mnorm_grp + grp] += (n3 * 0.50) * inv_g;
        }
        for (int k = 0; k < sp.mnorm_dim; ++k) M_norm[k] = q15(M_norm[k]);
    }
    // Open 15-Region Macro-Spinor LLG PDE (FP64 ref + Q1.15 parity!)
    std::vector<double> M0(kNumRegs * D, 0.0), Mcur(kNumRegs * D, 0.0), Mmid(kNumRegs * D, 0.0);
    for (int r = 0; r < kNumRegs; ++r) {
        const int rt = h_reg_type[r];
        for (int h = 0; h < H; ++h) {
            double x = M_raw[r*D + h*3 + 0] + Pw[sp.off_mtype + (rt*H + h)*3 + 0];
            double y = M_raw[r*D + h*3 + 1] + Pw[sp.off_mtype + (rt*H + h)*3 + 1];
            double z = M_raw[r*D + h*3 + 2] + Pw[sp.off_mtype + (rt*H + h)*3 + 2];
            double inv = 1.0 / std::sqrt(x*x + y*y + z*z + 1e-10);
            double s[3] = {x * inv, y * inv, z * inv};
            qnorm3(s);
            M0[r*D + h*3 + 0] = s[0];
            M0[r*D + h*3 + 1] = s[1];
            M0[r*D + h*3 + 2] = s[2];
        }
    }
    Mcur = M0;
    std::vector<double> Mqk_m(H * 9, 0.0);
    for (int h = 0; h < H; ++h) {
        const double a_m = Pw[sp.off_m_mqk_abw + h*5 + 0], b_m = Pw[sp.off_m_mqk_abw + h*5 + 1];
        const double wx  = Pw[sp.off_m_mqk_abw + h*5 + 2], wy  = Pw[sp.off_m_mqk_abw + h*5 + 3], wz = Pw[sp.off_m_mqk_abw + h*5 + 4];
        const double th  = Pw[sp.off_m_mqk_ang + h*2 + 0], ph  = Pw[sp.off_m_mqk_ang + h*2 + 1];
        const double nx = std::sin(th)*std::cos(ph), ny = std::sin(th)*std::sin(ph), nz = std::cos(th);
        double* m = &Mqk_m[h * 9];
        m[0] = a_m + b_m*nx*nx; m[1] = b_m*nx*ny - wz;  m[2] = b_m*nx*nz + wy;
        m[3] = b_m*ny*nx + wz;  m[4] = a_m + b_m*ny*ny; m[5] = b_m*ny*nz - wx;
        m[6] = b_m*nz*nx - wy;  m[7] = b_m*nz*ny + wx;  m[8] = a_m + b_m*nz*nz;
    }
    std::vector<double> E_macro_d(size_t(H) * kMacroOrbs, 0.0);
    if (sp.emacro_rank == 0) {
        for (int i = 0; i < H * kMacroOrbs; ++i) E_macro_d[i] = Pw[sp.off_m_emacro + i];
    } else {
        for (int h = 0; h < H; ++h)
            for (int o = 0; o < kMacroOrbs; ++o) {
                double s = Pw[sp.off_m_ebias + o];
                for (int r = 0; r < sp.emacro_rank; ++r)
                    s += Pw[sp.off_m_eu + h * sp.emacro_rank + r] * Pw[sp.off_m_ev + r * kMacroOrbs + o];
                E_macro_d[h * kMacroOrbs + o] = s;
            }
    }
    const int Km_run = (K1 == 64 && K2 == 64) ? 64 : sp.Km;
    std::vector<double> ax_phi_m(sp.R_ax_m, 0.0);
    for (int ra = 0; ra < sp.R_ax_m; ++ra)
        for (int p = 0; p < kPhaseDim; ++p) ax_phi_m[ra] += Pw[sp.off_m_pphi + ra*kPhaseDim + p] * phi[p];
    for (int km = 0; km < Km_run; ++km) {
        for (int h = 0; h < H; ++h) {
            const double beta = 0.1 + 9.9 * Sig64(Pw[sp.off_m_beta + h]);
            const double c_om = 0.5 * Sp64(Pw[sp.off_m_omega + h]);
            const double gam  = 0.8 * Sig64(Pw[sp.off_m_gamma + h]);
            const double vs   = Pw[sp.off_m_vscale + h];
            const double* mq  = &Mqk_m[h * 9];
            const double* rv  = &Pw[sp.off_m_rv + h * 3];
            const double* eh  = &E_macro_d[h * kMacroOrbs];
            for (int i = 0; i < kNumRegs; ++i) {
                const double* mi = &Mcur[i*D + h*3];
                const double qi[3] = {
                    mq[0]*mi[0]+mq[1]*mi[1]+mq[2]*mi[2],
                    mq[3]*mi[0]+mq[4]*mi[1]+mq[5]*mi[2],
                    mq[6]*mi[0]+mq[7]*mi[1]+mq[8]*mi[2]
                };
                double z[kNumRegs], mx = -1e30;
                for (int j = 0; j < kNumRegs; ++j) {
                    const double* mj = &Mcur[j*D + h*3];
                    z[j] = beta * (qi[0]*mj[0] + qi[1]*mj[1] + qi[2]*mj[2]) + eh[h_macro_orb[i][j]];
                    if (z[j] > mx) mx = z[j];
                }
                double sm = 0, u[3] = {0, 0, 0};
                for (int j = 0; j < kNumRegs; ++j) {
                    double w = std::exp(z[j] - mx); sm += w;
                    for (int q = 0; q < 3; ++q) u[q] += w * Mcur[j*D + h*3 + q];
                }
                for (int q = 0; q < 3; ++q) u[q] /= sm;
                double ru[3]; Rot3_64(rv, u, ru);
                double Bi[3] = {vs*ru[0], vs*ru[1], vs*ru[2]};
                double so[3]; S2Llg64(mi, Bi, c_om, gam, so);
                qnorm3(so);
                for (int q = 0; q < 3; ++q) Mmid[i*D + h*3 + q] = so[q];
            }
        }
        for (int i = 0; i < kNumRegs; ++i) {
            std::vector<double> ax(sp.R_ax_m, 0.0), hid(sp.d_hid_m, 0.0), dn(sp.R_ax_m, 0.0), bm(D, 0.0);
            for (int ra = 0; ra < sp.R_ax_m; ++ra) {
                double acc = ax_phi_m[ra];
                for (int d = 0; d < D; ++d)
                    acc += Pw[sp.off_m_pin + ra*(2*D) + d] * Mmid[i*D + d]
                         + Pw[sp.off_m_pin + ra*(2*D) + D + d] * M0[i*D + d];
                ax[ra] = acc;
            }
            for (int u = 0; u < sp.d_hid_m; ++u) {
                double acc = Pw[sp.off_m_bup + u];
                for (int ra = 0; ra < sp.R_ax_m; ++ra) acc += Pw[sp.off_m_wup + u*sp.R_ax_m + ra] * ax[ra];
                hid[u] = acc * Sig64(acc);
            }
            for (int ra = 0; ra < sp.R_ax_m; ++ra) {
                double acc = ax[ra] + Pw[sp.off_m_bdn + ra];
                for (int u = 0; u < sp.d_hid_m; ++u) acc += Pw[sp.off_m_wdn + ra*sp.d_hid_m + u] * hid[u];
                dn[ra] = acc;
            }
            for (int d = 0; d < D; ++d) {
                double acc = Pw[sp.off_m_bout + d];
                for (int ra = 0; ra < sp.R_ax_m; ++ra) acc += Pw[sp.off_m_qout + d*sp.R_ax_m + ra] * dn[ra];
                bm[d] = acc;
            }
            for (int h = 0; h < H; ++h) {
                double so[3];
                S2Llg64(&Mmid[i*D + h*3], &bm[h*3], 0.5*Sp64(Pw[sp.off_m_omega_mix+h]), 0.8*Sig64(Pw[sp.off_m_gamma_mix+h]), so);
                qnorm3(so);
                for (int q = 0; q < 3; ++q) Mcur[i*D + h*3 + q] = so[q];
            }
        }
    }
    if (max_norm_err) {
        double me = *max_norm_err;
        for (int i = 0; i < kNumRegs * H; ++i) {
            const double* s = &Mcur[i * 3];
            me = std::max(me, std::fabs(std::sqrt(s[0]*s[0] + s[1]*s[1] + s[2]*s[2]) - 1.0));
        }
        *max_norm_err = me;
    }
    const auto& M_fin = Mcur;

    // Unified Mars v4 Value Readout on M_final (val_mode 0=decoup ZERO-MLP, 1=V_thin+FiLM-SiLU, 2=ZERO-MLP mean+std, 3=H4 mean+std+mnorm decoup+val-FiLM)
    const bool has_std   = (sp.val_mode == 2 || sp.val_mode == 3);
    const bool has_mnorm = (sp.val_mode != 2);
    const bool has_vmar  = (sp.val_mode == 0 || sp.val_mode == 3);
    const bool has_vfilm = (sp.val_mode == 1 || sp.val_mode == 3);
    const bool has_mfilm = (sp.val_mode == 1);
    const int mnorm_off  = has_std ? (9 * D) : (6 * D);
    std::vector<double> zval(sp.val_feat, 0.0);
    for (int d = 0; d < D; ++d) {
        const double mu0 = 0.25 * (M_fin[0*D+d] + M_fin[1*D+d] + M_fin[2*D+d] + M_fin[3*D+d]);
        const double mu1 = 0.25 * (M_fin[4*D+d] + M_fin[5*D+d] + M_fin[6*D+d] + M_fin[7*D+d]);
        const double mu2 = 0.25 * (M_fin[8*D+d] + M_fin[9*D+d] + M_fin[10*D+d] + M_fin[11*D+d]);
        zval[0*D + d] = mu0;
        zval[1*D + d] = mu1;
        zval[2*D + d] = mu2;
        zval[3*D + d] = 0.50 * (M_fin[12*D+d] + M_fin[13*D+d]);
        zval[4*D + d] = M_fin[14*D + d];
        zval[5*D + d] = M_glb[d];
        if (has_std) {
            double v0 = 0, v1 = 0, v2 = 0;
            for (int c = 0; c < 4; ++c) {
                double d0 = M_fin[c*D + d] - mu0;     v0 += d0 * d0;
                double d1 = M_fin[(4+c)*D + d] - mu1; v1 += d1 * d1;
                double d2 = M_fin[(8+c)*D + d] - mu2; v2 += d2 * d2;
            }
            zval[6*D + d] = std::sqrt(0.25 * v0 + 1e-6);
            zval[7*D + d] = std::sqrt(0.25 * v1 + 1e-6);
            zval[8*D + d] = std::sqrt(0.25 * v2 + 1e-6);
        }
    }
    if (has_mnorm) {
        for (int k = 0; k < sp.mnorm_dim; ++k) zval[mnorm_off + k] = M_norm[k];
    }
    std::vector<double> u_val(sp.R_v, 0.0), u_mar(sp.R_m, 0.0);
    for (int r = 0; r < sp.R_v; ++r) {
        double av = 0.0;
        for (int f = 0; f < sp.val_feat; ++f) av += Pw[sp.off_vthin + r*sp.val_feat + f] * zval[f];
        u_val[r] = av;
        if (!has_vmar) u_mar[r] = av;
    }
    if (has_vmar) {
        for (int r = 0; r < sp.R_m; ++r) {
            double am = 0.0;
            for (int f = 0; f < sp.val_feat; ++f) am += Pw[sp.off_vmar + r*sp.val_feat + f] * zval[f];
            u_mar[r] = am;
        }
    }
    double vr = Pw[sp.off_bv2], mr = Pw[sp.off_bm2];
    for (int p = 0; p < kPhaseDim; ++p) { vr += Pw[sp.off_wvphi + p]*phi[p]; mr += Pw[sp.off_wmphi + p]*phi[p]; }
    for (int r = 0; r < sp.R_v; ++r) {
        double wv = Pw[sp.off_wvp + r*(1 + kPhaseDim)];
        for (int p = 0; p < kPhaseDim; ++p) wv += Pw[sp.off_wvp + r*(1 + kPhaseDim) + 1 + p] * phi[p];
        vr += wv * u_val[r];
        if (has_vfilm) {
            double fg = 0.0, fb = 0.0;
            for (int p = 0; p < kPhaseDim; ++p) {
                fg += Pw[sp.off_wvfg + r*kPhaseDim + p] * phi[p];
                fb += Pw[sp.off_wvfb + r*kPhaseDim + p] * phi[p];
            }
            const double zr = (1.0 + std::tanh(fg)) * u_val[r] + fb;
            const double hr = zr * Sig64(zr);
            vr += Pw[sp.off_wv2r + r] * hr;
            if (has_mfilm) mr += Pw[sp.off_wm2r + r] * hr;
        }
    }
    for (int r = 0; r < sp.R_m; ++r) {
        double wm = Pw[sp.off_wmp + r*(1 + kPhaseDim)];
        for (int p = 0; p < kPhaseDim; ++p) wm += Pw[sp.off_wmp + r*(1 + kPhaseDim) + 1 + p] * phi[p];
        mr += wm * u_mar[r];
    }
    const double val = std::tanh(vr), mar = std::tanh(mr);

    // Policy (Mars v2 / STACK-2: Shared 32-d Spin Basis B_pol + Rank-2 No-Parity W_pfg + No FiLM Bias!)
    auto expand_pol = [&](int off_c) {
        std::vector<double> W(size_t(sp.pol_hid) * D, 0.0);
        for (int j = 0; j < sp.pol_hid; ++j)
            for (int d = 0; d < D; ++d)
                for (int r = 0; r < sp.R_pb; ++r)
                    W[j*D + d] += Pw[off_c + j*sp.R_pb + r] * Pw[sp.off_bpol + r*D + d];
        return W;
    };
    auto W_pself = expand_pol(sp.off_cp_self);
    auto W_pqin  = expand_pol(sp.off_cp_qin);
    auto W_pqout = expand_pol(sp.off_cp_qout);
    auto W_pe    = expand_pol(sp.off_cp_e);
    auto W_pdc   = expand_pol(sp.off_cp_dc);
    std::vector<double> W_pfg(size_t(sp.pol_hid) * kPhaseDim, 0.0);
    for (int j = 0; j < sp.pol_hid; ++j) {
        for (int p10 = 0; p10 < kPolPhaseDim; ++p10) {
            const int p11 = (p10 < 3) ? p10 : (p10 + 1);
            double sf = 0.0;
            for (int r = 0; r < sp.R_pfg; ++r) sf += Pw[sp.off_upfg + j*sp.R_pfg + r] * Pw[sp.off_vpfg + r*kPolPhaseDim + p10];
            W_pfg[j*kPhaseDim + p11] = sf;
        }
    }
    double lg[65], z_leg_arr[64];
    std::vector<double> psc(sp.pol_hid), pmfin(sp.pol_hid, 0.0);
    double palph[4][kMaxPolHid]{};
    for (int j = 0; j < sp.pol_hid; ++j) {
        double fg = 0.0;
        for (int p = 0; p < kPhaseDim; ++p) fg += W_pfg[j*kPhaseDim + p]*phi[p];
        psc[j] = 1.0 + std::tanh(fg);
        if (sp.pol_ctx_mode == 1) {
            const double a = Sig64(Pw[sp.off_greg + j]);
            for (int t = 0; t < 4; ++t) palph[t][j] = a;
            double uv = 0.0;
            for (int r = 0; r < sp.R_v; ++r) uv += Pw[sp.off_wpmfin + j*sp.R_v + r] * u_val[r];
            pmfin[j] = uv;
        } else if (sp.pol_ctx_mode == 2 || sp.pol_ctx_mode == 3) {
            for (int t = 0; t < 4; ++t) palph[t][j] = Sig64(Pw[sp.off_greg + t*sp.pol_hid + j]);
            if (sp.pol_ctx_mode == 3) {
                double uv = 0.0;
                for (int r = 0; r < sp.R_v; ++r) uv += Pw[sp.off_wpmfin + j*sp.R_v + r] * u_val[r];
                pmfin[j] = uv;
            }
        }
    }
    const double alpha_leg = Sp64(Pw[sp.off_aleg]);
    const double cleg_phi  = Pw[sp.off_cleg + 0]*phi[0] + Pw[sp.off_cleg + 1]*phi[1] + Pw[sp.off_cleg + 2]*phi[2];
    for (int sq = 0; sq < 64; ++sq) {
        const int qi = h_sq_q_idx[sq], ec = h_sq_e_cnt[sq], dc = h_sq_dc_cnt[sq];
        const double* dfsq = ded_feat + sq * kHopfFeats;
        const double sk0 = dfsq[8], sk1 = dfsq[11], sk2 = dfsq[14], sk3 = dfsq[15], sk4 = dfsq[17];
        double l = Pw[sp.off_bp2];
        for (int j = 0; j < sp.pol_hid; ++j) {
            const double a0 = palph[0][j], a1 = palph[1][j], a2 = palph[2][j], a3 = palph[3][j];
            double u = Pw[sp.off_bp1 + j] + pmfin[j]
                     + Pw[sp.off_wpskip + j*kPolSkip + 0]*sk0
                     + Pw[sp.off_wpskip + j*kPolSkip + 1]*sk1
                     + Pw[sp.off_wpskip + j*kPolSkip + 2]*sk2
                     + Pw[sp.off_wpskip + j*kPolSkip + 3]*sk3
                     + Pw[sp.off_wpskip + j*kPolSkip + 4]*sk4;
            for (int d = 0; d < D; ++d) {
                u += W_pself[j*D + d] * Scur[sq*D + d];
                if (qi >= 0) {
                    const double m0 = (sp.pol_ctx_mode == 0) ? M_raw[qi*D + d]     : ((1.0 - a0)*M_raw[qi*D + d]     + a0*M_fin[qi*D + d]);
                    const double m1 = (sp.pol_ctx_mode == 0) ? M_raw[(4+qi)*D + d] : ((1.0 - a1)*M_raw[(4+qi)*D + d] + a1*M_fin[(4+qi)*D + d]);
                    u += W_pqin[j*D + d] * m0 + W_pqout[j*D + d] * m1;
                }
                if (ec == 1) {
                    const int re = h_sq_e_idx[sq][0];
                    const double me = (sp.pol_ctx_mode == 0) ? M_raw[re*D + d] : ((1.0 - a2)*M_raw[re*D + d] + a2*M_fin[re*D + d]);
                    u += W_pe[j*D + d] * me;
                } else if (ec == 2) {
                    const int re0 = h_sq_e_idx[sq][0], re1 = h_sq_e_idx[sq][1];
                    const double me0 = (sp.pol_ctx_mode == 0) ? M_raw[re0*D + d] : ((1.0 - a2)*M_raw[re0*D + d] + a2*M_fin[re0*D + d]);
                    const double me1 = (sp.pol_ctx_mode == 0) ? M_raw[re1*D + d] : ((1.0 - a2)*M_raw[re1*D + d] + a2*M_fin[re1*D + d]);
                    u += W_pe[j*D + d] * 0.5 * (me0 + me1);
                }
                if (dc == 1) {
                    const int rd = h_sq_dc_idx[sq][0];
                    const double md = (sp.pol_ctx_mode == 0) ? M_raw[rd*D + d] : ((1.0 - a3)*M_raw[rd*D + d] + a3*M_fin[rd*D + d]);
                    u += W_pdc[j*D + d] * md;
                } else if (dc == 2) {
                    const int rd0 = h_sq_dc_idx[sq][0], rd1 = h_sq_dc_idx[sq][1];
                    const double md0 = (sp.pol_ctx_mode == 0) ? M_raw[rd0*D + d] : ((1.0 - a3)*M_raw[rd0*D + d] + a3*M_fin[rd0*D + d]);
                    const double md1 = (sp.pol_ctx_mode == 0) ? M_raw[rd1*D + d] : ((1.0 - a3)*M_raw[rd1*D + d] + a3*M_fin[rd1*D + d]);
                    u += W_pdc[j*D + d] * 0.5 * (md0 + md1);
                }
            }
            double z = psc[j] * u;
            l += Pw[sp.off_wp2 + j] * (z * Sig64(z));
        }
        double zleg = cleg_phi;
        for (int d = 0; d < D; ++d) zleg += Pw[sp.off_wleg + d] * Scur[sq*D + d];
        z_leg_arr[sq] = zleg;
        lg[sq] = l - alpha_leg * Sp64(-zleg);
    }
    double plg = Pw[sp.off_bpass];
    for (int d = 0; d < D; ++d) plg += Pw[sp.off_wpass + d] * M_glb[d];
    lg[64] = plg;

    if (out_lg) std::memcpy(out_lg, lg, sizeof(lg));
    if (out_v) *out_v = val;
    if (out_m) *out_m = mar;

    if (!tpi) return 0.0;
    double mx = lg[0]; for (int j = 1; j < 65; ++j) mx = std::max(mx, lg[j]);
    double sm = 0; for (int j = 0; j < 65; ++j) sm += std::exp(lg[j] - mx);
    const double lse = mx + std::log(sm);
    double kl = 0, bce_z = 0;
    for (int j = 0; j < 65; ++j) {
        if (tpi[j] > 1e-12) kl += tpi[j] * (std::log(tpi[j]) - (lg[j] - lse));
    }
    for (int j = 0; j < 64; ++j) {
        double z = z_leg_arr[j];
        bce_z += ((z > 0) ? (z + std::log1p(std::exp(-z))) : std::log1p(std::exp(z))) - lm[j] * z;
    }
    const double bce = bce_z / 64.0;
    return kl + lam_leg * bce + lam_val * (val - tv) * (val - tv) + lam_mar * (mar - tm) * (mar - tm);
}

// =============================================================================
// Fast Bit-Exact SWAR CPU Layer-0 + AVX2+FMA S^2 Hopf-Quotient Inference Engine
// =============================================================================
static inline float avx2_hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehl_ps(s, s);
    s = _mm_add_ps(s, sh);
    sh = _mm_shuffle_ps(s, s, 1);
    return _mm_cvtss_f32(_mm_add_ss(s, sh));
}

static inline float avx2_dot_ps(const float* a, const float* b, int n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float res = avx2_hsum_ps(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
}

// Replaced by avx2_exp2_ps (fast degree-6 Taylor approximation of 2^x, ~3 ULP max).

static inline uint64_t CpuShBb(uint64_t x, int d) {
    constexpr uint64_t kNA = 0xFEFEFEFEFEFEFEFEULL, kNH = 0x7F7F7F7F7F7F7F7FULL;
    switch (d) {
        case 0: return (x & kNH) << 1; case 1: return (x & kNA) >> 1;
        case 2: return x << 8;         case 3: return x >> 8;
        case 4: return (x & kNH) << 9; case 5: return (x & kNA) << 7;
        case 6: return (x & kNH) >> 7; default: return (x & kNA) >> 9;
    }
}

static inline uint64_t CpuFlipsAndRays(uint64_t my, uint64_t opp, int sq, int& rays_out) {
    constexpr uint64_t kNA = 0xFEFEFEFEFEFEFEFEULL, kNH = 0x7F7F7F7F7F7F7F7FULL;
    static constexpr uint64_t dm[8] = {kNA, kNH, ~0ULL, ~0ULL, kNA, kNH, kNA, kNH};
    const uint64_t p = 1ULL << sq;
    uint64_t fl = 0ULL; int rays = 0;
    for (int d = 0; d < 8; ++d) {
        uint64_t mo = opp & dm[d], f = mo & CpuShBb(p, d);
        f |= mo & CpuShBb(f, d); f |= mo & CpuShBb(f, d); f |= mo & CpuShBb(f, d);
        f |= mo & CpuShBb(f, d); f |= mo & CpuShBb(f, d);
        if (CpuShBb(f, d) & my) { fl |= f; ++rays; }
    }
    rays_out = rays;
    return fl;
}

static inline uint64_t CpuStab2D(uint64_t mine) {
    constexpr uint64_t kNA = 0xFEFEFEFEFEFEFEFEULL, kNH = 0x7F7F7F7F7F7F7F7FULL;
    uint64_t st = 0ULL;
    for (int k = 0; k < 12; ++k) {
        const uint64_t n_ok  = 0x00000000000000FFULL | (st << 8);
        const uint64_t s_ok  = 0xFF00000000000000ULL | (st >> 8);
        const uint64_t w_ok  = 0x0101010101010101ULL | ((st & kNH) << 1);
        const uint64_t e_ok  = 0x8080808080808080ULL | ((st & kNA) >> 1);
        const uint64_t nw_ok = 0x01010101010101FFULL | ((st & kNH) << 9);
        const uint64_t se_ok = 0xFF80808080808080ULL | ((st & kNA) >> 9);
        const uint64_t ne_ok = 0x80808080808080FFULL | ((st & kNA) << 7);
        const uint64_t sw_ok = 0xFF01010101010101ULL | ((st & kNH) >> 7);
        const uint64_t nxt = mine & (n_ok | s_ok) & (w_ok | e_ok) & (nw_ok | se_ok) & (ne_ok | sw_ok);
        if (nxt == st) break;
        st = nxt;
    }
    return st;
}

static inline void RunLayer0V4SwarCpu(uint64_t my_bb, uint64_t opp_bb, uint8_t ded_tile[64],
                               float ded_feat[64 * kHopfFeats], float phase_phi[kPhaseDim],
                               uint64_t gauge_links[64 * kGaugeLinks]) {
    const uint64_t em_bb = ~(my_bb | opp_bb);
    const int emp = __builtin_popcountll(em_bb);
    const float u = std::min(1.0f, std::max(0.0f, float(emp) / 60.0f));
    phase_phi[0] = 1.0f;
    phase_phi[1] = u;
    phase_phi[2] = u * u;
    phase_phi[3] = (emp & 1) ? 1.0f : -1.0f;

    const uint64_t leg_m = LegalMovesBitboard(my_bb, opp_bb);
    const uint64_t leg_o = LegalMovesBitboard(opp_bb, my_bb);
    const uint64_t st_m  = CpuStab2D(my_bb), st_o = CpuStab2D(opp_bb);
    const uint64_t wdg_m = sh_edge_wedge(leg_m, opp_bb);
    const uint64_t wdg_o = sh_edge_wedge(leg_o, my_bb);
    const int cur_st     = __builtin_popcountll(st_m);
    const int cur_fr_m   = __builtin_popcountll(my_bb & sh_neighbors8(em_bb));
    const int cur_pmdiff = __builtin_popcountll(em_bb & sh_neighbors8(opp_bb)) - __builtin_popcountll(em_bb & sh_neighbors8(my_bb));

    // Pure 64-bit SWAR bitboard flood-fill + exact Empty-Region Access Ownership!
    constexpr uint64_t kNA = 0xFEFEFEFEFEFEFEFEULL, kNH = 0x7F7F7F7F7F7F7F7FULL;
    uint8_t csz[64]{};
    int odd_regs = 0, even_regs = 0, my_only = 0, opp_only = 0, shared_r = 0, my_odd = 0, opp_odd = 0;
    uint64_t rem = em_bb;
    while (rem) {
        uint64_t comp = rem & (~rem + 1ULL);
        for (;;) {
            uint64_t grow = comp | (em_bb & (((comp & kNH) << 1) | ((comp & kNA) >> 1) | (comp << 8) | (comp >> 8)));
            if (grow == comp) break;
            comp = grow;
        }
        const uint8_t sz = uint8_t(__builtin_popcountll(comp));
        const bool is_odd = (sz & 1u) != 0u;
        const bool hm = (comp & leg_m) != 0ULL;
        const bool ho = (comp & leg_o) != 0ULL;
        if (is_odd) ++odd_regs; else ++even_regs;
        if (hm && !ho) { ++my_only; if (is_odd) ++my_odd; }
        else if (ho && !hm) { ++opp_only; if (is_odd) ++opp_odd; }
        else if (hm && ho) { ++shared_r; }
        rem ^= comp;
        uint64_t c = comp;
        while (c) {
            const int sq = __builtin_ctzll(c); c &= c - 1;
            csz[sq] = sz;
        }
    }
    phase_phi[4]  = std::min(float(odd_regs), 8.0f) * 0.125f;
    phase_phi[5]  = std::max(-1.0f, std::min(1.0f, float(__builtin_popcountll(leg_m & ~leg_o) - __builtin_popcountll(leg_o & ~leg_m)) * (1.0f / 12.0f)));
    phase_phi[6]  = std::max(-1.0f, std::min(1.0f, float(sh_cor_edge_chain(my_bb) - sh_cor_edge_chain(opp_bb)) * (1.0f / 16.0f)));
    phase_phi[7]  = std::min(float(even_regs), 8.0f) * 0.125f;
    phase_phi[8]  = std::max(-1.0f, std::min(1.0f, float(my_only - opp_only) * (1.0f / 6.0f)));
    phase_phi[9]  = std::min(float(shared_r), 6.0f) * (1.0f / 6.0f);
    phase_phi[10] = std::max(-1.0f, std::min(1.0f, float(my_odd - opp_odd) * 0.25f));
    phase_phi[11] = ((leg_m & 0x8100000000000081ULL) != 0ULL) ? 1.0f : 0.0f;
    phase_phi[12] = ((leg_o & 0x8100000000000081ULL) != 0ULL) ? 1.0f : 0.0f;

    static float kLogSz[65];
    static bool log_init = false;
    if (!log_init) { for (int s = 0; s <= 64; ++s) kLogSz[s] = std::log1p(float(s)) * (1.0f / 4.2f); log_init = true; }

    std::memset(ded_feat, 0, size_t(64 * kHopfFeats) * sizeof(float));
    for (int i = 0; i < 64; ++i) {
        const uint64_t bit = 1ULL << i;
        const uint8_t raw = (my_bb & bit) ? 1u : ((opp_bb & bit) ? 2u : 0u);
        ded_tile[i] = raw;
        float* df = ded_feat + i * kHopfFeats;
        if (raw == 1u) {
            if (st_m & bit) df[6] = 1.0f;
        } else if (raw == 2u) {
            if (st_o & bit) df[6] = 1.0f;
        } else {
            df[7]  = (csz[i] & 1u) ? 1.0f : 0.0f;
            df[8]  = kLogSz[csz[i]];
        }
    }
    uint64_t lm = leg_m;
    while (lm) {
        const int i = __builtin_ctzll(lm); lm &= lm - 1;
        const uint64_t bit = 1ULL << i;
        int rm = 0;
        const uint64_t fl = CpuFlipsAndRays(my_bb, opp_bb, i, rm);
        const int fm = __builtin_popcountll(fl);
        const uint64_t n_my = my_bb | bit | fl, n_opp = opp_bb & ~fl;
        const uint64_t n_emp = ~(n_my | n_opp);
        const uint64_t oleg = LegalMovesBitboard(n_opp, n_my);
        const int om = __builtin_popcountll(oleg);
        int mxo = 0; uint64_t omask = oleg;
        while (omask) { int osq = __builtin_ctzll(omask); omask &= omask - 1; mxo = std::max(mxo, __builtin_popcountll(FlipsBitboard(n_opp, n_my, osq))); }
        const int new_st   = __builtin_popcountll(CpuStab2D(n_my));
        const int n_fr_m   = __builtin_popcountll(n_my & sh_neighbors8(n_emp));
        const int n_pmdiff = __builtin_popcountll(n_emp & sh_neighbors8(n_opp)) - __builtin_popcountll(n_emp & sh_neighbors8(n_my));
        float* df = ded_feat + i * kHopfFeats;
        df[0]  = 1.0f;
        df[2]  = std::min(float(fm), 18.0f) * (1.0f / 18.0f);
        df[4]  = std::min(float(rm), 4.0f) * 0.25f;
        df[9]  = std::min(float(om), 16.0f) * (1.0f / 16.0f);
        df[10] = (om == 0) ? 1.0f : 0.0f;
        df[11] = ((oleg & 0x8100000000000081ULL) != 0ULL) ? 1.0f : 0.0f;
        df[12] = std::min(float(mxo), 18.0f) * (1.0f / 18.0f);
        df[13] = std::min(float(std::max(0, new_st - cur_st)), 8.0f) * 0.125f;
        df[14] = std::max(-1.0f, std::min(1.0f, float(n_fr_m - cur_fr_m) * 0.125f));
        df[15] = std::max(-1.0f, std::min(1.0f, float(n_pmdiff - cur_pmdiff) * (1.0f / 12.0f)));
        if (!(leg_o & bit)) df[16] = 1.0f;
        if (wdg_m & bit)    df[17] = 1.0f;
    }
    uint64_t lo = leg_o;
    while (lo) {
        const int i = __builtin_ctzll(lo); lo &= lo - 1;
        const uint64_t bit = 1ULL << i;
        int ro = 0;
        const uint64_t fl = CpuFlipsAndRays(opp_bb, my_bb, i, ro);
        float* df = ded_feat + i * kHopfFeats;
        df[1] = 1.0f;
        df[3] = std::min(float(__builtin_popcountll(fl)), 18.0f) * (1.0f / 18.0f);
        df[5] = std::min(float(ro), 4.0f) * 0.25f;
        if (!(leg_m & bit)) df[16] = -1.0f;
        if (wdg_o & bit)    df[17] -= 1.0f;
    }
    for (int i = 0; i < 64; ++i) {
        uint64_t lo = 0ULL, lm = 0ULL, lb = 0ULL;
        sh_compute_gauge_links(my_bb, opp_bb, i, lo, lm, lb);
        gauge_links[i * kGaugeLinks + 0] = lo;
        gauge_links[i * kGaugeLinks + 1] = lm;
        gauge_links[i * kGaugeLinks + 2] = lb;
    }
}

// Replaced by Avx2S2LlgStep8 (8-wide vectorized Native S^2 LLG)!

static inline __m256 avx2_exp2_ps(__m256 x) {
    // Fast degree-6 Taylor approximation of 2^x on x in [-126, 126]:
    // exponent split via nearest-integer rounding, polynomial in r = x - round(x) in [-0.5, 0.5].
    // Worst-case error is ~3 ULP in FP32 (not a 1-ULP minimax); inputs below -126 flush to ~2^-126.
    x = _mm256_max_ps(_mm256_set1_ps(-126.0f), _mm256_min_ps(_mm256_set1_ps(126.0f), x));
    const __m256 fx = _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r  = _mm256_sub_ps(x, fx);
    __m256 y = _mm256_set1_ps(1.54035304e-4f);
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.33335581e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(9.61812911e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(5.55041087e-2f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(2.40226507e-1f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(6.93147181e-1f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.0f));
    __m256i emm0 = _mm256_cvtps_epi32(fx);
    emm0 = _mm256_slli_epi32(_mm256_add_epi32(emm0, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(emm0));
}

static inline __m256 avx2_rsqrt_ps(__m256 x) {
    const __m256 r = _mm256_rsqrt_ps(x);
    return _mm256_mul_ps(r, _mm256_fnmadd_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), x), _mm256_mul_ps(r, r), _mm256_set1_ps(1.5f)));
}

static inline __m256 avx2_rcp_ps(__m256 x) {
    const __m256 r = _mm256_rcp_ps(x);
    return _mm256_mul_ps(r, _mm256_fnmadd_ps(x, r, _mm256_set1_ps(2.0f)));
}

// 8-Wide Vectorized Native S^2 LLG Step (exact Cayley SO(3) + Pade Lorentz Boost for 8 squares at once!)
static inline void Avx2S2LlgStep8(__m256 sx, __m256 sy, __m256 sz,
                                  __m256 bx, __m256 by, __m256 bz,
                                  __m256 vc_om, __m256 vc_om2_iu2, __m256 vhalf_gam,
                                  __m256& ox, __m256& oy, __m256& oz) {
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 vtwo = _mm256_set1_ps(2.0f);
    const __m256 vqtr = _mm256_set1_ps(0.25f);
    const __m256 b2 = _mm256_fmadd_ps(bx, bx, _mm256_fmadd_ps(by, by, _mm256_mul_ps(bz, bz)));
    const __m256 alpha = _mm256_mul_ps(vc_om, avx2_rsqrt_ps(_mm256_fmadd_ps(vc_om2_iu2, b2, vone)));
    const __m256 rx = _mm256_mul_ps(bx, alpha);
    const __m256 ry = _mm256_mul_ps(by, alpha);
    const __m256 rz = _mm256_mul_ps(bz, alpha);
    const __m256 r2 = _mm256_fmadd_ps(rx, rx, _mm256_fmadd_ps(ry, ry, _mm256_mul_ps(rz, rz)));
    const __m256 td = _mm256_mul_ps(vtwo, avx2_rcp_ps(_mm256_add_ps(vone, r2)));
    const __m256 ax = _mm256_fmsub_ps(ry, sz, _mm256_mul_ps(rz, sy));
    const __m256 ay = _mm256_fmsub_ps(rz, sx, _mm256_mul_ps(rx, sz));
    const __m256 az = _mm256_fmsub_ps(rx, sy, _mm256_mul_ps(ry, sx));
    const __m256 cx = _mm256_fmsub_ps(ry, az, _mm256_mul_ps(rz, ay));
    const __m256 cy = _mm256_fmsub_ps(rz, ax, _mm256_mul_ps(rx, az));
    const __m256 cz = _mm256_fmsub_ps(rx, ay, _mm256_mul_ps(ry, ax));
    const __m256 srx = _mm256_fmadd_ps(td, _mm256_add_ps(ax, cx), sx);
    const __m256 sry = _mm256_fmadd_ps(td, _mm256_add_ps(ay, cy), sy);
    const __m256 srz = _mm256_fmadd_ps(td, _mm256_add_ps(az, cz), sz);

    const __m256 sc = _mm256_mul_ps(vhalf_gam, avx2_rsqrt_ps(_mm256_add_ps(vone, b2)));
    const __m256 px = _mm256_mul_ps(sc, bx);
    const __m256 py = _mm256_mul_ps(sc, by);
    const __m256 pz = _mm256_mul_ps(sc, bz);
    const __m256 p2 = _mm256_fmadd_ps(px, px, _mm256_fmadd_ps(py, py, _mm256_mul_ps(pz, pz)));
    const __m256 p0 = _mm256_fmadd_ps(vqtr, p2, vone);
    const __m256 ps = _mm256_fmadd_ps(px, srx, _mm256_fmadd_ps(py, sry, _mm256_mul_ps(pz, srz)));
    const __m256 p02 = _mm256_mul_ps(p0, p0);
    const __m256 c1  = _mm256_sub_ps(p02, p2);
    const __m256 c2  = _mm256_mul_ps(vtwo, _mm256_add_ps(ps, p0));
    const __m256 den = _mm256_fmadd_ps(_mm256_mul_ps(vtwo, p0), ps, _mm256_add_ps(p02, p2));
    const __m256 inv = avx2_rcp_ps(den);
    ox = _mm256_mul_ps(_mm256_fmadd_ps(c1, srx, _mm256_mul_ps(c2, px)), inv);
    oy = _mm256_mul_ps(_mm256_fmadd_ps(c1, sry, _mm256_mul_ps(c2, py)), inv);
    oz = _mm256_mul_ps(_mm256_fmadd_ps(c1, srz, _mm256_mul_ps(c2, pz)), inv);
}

// 4-Row x 16-Square SoA AVX2 GEMM Microkernel: Y[N][64] = op + W[N][K] @ X[K][64]
// ZERO horizontal sums, ZERO scalar tails, 14/16 YMM regs active!
static inline void SoaMatMul4x16(const float* W, const float* X, float* Y,
                                 int N, int K, const float* bias = nullptr, bool add_to_y = false, bool silu = false) {
    const __m256 v_nlog2e = _mm256_set1_ps(-1.44269504088896341f);
    const __m256 v_one    = _mm256_set1_ps(1.0f);
    int n = 0;
    for (; n + 4 <= N; n += 4) {
        const float* w0 = W + (n + 0) * K;
        const float* w1 = W + (n + 1) * K;
        const float* w2 = W + (n + 2) * K;
        const float* w3 = W + (n + 3) * K;
        float* y0 = Y + (n + 0) * 64;
        float* y1 = Y + (n + 1) * 64;
        float* y2 = Y + (n + 2) * 64;
        float* y3 = Y + (n + 3) * 64;
        for (int sq = 0; sq < 64; sq += 16) {
            __m256 c00, c01, c10, c11, c20, c21, c30, c31;
            if (add_to_y) {
                if (bias) {
                    const __m256 b0 = _mm256_set1_ps(bias[n+0]), b1 = _mm256_set1_ps(bias[n+1]);
                    const __m256 b2 = _mm256_set1_ps(bias[n+2]), b3 = _mm256_set1_ps(bias[n+3]);
                    c00 = _mm256_add_ps(_mm256_load_ps(y0 + sq), b0); c01 = _mm256_add_ps(_mm256_load_ps(y0 + sq + 8), b0);
                    c10 = _mm256_add_ps(_mm256_load_ps(y1 + sq), b1); c11 = _mm256_add_ps(_mm256_load_ps(y1 + sq + 8), b1);
                    c20 = _mm256_add_ps(_mm256_load_ps(y2 + sq), b2); c21 = _mm256_add_ps(_mm256_load_ps(y2 + sq + 8), b2);
                    c30 = _mm256_add_ps(_mm256_load_ps(y3 + sq), b3); c31 = _mm256_add_ps(_mm256_load_ps(y3 + sq + 8), b3);
                } else {
                    c00 = _mm256_load_ps(y0 + sq); c01 = _mm256_load_ps(y0 + sq + 8);
                    c10 = _mm256_load_ps(y1 + sq); c11 = _mm256_load_ps(y1 + sq + 8);
                    c20 = _mm256_load_ps(y2 + sq); c21 = _mm256_load_ps(y2 + sq + 8);
                    c30 = _mm256_load_ps(y3 + sq); c31 = _mm256_load_ps(y3 + sq + 8);
                }
            } else if (bias) {
                c00 = c01 = _mm256_set1_ps(bias[n + 0]);
                c10 = c11 = _mm256_set1_ps(bias[n + 1]);
                c20 = c21 = _mm256_set1_ps(bias[n + 2]);
                c30 = c31 = _mm256_set1_ps(bias[n + 3]);
            } else {
                c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = _mm256_setzero_ps();
            }
            for (int k = 0; k < K; ++k) {
                const __m256 x0 = _mm256_load_ps(X + k * 64 + sq);
                const __m256 x1 = _mm256_load_ps(X + k * 64 + sq + 8);
                const __m256 a0 = _mm256_broadcast_ss(w0 + k);
                c00 = _mm256_fmadd_ps(a0, x0, c00); c01 = _mm256_fmadd_ps(a0, x1, c01);
                const __m256 a1 = _mm256_broadcast_ss(w1 + k);
                c10 = _mm256_fmadd_ps(a1, x0, c10); c11 = _mm256_fmadd_ps(a1, x1, c11);
                const __m256 a2 = _mm256_broadcast_ss(w2 + k);
                c20 = _mm256_fmadd_ps(a2, x0, c20); c21 = _mm256_fmadd_ps(a2, x1, c21);
                const __m256 a3 = _mm256_broadcast_ss(w3 + k);
                c30 = _mm256_fmadd_ps(a3, x0, c30); c31 = _mm256_fmadd_ps(a3, x1, c31);
            }
            if (silu) {
                auto do_silu = [&](__m256 v) {
                    return _mm256_mul_ps(v, avx2_rcp_ps(_mm256_add_ps(v_one, avx2_exp2_ps(_mm256_mul_ps(v, v_nlog2e)))));
                };
                c00 = do_silu(c00); c01 = do_silu(c01); c10 = do_silu(c10); c11 = do_silu(c11);
                c20 = do_silu(c20); c21 = do_silu(c21); c30 = do_silu(c30); c31 = do_silu(c31);
            }
            _mm256_store_ps(y0 + sq, c00); _mm256_store_ps(y0 + sq + 8, c01);
            _mm256_store_ps(y1 + sq, c10); _mm256_store_ps(y1 + sq + 8, c11);
            _mm256_store_ps(y2 + sq, c20); _mm256_store_ps(y2 + sq + 8, c21);
            _mm256_store_ps(y3 + sq, c30); _mm256_store_ps(y3 + sq + 8, c31);
        }
    }
    for (; n < N; ++n) {
        const float* wn = W + n * K;
        float* yn = Y + n * 64;
        for (int sq = 0; sq < 64; sq += 16) {
            __m256 c0, c1;
            if (add_to_y) {
                const __m256 bv = bias ? _mm256_set1_ps(bias[n]) : _mm256_setzero_ps();
                c0 = _mm256_add_ps(_mm256_load_ps(yn + sq), bv);
                c1 = _mm256_add_ps(_mm256_load_ps(yn + sq + 8), bv);
            } else {
                c0 = c1 = bias ? _mm256_set1_ps(bias[n]) : _mm256_setzero_ps();
            }
            for (int k = 0; k < K; ++k) {
                const __m256 a = _mm256_broadcast_ss(wn + k);
                c0 = _mm256_fmadd_ps(a, _mm256_load_ps(X + k * 64 + sq), c0);
                c1 = _mm256_fmadd_ps(a, _mm256_load_ps(X + k * 64 + sq + 8), c1);
            }
            if (silu) {
                c0 = _mm256_mul_ps(c0, avx2_rcp_ps(_mm256_add_ps(v_one, avx2_exp2_ps(_mm256_mul_ps(c0, v_nlog2e)))));
                c1 = _mm256_mul_ps(c1, avx2_rcp_ps(_mm256_add_ps(v_one, avx2_exp2_ps(_mm256_mul_ps(c1, v_nlog2e)))));
            }
            _mm256_store_ps(yn + sq, c0); _mm256_store_ps(yn + sq + 8, c1);
        }
    }
}

struct CpuV4Model {
    V4Spec sp;
    std::vector<float> P;
    std::vector<float> Efull_log2[kStages];  // [H * 64 * 64] pre-scaled by log2(e)!
    std::vector<float> wg_log2[kStages];     // [H * kGaugeLinks] pre-scaled by log2(e)!
    std::vector<float> Mqk_log2[kStages];    // [H * 9] = log2(e) * beta_h * M_qk!
    std::vector<float> Vmat[kStages];        // [H * 9] = v_scale[h] * R(r_V[h])!
    float c_om_a[kStages][kMaxH]{}, gam_a[kStages][kMaxH]{};
    float c_om_m[kStages][kMaxH]{}, gam_m[kStages][kMaxH]{};
    float c_om_vc[kMaxH]{}, gam_vc[kMaxH]{};
    std::vector<float> w_vc;            // [H * kVcChans]
    std::vector<float> Rmat_vc;         // [kVcCorSlots * H * 9] untied corner subring for V-Cycle restrict
    std::vector<float> Rmat;            // [17 * H * 9]
    std::vector<float> Mqk_m, Vmat_m, E_macro_m;  // Macro-Spinor [H * 9] & [H * kMacroOrbs]
    float beta_m[kMaxH]{}, c_om_ma[kMaxH]{}, gam_ma[kMaxH]{}, c_om_mm[kMaxH]{}, gam_mm[kMaxH]{};
    std::vector<float> W_pself, W_pqin, W_pqout, W_pe, W_pdc;  // [pol_hid * D] pre-multiplied C_* @ B_pol
    std::vector<float> W_pfg;           // [pol_hid * kPhaseDim] pre-multiplied U_pfg @ V_pfg (col 3 = 0)
    float palph[4][kMaxPolHid]{};       // Pre-computed sigmoid(g_reg / g_dual) for pol_ctx_mode 1/2 (0 for mode 0!)
    float alpha_leg = 1.0f;
    std::vector<float> tile_orb;        // [3 * 10 * D]
    std::vector<float> pin_mid[kStages], pin_s0[kStages];
    bool initialized_ = false;

    void InitFromSpecParams(const V4Spec& spec_in, const std::vector<float>& params_in) {
        InitHostGeoTables();
        const std::string spec_err = ValidateV4Spec(spec_in);
        if (!spec_err.empty())
            throw std::runtime_error("CpuV4Model::InitFromSpecParams: invalid spec (" + spec_err + ")");
        if (params_in.size() != size_t(spec_in.total_params))
            throw std::runtime_error("CpuV4Model::InitFromSpecParams: parameter count mismatch (expected " +
                                     std::to_string(spec_in.total_params) + ", got " +
                                     std::to_string(params_in.size()) + ")");
        for (size_t i = 0; i < params_in.size(); ++i) {
            if (!std::isfinite(params_in[i]))
                throw std::runtime_error("CpuV4Model::InitFromSpecParams: non-finite parameter at index " +
                                         std::to_string(i));
        }
        initialized_ = false;
        sp = spec_in;
        P  = params_in;
        const int H = sp.H, D = sp.D;
        constexpr float kLog2E = 1.44269504088896341f;
        auto sigf = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
        auto spf  = [](float x) { return (x > 20.0f) ? x : std::log1p(std::exp(x)); };

        tile_orb.resize(size_t(kDedTiles * kOrbits * D));
        for (int t = 0; t < kDedTiles; ++t)
            for (int o = 0; o < kOrbits; ++o)
                for (int d = 0; d < D; ++d)
                    tile_orb[(t * kOrbits + o) * D + d] = P[sp.off_tile + t*D + d] + P[sp.off_orbit + o*D + d];

        for (int st = 0; st < kStages; ++st) {
            const auto& blk = sp.blk[st];
            std::vector<float> eo(size_t(H) * 100, 0.0f);
            for (int h = 0; h < H; ++h) {
                for (int oi = 0; oi < 10; ++oi)
                    for (int oj = 0; oj < 10; ++oj)
                        for (int r = 0; r < sp.R_o; ++r)
                            eo[h*100 + oi*10 + oj] += P[blk.uoq + (h*sp.R_o + r)*10 + oi] * P[blk.uok + (h*sp.R_o + r)*10 + oj];
            }
            Efull_log2[st].resize(size_t(H) * 64 * 64);
            wg_log2[st].resize(size_t(H) * kGaugeLinks);
            Mqk_log2[st].resize(size_t(H) * 9);
            Vmat[st].resize(size_t(H) * 9);
            for (int h = 0; h < H; ++h) {
                for (int g = 0; g < kGaugeLinks; ++g)
                    wg_log2[st][h * kGaugeLinks + g] = kLog2E * P[blk.wg + h * kGaugeLinks + g];
                const float beta = 0.1f + 9.9f * sigf(P[blk.beta + h]);
                const float vsc  = P[blk.vscale + h];
                const float* rv  = &P[blk.rv + h * 3];
                const float vx = rv[0], vy = rv[1], vz = rv[2];
                const float td = 2.0f / (1.0f + vx*vx + vy*vy + vz*vz);
                float* vm = &Vmat[st][h * 9];
                vm[0] = vsc * (1.0f - td*(vy*vy + vz*vz)); vm[1] = vsc * td*(vx*vy - vz);             vm[2] = vsc * td*(vx*vz + vy);
                vm[3] = vsc * td*(vx*vy + vz);             vm[4] = vsc * (1.0f - td*(vx*vx + vz*vz)); vm[5] = vsc * td*(vy*vz - vx);
                vm[6] = vsc * td*(vx*vz - vy);             vm[7] = vsc * td*(vy*vz + vx);             vm[8] = vsc * (1.0f - td*(vx*vx + vy*vy));

                c_om_a[st][h] = 0.5f * spf(P[blk.omega + h]);
                gam_a[st][h]  = 0.8f * sigf(P[blk.gamma + h]);
                c_om_m[st][h] = 0.5f * spf(P[blk.omega_mix + h]);
                gam_m[st][h]  = 0.8f * sigf(P[blk.gamma_mix + h]);
                const float a_m = P[blk.mqk_abw + h*5 + 0], b_m = P[blk.mqk_abw + h*5 + 1];
                const float wx  = P[blk.mqk_abw + h*5 + 2], wy  = P[blk.mqk_abw + h*5 + 3], wz = P[blk.mqk_abw + h*5 + 4];
                const float th  = P[blk.mqk_ang + h*2 + 0], ph  = P[blk.mqk_ang + h*2 + 1];
                const float nx = std::sin(th)*std::cos(ph), ny = std::sin(th)*std::sin(ph), nz = std::cos(th);
                const float mq_src[9] = {
                    a_m + b_m*nx*nx, b_m*nx*ny - wz,  b_m*nx*nz + wy,
                    b_m*ny*nx + wz,  a_m + b_m*ny*ny, b_m*ny*nz - wx,
                    b_m*nz*nx - wy,  b_m*nz*ny + wx,  a_m + b_m*nz*nz
                };
                float* mq_dst = &Mqk_log2[st][h * 9];
                for (int k = 0; k < 9; ++k) mq_dst[k] = kLog2E * beta * mq_src[k];
                const float* ue_h = &P[blk.ue + h * sp.R_e];
                for (int i = 0; i < 64; ++i) {
                    const int oi = h_sq_orbit[i];
                    float* dst = &Efull_log2[st][(h * 64 + i) * 64];
                    for (int j = 0; j < 64; ++j) {
                        const int ij = i * 64 + j;
                        float er = eo[h * 100 + oi * 10 + h_sq_orbit[j]];
                        for (int r = 0; r < sp.R_e; ++r) er += ue_h[r] * h_ana64[r][ij];
                        dst[j] = kLog2E * er;
                    }
                }
            }
            const int R = sp.R_ax, D2 = 2 * D;
            pin_mid[st].resize(size_t(R) * D);
            pin_s0[st].resize(size_t(R) * D);
            for (int r = 0; r < R; ++r) {
                std::memcpy(&pin_mid[st][r * D], &P[blk.pin + r * D2],     size_t(D) * 4);
                std::memcpy(&pin_s0[st][r * D],  &P[blk.pin + r * D2 + D], size_t(D) * 4);
            }
        }
        w_vc.resize(size_t(H) * kVcChans);
        for (int h = 0; h < H; ++h) {
            c_om_vc[h] = 0.5f * spf(P[sp.off_omvc + h]);
            gam_vc[h]  = 0.8f * sigf(P[sp.off_gamvc + h]);
            for (int c = 0; c < kVcChans; ++c) w_vc[h * kVcChans + c] = P[sp.off_wvc + h * kVcChans + c];
        }
        Rmat_vc.resize(size_t(kVcCorSlots) * H * 9);
        for (int sl = 0; sl < kVcCorSlots; ++sl) {
            for (int h = 0; h < H; ++h) {
                const float* v = &P[sp.off_vrot_vc + (sl * H + h) * 3];
                const float vx = v[0], vy = v[1], vz = v[2];
                const float td = 2.0f / (1.0f + vx*vx + vy*vy + vz*vz);
                float* m = &Rmat_vc[(sl * H + h) * 9];
                m[0] = 1.0f - td*(vy*vy + vz*vz); m[1] = td*(vx*vy - vz);         m[2] = td*(vx*vz + vy);
                m[3] = td*(vx*vy + vz);           m[4] = 1.0f - td*(vx*vx+vz*vz); m[5] = td*(vy*vz - vx);
                m[6] = td*(vx*vz - vy);           m[7] = td*(vy*vz + vx);         m[8] = 1.0f - td*(vx*vx+vy*vy);
            }
        }
        Rmat.resize(size_t(kNumSlots) * H * 9);
        for (int sl = 0; sl < kNumSlots; ++sl) {
            for (int h = 0; h < H; ++h) {
                const float* v = &P[sp.off_vrot + (sl * H + h) * 3];
                const float vx = v[0], vy = v[1], vz = v[2];
                const float td = 2.0f / (1.0f + vx*vx + vy*vy + vz*vz);
                float* m = &Rmat[(sl * H + h) * 9];
                m[0] = 1.0f - td*(vy*vy + vz*vz); m[1] = td*(vx*vy - vz);         m[2] = td*(vx*vz + vy);
                m[3] = td*(vx*vy + vz);           m[4] = 1.0f - td*(vx*vx+vz*vz); m[5] = td*(vy*vz - vx);
                m[6] = td*(vx*vz - vy);           m[7] = td*(vy*vz + vx);         m[8] = 1.0f - td*(vx*vx+vy*vy);
            }
        }
        Mqk_m.resize(size_t(H) * 9); Vmat_m.resize(size_t(H) * 9); E_macro_m.resize(size_t(H) * kMacroOrbs);
        if (sp.emacro_rank == 0) {
            std::memcpy(E_macro_m.data(), &P[sp.off_m_emacro], size_t(H) * kMacroOrbs * 4);
        } else {
            for (int h = 0; h < H; ++h)
                for (int o = 0; o < kMacroOrbs; ++o) {
                    float s = P[sp.off_m_ebias + o];
                    for (int r = 0; r < sp.emacro_rank; ++r)
                        s += P[sp.off_m_eu + h * sp.emacro_rank + r] * P[sp.off_m_ev + r * kMacroOrbs + o];
                    E_macro_m[h * kMacroOrbs + o] = s;
                }
        }
        for (int h = 0; h < H; ++h) {
            beta_m[h]  = 0.1f + 9.9f * sigf(P[sp.off_m_beta + h]);
            c_om_ma[h] = 0.5f * spf(P[sp.off_m_omega + h]);
            gam_ma[h]  = 0.8f * sigf(P[sp.off_m_gamma + h]);
            c_om_mm[h] = 0.5f * spf(P[sp.off_m_omega_mix + h]);
            gam_mm[h]  = 0.8f * sigf(P[sp.off_m_gamma_mix + h]);
            const float vsc = P[sp.off_m_vscale + h];
            const float* rv = &P[sp.off_m_rv + h * 3];
            const float vx = rv[0], vy = rv[1], vz = rv[2], td = 2.0f / (1.0f + vx*vx + vy*vy + vz*vz);
            float* vm = &Vmat_m[h * 9];
            vm[0] = vsc*(1.0f - td*(vy*vy+vz*vz)); vm[1] = vsc*td*(vx*vy - vz);          vm[2] = vsc*td*(vx*vz + vy);
            vm[3] = vsc*td*(vx*vy + vz);           vm[4] = vsc*(1.0f - td*(vx*vx+vz*vz)); vm[5] = vsc*td*(vy*vz - vx);
            vm[6] = vsc*td*(vx*vz - vy);           vm[7] = vsc*td*(vy*vz + vx);          vm[8] = vsc*(1.0f - td*(vx*vx+vy*vy));
            const float a_m = P[sp.off_m_mqk_abw + h*5 + 0], b_m = P[sp.off_m_mqk_abw + h*5 + 1];
            const float wx  = P[sp.off_m_mqk_abw + h*5 + 2], wy  = P[sp.off_m_mqk_abw + h*5 + 3], wz = P[sp.off_m_mqk_abw + h*5 + 4];
            const float th  = P[sp.off_m_mqk_ang + h*2 + 0], ph  = P[sp.off_m_mqk_ang + h*2 + 1];
            const float nx = std::sin(th)*std::cos(ph), ny = std::sin(th)*std::sin(ph), nz = std::cos(th);
            float* mq = &Mqk_m[h * 9];
            mq[0] = a_m + b_m*nx*nx; mq[1] = b_m*nx*ny - wz;  mq[2] = b_m*nx*nz + wy;
            mq[3] = b_m*ny*nx + wz;  mq[4] = a_m + b_m*ny*ny; mq[5] = b_m*ny*nz - wx;
            mq[6] = b_m*nz*nx - wy;  mq[7] = b_m*nz*ny + wx;  mq[8] = a_m + b_m*nz*nz;
        }
        auto expand_pol_f = [&](int off_c, std::vector<float>& dst) {
            dst.assign(size_t(sp.pol_hid) * D, 0.0f);
            for (int j = 0; j < sp.pol_hid; ++j)
                for (int d = 0; d < D; ++d)
                    for (int r = 0; r < sp.R_pb; ++r)
                        dst[j * D + d] += P[off_c + j * sp.R_pb + r] * P[sp.off_bpol + r * D + d];
        };
        expand_pol_f(sp.off_cp_self, W_pself);
        expand_pol_f(sp.off_cp_qin,  W_pqin);
        expand_pol_f(sp.off_cp_qout, W_pqout);
        expand_pol_f(sp.off_cp_e,    W_pe);
        expand_pol_f(sp.off_cp_dc,   W_pdc);
        W_pfg.assign(size_t(sp.pol_hid) * kPhaseDim, 0.0f);
        for (int j = 0; j < sp.pol_hid; ++j) {
            for (int p10 = 0; p10 < kPolPhaseDim; ++p10) {
                const int p11 = (p10 < 3) ? p10 : (p10 + 1);
                float sf = 0.0f;
                for (int r = 0; r < sp.R_pfg; ++r) sf += P[sp.off_upfg + j*sp.R_pfg + r] * P[sp.off_vpfg + r*kPolPhaseDim + p10];
                W_pfg[j*kPhaseDim + p11] = sf;
            }
            for (int t = 0; t < 4; ++t) palph[t][j] = 0.0f;
            if (sp.pol_ctx_mode == 1) {
                const float a = sigf(P[sp.off_greg + j]);
                for (int t = 0; t < 4; ++t) palph[t][j] = a;
            } else if (sp.pol_ctx_mode == 2 || sp.pol_ctx_mode == 3) {
                for (int t = 0; t < 4; ++t) palph[t][j] = sigf(P[sp.off_greg + t * sp.pol_hid + j]);
            }
        }
        alpha_leg = spf(P[sp.off_aleg]);
        initialized_ = true;
    }

    void Load(const std::string& path) {
        InitHostGeoTables();
        std::vector<float> params;
        V4Spec spec = LoadV4Ckpt(path, params);
        InitFromSpecParams(spec, params);
    }

    struct DumpTap {
        float* S0; float* S1; float* S2; float* Mreg; float* Csp; float* mar; float* logits;
    };

    PolicyValue Eval(const Othello8State& st, float temp = 1.0f, DumpTap* tap = nullptr) const {
        InitHostGeoTables();
        if (!initialized_ || sp.total_params <= 0 || P.size() != size_t(sp.total_params))
            throw std::runtime_error("CpuV4Model::Eval: model is not initialized");
        if (!std::isfinite(temp) || !(temp > 0.0f))
            throw std::runtime_error("CpuV4Model::Eval: temperature must be finite and > 0");
        const int H = sp.H, D = sp.D;
        uint8_t ded_tile[64];
        alignas(32) float df_all[64 * kHopfFeats], phi[kPhaseDim];
        uint64_t gauge_links[64 * kGaugeLinks];
        RunLayer0V4SwarCpu(st.my, st.opp, ded_tile, df_all, phi, gauge_links);

        // SoA layout: [D][64] so 64 squares = exact 8 AVX2 vectors (ZERO hsum, ZERO scalar tails!)
        alignas(32) float S0[kMaxD * 64], Scur[kMaxD * 64], S_mid[kMaxD * 64];
        for (int sq = 0; sq < 64; ++sq) {
            alignas(32) float ev[kMaxD];
            const float* base = &tile_orb[(ded_tile[sq] * kOrbits + h_sq_orbit[sq]) * D];
            std::memcpy(ev, base, size_t(D) * 4);
            const float* df = df_all + sq * kHopfFeats;
            for (int f = 0; f < kHopfFeats; ++f) {
                const float fv = df[f];
                if (fv == 0.0f) continue;
                const float* hw = &P[sp.off_hopf + f * D];
                const __m256 vfv = _mm256_set1_ps(fv);
                int d = 0;
                for (; d + 8 <= D; d += 8)
                    _mm256_store_ps(ev + d, _mm256_fmadd_ps(_mm256_loadu_ps(hw + d), vfv, _mm256_load_ps(ev + d)));
                for (; d < D; ++d) ev[d] += hw[d] * fv;
            }
            for (int h = 0; h < H; ++h) {
                const float a = ev[h*3], b = ev[h*3+1], c = ev[h*3+2];
                const float iv = 1.0f / std::sqrt(a*a + b*b + c*c + 1e-8f);
                S0[(h*3 + 0) * 64 + sq] = a * iv;
                S0[(h*3 + 1) * 64 + sq] = b * iv;
                S0[(h*3 + 2) * 64 + sq] = c * iv;
            }
        }
        std::memcpy(Scur, S0, size_t(D * 64) * 4);
        auto dump_soa = [&](float* dst, const float* src) {
            for (int sq = 0; sq < 64; ++sq)
                for (int d = 0; d < D; ++d) dst[sq * D + d] = src[d * 64 + sq];
        };
        if (tap && tap->S0) dump_soa(tap->S0, S0);

        const int R_ax = sp.R_ax, d_hid = sp.d_hid;
        alignas(32) float ax_s0[32 * 64], ax[32 * 64], hid[128 * 64], bm_soa[kMaxD * 64];
        // Pre-expand 3 dynamical gauge-link bitmasks ONCE per board -> bake into per-stage E_st ONCE per stage (0 inner-loop overhead!)
        alignas(32) float f_go[4096], f_gm[4096], f_gb[4096];
        for (int i = 0; i < 64; ++i) {
            const uint64_t go = gauge_links[i * kGaugeLinks + 0];
            const uint64_t gm = gauge_links[i * kGaugeLinks + 1];
            const uint64_t gb = gauge_links[i * kGaugeLinks + 2];
            for (int j = 0; j < 64; j += 8) {
                _mm256_store_ps(f_go + i * 64 + j, _mm256_load_ps(h_byte_mask_ps[(go >> j) & 0xFFu]));
                _mm256_store_ps(f_gm + i * 64 + j, _mm256_load_ps(h_byte_mask_ps[(gm >> j) & 0xFFu]));
                _mm256_store_ps(f_gb + i * 64 + j, _mm256_load_ps(h_byte_mask_ps[(gb >> j) & 0xFFu]));
            }
        }
        static thread_local float E_st[kMaxH * 4096] __attribute__((aligned(32)));

        constexpr float kInvU2 = 1.0f / (kUMaxS2 * kUMaxS2);
        const __m256 v_zero = _mm256_setzero_ps();
        const int Ktot = sp.K1 + sp.K2;

        for (int k = 0; k < Ktot; ++k) {
            const int st_idx = (k < sp.K1) ? 0 : 1;
            if (k == 0 || k == sp.K1) {
                SoaMatMul4x16(pin_s0[st_idx].data(), S0, ax_s0, R_ax, D);
                for (int h = 0; h < H; ++h) {
                    const float* src = &Efull_log2[st_idx][h * 4096];
                    float* dst = E_st + h * 4096;
                    const __m256 v0 = _mm256_set1_ps(wg_log2[st_idx][h * kGaugeLinks + 0]);
                    const __m256 v1 = _mm256_set1_ps(wg_log2[st_idx][h * kGaugeLinks + 1]);
                    const __m256 v2 = _mm256_set1_ps(wg_log2[st_idx][h * kGaugeLinks + 2]);
                    for (int p = 0; p < 4096; p += 8) {
                        __m256 e = _mm256_loadu_ps(src + p);
                        e = _mm256_fmadd_ps(v0, _mm256_load_ps(f_go + p), e);
                        e = _mm256_fmadd_ps(v1, _mm256_load_ps(f_gm + p), e);
                        e = _mm256_fmadd_ps(v2, _mm256_load_ps(f_gb + p), e);
                        _mm256_store_ps(dst + p, e);
                    }
                }
            }
            const auto& blk = sp.blk[st_idx];

            // 2-Row Blocked Attention + Pre-Baked Stage Gauge E_st + Folded exp2 + Factored Vmat + 8-Wide AVX2 S^2 LLG!
            for (int h = 0; h < H; ++h) {
                const float* sx = &Scur[(h*3 + 0) * 64];
                const float* sy = &Scur[(h*3 + 1) * 64];
                const float* sz = &Scur[(h*3 + 2) * 64];
                const float* mq = &Mqk_log2[st_idx][h * 9];
                alignas(32) float qx[64], qy[64], qz[64], ux[64], uy[64], uz[64];
                const __m256 m0 = _mm256_set1_ps(mq[0]), m1 = _mm256_set1_ps(mq[1]), m2 = _mm256_set1_ps(mq[2]);
                const __m256 m3 = _mm256_set1_ps(mq[3]), m4 = _mm256_set1_ps(mq[4]), m5 = _mm256_set1_ps(mq[5]);
                const __m256 m6 = _mm256_set1_ps(mq[6]), m7 = _mm256_set1_ps(mq[7]), m8 = _mm256_set1_ps(mq[8]);
                for (int j = 0; j < 64; j += 8) {
                    const __m256 vsx = _mm256_load_ps(sx + j), vsy = _mm256_load_ps(sy + j), vsz = _mm256_load_ps(sz + j);
                    _mm256_store_ps(qx + j, _mm256_fmadd_ps(m0, vsx, _mm256_fmadd_ps(m1, vsy, _mm256_mul_ps(m2, vsz))));
                    _mm256_store_ps(qy + j, _mm256_fmadd_ps(m3, vsx, _mm256_fmadd_ps(m4, vsy, _mm256_mul_ps(m5, vsz))));
                    _mm256_store_ps(qz + j, _mm256_fmadd_ps(m6, vsx, _mm256_fmadd_ps(m7, vsy, _mm256_mul_ps(m8, vsz))));
                }
                const float* ef_h = E_st + h * 4096;
                for (int i = 0; i < 64; i += 2) {
                    const __m256 qx0 = _mm256_set1_ps(qx[i]),   qy0 = _mm256_set1_ps(qy[i]),   qz0 = _mm256_set1_ps(qz[i]);
                    const __m256 qx1 = _mm256_set1_ps(qx[i+1]), qy1 = _mm256_set1_ps(qy[i+1]), qz1 = _mm256_set1_ps(qz[i+1]);
                    const float* ef0 = ef_h + i * 64;
                    const float* ef1 = ef_h + (i + 1) * 64;
                    alignas(32) float zv0[64], zv1[64];
                    __m256 mx0 = _mm256_set1_ps(-1e30f), mx1 = _mm256_set1_ps(-1e30f);
                    for (int j = 0; j < 64; j += 8) {
                        const __m256 vsx = _mm256_load_ps(sx + j), vsy = _mm256_load_ps(sy + j), vsz = _mm256_load_ps(sz + j);
                        __m256 z0 = _mm256_fmadd_ps(qx0, vsx, _mm256_load_ps(ef0 + j));
                        z0 = _mm256_fmadd_ps(qy0, vsy, z0); z0 = _mm256_fmadd_ps(qz0, vsz, z0);
                        _mm256_store_ps(zv0 + j, z0); mx0 = _mm256_max_ps(mx0, z0);
                        __m256 z1 = _mm256_fmadd_ps(qx1, vsx, _mm256_load_ps(ef1 + j));
                        z1 = _mm256_fmadd_ps(qy1, vsy, z1); z1 = _mm256_fmadd_ps(qz1, vsz, z1);
                        _mm256_store_ps(zv1 + j, z1); mx1 = _mm256_max_ps(mx1, z1);
                    }
                    auto hmax_bcast = [](__m256 v) {
                        __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
                        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
                        m = _mm_max_ps(m, _mm_shuffle_ps(m, m, 1));
                        return _mm256_set1_ps(_mm_cvtss_f32(m));
                    };
                    const __m256 bm0 = hmax_bcast(mx0), bm1 = hmax_bcast(mx1);
                    __m256 sm0 = v_zero, u00 = v_zero, u01 = v_zero, u02 = v_zero;
                    __m256 sm1 = v_zero, u10 = v_zero, u11 = v_zero, u12 = v_zero;
                    for (int j = 0; j < 64; j += 8) {
                        const __m256 vsx = _mm256_load_ps(sx + j), vsy = _mm256_load_ps(sy + j), vsz = _mm256_load_ps(sz + j);
                        const __m256 e0 = avx2_exp2_ps(_mm256_sub_ps(_mm256_load_ps(zv0 + j), bm0));
                        sm0 = _mm256_add_ps(sm0, e0);
                        u00 = _mm256_fmadd_ps(e0, vsx, u00); u01 = _mm256_fmadd_ps(e0, vsy, u01); u02 = _mm256_fmadd_ps(e0, vsz, u02);
                        const __m256 e1 = avx2_exp2_ps(_mm256_sub_ps(_mm256_load_ps(zv1 + j), bm1));
                        sm1 = _mm256_add_ps(sm1, e1);
                        u10 = _mm256_fmadd_ps(e1, vsx, u10); u11 = _mm256_fmadd_ps(e1, vsy, u11); u12 = _mm256_fmadd_ps(e1, vsz, u12);
                    }
                    const float is0 = 1.0f / avx2_hsum_ps(sm0), is1 = 1.0f / avx2_hsum_ps(sm1);
                    ux[i]   = avx2_hsum_ps(u00) * is0; uy[i]   = avx2_hsum_ps(u01) * is0; uz[i]   = avx2_hsum_ps(u02) * is0;
                    ux[i+1] = avx2_hsum_ps(u10) * is1; uy[i+1] = avx2_hsum_ps(u11) * is1; uz[i+1] = avx2_hsum_ps(u12) * is1;
                }
                // Vectorized 8-wide factored Vmat (v_scale * R(r_V)) + 8-wide S^2 LLG!
                const float* vm = &Vmat[st_idx][h * 9];
                const __m256 v0 = _mm256_set1_ps(vm[0]), v1 = _mm256_set1_ps(vm[1]), v2 = _mm256_set1_ps(vm[2]);
                const __m256 v3 = _mm256_set1_ps(vm[3]), v4 = _mm256_set1_ps(vm[4]), v5 = _mm256_set1_ps(vm[5]);
                const __m256 v6 = _mm256_set1_ps(vm[6]), v7 = _mm256_set1_ps(vm[7]), v8 = _mm256_set1_ps(vm[8]);
                const float c_om = c_om_a[st_idx][h];
                const __m256 vcom = _mm256_set1_ps(c_om);
                const __m256 vcom2 = _mm256_set1_ps(c_om * c_om * kInvU2);
                const __m256 vhgam = _mm256_set1_ps(0.5f * gam_a[st_idx][h]);
                float* ox_p = &S_mid[(h*3 + 0) * 64];
                float* oy_p = &S_mid[(h*3 + 1) * 64];
                float* oz_p = &S_mid[(h*3 + 2) * 64];
                for (int j = 0; j < 64; j += 8) {
                    const __m256 vux = _mm256_load_ps(ux + j), vuy = _mm256_load_ps(uy + j), vuz = _mm256_load_ps(uz + j);
                    const __m256 bx = _mm256_fmadd_ps(v0, vux, _mm256_fmadd_ps(v1, vuy, _mm256_mul_ps(v2, vuz)));
                    const __m256 by = _mm256_fmadd_ps(v3, vux, _mm256_fmadd_ps(v4, vuy, _mm256_mul_ps(v5, vuz)));
                    const __m256 bz = _mm256_fmadd_ps(v6, vux, _mm256_fmadd_ps(v7, vuy, _mm256_mul_ps(v8, vuz)));
                    __m256 ox, oy, oz;
                    Avx2S2LlgStep8(_mm256_load_ps(sx + j), _mm256_load_ps(sy + j), _mm256_load_ps(sz + j),
                                   bx, by, bz, vcom, vcom2, vhgam, ox, oy, oz);
                    _mm256_store_ps(ox_p + j, ox); _mm256_store_ps(oy_p + j, oy); _mm256_store_ps(oz_p + j, oz);
                }
            }

            // Ultra-Fast 4x16 SoA Reaction MLP (ZERO hsum, ZERO scalar tails, Fused AVX2 SiLU!)
            std::memcpy(ax, ax_s0, size_t(R_ax * 64) * 4);
            SoaMatMul4x16(pin_mid[st_idx].data(), S_mid, ax, R_ax, D, nullptr, true, false);
            SoaMatMul4x16(&P[blk.wup], ax, hid, d_hid, R_ax, &P[blk.bup], false, true);
            SoaMatMul4x16(&P[blk.wdn], hid, ax, R_ax, d_hid, &P[blk.bdn], true, false);
            SoaMatMul4x16(&P[blk.qout], ax, bm_soa, D, R_ax, &P[blk.bout], false, false);

            // Vectorized 8-wide S^2 Mix-LLG!
            for (int h = 0; h < H; ++h) {
                const float c_om = c_om_m[st_idx][h];
                const __m256 vcom  = _mm256_set1_ps(c_om);
                const __m256 vcom2 = _mm256_set1_ps(c_om * c_om * kInvU2);
                const __m256 vhgam = _mm256_set1_ps(0.5f * gam_m[st_idx][h]);
                const float* smx = &S_mid[(h*3 + 0) * 64], *smy = &S_mid[(h*3 + 1) * 64], *smz = &S_mid[(h*3 + 2) * 64];
                const float* bmx = &bm_soa[(h*3 + 0) * 64], *bmy = &bm_soa[(h*3 + 1) * 64], *bmz = &bm_soa[(h*3 + 2) * 64];
                float* ox_p = &Scur[(h*3 + 0) * 64], *oy_p = &Scur[(h*3 + 1) * 64], *oz_p = &Scur[(h*3 + 2) * 64];
                for (int j = 0; j < 64; j += 8) {
                    __m256 ox, oy, oz;
                    Avx2S2LlgStep8(_mm256_load_ps(smx + j), _mm256_load_ps(smy + j), _mm256_load_ps(smz + j),
                                   _mm256_load_ps(bmx + j), _mm256_load_ps(bmy + j), _mm256_load_ps(bmz + j),
                                   vcom, vcom2, vhgam, ox, oy, oz);
                    _mm256_store_ps(ox_p + j, ox); _mm256_store_ps(oy_p + j, oy); _mm256_store_ps(oz_p + j, oz);
                }
            }
            // Exact 2-Level Kadanoff Multigrid V-Cycle (64 -> 18 -> 64) at Stage 0 -> Stage 1 boundary!
            if (k == sp.K1 - 1 && sp.K1 > 0 && sp.K2 > 0) {
                alignas(32) float M_vc[kVcNodes][kMaxD]{};
                int nl = 0;
                for (int sq = 0; sq < 64; ++sq) if (df_all[sq * kHopfFeats + 0] > 0.5f) ++nl;
                const float inv_l = (nl > 0) ? (1.0f / float(nl)) : 0.0f;
                for (int h = 0; h < H; ++h) {
                    const float* sx = &Scur[(h*3 + 0) * 64];
                    const float* sy = &Scur[(h*3 + 1) * 64];
                    const float* sz = &Scur[(h*3 + 2) * 64];
                    for (int reg = 0; reg < kNumRegs; ++reg) {
                        const int len = h_reg_len[reg];
                        const float inv = 1.0f / float(len);
                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
                        for (int t = 0; t < len; ++t) {
                            const int sq = h_reg_sq[reg][t], sl = h_reg_slot[reg][t];
                            const float* m = (sl < kVcCorSlots) ? &Rmat_vc[(sl * H + h) * 9] : &Rmat[(sl * H + h) * 9];
                            const float s0 = sx[sq], s1 = sy[sq], s2 = sz[sq];
                            a0 += m[0]*s0 + m[1]*s1 + m[2]*s2;
                            a1 += m[3]*s0 + m[4]*s1 + m[5]*s2;
                            a2 += m[6]*s0 + m[7]*s1 + m[8]*s2;
                        }
                        M_vc[reg][h*3 + 0] = a0 * inv;
                        M_vc[reg][h*3 + 1] = a1 * inv;
                        M_vc[reg][h*3 + 2] = a2 * inv;
                    }
                    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
                    for (int sq = 0; sq < 64; ++sq) {
                        const float s0 = sx[sq], s1 = sy[sq], s2 = sz[sq];
                        g0 += s0; g1 += s1; g2 += s2;
                        if (df_all[sq * kHopfFeats + 0] > 0.5f) { l0 += s0; l1 += s1; l2 += s2; }
                    }
                    M_vc[15][h*3+0] = l0 * inv_l; M_vc[15][h*3+1] = l1 * inv_l; M_vc[15][h*3+2] = l2 * inv_l;
                    M_vc[16][h*3+0] = g0 * (1.0f / 64.0f); M_vc[16][h*3+1] = g1 * (1.0f / 64.0f); M_vc[16][h*3+2] = g2 * (1.0f / 64.0f);

                    alignas(32) float bx[64], by[64], bz[64];
                    const float* wh = &w_vc[h * kVcChans];
                    for (int i = 0; i < 64; ++i) {
                        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
                        for (int c = 0; c < kVcChans; ++c) {
                            const float wc = wh[c];
                            const int n0 = h_vc_idx[i][c][0], n1 = h_vc_idx[i][c][1];
                            const float w0 = h_vc_wt[i][c][0], w1 = h_vc_wt[i][c][1];
                            b0 += wc * (w0 * M_vc[n0][h*3+0] + w1 * M_vc[n1][h*3+0]);
                            b1 += wc * (w0 * M_vc[n0][h*3+1] + w1 * M_vc[n1][h*3+1]);
                            b2 += wc * (w0 * M_vc[n0][h*3+2] + w1 * M_vc[n1][h*3+2]);
                        }
                        bx[i] = b0; by[i] = b1; bz[i] = b2;
                    }
                    const float c_om = c_om_vc[h];
                    const __m256 vcom  = _mm256_set1_ps(c_om);
                    const __m256 vcom2 = _mm256_set1_ps(c_om * c_om * kInvU2);
                    const __m256 vhgam = _mm256_set1_ps(0.5f * gam_vc[h]);
                    float* ox_p = &Scur[(h*3 + 0) * 64], *oy_p = &Scur[(h*3 + 1) * 64], *oz_p = &Scur[(h*3 + 2) * 64];
                    for (int j = 0; j < 64; j += 8) {
                        __m256 ox, oy, oz;
                        Avx2S2LlgStep8(_mm256_load_ps(ox_p + j), _mm256_load_ps(oy_p + j), _mm256_load_ps(oz_p + j),
                                       _mm256_load_ps(bx + j), _mm256_load_ps(by + j), _mm256_load_ps(bz + j),
                                       vcom, vcom2, vhgam, ox, oy, oz);
                        _mm256_store_ps(ox_p + j, ox); _mm256_store_ps(oy_p + j, oy); _mm256_store_ps(oz_p + j, oz);
                    }
                }
            }
            if (tap && k == sp.K1 - 1 && tap->S1) dump_soa(tap->S1, Scur);
        }
        if (tap && tap->S2) dump_soa(tap->S2, Scur);

        // Transpose Scur [D][64] -> Scur_aos [64][D] once (4.6K floats, ~2 us) for Kadanoff & Policy
        alignas(32) float Scur_aos[64 * kMaxD];
        alignas(32) float M_raw[kNumRegs][kMaxD]{}, M_fin[kNumRegs][kMaxD]{}, M_glb[kMaxD]{}, M_norm[32]{};
        for (int d = 0; d < D; ++d) {
            const float* sd = &Scur[d * 64];
            __m256 acc = v_zero;
            for (int j = 0; j < 64; j += 8) acc = _mm256_add_ps(acc, _mm256_load_ps(sd + j));
            M_glb[d] = avx2_hsum_ps(acc) * (1.0f / 64.0f);
            for (int sq = 0; sq < 64; ++sq) Scur_aos[sq * D + d] = sd[sq];
        }

        auto sigf = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
        for (int reg = 0; reg < kNumRegs; ++reg) {
            const int len = h_reg_len[reg];
            const float inv = 1.0f / float(len);
            for (int k = 0; k < len; ++k) {
                const int sq = h_reg_sq[reg][k], sl = h_reg_slot[reg][k];
                const float* s_sq = &Scur_aos[sq * D];
                for (int h = 0; h < H; ++h) {
                    const float* m = &Rmat[(sl * H + h) * 9];
                    const float* s = s_sq + h * 3;
                    M_raw[reg][h*3+0] += m[0]*s[0] + m[1]*s[1] + m[2]*s[2];
                    M_raw[reg][h*3+1] += m[3]*s[0] + m[4]*s[1] + m[5]*s[2];
                    M_raw[reg][h*3+2] += m[6]*s[0] + m[7]*s[1] + m[8]*s[2];
                }
            }
            for (int d = 0; d < D; ++d) M_raw[reg][d] *= inv;
        }
        if (sp.val_mode != 2) {
            const int gsize = H / sp.mnorm_grp;
            const float inv_g = 1.0f / float(gsize);
            auto norm3 = [&](int reg, int h) {
                const float* p = &M_raw[reg][h * 3];
                return std::sqrt(p[0]*p[0] + p[1]*p[1] + p[2]*p[2] + 1e-8f);
            };
            for (int h = 0; h < H; ++h) {
                float n0 = 0, n1 = 0, n2 = 0;
                for (int c = 0; c < 4; ++c) { n0 += norm3(c, h); n1 += norm3(4+c, h); n2 += norm3(8+c, h); }
                const float n3 = norm3(12, h) + norm3(13, h);
                const int grp = h / gsize;
                M_norm[0 * sp.mnorm_grp + grp] += (n0 * 0.25f) * inv_g;
                M_norm[1 * sp.mnorm_grp + grp] += (n1 * 0.25f) * inv_g;
                M_norm[2 * sp.mnorm_grp + grp] += (n2 * 0.25f) * inv_g;
                M_norm[3 * sp.mnorm_grp + grp] += (n3 * 0.50f) * inv_g;
            }
        }
        // Open 15-Region Macro-Spinor LLG PDE (CPU FP32 exact match!)
        auto cpu_s2_llg = [](const float s[3], const float B[3], float c_om, float gam, float out[3]) {
            const float b2 = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
            const float alpha = c_om / std::sqrt(1.0f + (c_om * c_om / (kUMaxS2 * kUMaxS2)) * b2);
            const float rx = B[0]*alpha, ry = B[1]*alpha, rz = B[2]*alpha;
            const float td = 2.0f / (1.0f + rx*rx + ry*ry + rz*rz);
            const float ax = ry*s[2] - rz*s[1], ay = rz*s[0] - rx*s[2], az = rx*s[1] - ry*s[0];
            const float cx = ry*az - rz*ay, cy = rz*ax - rx*az, cz = rx*ay - ry*ax;
            const float srx = s[0] + td*(ax + cx), sry = s[1] + td*(ay + cy), srz = s[2] + td*(az + cz);
            const float sc = (0.5f * gam) / std::sqrt(1.0f + b2);
            const float px = sc*B[0], py = sc*B[1], pz = sc*B[2];
            const float p2 = px*px + py*py + pz*pz, p0 = 1.0f + 0.25f*p2;
            const float ps = px*srx + py*sry + pz*srz, p02 = p0*p0;
            const float c1 = p02 - p2, c2 = 2.0f*(ps + p0), inv = 1.0f / (p02 + p2 + 2.0f*p0*ps);
            out[0] = (c1*srx + c2*px)*inv; out[1] = (c1*sry + c2*py)*inv; out[2] = (c1*srz + c2*pz)*inv;
        };
        alignas(32) float M0[kNumRegs][kMaxD]{}, Mmid[kNumRegs][kMaxD]{};
        for (int r = 0; r < kNumRegs; ++r) {
            const int rt = h_reg_type[r];
            for (int h = 0; h < H; ++h) {
                float x = M_raw[r][h*3+0] + P[sp.off_mtype + (rt*H + h)*3 + 0];
                float y = M_raw[r][h*3+1] + P[sp.off_mtype + (rt*H + h)*3 + 1];
                float z = M_raw[r][h*3+2] + P[sp.off_mtype + (rt*H + h)*3 + 2];
                float inv = 1.0f / std::sqrt(x*x + y*y + z*z + 1e-10f);
                M0[r][h*3+0] = x*inv; M0[r][h*3+1] = y*inv; M0[r][h*3+2] = z*inv;
                M_fin[r][h*3+0] = x*inv; M_fin[r][h*3+1] = y*inv; M_fin[r][h*3+2] = z*inv;
            }
        }
        float ax_phi_m[32]{};
        for (int ra = 0; ra < sp.R_ax_m; ++ra)
            for (int p = 0; p < kPhaseDim; ++p) ax_phi_m[ra] += P[sp.off_m_pphi + ra*kPhaseDim + p] * phi[p];
        for (int km = 0; km < sp.Km; ++km) {
            for (int h = 0; h < H; ++h) {
                const float* mq = &Mqk_m[h * 9];
                const float* vm = &Vmat_m[h * 9];
                const float* eh = &E_macro_m[h * kMacroOrbs];
                for (int i = 0; i < kNumRegs; ++i) {
                    const float* mi = &M_fin[i][h*3];
                    const float qi[3] = {
                        mq[0]*mi[0]+mq[1]*mi[1]+mq[2]*mi[2],
                        mq[3]*mi[0]+mq[4]*mi[1]+mq[5]*mi[2],
                        mq[6]*mi[0]+mq[7]*mi[1]+mq[8]*mi[2]
                    };
                    float z[kNumRegs], mx = -1e30f;
                    for (int j = 0; j < kNumRegs; ++j) {
                        const float* mj = &M_fin[j][h*3];
                        z[j] = beta_m[h]*(qi[0]*mj[0]+qi[1]*mj[1]+qi[2]*mj[2]) + eh[h_macro_orb[i][j]];
                        if (z[j] > mx) mx = z[j];
                    }
                    float sm = 0, u[3] = {0, 0, 0};
                    for (int j = 0; j < kNumRegs; ++j) {
                        float w = std::exp(z[j] - mx); sm += w;
                        u[0] += w*M_fin[j][h*3+0]; u[1] += w*M_fin[j][h*3+1]; u[2] += w*M_fin[j][h*3+2];
                    }
                    u[0] /= sm; u[1] /= sm; u[2] /= sm;
                    const float Bi[3] = {
                        vm[0]*u[0]+vm[1]*u[1]+vm[2]*u[2],
                        vm[3]*u[0]+vm[4]*u[1]+vm[5]*u[2],
                        vm[6]*u[0]+vm[7]*u[1]+vm[8]*u[2]
                    };
                    cpu_s2_llg(mi, Bi, c_om_ma[h], gam_ma[h], &Mmid[i][h*3]);
                }
            }
            for (int i = 0; i < kNumRegs; ++i) {
                float axm[32], hidm[64], dnm[32], bmm[kMaxD];
                for (int ra = 0; ra < sp.R_ax_m; ++ra) {
                    axm[ra] = ax_phi_m[ra]
                            + avx2_dot_ps(&P[sp.off_m_pin + ra*(2*D)],     Mmid[i], D)
                            + avx2_dot_ps(&P[sp.off_m_pin + ra*(2*D) + D], M0[i],   D);
                }
                for (int u = 0; u < sp.d_hid_m; ++u) {
                    float a = P[sp.off_m_bup + u];
                    for (int ra = 0; ra < sp.R_ax_m; ++ra) a += P[sp.off_m_wup + u*sp.R_ax_m + ra] * axm[ra];
                    hidm[u] = a * sigf(a);
                }
                for (int ra = 0; ra < sp.R_ax_m; ++ra) {
                    float a = axm[ra] + P[sp.off_m_bdn + ra];
                    for (int u = 0; u < sp.d_hid_m; ++u) a += P[sp.off_m_wdn + ra*sp.d_hid_m + u] * hidm[u];
                    dnm[ra] = a;
                }
                for (int d = 0; d < D; ++d) {
                    float a = P[sp.off_m_bout + d];
                    for (int ra = 0; ra < sp.R_ax_m; ++ra) a += P[sp.off_m_qout + d*sp.R_ax_m + ra] * dnm[ra];
                    bmm[d] = a;
                }
                for (int h = 0; h < H; ++h) cpu_s2_llg(&Mmid[i][h*3], &bmm[h*3], c_om_mm[h], gam_mm[h], &M_fin[i][h*3]);
            }
        }

        const bool has_std   = (sp.val_mode == 2 || sp.val_mode == 3);
        const bool has_mnorm = (sp.val_mode != 2);
        const bool has_vmar  = (sp.val_mode == 0 || sp.val_mode == 3);
        const bool has_vfilm = (sp.val_mode == 1 || sp.val_mode == 3);
        const bool has_mfilm = (sp.val_mode == 1);
        const int mnorm_off  = has_std ? (9 * D) : (6 * D);
        alignas(32) float zval[kMaxValFeat]{};
        for (int d = 0; d < D; ++d) {
            const float mu0 = 0.25f * (M_fin[0][d] + M_fin[1][d] + M_fin[2][d] + M_fin[3][d]);
            const float mu1 = 0.25f * (M_fin[4][d] + M_fin[5][d] + M_fin[6][d] + M_fin[7][d]);
            const float mu2 = 0.25f * (M_fin[8][d] + M_fin[9][d] + M_fin[10][d] + M_fin[11][d]);
            zval[0*D + d] = mu0;
            zval[1*D + d] = mu1;
            zval[2*D + d] = mu2;
            zval[3*D + d] = 0.50f * (M_fin[12][d] + M_fin[13][d]);
            zval[4*D + d] = M_fin[14][d];
            zval[5*D + d] = M_glb[d];
            if (has_std) {
                float v0 = 0, v1 = 0, v2 = 0;
                for (int c = 0; c < 4; ++c) {
                    float d0 = M_fin[c][d] - mu0;     v0 += d0 * d0;
                    float d1 = M_fin[4+c][d] - mu1;   v1 += d1 * d1;
                    float d2 = M_fin[8+c][d] - mu2;   v2 += d2 * d2;
                }
                zval[6*D + d] = std::sqrt(0.25f * v0 + 1e-6f);
                zval[7*D + d] = std::sqrt(0.25f * v1 + 1e-6f);
                zval[8*D + d] = std::sqrt(0.25f * v2 + 1e-6f);
            }
        }
        if (has_mnorm && sp.mnorm_dim > 0) std::memcpy(&zval[mnorm_off], M_norm, size_t(sp.mnorm_dim)*4);

        float u_val[kMaxRv]{}, u_mar[kMaxRv]{};
        for (int r = 0; r < sp.R_v; ++r) {
            u_val[r] = avx2_dot_ps(&P[sp.off_vthin + r*sp.val_feat], zval, sp.val_feat);
            if (!has_vmar) u_mar[r] = u_val[r];
        }
        if (has_vmar) {
            for (int r = 0; r < sp.R_m; ++r)
                u_mar[r] = avx2_dot_ps(&P[sp.off_vmar + r*sp.val_feat], zval, sp.val_feat);
        }
        float vr = P[sp.off_bv2], mr = P[sp.off_bm2];
        for (int p = 0; p < kPhaseDim; ++p) { vr += P[sp.off_wvphi+p]*phi[p]; mr += P[sp.off_wmphi+p]*phi[p]; }
        for (int r = 0; r < sp.R_v; ++r) {
            float wv = P[sp.off_wvp + r*(1 + kPhaseDim)];
            for (int p = 0; p < kPhaseDim; ++p) wv += P[sp.off_wvp + r*(1 + kPhaseDim) + 1 + p] * phi[p];
            vr += wv * u_val[r];
            if (has_vfilm) {
                float fg = 0.0f, fb = 0.0f;
                for (int p = 0; p < kPhaseDim; ++p) {
                    fg += P[sp.off_wvfg + r*kPhaseDim + p] * phi[p];
                    fb += P[sp.off_wvfb + r*kPhaseDim + p] * phi[p];
                }
                const float zr = (1.0f + std::tanh(fg)) * u_val[r] + fb;
                const float hr = zr * sigf(zr);
                vr += P[sp.off_wv2r + r] * hr;
                if (has_mfilm) mr += P[sp.off_wm2r + r] * hr;
            }
        }
        for (int r = 0; r < sp.R_m; ++r) {
            float wm = P[sp.off_wmp + r*(1 + kPhaseDim)];
            for (int p = 0; p < kPhaseDim; ++p) wm += P[sp.off_wmp + r*(1 + kPhaseDim) + 1 + p] * phi[p];
            mr += wm * u_mar[r];
        }
        if (tap) {
            if (tap->Mreg) for (int r = 0; r < kNumRegs; ++r) std::memcpy(tap->Mreg + r * D, M_fin[r], size_t(D) * 4);
            if (tap->Csp && sp.mnorm_dim > 0) std::memcpy(tap->Csp, M_norm, size_t(sp.mnorm_dim) * 4);
            if (tap->mar)  *tap->mar = std::tanh(mr);
        }

        PolicyValue out; out.probs.fill(0.0f); out.value = std::tanh(vr);
        auto checked_out = [&](PolicyValue v) -> PolicyValue {
            if (!std::isfinite(v.value))
                throw std::runtime_error("CpuV4Model::Eval: non-finite value output");
            for (int sq = 0; sq < 64; ++sq) {
                if (!std::isfinite(v.probs[size_t(sq)]))
                    throw std::runtime_error("CpuV4Model::Eval: non-finite policy probability");
            }
            if (tap) {
                auto check_buf = [](const float* buf, int n, const char* what) {
                    if (!buf) return;
                    for (int i = 0; i < n; ++i) {
                        if (!std::isfinite(buf[i]))
                            throw std::runtime_error(std::string("CpuV4Model::Eval: non-finite ") + what + " output");
                    }
                };
                check_buf(tap->S0, D * 64, "S0 tap");
                check_buf(tap->S1, D * 64, "S1 tap");
                check_buf(tap->S2, D * 64, "S2 tap");
                check_buf(tap->Mreg, kNumRegs * D, "Mreg tap");
                if (sp.mnorm_dim > 0) check_buf(tap->Csp, sp.mnorm_dim, "Csp tap");
                if (tap->mar && !std::isfinite(*tap->mar))
                    throw std::runtime_error("CpuV4Model::Eval: non-finite margin output");
                if (tap->logits) {
                    for (int sq = 0; sq < 65; ++sq) {
                        if (!std::isfinite(tap->logits[sq]))
                            throw std::runtime_error("CpuV4Model::Eval: non-finite logit output");
                    }
                }
            }
            return v;
        };
        const uint64_t leg = st.LegalMask();
        const bool need_all_logits = (tap && tap->logits != nullptr);
        if (!leg && !need_all_logits) return checked_out(out);

        auto spf = [](float x) { return (x > 20.0f) ? x : std::log1p(std::exp(x)); };
        float pq_b[4][kMaxPolHid]{}, pe_b[4][kMaxPolHid]{}, pdc_b[3][kMaxPolHid]{}, psc[kMaxPolHid]{}, pmfin[kMaxPolHid]{};
        for (int j = 0; j < sp.pol_hid; ++j) {
            float fg = 0.0f;
            for (int p = 0; p < kPhaseDim; ++p) fg += W_pfg[j*kPhaseDim + p]*phi[p];
            psc[j] = 1.0f + std::tanh(fg);
            if (sp.pol_ctx_mode == 1 || sp.pol_ctx_mode == 3) {
                float uv = 0.0f;
                for (int r = 0; r < sp.R_v; ++r) uv += P[sp.off_wpmfin + j*sp.R_v + r] * u_val[r];
                pmfin[j] = uv;
            }
            const float a0 = palph[0][j], a1 = palph[1][j], a2 = palph[2][j], a3 = palph[3][j];
            for (int q = 0; q < 4; ++q) {
                if (sp.pol_ctx_mode == 0) {
                    pq_b[q][j] = avx2_dot_ps(&W_pqin[j*D],  M_raw[q],     D)
                               + avx2_dot_ps(&W_pqout[j*D], M_raw[4 + q], D);
                } else {
                    const float ri = avx2_dot_ps(&W_pqin[j*D],  M_raw[q],     D);
                    const float fi = avx2_dot_ps(&W_pqin[j*D],  M_fin[q],     D);
                    const float ro = avx2_dot_ps(&W_pqout[j*D], M_raw[4 + q], D);
                    const float fo = avx2_dot_ps(&W_pqout[j*D], M_fin[4 + q], D);
                    pq_b[q][j] = ((1.0f - a0)*ri + a0*fi) + ((1.0f - a1)*ro + a1*fo);
                }
            }
            for (int e = 0; e < 4; ++e) {
                const float re = avx2_dot_ps(&W_pe[j*D], M_raw[8 + e], D);
                pe_b[e][j] = (sp.pol_ctx_mode == 0) ? re : ((1.0f - a2)*re + a2*avx2_dot_ps(&W_pe[j*D], M_fin[8 + e], D));
            }
            for (int d = 0; d < 3; ++d) {
                const float rd = avx2_dot_ps(&W_pdc[j*D], M_raw[12 + d], D);
                pdc_b[d][j] = (sp.pol_ctx_mode == 0) ? rd : ((1.0f - a3)*rd + a3*avx2_dot_ps(&W_pdc[j*D], M_fin[12 + d], D));
            }
        }

        const float cleg_phi = P[sp.off_cleg + 0]*phi[0] + P[sp.off_cleg + 1]*phi[1] + P[sp.off_cleg + 2]*phi[2];
        const float* wleg_p  = &P[sp.off_wleg];
        auto eval_sq_logit = [&](int sq) -> float {
            const int qi = h_sq_q_idx[sq], ec = h_sq_e_cnt[sq], dc = h_sq_dc_cnt[sq];
            const float* si = &Scur_aos[sq * D];
            const float* dfi = df_all + sq * kHopfFeats;
            const float sk0 = dfi[8], sk1 = dfi[11], sk2 = dfi[14], sk3 = dfi[15], sk4 = dfi[17];
            float l = P[sp.off_bp2];
            for (int j = 0; j < sp.pol_hid; ++j) {
                const float* wps = &P[sp.off_wpskip + j * kPolSkip];
                float u = P[sp.off_bp1+j] + pmfin[j] + wps[0]*sk0 + wps[1]*sk1 + wps[2]*sk2 + wps[3]*sk3 + wps[4]*sk4
                        + avx2_dot_ps(&W_pself[j*D], si, D);
                if (qi >= 0) u += pq_b[qi][j];
                if (ec == 1) u += pe_b[h_sq_e_idx[sq][0] - 8][j];
                else if (ec == 2) u += 0.5f * (pe_b[h_sq_e_idx[sq][0] - 8][j] + pe_b[h_sq_e_idx[sq][1] - 8][j]);
                if (dc == 1) u += pdc_b[h_sq_dc_idx[sq][0] - 12][j];
                else if (dc == 2) u += 0.5f * (pdc_b[h_sq_dc_idx[sq][0] - 12][j] + pdc_b[h_sq_dc_idx[sq][1] - 12][j]);
                float z = psc[j]*u;
                l += P[sp.off_wp2+j]*(z*sigf(z));
            }
            const float z_leg = cleg_phi + avx2_dot_ps(wleg_p, si, D);
            return l - alpha_leg * spf(-z_leg);
        };

        float lg[64], mx = -1e30f;
        const float inv_t = 1.0f / temp;
        if (need_all_logits) {
            for (int sq = 0; sq < 64; ++sq) {
                const float l = eval_sq_logit(sq);
                tap->logits[sq] = l;
                if (leg & (1ULL << sq)) {
                    lg[sq] = l * inv_t;
                    if (lg[sq] > mx) mx = lg[sq];
                }
            }
            tap->logits[64] = P[sp.off_bpass] + avx2_dot_ps(&P[sp.off_wpass], M_glb, D);
            if (!leg) return checked_out(out);
        } else {
            uint64_t m = leg;
            while (m) {
                const int sq = __builtin_ctzll(m); m &= m - 1;
                const float l = eval_sq_logit(sq);
                lg[sq] = l * inv_t;
                if (lg[sq] > mx) mx = lg[sq];
            }
        }
        float sm = 0.0f; uint64_t m = leg;
        while (m) { int sq = __builtin_ctzll(m); m &= m - 1; float e = std::exp(lg[sq] - mx); out.probs[size_t(sq)] = e; sm += e; }
        const float is = 1.0f / std::max(1e-12f, sm);
        m = leg;
        while (m) { int sq = __builtin_ctzll(m); m &= m - 1; out.probs[size_t(sq)] *= is; }
        return checked_out(out);
    }
};

// =============================================================================
// Tier1 probe record: 304 bytes/board (EGD4 distillation records are 88 bytes/board)

struct Tier1Sample {
    uint64_t my, opp, legal_mask, near_mask;
    float value; uint8_t best_sq, empty_cnt, pad[2]; float policy[65];
};
static_assert(sizeof(Tier1Sample) == 304, "Tier1Sample size mismatch");

static inline bool ValidateTier1Sample(const Tier1Sample& sm, std::string* why = nullptr) {
    auto fail = [&](const std::string& msg) {
        if (why) *why = msg;
        return false;
    };
    if ((sm.my & sm.opp) != 0ULL) return fail("my/opp bitboards overlap");
    const uint64_t legal = LegalMovesBitboard(sm.my, sm.opp);
    if (sm.legal_mask != legal) return fail("legal_mask does not match LegalMovesBitboard(my, opp)");
    if ((sm.near_mask & ~legal) != 0ULL) return fail("near_mask is not a subset of legal_mask");
    const int occupied = __builtin_popcountll(sm.my | sm.opp);
    if (int(sm.empty_cnt) != 64 - occupied)
        return fail("empty_cnt inconsistent with board occupancy");
    if (legal != 0ULL) {
        if (sm.best_sq >= 64 || ((legal >> sm.best_sq) & 1ULL) == 0ULL)
            return fail("best_sq is not a legal move");
    } else {
        if (sm.best_sq < 64) return fail("best_sq must be a pass sentinel (>=64) when no legal moves exist");
    }
    if (!std::isfinite(sm.value)) return fail("non-finite value");
    for (int k = 0; k < 65; ++k) {
        if (!std::isfinite(sm.policy[k]))
            return fail("non-finite policy entry " + std::to_string(k));
    }
    return true;
}

static inline std::vector<Tier1Sample> LoadTier1(const std::string& path) {
    static constexpr uint32_t kTier1Magic = 0x38544F53u;  // "SOT8" little-endian
    static constexpr uint32_t kTier1Version = 1u;
    static constexpr uint32_t kTier1RecSize = 304u;
    static constexpr uint32_t kMaxTier1Samples = 1'000'000u;
    static_assert(sizeof(Tier1Sample) == kTier1RecSize, "Tier1Sample record size must match probe format");

    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open " + path);
    const std::streamoff fsize = f.tellg();
    if (fsize < 0) throw std::runtime_error("Cannot determine size of probe: " + path);
    if (fsize < std::streamoff(sizeof(uint32_t) * 4))
        throw std::runtime_error("Truncated probe header: " + path);
    f.seekg(0, std::ios::beg);
    uint32_t hdr[4]{};
    if (!f.read(reinterpret_cast<char*>(hdr), sizeof(hdr)) || f.gcount() != std::streamsize(sizeof(hdr)))
        throw std::runtime_error("Failed to read probe header: " + path);
    if (hdr[0] != kTier1Magic)
        throw std::runtime_error("Bad probe magic in " + path + " (expected 0x38544F53 / SOT8)");
    if (hdr[1] != kTier1Version)
        throw std::runtime_error("Unsupported probe version " + std::to_string(hdr[1]) + " in " + path);
    if (hdr[3] != kTier1RecSize)
        throw std::runtime_error("Probe record size mismatch in " + path + " (expected 304, got " +
                                 std::to_string(hdr[3]) + ")");
    if (hdr[2] == 0)
        throw std::runtime_error("Probe contains zero records: " + path);
    if (hdr[2] > kMaxTier1Samples)
        throw std::runtime_error("Probe record count " + std::to_string(hdr[2]) +
                                 " exceeds cap " + std::to_string(kMaxTier1Samples) + ": " + path);
    const uint64_t expected_size = 16ULL + uint64_t(hdr[2]) * uint64_t(kTier1RecSize);
    if (uint64_t(fsize) != expected_size)
        throw std::runtime_error("Probe file size mismatch in " + path + " (expected " +
                                 std::to_string(expected_size) + " bytes, got " +
                                 std::to_string(uint64_t(fsize)) + "): truncated or trailing bytes");
    std::vector<Tier1Sample> out = std::vector<Tier1Sample>(static_cast<size_t>(hdr[2]));
    const std::streamsize payload_bytes = std::streamsize(out.size() * sizeof(Tier1Sample));
    if (!f.read(reinterpret_cast<char*>(out.data()), payload_bytes) || f.gcount() != payload_bytes)
        throw std::runtime_error("Short read in probe payload: " + path);
    for (size_t i = 0; i < out.size(); ++i) {
        std::string why;
        if (!ValidateTier1Sample(out[i], &why))
            throw std::runtime_error("Malformed probe record " + std::to_string(i) + " in " + path + ": " + why);
    }
    return out;
}

static inline void PackBoardSym(uint64_t my, uint64_t opp, int sym, uint8_t out[64]) {
    const uint64_t m = D4MapMask(sym, my), o = D4MapMask(sym, opp);
    for (int sq = 0; sq < 64; ++sq) {
        const uint64_t b = 1ULL << sq;
        out[sq] = (m & b) ? 1u : ((o & b) ? 2u : 0u);
    }
}


struct Q15ParityRes {
    double leg_fp32 = 100.0, top1_fp32 = 0.0, near_fp32 = 0.0, vals_fp32 = 0.0, mae_fp32 = 0.0;
    double leg_q15 = 100.0, top1_q15 = 0.0, mae_q15 = 0.0, max_norm_err = 0.0;
    double leg_int8 = 100.0, top1_int8 = 0.0, mae_int8 = 0.0;
    bool valid = false;
    // Non-breaking extras: full metrics for quantized FP64-simulated arms + FP64-sim FP32 reference
    // and runtime-vs-simulation differences. Existing fields above are preserved verbatim.
    double near_q15 = 0.0, vals_q15 = 0.0;
    double near_int8 = 0.0, vals_int8 = 0.0;
    double leg_sim_fp32 = 100.0, top1_sim_fp32 = 0.0, near_sim_fp32 = 0.0, vals_sim_fp32 = 0.0, mae_sim_fp32 = 0.0;
    double max_val_diff_fp32_runtime_vs_sim = 0.0;
    double max_logit_diff_fp32_runtime_vs_sim = 0.0;
};

static inline Q15ParityRes InvalidQ15ParityRes(const std::string& why = std::string()) {
    Q15ParityRes r;
    r.leg_fp32 = r.top1_fp32 = r.near_fp32 = r.vals_fp32 = r.mae_fp32 = 0.0;
    r.leg_q15 = r.top1_q15 = r.mae_q15 = r.max_norm_err = 0.0;
    r.leg_int8 = r.top1_int8 = r.mae_int8 = 0.0;
    r.leg_sim_fp32 = r.top1_sim_fp32 = r.near_sim_fp32 = r.vals_sim_fp32 = r.mae_sim_fp32 = 0.0;
    r.valid = false;
    if (!why.empty()) std::fprintf(stderr, "[RunQ15ParityV4] invalid result: %s\n", why.c_str());
    return r;
}

static inline Q15ParityRes RunQ15ParityV4(const V4Spec& sp, const std::vector<float>& Pf, const std::vector<Tier1Sample>& val) {
    Q15ParityRes res;
    if (val.empty()) return InvalidQ15ParityRes();
    InitHostGeoTables();
    const std::string spec_err = ValidateV4Spec(sp);
    if (!spec_err.empty()) return InvalidQ15ParityRes("invalid spec: " + spec_err);
    if (Pf.size() != size_t(sp.total_params))
        return InvalidQ15ParityRes("parameter count mismatch");
    for (size_t i = 0; i < Pf.size(); ++i) {
        if (!std::isfinite(Pf[i]))
            return InvalidQ15ParityRes("non-finite parameter at index " + std::to_string(i));
    }
    for (size_t i = 0; i < val.size(); ++i) {
        std::string why;
        if (!ValidateTier1Sample(val[i], &why))
            return InvalidQ15ParityRes("malformed sample " + std::to_string(i) + ": " + why);
    }

    // Actual FP32 AVX2 runtime (CpuV4Model::Eval) compared against FP64-simulated arms.
    CpuV4Model rt_model;
    try {
        rt_model.InitFromSpecParams(sp, Pf);
    } catch (const std::exception& e) {
        return InvalidQ15ParityRes(std::string("runtime model init failed: ") + e.what());
    }

    std::vector<double> P(Pf.begin(), Pf.end());
    // Per-span symmetric INT8 weights (dequantized to FP64 grid); NOT re-rounded through Q1.15.
    std::vector<double> P8 = P;
    for (const auto& span : sp.spans) {
        double amax = 1e-6;
        for (int i = 0; i < span.sz; ++i) amax = std::max(amax, std::fabs(P8[span.off + i]));
        const double sc = 127.0 / amax, isc = amax / 127.0;
        for (int i = 0; i < span.sz; ++i)
            P8[span.off + i] = double(std::clamp(int32_t(std::llround(P8[span.off + i] * sc)), -127, 127)) * isc;
    }
    std::printf("\n[CPU FP32 RUNTIME + FP64-SIMULATED Q1.15/INT8 PARITY: %s (%d params = %.2f KB Q1.15 / %.2f KB INT8)]\n",
                sp.name.c_str(), sp.total_params, sp.total_params * 2.0 / 1024.0, sp.total_params * 1.0 / 1024.0);
    int leg_f=0, t1_f=0, nr_f=0, vs_f=0;
    int leg_sim=0, t1_sim=0, nr_sim=0, vs_sim=0;
    int leg_q=0, t1_q=0, nr_q=0, vs_q=0;
    int leg_8=0, t1_8=0, nr_8=0, vs_8=0;
    int vn=0, nonfinite=0;
    double mae_f=0, mae_sim=0, mae_q=0, mae_8=0, mne_q=0, max_dv=0, max_dl=0;
    #pragma omp parallel for reduction(+:leg_f,t1_f,nr_f,vs_f,leg_sim,t1_sim,nr_sim,vs_sim,leg_q,t1_q,nr_q,vs_q,leg_8,t1_8,nr_8,vs_8,vn,nonfinite,mae_f,mae_sim,mae_q,mae_8) reduction(max:mne_q,max_dv,max_dl)
    for (int i = 0; i < int(val.size()); ++i) {
        const auto& sm = val[i];
        uint8_t bd[64]; PackBoardSym(sm.my, sm.opp, 0, bd);
        const uint64_t leg = LegalMovesBitboard(sm.my, sm.opp);
        double lgf[65]{}, lgq[65]{}, lg8[65]{}, lgr[65]{};
        double vf=0, mf=0, vq=0, mq=0, v8=0, m8=0, vr=0, mr=0, ne=0;
        // FP64-simulated FP32 reference (non-quantized math, FP64 evaluation)
        ForwardLossFp64V4(sp, P,  bd, sp.K1, sp.K2, nullptr, nullptr, 0, 0, 0, 0, 0,
                          lgf, &vf, &mf, false, nullptr, true);
        // FP64-simulated Q1.15 weights + states/features (nonlinear ops in FP64)
        ForwardLossFp64V4(sp, P,  bd, sp.K1, sp.K2, nullptr, nullptr, 0, 0, 0, 0, 0,
                          lgq, &vq, &mq, true, &ne, true);
        // FP64-simulated INT8 weights + Q1.15 states/features (no weight re-rounding through Q1.15)
        ForwardLossFp64V4(sp, P8, bd, sp.K1, sp.K2, nullptr, nullptr, 0, 0, 0, 0, 0,
                          lg8, &v8, &m8, true, nullptr, false);

        bool sample_ok = true;
        try {
            Othello8State st; st.my = sm.my; st.opp = sm.opp; st.black_to_move = true;
            float lgr_f[65]{};
            float mar_r = 0.0f;
            CpuV4Model::DumpTap tap{nullptr, nullptr, nullptr, nullptr, nullptr, &mar_r, lgr_f};
            const PolicyValue pv = rt_model.Eval(st, 1.0f, &tap);
            vr = double(pv.value);
            mr = double(mar_r);
            for (int q = 0; q < 65; ++q) lgr[q] = double(lgr_f[q]);
        } catch (const std::exception&) {
            sample_ok = false;
        }
        if (!sample_ok) { ++nonfinite; continue; }

        for (int q = 0; q < 65; ++q) {
            if (!std::isfinite(lgf[q]) || !std::isfinite(lgq[q]) ||
                !std::isfinite(lg8[q]) || !std::isfinite(lgr[q])) {
                sample_ok = false;
                break;
            }
            max_dl = std::max(max_dl, std::fabs(lgr[q] - lgf[q]));
        }
        if (!std::isfinite(vf) || !std::isfinite(vq) || !std::isfinite(v8) || !std::isfinite(vr) ||
            !std::isfinite(mf) || !std::isfinite(mq) || !std::isfinite(m8) || !std::isfinite(mr) ||
            !std::isfinite(ne)) {
            sample_ok = false;
        }
        if (std::isfinite(vr) && std::isfinite(vf))
            max_dv = std::max(max_dv, std::fabs(vr - vf));
        if (!sample_ok) { ++nonfinite; continue; }

        mne_q = std::max(mne_q, ne);
        auto score = [&](const double lg[65], double v, int& lo, int& t1, int& nr, int& vs, double& ma) {
            const int rtop = int(std::max_element(lg, lg + 65) - lg);
            if (leg ? (rtop < 64 && (leg & (1ULL << rtop))) : (rtop == 64)) ++lo;
            int bsq = -1; double bv = -1e30;
            for (int sq = 0; sq < 64; ++sq) if ((leg & (1ULL << sq)) && lg[sq] > bv) { bv = lg[sq]; bsq = sq; }
            if (bsq == sm.best_sq) ++t1;
            if (bsq >= 0 && (sm.near_mask & (1ULL << bsq))) ++nr;
            ma += std::fabs(v - sm.value);
            if (std::fabs(sm.value) >= 0.15 && ((v > 0) == (sm.value > 0))) ++vs;
        };
        if (std::fabs(sm.value) >= 0.15) ++vn;
        score(lgr, vr, leg_f, t1_f, nr_f, vs_f, mae_f);
        score(lgf, vf, leg_sim, t1_sim, nr_sim, vs_sim, mae_sim);
        score(lgq, vq, leg_q, t1_q, nr_q, vs_q, mae_q);
        score(lg8, v8, leg_8, t1_8, nr_8, vs_8, mae_8);
    }
    if (nonfinite > 0)
        return InvalidQ15ParityRes("non-finite outputs in " + std::to_string(nonfinite) + " sample(s)");

    const double N = double(val.size());
    const double vden = double(std::max(1, vn));
    res.leg_fp32 = 100.0 * leg_f / N; res.top1_fp32 = 100.0 * t1_f / N;
    res.near_fp32 = 100.0 * nr_f / N; res.vals_fp32 = 100.0 * vs_f / vden; res.mae_fp32 = mae_f / N;
    res.leg_q15 = 100.0 * leg_q / N; res.top1_q15 = 100.0 * t1_q / N;
    res.near_q15 = 100.0 * nr_q / N; res.vals_q15 = 100.0 * vs_q / vden; res.mae_q15 = mae_q / N;
    res.max_norm_err = mne_q;
    res.leg_int8 = 100.0 * leg_8 / N; res.top1_int8 = 100.0 * t1_8 / N;
    res.near_int8 = 100.0 * nr_8 / N; res.vals_int8 = 100.0 * vs_8 / vden; res.mae_int8 = mae_8 / N;
    res.leg_sim_fp32 = 100.0 * leg_sim / N; res.top1_sim_fp32 = 100.0 * t1_sim / N;
    res.near_sim_fp32 = 100.0 * nr_sim / N; res.vals_sim_fp32 = 100.0 * vs_sim / vden;
    res.mae_sim_fp32 = mae_sim / N;
    res.max_val_diff_fp32_runtime_vs_sim = max_dv;
    res.max_logit_diff_fp32_runtime_vs_sim = max_dl;

    const double metrics[] = {
        res.leg_fp32, res.top1_fp32, res.near_fp32, res.vals_fp32, res.mae_fp32,
        res.leg_q15, res.top1_q15, res.near_q15, res.vals_q15, res.mae_q15, res.max_norm_err,
        res.leg_int8, res.top1_int8, res.near_int8, res.vals_int8, res.mae_int8,
        res.leg_sim_fp32, res.top1_sim_fp32, res.near_sim_fp32, res.vals_sim_fp32, res.mae_sim_fp32,
        res.max_val_diff_fp32_runtime_vs_sim, res.max_logit_diff_fp32_runtime_vs_sim
    };
    for (double mv : metrics) {
        if (!std::isfinite(mv)) return InvalidQ15ParityRes("non-finite aggregate metric");
    }
    res.valid = true;

    std::printf("  K=%d+%d | FP32 runtime (CpuV4Model::Eval AVX2): Leg=%5.1f%% Top1=%5.1f%% Near=%5.1f%% ValS=%5.1f%% MAE=%.3f\n",
                sp.K1, sp.K2, res.leg_fp32, res.top1_fp32, res.near_fp32, res.vals_fp32, res.mae_fp32);
    std::printf("        | FP64-sim FP32 reference            : Leg=%5.1f%% Top1=%5.1f%% Near=%5.1f%% ValS=%5.1f%% MAE=%.3f (max|dV|=%.2e max|dLogit|=%.2e vs runtime)\n",
                res.leg_sim_fp32, res.top1_sim_fp32, res.near_sim_fp32, res.vals_sim_fp32, res.mae_sim_fp32, max_dv, max_dl);
    std::printf("        | FP64-sim Q1.15 (Q1.15 weights/states/features; FP64 math): Leg=%5.1f%% Top1=%5.1f%% Near=%5.1f%% ValS=%5.1f%% MAE=%.3f | max_norm_err=%.2e\n",
                res.leg_q15, res.top1_q15, res.near_q15, res.vals_q15, res.mae_q15, res.max_norm_err);
    std::printf("        | FP64-sim INT8  (per-span INT8 weights + Q1.15 states/features; FP64 math; no Q1.15 weight re-round): Leg=%5.1f%% Top1=%5.1f%% Near=%5.1f%% ValS=%5.1f%% MAE=%.3f\n",
                res.leg_int8, res.top1_int8, res.near_int8, res.vals_int8, res.mae_int8);
    std::fflush(stdout);
    return res;
}


}  // namespace marsv4::cpu
