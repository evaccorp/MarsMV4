// =============================================================================
// Mars v4 CUDA inference + MCTS + alpha-beta/endgame engine.
//
// Implementation notes (kept in sync with the code rather than older docs):
//   - MarsGpuWeights loads LOMG v11 FP32 checkpoints and pre-folds them into
//     FP16 GPU weights. There is no INT8/Q1.15 GPU weight or runtime path in
//     this file; Q1.15/INT8 parity is a CPU FP64 simulation only.
//   - The Reaction MLP uses inline-PTX mma.sync.m16n8k16. Attention uses
//     scalar half2 PTX (ptx_hfma2) by default (MARS_ATTN_TC defaults to 0);
//     the mma.sync attention kernels are opt-in via -DMARS_ATTN_TC=1/2.
//   - Forward kernel families: L0 embed, AxS0 (single/both variants),
//     Attention, Reaction, V-cycle, and fused Macro+Readout.
//   - MCTS state (nodes/edges/cache) is GPU-resident, but Search is NOT
//     zero-host-sync: it copies done_flag (+ optional root snap) back and
//     synchronizes the stream after every graph launch, then reads back
//     best_move/PV/stats. The eval cache is write-locked (not lock-free);
//     read-side safety relies on single-stream graph serialization.
//   - graph_steps defaults to 8 and is configurable; it is not "16+" fixed.
//   - The GPU engine owns and frees its CUDA buffers/streams in destructors.
// =============================================================================
#include "othello8.h"
#include "marsv4_cpu_ref.h"
#include "mp2s_optimizer.h"

int marsv4_train_main(int argc, char** argv);

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace marsv4_engine {

using namespace marsv4::othello8;

#define CUDA_CHECK(call)                                                                  \
    do {                                                                                  \
        cudaError_t err__ = (call);                                                       \
        if (err__ != cudaSuccess) {                                                       \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,            \
                         cudaGetErrorString(err__));                                      \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

// =============================================================================
// Mars v4 Architecture Constants (Exact Match to marsv4_train.cu "LOMG" v11!)
// Supports Mars v4 blueprints: Spec 1 (H1_PureLin), Spec 2 (H2_FiLMRes), Spec 3 (H3_DualStd)
// =============================================================================
constexpr float kUMaxS2     = 1.25f;
constexpr float kLog2E      = 1.44269504088896341f;
constexpr int   kAnaOps     = 11;
constexpr int   kGaugeLinks = 3;
constexpr int   kOrbits     = 10;
constexpr int   kDedTiles   = 3;
constexpr int   kHopfFeats  = 18;
constexpr int   kStages     = 2;
constexpr int   kQuadDim      = 3;
constexpr int   kDiscPhaseDim = 10;
constexpr int   kPhaseDim     = 13;
constexpr int   kPolPhaseDim  = 12;
constexpr int   kPolSkip      = 5;
constexpr int   kNumRegs      = 15;
constexpr int   kVcNodes      = 17;
constexpr int   kVcChans      = 7;
constexpr int   kVcCorSlots   = 6;
constexpr int   kNumSlots     = 17;
constexpr int   kH            = 24;
constexpr int   kD            = 72;
constexpr int   kDPad         = 80;
constexpr int   kSMemStride   = 82;
constexpr int   kRax          = 16;
constexpr int   kRegTypes     = 5;
constexpr int   kMacroOrbs    = 44;
constexpr int   kRaxM         = 12;
constexpr int   kDhidMPad     = 32;
constexpr int   kRpbPad       = 32;
constexpr int   kMaxPolHid    = 20;
constexpr int   kPolHidPad    = 24;
constexpr int   kMaxRv        = 6;
constexpr int   kMnormGrp     = 4;
constexpr int   kMnormDim     = 16;
constexpr int   kMaxValFeat   = 9 * kD + kMnormDim;  // 664 (H4 mean+std+mnorm)
constexpr int   kMaxMoves   = 36;  // Max legal moves in 8x8 Othello is proven 33
#ifndef MARS_ATTN_TC
#define MARS_ATTN_TC 0
#endif
#ifndef MARS_ATTN_BPG
#define MARS_ATTN_BPG 1
#endif
#ifndef MARS_ATTN_MINBLK
// Conservative occupancy hint: sm_89 supports at most 1536 threads/SM.
// 128-thread TC attention kernels with minBlocks=8 request <=1024 threads/SM
// (the previous 16 requested 2048 threads/SM and could fail launch/resource
// planning under -DMARS_ATTN_TC=1/2).
#define MARS_ATTN_MINBLK 8
#endif
#ifndef MARS_REACT_F16
#define MARS_REACT_F16 0
#endif
#ifndef MARS_REACT_BPB
#define MARS_REACT_BPB 1
#endif
#ifndef MARS_VC_BPG
#define MARS_VC_BPG 1
#endif
constexpr int   kAttnBpg    = MARS_ATTN_BPG;
constexpr int   kVcBpg      = MARS_VC_BPG;

// Device & Host Geometry Tables (__device__ L1-cached -> ZERO 32-way constant-cache serialization!)
__device__ uint8_t d_sq_orbit[64];
__device__ uint8_t d_reg_len[kNumRegs];
__device__ uint8_t d_reg_sq[kNumRegs][16];
__device__ uint8_t d_reg_slot[kNumRegs][16];
__device__ int8_t  d_sq_q_idx[64];
__device__ uint8_t d_sq_e_cnt[64];
__device__ uint8_t d_sq_e_idx[64][2];
__device__ uint8_t d_sq_dc_cnt[64];
__device__ uint8_t d_sq_dc_idx[64][2];
__device__ uint8_t d_vc_idx[64][kVcChans][2];
__device__ float   d_vc_wt[64][kVcChans][2];
__device__ uint8_t d_reg_type[kNumRegs];
__device__ uint8_t d_macro_orb[kNumRegs][kNumRegs];

static uint8_t h_sq_orbit[64];
static uint8_t h_reg_len[kNumRegs];
static uint8_t h_reg_sq[kNumRegs][16];
static uint8_t h_reg_slot[kNumRegs][16];
static int8_t  h_sq_q_idx[64];
static uint8_t h_sq_e_cnt[64];
static uint8_t h_sq_e_idx[64][2];
static uint8_t h_sq_dc_cnt[64];
static uint8_t h_sq_dc_idx[64][2];
static uint8_t h_vc_idx[64][kVcChans][2];
static float   h_vc_wt[64][kVcChans][2];
static uint8_t h_reg_type[kNumRegs];
static uint8_t h_macro_orb[kNumRegs][kNumRegs];
static double  h_ana64_f64[kAnaOps][4096];

static void InitMarsGeoTables() {
    for (int sq = 0; sq < 64; ++sq) {
        int r = sq >> 3, c = sq & 7;
        int a = std::min(r, 7 - r), b = std::min(c, 7 - c);
        if (a > b) std::swap(a, b);
        static constexpr int kRowOff[4] = {0, 4, 7, 9};
        h_sq_orbit[sq] = uint8_t(kRowOff[a] + (b - a));
    }

    std::memset(h_reg_len, 0, sizeof(h_reg_len));
    std::memset(h_reg_sq, 0, sizeof(h_reg_sq));
    std::memset(h_reg_slot, 0, sizeof(h_reg_slot));
    std::memset(h_sq_q_idx, -1, sizeof(h_sq_q_idx));
    std::memset(h_sq_e_cnt, 0, sizeof(h_sq_e_cnt));
    std::memset(h_sq_e_idx, 0, sizeof(h_sq_e_idx));
    std::memset(h_sq_dc_cnt, 0, sizeof(h_sq_dc_cnt));
    std::memset(h_sq_dc_idx, 0, sizeof(h_sq_dc_idx));

    static constexpr int kCr[4] = {0, 0, 7, 7}, kCc[4] = {0, 7, 7, 0};
    static constexpr int kDr[4] = {1, 1, -1, -1}, kDc[4] = {1, -1, -1, 1};
    static constexpr int kCornerSlot[3][3] = {{0, 1, 3}, {1, 2, 4}, {3, 4, 5}};
    for (int q = 0; q < 4; ++q) {
        int idx_in = 0, idx_out = 0;
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                int r = kCr[q] + kDr[q] * a, c = kCc[q] + kDc[q] * b, sq = r * 8 + c;
                const uint8_t sl = uint8_t(kCornerSlot[a][b]);
                if (a <= 1 && b <= 1) {
                    h_reg_sq[q][idx_in] = uint8_t(sq); h_reg_slot[q][idx_in] = sl; ++idx_in;
                } else {
                    h_reg_sq[4 + q][idx_out] = uint8_t(sq); h_reg_slot[4 + q][idx_out] = sl; ++idx_out;
                }
                h_sq_q_idx[sq] = int8_t(q);
            }
        }
        h_reg_len[q] = uint8_t(idx_in);
        h_reg_len[4 + q] = uint8_t(idx_out);
    }
    for (int t = 0; t < 8; ++t) {
        const uint8_t sl = uint8_t(6 + std::min(t, 7 - t));
        int sqs[4] = {t, t * 8 + 7, 56 + (7 - t), (7 - t) * 8};
        for (int e = 0; e < 4; ++e) {
            const int reg = 8 + e;
            h_reg_sq[reg][t] = uint8_t(sqs[e]); h_reg_slot[reg][t] = sl; h_reg_len[reg] = 8;
            h_sq_e_idx[sqs[e]][h_sq_e_cnt[sqs[e]]++] = uint8_t(reg);
        }
    }
    for (int t = 0; t < 8; ++t) {
        const uint8_t sl = uint8_t(10 + std::min(t, 7 - t));
        int sq0 = t * 8 + t, sq1 = t * 8 + (7 - t);
        h_reg_sq[12][t] = uint8_t(sq0); h_reg_slot[12][t] = sl; h_reg_len[12] = 8;
        h_reg_sq[13][t] = uint8_t(sq1); h_reg_slot[13][t] = sl; h_reg_len[13] = 8;
        h_sq_dc_idx[sq0][h_sq_dc_cnt[sq0]++] = 12;
        h_sq_dc_idx[sq1][h_sq_dc_cnt[sq1]++] = 13;
    }
    int ci = 0;
    for (int r = 2; r <= 5; ++r) {
        for (int c = 2; c <= 5; ++c) {
            int sq = r * 8 + c;
            int a = std::min(r, 7 - r) - 2, b = std::min(c, 7 - c) - 2;
            if (a > b) std::swap(a, b);
            h_reg_sq[14][ci] = uint8_t(sq); h_reg_slot[14][ci] = uint8_t(14 + (a == 0 ? b : 2)); ++ci;
            h_sq_dc_idx[sq][h_sq_dc_cnt[sq]++] = 14;
        }
    }
    h_reg_len[14] = 16;

    std::memset(h_vc_idx, 0, sizeof(h_vc_idx));
    std::memset(h_vc_wt, 0, sizeof(h_vc_wt));
    for (int i = 0; i < 64; ++i) {
        const int r = i >> 3, c = i & 7;
        const int q = (r < 4) ? ((c < 4) ? 0 : 1) : ((c >= 4) ? 2 : 3);
        auto set1 = [&](int ch, int n0) {
            h_vc_idx[i][ch][0] = uint8_t(n0); h_vc_wt[i][ch][0] = 1.0f;
            h_vc_idx[i][ch][1] = 0;           h_vc_wt[i][ch][1] = 0.0f;
        };
        auto set2 = [&](int ch, int n0, int n1) {
            h_vc_idx[i][ch][0] = uint8_t(n0); h_vc_wt[i][ch][0] = 0.5f;
            h_vc_idx[i][ch][1] = uint8_t(n1); h_vc_wt[i][ch][1] = 0.5f;
        };
        set1(0, q); set1(1, 4 + q); set2(2, (q + 1) & 3, (q + 3) & 3); set1(3, (q + 2) & 3);
        if (h_sq_e_cnt[i] == 1)      set1(4, h_sq_e_idx[i][0]);
        else if (h_sq_e_cnt[i] == 2) set2(4, h_sq_e_idx[i][0], h_sq_e_idx[i][1]);
        else                         set2(4, 8 + q, 8 + ((q + 3) & 3));
        set1(5, 15); set1(6, 16);
    }

    CUDA_CHECK(cudaMemcpyToSymbol(d_sq_orbit,  h_sq_orbit,  sizeof(h_sq_orbit)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_reg_len,   h_reg_len,   sizeof(h_reg_len)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_reg_sq,    h_reg_sq,    sizeof(h_reg_sq)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_reg_slot,  h_reg_slot,  sizeof(h_reg_slot)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_sq_q_idx,  h_sq_q_idx,  sizeof(h_sq_q_idx)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_sq_e_cnt,  h_sq_e_cnt,  sizeof(h_sq_e_cnt)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_sq_e_idx,  h_sq_e_idx,  sizeof(h_sq_e_idx)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_sq_dc_cnt, h_sq_dc_cnt, sizeof(h_sq_dc_cnt)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_sq_dc_idx, h_sq_dc_idx, sizeof(h_sq_dc_idx)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_vc_idx,    h_vc_idx,    sizeof(h_vc_idx)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_vc_wt,     h_vc_wt,     sizeof(h_vc_wt)));

    // Exact 44 D4-equivariant directed macro-region pair orbits on the 15 Kadanoff regions
    for (int r = 0; r < kNumRegs; ++r)
        h_reg_type[r] = uint8_t((r < 4) ? 0 : ((r < 8) ? 1 : ((r < 12) ? 2 : ((r < 14) ? 3 : 4))));
    uint64_t reg_mask[kNumRegs]{};
    for (int r = 0; r < kNumRegs; ++r)
        for (int k = 0; k < h_reg_len[r]; ++k) reg_mask[r] |= (1ULL << h_reg_sq[r][k]);
    int reg_perm[8][kNumRegs]{};
    for (int sym = 0; sym < 8; ++sym) {
        for (int r = 0; r < kNumRegs; ++r) {
            uint64_t mapped = 0ULL;
            for (int k = 0; k < h_reg_len[r]; ++k) {
                int sq = h_reg_sq[r][k], rr = sq >> 3, cc = sq & 7;
                if (sym & 1) cc = 7 - cc;
                if (sym & 2) rr = 7 - rr;
                if (sym & 4) std::swap(rr, cc);
                mapped |= (1ULL << ((rr << 3) | cc));
            }
            int found = -1;
            for (int r2 = 0; r2 < kNumRegs; ++r2) if (reg_mask[r2] == mapped) { found = r2; break; }
            if (found < 0) throw std::runtime_error("D4 macro region perm failed");
            reg_perm[sym][r] = found;
        }
    }
    std::memset(h_macro_orb, 255, sizeof(h_macro_orb));
    int n_morb = 0;
    for (int i = 0; i < kNumRegs; ++i) {
        for (int j = 0; j < kNumRegs; ++j) {
            if (h_macro_orb[i][j] != 255) continue;
            for (int sym = 0; sym < 8; ++sym) h_macro_orb[reg_perm[sym][i]][reg_perm[sym][j]] = uint8_t(n_morb);
            ++n_morb;
        }
    }
    if (n_morb != kMacroOrbs) throw std::runtime_error("Expected 44 D4 macro region orbits");
    CUDA_CHECK(cudaMemcpyToSymbol(d_reg_type,  h_reg_type,  sizeof(h_reg_type)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_macro_orb, h_macro_orb, sizeof(h_macro_orb)));

    // 11 Exact Unprojected 64x64 UV/IR PDE Operators + Lowdin Orthonormalization
    double Ao[64][64]{}, Ad[64][64]{}, D02[64][64]{}, D22[64][64]{}, Akn[64][64]{};
    double LoN[64][64]{}, LdN[64][64]{}, LoD[64][64]{}, LdD[64][64]{};
    for (int i = 0; i < 64; ++i) {
        const int ri = i >> 3, ci = i & 7;
        double do_s = 0, dd_s = 0;
        for (int j = 0; j < 64; ++j) {
            const int dr = std::abs(ri - (j >> 3)), dc = std::abs(ci - (j & 7));
            if (dr + dc == 1) { Ao[i][j] = 1; do_s += 1; }
            else if (dr == 1 && dc == 1) { Ad[i][j] = 1; dd_s += 1; }
            else if ((dr == 2 && dc == 0) || (dr == 0 && dc == 2)) D02[i][j] = 1;
            else if (dr == 2 && dc == 2) D22[i][j] = 1;
            else if ((dr == 2 && dc == 1) || (dr == 1 && dc == 2)) Akn[i][j] = 1;
        }
        for (int j = 0; j < 64; ++j) {
            LoN[i][j] = (i == j ? do_s : 0.0) - Ao[i][j];
            LdN[i][j] = (i == j ? dd_s : 0.0) - Ad[i][j];
            LoD[i][j] = (i == j ? 4.0  : 0.0) - Ao[i][j];
            LdD[i][j] = (i == j ? 4.0  : 0.0) - Ad[i][j];
        }
    }
    auto inv64 = [](const double A[64][64], double out[64][64]) {
        double aug[64][128]{};
        for (int i = 0; i < 64; ++i) { for (int j = 0; j < 64; ++j) aug[i][j] = A[i][j]; aug[i][64 + i] = 1.0; }
        for (int c = 0; c < 64; ++c) {
            int piv = c;
            for (int r = c + 1; r < 64; ++r) if (std::fabs(aug[r][c]) > std::fabs(aug[piv][c])) piv = r;
            if (piv != c) for (int k = 0; k < 128; ++k) std::swap(aug[c][k], aug[piv][k]);
            const double ip = 1.0 / aug[c][c];
            for (int k = c; k < 128; ++k) aug[c][k] *= ip;
            for (int r = 0; r < 64; ++r) if (r != c && aug[r][c] != 0.0) {
                const double f = aug[r][c];
                for (int k = c; k < 128; ++k) aug[r][k] -= f * aug[c][k];
            }
        }
        for (int i = 0; i < 64; ++i) for (int j = 0; j < 64; ++j) out[i][j] = aug[i][64 + j];
    };
    auto inv_cplx = [&](const double Ar[64][64], double om, double out[64][64]) {
        double M[64][64]{}, Minv[64][64]{};
        for (int i = 0; i < 64; ++i) for (int j = 0; j < 64; ++j) {
            double s = (i == j) ? om * om : 0.0;
            for (int k = 0; k < 64; ++k) s += Ar[i][k] * Ar[k][j];
            M[i][j] = s;
        }
        inv64(M, Minv);
        for (int i = 0; i < 64; ++i) for (int j = 0; j < 64; ++j) {
            double s = 0; for (int k = 0; k < 64; ++k) s += Minv[i][k] * Ar[k][j];
            out[i][j] = s;
        }
    };
    auto store = [](const double G[64][64], double out[4096]) {
        for (int i = 0; i < 64; ++i) for (int j = 0; j < 64; ++j) out[i * 64 + j] = G[i][j];
    };
    static double raw[kAnaOps][4096]{};
    double M[64][64], G[64][64];
    for (int i = 0; i < 64; ++i) raw[0][i * 64 + i] = 1.0;
    store(Ao, raw[1]); store(Ad, raw[2]); store(D02, raw[3]); store(D22, raw[4]); store(Akn, raw[5]);
    for (int i = 0; i < 64; ++i) for (int j = 0; j < 64; ++j) M[i][j] = (i==j?0.5:0.0) + LoN[i][j] + 0.25*LdN[i][j];
    inv64(M, G); store(G, raw[6]);
    for (int i = 0; i < 64; ++i) for (int j = 0; j < 64; ++j) M[i][j] = (i==j?0.5:0.0) + LoD[i][j] + 0.25*LdD[i][j];
    inv64(M, G); store(G, raw[7]);
    for (int i = 0; i < 64; ++i) for (int j = 0; j < 64; ++j) M[i][j] = (i==j?0.25:0.0) + LoN[i][j] - 0.5*LdN[i][j];
    inv_cplx(M, 0.0625, G); store(G, raw[8]);
    for (int i = 0; i < 64; ++i) for (int j = 0; j < 64; ++j) M[i][j] = (i==j?1.0:0.0) + 0.25*Ao[i][j];
    inv64(M, G); store(G, raw[9]);
    for (int i = 0; i < 64; ++i) for (int j = 0; j < 64; ++j) M[i][j] = (i==j?1.0:0.0) + 0.25*Ad[i][j];
    inv64(M, G); store(G, raw[10]);

    for (int r = 0; r < kAnaOps; ++r) {
        for (int i = 0; i < 64; ++i) {
            double mu = 0; for (int j = 0; j < 64; ++j) mu += raw[r][i * 64 + j]; mu /= 64.0;
            for (int j = 0; j < 64; ++j) raw[r][i * 64 + j] -= mu;
        }
        double v2 = 0; for (int p = 0; p < 4096; ++p) v2 += raw[r][p] * raw[r][p];
        const double inv = 1.0 / std::sqrt(v2 / 4096.0);
        for (int p = 0; p < 4096; ++p) raw[r][p] *= inv;
    }
    double Sg[kAnaOps][kAnaOps]{}, Ve[kAnaOps][kAnaOps]{};
    for (int i = 0; i < kAnaOps; ++i) {
        Ve[i][i] = 1.0;
        for (int j = 0; j < kAnaOps; ++j) {
            double s = 0; for (int p = 0; p < 4096; ++p) s += raw[i][p] * raw[j][p];
            Sg[i][j] = s / 4096.0;
        }
    }
    for (int sw = 0; sw < 60; ++sw) {
        for (int p = 0; p < kAnaOps; ++p) for (int q = p + 1; q < kAnaOps; ++q) {
            const double apq = Sg[p][q]; if (std::fabs(apq) < 1e-15) continue;
            const double tau = (Sg[q][q] - Sg[p][p]) / (2.0 * apq);
            const double t = (tau >= 0 ? 1.0 : -1.0) / (std::fabs(tau) + std::sqrt(1.0 + tau * tau));
            const double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
            Sg[p][p] -= t * apq; Sg[q][q] += t * apq; Sg[p][q] = Sg[q][p] = 0.0;
            for (int k = 0; k < kAnaOps; ++k) {
                if (k != p && k != q) {
                    const double akp = Sg[k][p], akq = Sg[k][q];
                    Sg[k][p] = Sg[p][k] = c * akp - s * akq;
                    Sg[k][q] = Sg[q][k] = s * akp + c * akq;
                }
                const double vkp = Ve[k][p], vkq = Ve[k][q];
                Ve[k][p] = c * vkp - s * vkq; Ve[k][q] = s * vkp + c * vkq;
            }
        }
    }
    double Sih[kAnaOps][kAnaOps]{};
    for (int i = 0; i < kAnaOps; ++i) for (int j = 0; j < kAnaOps; ++j)
        for (int k = 0; k < kAnaOps; ++k) Sih[i][j] += Ve[i][k] * (1.0 / std::sqrt(std::max(1e-12, Sg[k][k]))) * Ve[j][k];
    for (int r = 0; r < kAnaOps; ++r) for (int p = 0; p < 4096; ++p) {
        double v = 0; for (int k = 0; k < kAnaOps; ++k) v += Sih[r][k] * raw[k][p];
        h_ana64_f64[r][p] = v;
    }
}

// =============================================================================
// Mars v4 (H1/H2/H3) Checkpoint Loader + Pre-Folded Weight Pack ("LOMG" v11)
// =============================================================================
struct MarsOffV4 {
    int spec_id = 1;
    std::string name;
    int K1 = 3, K2 = 6, Km = 3;
    int d_hid = 56, d_hid_m = 28, emacro_rank = 0;
    int pol_ctx_mode = 0, val_mode = 0, R_v = 4, R_m = 4, pol_hid = 16, R_pb = 24, R_pfg = 2;
    int val_feat = 448, total_params = 0;

    int off_tile, off_hopf, off_orbit;
    struct Blk {
        int mqk_abw, mqk_ang, vscale, rv, ue, uoq, uok, wg, beta, omega, gamma, omega_mix, gamma_mix;
        int pin, wup, bup, wdn, bdn, qout, bout;
    } blk[kStages];
    int off_wvc, off_omvc, off_gamvc, off_vrot_vc;
    int off_vrot;
    int off_mtype, off_m_mqk_abw, off_m_mqk_ang, off_m_vscale, off_m_rv;
    int off_m_emacro = 0, off_m_ebias = 0, off_m_eu = 0, off_m_ev = 0;
    int off_m_beta, off_m_omega, off_m_gamma, off_m_omega_mix, off_m_gamma_mix;
    int off_m_pin, off_m_pphi, off_m_wup, off_m_bup, off_m_wdn, off_m_bdn, off_m_qout, off_m_bout;
    int off_vthin, off_vmar = 0, off_wvp, off_wmp, off_wvphi, off_bv2, off_wmphi, off_bm2;
    int off_wvfg = 0, off_wvfb = 0, off_wv2r = 0, off_wm2r = 0;
    int off_bpol, off_cp_self, off_cp_qin, off_cp_qout, off_cp_e, off_cp_dc;
    int off_greg = 0, off_wpmfin = 0;
    int off_wpskip, off_bp1, off_upfg, off_vpfg, off_wp2, off_bp2, off_wpass, off_bpass, off_wleg, off_cleg, off_aleg;

    static MarsOffV4 Build(int sid) {
        MarsOffV4 o{};
        o.spec_id = sid;
        if (sid == 2) {
            o.name = "L2_MarsV4_H2_FiLMRes";
            o.d_hid = 48; o.Km = 4; o.d_hid_m = 32; o.emacro_rank = 0;
            o.pol_ctx_mode = 1; o.val_mode = 1; o.R_v = 6; o.R_m = 6; o.pol_hid = 16;
            o.R_pb = 32; o.R_pfg = 2; o.K1 = 3; o.K2 = 6;
        } else if (sid == 3) {
            o.name = "L2_MarsV4_H3_DualStd";
            o.d_hid = 56; o.Km = 3; o.d_hid_m = 32; o.emacro_rank = 8;
            o.pol_ctx_mode = 2; o.val_mode = 2; o.R_v = 6; o.R_m = 6; o.pol_hid = 20;
            o.R_pb = 28; o.R_pfg = 1; o.K1 = 3; o.K2 = 6;
        } else if (sid == 4) {
            o.name = "L2_MarsV4_H4_Synthesis";
            o.d_hid = 48; o.Km = 4; o.d_hid_m = 32; o.emacro_rank = 0;
            o.pol_ctx_mode = 3; o.val_mode = 3; o.R_v = 4; o.R_m = 2; o.pol_hid = 16;
            o.R_pb = 32; o.R_pfg = 2; o.K1 = 3; o.K2 = 6;
        } else if (sid == 1) {
            o.name = "L2_MarsV4_H1_PureLin";
            o.d_hid = 56; o.Km = 3; o.d_hid_m = 28; o.emacro_rank = 0;
            o.pol_ctx_mode = 0; o.val_mode = 0; o.R_v = 4; o.R_m = 4; o.pol_hid = 16;
            o.R_pb = 24; o.R_pfg = 2; o.K1 = 3; o.K2 = 6;
        } else {
            throw std::runtime_error("Unsupported MarsV4 production spec_id: " + std::to_string(sid));
        }
        o.val_feat = (o.val_mode == 2) ? (9 * kD) : ((o.val_mode == 3) ? (9 * kD + kMnormDim) : (6 * kD + kMnormDim));

        int cur = 0;
        auto add = [&](int sz) { int p = cur; cur += sz; return p; };
        o.off_tile  = add(kDedTiles * kD);
        o.off_hopf  = add(kHopfFeats * kD);
        o.off_orbit = add(kOrbits * kD);
        for (int st = 0; st < kStages; ++st) {
            auto& b = o.blk[st];
            b.mqk_abw   = add(kH * 5);
            b.mqk_ang   = add(kH * 2);
            b.vscale    = add(kH);
            b.rv        = add(kH * 3);
            b.ue        = add(kH * kAnaOps);
            b.uoq       = add(kH * 2 * kOrbits);
            b.uok       = add(kH * 2 * kOrbits);
            b.wg        = add(kH * kGaugeLinks);
            b.beta      = add(kH);
            b.omega     = add(kH);
            b.gamma     = add(kH);
            b.omega_mix = add(kH);
            b.gamma_mix = add(kH);
            b.pin       = add(kRax * (2 * kD));
            b.wup       = add(o.d_hid * kRax);
            b.bup       = add(o.d_hid);
            b.wdn       = add(kRax * o.d_hid);
            b.bdn       = add(kRax);
            b.qout      = add(kD * kRax);
            b.bout      = add(kD);
        }
        o.off_wvc     = add(kH * kVcChans);
        o.off_omvc    = add(kH);
        o.off_gamvc   = add(kH);
        o.off_vrot_vc = add(kVcCorSlots * kH * 3);
        o.off_vrot    = add(kNumSlots * kH * 3);
        o.off_mtype       = add(kRegTypes * kD);
        o.off_m_mqk_abw   = add(kH * 5);
        o.off_m_mqk_ang   = add(kH * 2);
        o.off_m_vscale    = add(kH);
        o.off_m_rv        = add(kH * 3);
        if (o.emacro_rank == 0) {
            o.off_m_emacro = add(kH * kMacroOrbs);
        } else {
            o.off_m_ebias  = add(kMacroOrbs);
            o.off_m_eu     = add(kH * o.emacro_rank);
            o.off_m_ev     = add(o.emacro_rank * kMacroOrbs);
        }
        o.off_m_beta      = add(kH);
        o.off_m_omega     = add(kH);
        o.off_m_gamma     = add(kH);
        o.off_m_omega_mix = add(kH);
        o.off_m_gamma_mix = add(kH);
        o.off_m_pin       = add(kRaxM * (2 * kD));
        o.off_m_pphi      = add(kRaxM * kPhaseDim);
        o.off_m_wup       = add(o.d_hid_m * kRaxM);
        o.off_m_bup       = add(o.d_hid_m);
        o.off_m_wdn       = add(kRaxM * o.d_hid_m);
        o.off_m_bdn       = add(kRaxM);
        o.off_m_qout      = add(kD * kRaxM);
        o.off_m_bout      = add(kD);
        if (o.val_mode == 0 || o.val_mode == 3) {
            o.off_vthin = add(o.R_v * o.val_feat);
            o.off_vmar  = add(o.R_m * o.val_feat);
        } else {
            o.off_vthin = add(o.R_v * o.val_feat);
        }
        o.off_wvp   = add(o.R_v * (1 + kPhaseDim));
        o.off_wmp   = add(o.R_m * (1 + kPhaseDim));
        o.off_wvphi = add(kPhaseDim);
        o.off_bv2   = add(1);
        o.off_wmphi = add(kPhaseDim);
        o.off_bm2   = add(1);
        if (o.val_mode == 1 || o.val_mode == 3) {
            o.off_wvfg = add(o.R_v * kPhaseDim);
            o.off_wvfb = add(o.R_v * kPhaseDim);
            o.off_wv2r = add(o.R_v);
            if (o.val_mode == 1) o.off_wm2r = add(o.R_v);
        }
        o.off_bpol    = add(o.R_pb * kD);
        o.off_cp_self = add(o.pol_hid * o.R_pb);
        o.off_cp_qin  = add(o.pol_hid * o.R_pb);
        o.off_cp_qout = add(o.pol_hid * o.R_pb);
        o.off_cp_e    = add(o.pol_hid * o.R_pb);
        o.off_cp_dc   = add(o.pol_hid * o.R_pb);
        if (o.pol_ctx_mode == 1) {
            o.off_greg   = add(o.pol_hid);
            o.off_wpmfin = add(o.pol_hid * o.R_v);
        } else if (o.pol_ctx_mode == 2) {
            o.off_greg   = add(4 * o.pol_hid);
        } else if (o.pol_ctx_mode == 3) {
            o.off_greg   = add(4 * o.pol_hid);
            o.off_wpmfin = add(o.pol_hid * o.R_v);
        }
        o.off_wpskip  = add(o.pol_hid * kPolSkip);
        o.off_bp1     = add(o.pol_hid);
        o.off_upfg    = add(o.pol_hid * o.R_pfg);
        o.off_vpfg    = add(o.R_pfg * kPolPhaseDim);
        o.off_wp2     = add(o.pol_hid);
        o.off_bp2     = add(1);
        o.off_wpass   = add(kD);
        o.off_bpass   = add(1);
        o.off_wleg    = add(kD);
        o.off_cleg    = add(kQuadDim);
        o.off_aleg    = add(1);
        o.total_params = cur;
        return o;
    }
};

// All pre-folded GPU weights live in one compact device struct (L2-resident!)
struct MarsGpuWeights {
    std::vector<void*> owned_ptrs;
    MarsGpuWeights() = default;
    MarsGpuWeights(const MarsGpuWeights&) = delete;
    MarsGpuWeights& operator=(const MarsGpuWeights&) = delete;
    ~MarsGpuWeights() {
        for (void* p : owned_ptrs) if (p) cudaFree(p);
        owned_ptrs.clear();
    }
    int spec_id = 1;
    std::string spec_name;
    int K1 = 3, K2 = 6, Km = 3;
    int d_hid = 56, d_hid_m = 28, pol_ctx_mode = 0, val_mode = 0, R_v = 4, R_m = 4, pol_hid = 16, R_pb = 24, val_feat = 448;
    // Embedding: tile_orb[3][10][72] + hopf_w[18][72]
    float* d_tile_orb = nullptr;
    float* d_hopf     = nullptr;
    // Per-stage pre-folded Attention + Reaction FP16 Tensor Core weights
    __half* d_efull_log2[kStages]{};   // [24 * 4096] FP16 (192 KB/stage, L2-resident!)
    float*  d_mqk_log2[kStages]{};     // [24 * 9]
    float*  d_vmat[kStages]{};         // [24 * 9] = v_scale * R(r_V)
    float*  d_wg_log2[kStages]{};      // [24 * 3]
    float*  d_com_a[kStages]{};        // [24]
    float*  d_gam_a[kStages]{};        // [24]
    float*  d_com_m[kStages]{};        // [24]
    float*  d_gam_m[kStages]{};        // [24]
    // Reaction MLP FP16 padded for exact m16n8k16 Tensor Cores!
    __half* d_pin_s0_h[kStages]{};     // [16 * 80]
    __half* d_pin_mid_h[kStages]{};    // [16 * 80]
    __half* d_wup_h[kStages]{};        // [d_hid * 16]
    float*  d_bup[kStages]{};          // [d_hid]
    __half* d_wdn_h[kStages]{};        // [16 * d_hid_pad] (48 for H2, 64 for H1/H3!)
    float*  d_bdn[kStages]{};          // [16]
    __half* d_qout_h[kStages]{};       // [72 * 16]
    float*  d_bout[kStages]{};         // [72]
    // V-Cycle + Kadanoff pre-folded 3x3 rotation matrices
    float* d_rmat_vc = nullptr;        // [6 * 24 * 9]
    float* d_rmat    = nullptr;        // [17 * 24 * 9]
    float* d_wvc     = nullptr;        // [24 * 7]
    float* d_com_vc  = nullptr;        // [24]
    float* d_gam_vc  = nullptr;        // [24]
    // Open 15-Region Macro-Spinor LLG PDE + MarsV4 Open Value/Policy Readout!
    float *d_m_type = nullptr, *d_m_mqk_log2 = nullptr, *d_m_vmat = nullptr, *d_m_emacro_log2 = nullptr;
    float *d_m_com_a = nullptr, *d_m_gam_a = nullptr, *d_m_com_m = nullptr, *d_m_gam_m = nullptr;
    __half *d_m_pin_mid_h = nullptr, *d_m_pin_s0_h = nullptr;  // [16 * 80]
    float *d_m_pphi = nullptr;
    __half *d_m_wup_h = nullptr;  // [32 * 16] padded (zeros at 28..31 for H1!)
    float *d_m_bup = nullptr;     // [32] padded
    __half *d_m_wdn_h = nullptr;  // [16 * 32] padded
    float *d_m_bdn = nullptr;     // [16] padded
    __half *d_m_qout_h = nullptr; // [72 * 16]
    float *d_m_bout = nullptr;    // [72]
    float *d_vthin = nullptr, *d_vmar = nullptr, *d_wvp = nullptr, *d_wvphi = nullptr, *d_bv2 = nullptr;
    float *d_wmp = nullptr, *d_wmphi = nullptr, *d_bm2 = nullptr;
    float *d_wvfg = nullptr, *d_wvfb = nullptr, *d_wv2r = nullptr, *d_wm2r = nullptr;
    __half *d_wp_self_h = nullptr;  // [pol_hid_pad * 80] FP16
    __half *d_bpol_h    = nullptr;  // [32 * 80] FP16 padded
    float *d_cp_qin = nullptr, *d_cp_qout = nullptr, *d_cp_e = nullptr, *d_cp_dc = nullptr;  // [pol_hid * 32] padded
    float *d_alpha_reg = nullptr, *d_wpmfin = nullptr;
    float *d_wpskip = nullptr, *d_bp1 = nullptr, *d_wpfg = nullptr;
    float *d_wp2 = nullptr, *d_bp2 = nullptr, *d_wpass = nullptr, *d_bpass = nullptr;
    float *d_wleg = nullptr, *d_cleg = nullptr;
    float  alpha_leg = 1.0f;

    static void CayleyRot3x3(const float v[3], float scale, float m[9]) {
        const float vx = v[0], vy = v[1], vz = v[2];
        const float td = 2.0f / (1.0f + vx*vx + vy*vy + vz*vz);
        m[0] = scale * (1.0f - td*(vy*vy + vz*vz)); m[1] = scale * td*(vx*vy - vz);             m[2] = scale * td*(vx*vz + vy);
        m[3] = scale * td*(vx*vy + vz);             m[4] = scale * (1.0f - td*(vx*vx + vz*vz)); m[5] = scale * td*(vy*vz - vx);
        m[6] = scale * td*(vx*vz - vy);             m[7] = scale * td*(vy*vz + vx);             m[8] = scale * (1.0f - td*(vx*vx + vy*vy));
    }

    static bool IsFiniteElem(float v) { return std::isfinite(v); }
    static bool IsFiniteElem(__half v) { return std::isfinite(__half2float(v)); }
    template <typename T>
    T* Upload(const std::vector<T>& v) {
        if (v.empty()) return nullptr;
        for (const auto& x : v) {
            if (!IsFiniteElem(x))
                throw std::runtime_error("Non-finite pre-folded GPU weight");
        }
        T* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, v.size() * sizeof(T)));
        owned_ptrs.push_back(static_cast<void*>(p));
        CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    float* UploadSlice(const std::vector<float>& P, int off, int sz) {
        if (sz <= 0) return nullptr;
        if (off < 0 || size_t(off) + size_t(sz) > P.size())
            throw std::runtime_error("Checkpoint slice out of range");
        for (int i = 0; i < sz; ++i) {
            if (!std::isfinite(P[size_t(off + i)]))
                throw std::runtime_error("Non-finite checkpoint slice value");
        }
        float* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, size_t(sz) * 4));
        owned_ptrs.push_back(static_cast<void*>(p));
        CUDA_CHECK(cudaMemcpy(p, P.data() + off, size_t(sz) * 4, cudaMemcpyHostToDevice));
        return p;
    }

    void LoadFromCkpt(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open MarsV4 checkpoint: " + path);
        f.seekg(0, std::ios::end);
        const std::streamoff file_size = f.tellg();
        if (!f || file_size < 16)
            throw std::runtime_error("Malformed/truncated MarsV4 checkpoint: " + path);
        f.seekg(0, std::ios::beg);
        uint32_t hdr[4]{};
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (!f || f.gcount() != std::streamsize(sizeof(hdr)))
            throw std::runtime_error("Truncated MarsV4 checkpoint header: " + path);
        if (hdr[0] != 0x474D4F4Cu || (hdr[3] & 0xFFu) != 11u)
            throw std::runtime_error("Expected LOMG v11 (Mars v4 H1/H2/H3) checkpoint: " + path);
        MarsOffV4 o = MarsOffV4::Build(int(hdr[1]));
        if (int(hdr[2]) != o.total_params) throw std::runtime_error("Param count mismatch in " + path);
        const uint64_t expected_size = 16ull + uint64_t(o.total_params) * 4ull;
        if (uint64_t(file_size) != expected_size)
            throw std::runtime_error("MarsV4 checkpoint size mismatch/trailing data: " + path);
        spec_id      = o.spec_id;
        spec_name    = o.name;
        d_hid        = o.d_hid;
        d_hid_m      = o.d_hid_m;
        pol_ctx_mode = o.pol_ctx_mode;
        val_mode     = o.val_mode;
        R_v          = o.R_v;
        R_m          = o.R_m;
        pol_hid      = o.pol_hid;
        R_pb         = o.R_pb;
        val_feat     = o.val_feat;
        K1 = int((hdr[3] >> 8) & 0xFFu);
        K2 = int((hdr[3] >> 16) & 0xFFu);
        Km = int((hdr[3] >> 24) & 0xFFu);
        constexpr int kGpuMaxK  = 16;
        constexpr int kGpuMaxKm = 8;
        if (K1 < 1 || K2 < 1 || Km < 1 || K1 > kGpuMaxK || K2 > kGpuMaxK || Km > kGpuMaxKm)
            throw std::runtime_error("Checkpoint K/Km out of supported bounds: " + path);
        std::vector<float> P(size_t(o.total_params));
        f.read(reinterpret_cast<char*>(P.data()), std::streamsize(P.size() * 4));
        if (!f || f.gcount() != std::streamsize(P.size() * 4) ||
            f.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("Truncated MarsV4 checkpoint payload: " + path);
        for (float v : P) {
            if (!std::isfinite(v))
                throw std::runtime_error("Non-finite MarsV4 checkpoint parameter: " + path);
        }

        auto sigf = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
        auto spf  = [](float x) { return (x > 20.0f) ? x : std::log1p(std::exp(x)); };

        std::vector<float> tile_orb(kDedTiles * kOrbits * kD);
        for (int t = 0; t < kDedTiles; ++t)
            for (int ob = 0; ob < kOrbits; ++ob)
                for (int d = 0; d < kD; ++d)
                    tile_orb[(t * kOrbits + ob) * kD + d] = P[o.off_tile + t*kD + d] + P[o.off_orbit + ob*kD + d];
        d_tile_orb = Upload(tile_orb);
        d_hopf     = UploadSlice(P, o.off_hopf, kHopfFeats * kD);

        const int d_hid_pad = (d_hid == 48) ? 48 : 64;
        for (int st = 0; st < kStages; ++st) {
            const auto& b = o.blk[st];
            std::vector<double> eo(kH * 100, 0.0);
            for (int h = 0; h < kH; ++h)
                for (int oi = 0; oi < 10; ++oi)
                    for (int oj = 0; oj < 10; ++oj)
                        for (int r = 0; r < 2; ++r)
                            eo[h*100 + oi*10 + oj] += double(P[b.uoq + (h*2 + r)*10 + oi]) * double(P[b.uok + (h*2 + r)*10 + oj]);

            std::vector<__half> ef_h(kH * 4096);
            std::vector<float> mqk_l2(kH * 9), vmat(kH * 9), wg_l2(kH * kGaugeLinks);
            std::vector<float> ca(kH), ga(kH), cm(kH), gm(kH);
            for (int h = 0; h < kH; ++h) {
                const float beta = 0.1f + 9.9f * sigf(P[b.beta + h]);
                const float a_m = P[b.mqk_abw + h*5 + 0], b_m = P[b.mqk_abw + h*5 + 1];
                const float wx  = P[b.mqk_abw + h*5 + 2], wy  = P[b.mqk_abw + h*5 + 3], wz = P[b.mqk_abw + h*5 + 4];
                const float th  = P[b.mqk_ang + h*2 + 0], ph  = P[b.mqk_ang + h*2 + 1];
                const float nx = std::sin(th)*std::cos(ph), ny = std::sin(th)*std::sin(ph), nz = std::cos(th);
                const float mq[9] = {
                    a_m + b_m*nx*nx, b_m*nx*ny - wz,  b_m*nx*nz + wy,
                    b_m*ny*nx + wz,  a_m + b_m*ny*ny, b_m*ny*nz - wx,
                    b_m*nz*nx - wy,  b_m*nz*ny + wx,  a_m + b_m*nz*nz
                };
                for (int k = 0; k < 9; ++k) mqk_l2[h*9 + k] = kLog2E * beta * mq[k];
                CayleyRot3x3(&P[b.rv + h*3], P[b.vscale + h], &vmat[h*9]);
                for (int g = 0; g < kGaugeLinks; ++g) wg_l2[h*kGaugeLinks + g] = kLog2E * P[b.wg + h*kGaugeLinks + g];
                ca[h] = 0.5f * spf(P[b.omega + h]);
                ga[h] = 0.8f * sigf(P[b.gamma + h]);
                cm[h] = 0.5f * spf(P[b.omega_mix + h]);
                gm[h] = 0.8f * sigf(P[b.gamma_mix + h]);
#if MARS_ATTN_TC
                // MMA-warp-coalesced [h][w:0..3][t:0..3][lane:0..31][8 halfs] = 1x float4 coalesced load!
                std::vector<double> er64(64 * 64);
                for (int i = 0; i < 64; ++i) {
                    const int oi = h_sq_orbit[i];
                    for (int j = 0; j < 64; ++j) {
                        double er = eo[h*100 + oi*10 + h_sq_orbit[j]];
                        for (int r = 0; r < kAnaOps; ++r) er += double(P[b.ue + h*kAnaOps + r]) * h_ana64_f64[r][i*64 + j];
                        er64[i * 64 + j] = kLog2E * er;
                    }
                }
                for (int w = 0; w < 4; ++w)
                    for (int t = 0; t < 4; ++t)
                        for (int lane = 0; lane < 32; ++lane) {
                            const int gid = lane >> 2, tg = lane & 3;
                            const int r0 = w * 16 + gid, r1 = r0 + 8;
                            const int c0 = t * 16 + tg * 2, c1 = c0 + 8;
                            const int idx = (((h * 4 + w) * 4 + t) * 32 + lane) * 8;
                            ef_h[idx + 0] = __float2half(float(er64[r0 * 64 + c0 + 0]));
                            ef_h[idx + 1] = __float2half(float(er64[r0 * 64 + c0 + 1]));
                            ef_h[idx + 2] = __float2half(float(er64[r1 * 64 + c0 + 0]));
                            ef_h[idx + 3] = __float2half(float(er64[r1 * 64 + c0 + 1]));
                            ef_h[idx + 4] = __float2half(float(er64[r0 * 64 + c1 + 0]));
                            ef_h[idx + 5] = __float2half(float(er64[r0 * 64 + c1 + 1]));
                            ef_h[idx + 6] = __float2half(float(er64[r1 * 64 + c1 + 0]));
                            ef_h[idx + 7] = __float2half(float(er64[r1 * 64 + c1 + 1]));
                        }
#else
                for (int i = 0; i < 64; ++i) {
                    const int oi = h_sq_orbit[i];
                    for (int j = 0; j < 64; ++j) {
                        double er = eo[h*100 + oi*10 + h_sq_orbit[j]];
                        for (int r = 0; r < kAnaOps; ++r) er += double(P[b.ue + h*kAnaOps + r]) * h_ana64_f64[r][i*64 + j];
                        const int t = j >> 4, s = (j >> 3) & 1, jj = j & 7;
                        ef_h[(((h * 4 + t) * 2 + s) * 64 + i) * 8 + jj] = __float2half(float(kLog2E * er));
                    }
                }
#endif
            }
            d_efull_log2[st] = Upload(ef_h);
            d_mqk_log2[st]   = Upload(mqk_l2);
            d_vmat[st]       = Upload(vmat);
            d_wg_log2[st]    = Upload(wg_l2);
            d_com_a[st]      = Upload(ca);
            d_gam_a[st]      = Upload(ga);
            d_com_m[st]      = Upload(cm);
            d_gam_m[st]      = Upload(gm);

            std::vector<__half> pin_mid_h(kRax * 80, __float2half(0.0f));
            std::vector<__half> pin_s0_h(kRax * 80,  __float2half(0.0f));
            for (int r = 0; r < kRax; ++r)
                for (int d = 0; d < kD; ++d) {
                    pin_mid_h[r * 80 + d] = __float2half(P[b.pin + r * (2 * kD) + d]);
                    pin_s0_h[r * 80 + d]  = __float2half(P[b.pin + r * (2 * kD) + kD + d]);
                }
            std::vector<__half> wup_h(d_hid * kRax);
            for (int i = 0; i < d_hid * kRax; ++i) wup_h[i] = __float2half(P[b.wup + i]);
            std::vector<__half> wdn_h(kRax * d_hid_pad, __float2half(0.0f));
            for (int r = 0; r < kRax; ++r)
                for (int j = 0; j < d_hid; ++j)
                    wdn_h[r * d_hid_pad + j] = __float2half(P[b.wdn + r * d_hid + j]);
            std::vector<__half> qout_h(kD * kRax);
            for (int i = 0; i < kD * kRax; ++i) qout_h[i] = __float2half(P[b.qout + i]);

            d_pin_mid_h[st] = Upload(pin_mid_h);
            d_pin_s0_h[st]  = Upload(pin_s0_h);
            d_wup_h[st]     = Upload(wup_h);
            d_bup[st]       = UploadSlice(P, b.bup, d_hid);
            d_wdn_h[st]     = Upload(wdn_h);
            d_bdn[st]       = UploadSlice(P, b.bdn, kRax);
            d_qout_h[st]    = Upload(qout_h);
            d_bout[st]      = UploadSlice(P, b.bout, kD);
        }

        std::vector<float> rmat_vc(kVcCorSlots * kH * 9), rmat(kNumSlots * kH * 9);
        for (int sl = 0; sl < kVcCorSlots; ++sl)
            for (int h = 0; h < kH; ++h)
                CayleyRot3x3(&P[o.off_vrot_vc + (sl * kH + h) * 3], 1.0f, &rmat_vc[(sl * kH + h) * 9]);
        for (int sl = 0; sl < kNumSlots; ++sl)
            for (int h = 0; h < kH; ++h)
                CayleyRot3x3(&P[o.off_vrot + (sl * kH + h) * 3], 1.0f, &rmat[(sl * kH + h) * 9]);
        std::vector<float> cvc(kH), gvc(kH);
        for (int h = 0; h < kH; ++h) {
            cvc[h] = 0.5f * spf(P[o.off_omvc + h]);
            gvc[h] = 0.8f * sigf(P[o.off_gamvc + h]);
        }
        d_rmat_vc = Upload(rmat_vc);
        d_rmat    = Upload(rmat);
        d_wvc     = UploadSlice(P, o.off_wvc, kH * kVcChans);
        d_com_vc  = Upload(cvc);
        d_gam_vc  = Upload(gvc);

        // Pre-fold Open 15-Region Macro-Spinor LLG PDE weights (supports both full and factorized m_E_macro!)
        d_m_type = UploadSlice(P, o.off_mtype, kRegTypes * kD);
        std::vector<float> m_mqk_l2(kH * 9), m_vmat(kH * 9), m_em_l2(kH * kMacroOrbs);
        std::vector<float> m_ca(kH), m_ga(kH), m_cm(kH), m_gm(kH);
        for (int h = 0; h < kH; ++h) {
            const float beta = 0.1f + 9.9f * sigf(P[o.off_m_beta + h]);
            const float a_m = P[o.off_m_mqk_abw + h*5 + 0], b_m = P[o.off_m_mqk_abw + h*5 + 1];
            const float wx  = P[o.off_m_mqk_abw + h*5 + 2], wy  = P[o.off_m_mqk_abw + h*5 + 3], wz = P[o.off_m_mqk_abw + h*5 + 4];
            const float th  = P[o.off_m_mqk_ang + h*2 + 0], ph  = P[o.off_m_mqk_ang + h*2 + 1];
            const float nx = std::sin(th)*std::cos(ph), ny = std::sin(th)*std::sin(ph), nz = std::cos(th);
            const float mq[9] = {
                a_m + b_m*nx*nx, b_m*nx*ny - wz,  b_m*nx*nz + wy,
                b_m*ny*nx + wz,  a_m + b_m*ny*ny, b_m*ny*nz - wx,
                b_m*nz*nx - wy,  b_m*nz*ny + wx,  a_m + b_m*nz*nz
            };
            for (int k = 0; k < 9; ++k) m_mqk_l2[h*9 + k] = kLog2E * beta * mq[k];
            CayleyRot3x3(&P[o.off_m_rv + h*3], P[o.off_m_vscale + h], &m_vmat[h*9]);
            for (int ob = 0; ob < kMacroOrbs; ++ob) {
                float em = 0.0f;
                if (o.emacro_rank == 0) {
                    em = P[o.off_m_emacro + h * kMacroOrbs + ob];
                } else {
                    em = P[o.off_m_ebias + ob];
                    for (int r = 0; r < o.emacro_rank; ++r)
                        em += P[o.off_m_eu + h * o.emacro_rank + r] * P[o.off_m_ev + r * kMacroOrbs + ob];
                }
                m_em_l2[h * kMacroOrbs + ob] = kLog2E * em;
            }
            m_ca[h] = 0.5f * spf(P[o.off_m_omega + h]);
            m_ga[h] = 0.8f * sigf(P[o.off_m_gamma + h]);
            m_cm[h] = 0.5f * spf(P[o.off_m_omega_mix + h]);
            m_gm[h] = 0.8f * sigf(P[o.off_m_gamma_mix + h]);
        }
        d_m_mqk_log2    = Upload(m_mqk_l2);
        d_m_vmat        = Upload(m_vmat);
        d_m_emacro_log2 = Upload(m_em_l2);
        d_m_com_a       = Upload(m_ca);
        d_m_gam_a       = Upload(m_ga);
        d_m_com_m       = Upload(m_cm);
        d_m_gam_m       = Upload(m_gm);

        // Pad FP16 Macro-Reaction MLP matrices to 16x80 / 32x16 / 16x32 / 72x16 (exact for d_hid_m=28 or 32!)
        std::vector<__half> m_pin_mid_h(16 * kDPad, __float2half(0.0f));
        std::vector<__half> m_pin_s0_h(16 * kDPad,  __float2half(0.0f));
        for (int r = 0; r < kRaxM; ++r)
            for (int d = 0; d < kD; ++d) {
                m_pin_mid_h[r * kDPad + d] = __float2half(P[o.off_m_pin + r * (2 * kD) + d]);
                m_pin_s0_h[r * kDPad + d]  = __float2half(P[o.off_m_pin + r * (2 * kD) + kD + d]);
            }
        std::vector<__half> m_wup_h(kDhidMPad * 16, __float2half(0.0f));
        std::vector<float>  m_bup_pad(kDhidMPad, 0.0f);
        for (int u = 0; u < d_hid_m; ++u) {
            m_bup_pad[u] = P[o.off_m_bup + u];
            for (int r = 0; r < kRaxM; ++r) m_wup_h[u * 16 + r] = __float2half(P[o.off_m_wup + u * kRaxM + r]);
        }
        std::vector<__half> m_wdn_h(16 * kDhidMPad, __float2half(0.0f));
        for (int r = 0; r < kRaxM; ++r)
            for (int u = 0; u < d_hid_m; ++u) m_wdn_h[r * kDhidMPad + u] = __float2half(P[o.off_m_wdn + r * d_hid_m + u]);
        std::vector<__half> m_qout_h(kD * 16, __float2half(0.0f));
        for (int d = 0; d < kD; ++d)
            for (int r = 0; r < kRaxM; ++r) m_qout_h[d * 16 + r] = __float2half(P[o.off_m_qout + d * kRaxM + r]);
        std::vector<float> m_bdn_pad(16, 0.0f);
        for (int r = 0; r < kRaxM; ++r) m_bdn_pad[r] = P[o.off_m_bdn + r];

        d_m_pin_mid_h = Upload(m_pin_mid_h);
        d_m_pin_s0_h  = Upload(m_pin_s0_h);
        d_m_pphi      = UploadSlice(P, o.off_m_pphi, kRaxM * kPhaseDim);
        d_m_wup_h     = Upload(m_wup_h);
        d_m_bup       = Upload(m_bup_pad);
        d_m_wdn_h     = Upload(m_wdn_h);
        d_m_bdn       = Upload(m_bdn_pad);
        d_m_qout_h    = Upload(m_qout_h);
        d_m_bout      = UploadSlice(P, o.off_m_bout, kD);

        d_vthin = UploadSlice(P, o.off_vthin, R_v * val_feat);
        if (val_mode == 0 || val_mode == 3) d_vmar = UploadSlice(P, o.off_vmar, R_m * val_feat);
        d_wvp   = UploadSlice(P, o.off_wvp,   R_v * (1 + kPhaseDim));
        d_wvphi = UploadSlice(P, o.off_wvphi, kPhaseDim);
        d_bv2   = UploadSlice(P, o.off_bv2,   1);
        d_wmp   = UploadSlice(P, o.off_wmp,   R_m * (1 + kPhaseDim));
        d_wmphi = UploadSlice(P, o.off_wmphi, kPhaseDim);
        d_bm2   = UploadSlice(P, o.off_bm2,   1);
        if (val_mode == 1 || val_mode == 3) {
            d_wvfg = UploadSlice(P, o.off_wvfg, R_v * kPhaseDim);
            d_wvfb = UploadSlice(P, o.off_wvfb, R_v * kPhaseDim);
            d_wv2r = UploadSlice(P, o.off_wv2r, R_v);
            if (val_mode == 1) d_wm2r = UploadSlice(P, o.off_wm2r, R_v);
        }

        // Pre-multiply W_pself [pol_hid_pad x 80] FP16 + pad B_pol [32 x 80] FP16 & Cp_* [pol_hid x 32]!
        const int ph_pad = (pol_hid <= 16) ? 16 : 24;
        std::vector<__half> wps_h(ph_pad * kDPad, __float2half(0.0f));
        for (int j = 0; j < pol_hid; ++j)
            for (int d = 0; d < kD; ++d) {
                float acc = 0.0f;
                for (int r = 0; r < R_pb; ++r)
                    acc += P[o.off_cp_self + j * R_pb + r] * P[o.off_bpol + r * kD + d];
                wps_h[j * kDPad + d] = __float2half(acc);
            }
        d_wp_self_h = Upload(wps_h);
        std::vector<__half> bpol_h(kRpbPad * kDPad, __float2half(0.0f));
        for (int r = 0; r < R_pb; ++r)
            for (int d = 0; d < kD; ++d) bpol_h[r * kDPad + d] = __float2half(P[o.off_bpol + r * kD + d]);
        d_bpol_h = Upload(bpol_h);

        auto pad_cp = [&](int off) {
            std::vector<float> v(pol_hid * kRpbPad, 0.0f);
            for (int j = 0; j < pol_hid; ++j)
                for (int r = 0; r < R_pb; ++r) v[j * kRpbPad + r] = P[off + j * R_pb + r];
            return Upload(v);
        };
        d_cp_qin  = pad_cp(o.off_cp_qin);
        d_cp_qout = pad_cp(o.off_cp_qout);
        d_cp_e    = pad_cp(o.off_cp_e);
        d_cp_dc   = pad_cp(o.off_cp_dc);

        std::vector<float> alpha_reg(4 * pol_hid, 0.0f);
        if (pol_ctx_mode == 1) {
            for (int j = 0; j < pol_hid; ++j) {
                const float a = sigf(P[o.off_greg + j]);
                for (int t = 0; t < 4; ++t) alpha_reg[t * pol_hid + j] = a;
            }
            d_wpmfin = UploadSlice(P, o.off_wpmfin, pol_hid * R_v);
        } else if (pol_ctx_mode == 2 || pol_ctx_mode == 3) {
            for (int t = 0; t < 4; ++t)
                for (int j = 0; j < pol_hid; ++j)
                    alpha_reg[t * pol_hid + j] = sigf(P[o.off_greg + t * pol_hid + j]);
            if (pol_ctx_mode == 3) d_wpmfin = UploadSlice(P, o.off_wpmfin, pol_hid * R_v);
        }
        d_alpha_reg = Upload(alpha_reg);

        std::vector<float> wpfg(pol_hid * kPhaseDim, 0.0f);
        for (int j = 0; j < pol_hid; ++j) {
            for (int p12 = 0; p12 < kPolPhaseDim; ++p12) {
                const int p13 = (p12 < 3) ? p12 : (p12 + 1);
                for (int r = 0; r < o.R_pfg; ++r)
                    wpfg[j * kPhaseDim + p13] += P[o.off_upfg + j * o.R_pfg + r] * P[o.off_vpfg + r * kPolPhaseDim + p12];
            }
        }
        d_wpskip  = UploadSlice(P, o.off_wpskip, pol_hid * kPolSkip);
        d_bp1     = UploadSlice(P, o.off_bp1,    pol_hid);
        d_wpfg    = Upload(wpfg);
        d_wp2     = UploadSlice(P, o.off_wp2,    pol_hid);
        d_bp2     = UploadSlice(P, o.off_bp2,    1);
        d_wpass   = UploadSlice(P, o.off_wpass,  kD);
        d_bpass   = UploadSlice(P, o.off_bpass,  1);
        d_wleg    = UploadSlice(P, o.off_wleg,   kD);
        d_cleg    = UploadSlice(P, o.off_cleg,   kQuadDim);
        alpha_leg = spf(P[o.off_aleg]);
    }
};

// =============================================================================
// Inline PTX Primitives (Ada Lovelace sm_89 SFU + FP16 Tensor Core MMA!)
// =============================================================================
__device__ __forceinline__ float ptx_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float ptx_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float ptx_rsqrt(float x) {
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ uint64_t ptx_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ uint4 ptx_ldcg_u4(const void* ptr) {
    uint4 r;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
}
__device__ __forceinline__ uint8_t ptx_ldcg_u8(const uint8_t* ptr) {
    uint32_t r;
    asm volatile("ld.global.cg.u8 %0, [%1];" : "=r"(r) : "l"(ptr));
    return uint8_t(r);
}
__device__ __forceinline__ uint64_t ptx_ldcg_u64(const uint64_t* ptr) {
    uint64_t r;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(r) : "l"(ptr));
    return r;
}
__device__ __forceinline__ int32_t ptx_ldcg_i32(const int32_t* ptr) {
    int32_t r;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(r) : "l"(ptr));
    return r;
}
__device__ __forceinline__ float ptx_ldcg_f32(const float* ptr) {
    float r;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(ptr));
    return r;
}
__device__ __forceinline__ float ptx_silu(float x) {
    return x * ptx_rcp(1.0f + ptx_ex2(-x * kLog2E));
}
__device__ __forceinline__ float ptx_sp(float x) {
    return (x > 20.0f) ? x : log1pf(ptx_ex2(x * kLog2E));
}
__device__ __forceinline__ uint32_t ptx_pack_f16x2(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}
__device__ __forceinline__ uint2 ptx_pack_spin(float s0, float s1, float s2) {
    return make_uint2(ptx_pack_f16x2(s0, s1), ptx_pack_f16x2(s2, 0.0f));
}
__device__ __forceinline__ void ptx_unpack_spin(uint2 u, float& s0, float& s1, float& s2) {
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    s0 = f01.x; s1 = f01.y; s2 = f23.x;
}
__device__ __forceinline__ void d_load_hm_to_smem_128(const uint2* S_hm_b, __half* s_S, int tid) {
    if (tid < 64) {
        uint32_t* zp = reinterpret_cast<uint32_t*>(s_S + tid * kSMemStride + kD);
        zp[0] = 0u; zp[1] = 0u; zp[2] = 0u; zp[3] = 0u;
    }
    #pragma unroll
    for (int idx = tid; idx < kH * 64; idx += 128) {
        const uint2 u = S_hm_b[idx];
        const int h = idx >> 6, sq = idx & 63;
        __half* dst = s_S + sq * kSMemStride + h * 3;
        const __half* src = reinterpret_cast<const __half*>(&u);
        dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2];
    }
}
__device__ __forceinline__ __half2 ptx_hadd2(__half2 a, __half2 b) {
    uint32_t r;
    asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(*reinterpret_cast<const uint32_t*>(&a)), "r"(*reinterpret_cast<const uint32_t*>(&b)));
    return *reinterpret_cast<const __half2*>(&r);
}
__device__ __forceinline__ __half2 ptx_hsub2(__half2 a, __half2 b) {
    uint32_t r;
    asm("sub.f16x2 %0, %1, %2;" : "=r"(r) : "r"(*reinterpret_cast<const uint32_t*>(&a)), "r"(*reinterpret_cast<const uint32_t*>(&b)));
    return *reinterpret_cast<const __half2*>(&r);
}
__device__ __forceinline__ __half2 ptx_hmax2(__half2 a, __half2 b) {
    uint32_t r;
    asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(*reinterpret_cast<const uint32_t*>(&a)), "r"(*reinterpret_cast<const uint32_t*>(&b)));
    return *reinterpret_cast<const __half2*>(&r);
}
__device__ __forceinline__ __half2 ptx_hex2_2(__half2 a) {
    uint32_t r;
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(*reinterpret_cast<const uint32_t*>(&a)));
    return *reinterpret_cast<const __half2*>(&r);
}
__device__ __forceinline__ __half2 ptx_hfma2(__half2 a, __half2 b, __half2 c) {
    uint32_t r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(*reinterpret_cast<const uint32_t*>(&a)), "r"(*reinterpret_cast<const uint32_t*>(&b)), "r"(*reinterpret_cast<const uint32_t*>(&c)));
    return *reinterpret_cast<const __half2*>(&r);
}
__device__ __forceinline__ __half2 ptx_hmul2(__half2 a, __half2 b) {
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(*reinterpret_cast<const uint32_t*>(&a)), "r"(*reinterpret_cast<const uint32_t*>(&b)));
    return *reinterpret_cast<const __half2*>(&r);
}
__device__ __forceinline__ void ptx_mma_m16n8k16_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t c0, uint32_t c1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1));
}
__device__ __forceinline__ void ptx_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// Inline-PTX Native S^2 LLG Step (Cayley SO(3) + Pade Lorentz Boost, single-cycle SFU!)
__device__ __forceinline__ void d_s2_llg_ptx(
    const float s0, const float s1, const float s2,
    const float b0, const float b1, const float b2,
    const float c_om, const float gam,
    float& o0, float& o1, float& o2) {
    constexpr float kInvU2 = 1.0f / (kUMaxS2 * kUMaxS2);
    const float bsq = b0*b0 + b1*b1 + b2*b2;
    const float alpha = c_om * ptx_rsqrt(1.0f + c_om * c_om * bsq * kInvU2);
    const float rx = alpha * b0, ry = alpha * b1, rz = alpha * b2;
    const float td = 2.0f * ptx_rcp(1.0f + rx*rx + ry*ry + rz*rz);
    const float ax = ry*s2 - rz*s1, ay = rz*s0 - rx*s2, az = rx*s1 - ry*s0;
    const float cx = ry*az - rz*ay, cy = rz*ax - rx*az, cz = rx*ay - ry*ax;
    const float sr0 = s0 + td * (ax + cx);
    const float sr1 = s1 + td * (ay + cy);
    const float sr2 = s2 + td * (az + cz);

    const float sig = 0.5f * gam * ptx_rsqrt(1.0f + bsq);
    const float px = sig * b0, py = sig * b1, pz = sig * b2;
    const float p2 = px*px + py*py + pz*pz;
    const float p0 = 1.0f + 0.25f * p2;
    const float ps = px*sr0 + py*sr1 + pz*sr2;
    const float p02 = p0 * p0;
    const float c1 = p02 - p2;
    const float c2 = 2.0f * (ps + p0);
    const float inv_den = ptx_rcp((p02 + p2) + 2.0f * p0 * ps);
    o0 = (c1 * sr0 + c2 * px) * inv_den;
    o1 = (c1 * sr1 + c2 * py) * inv_den;
    o2 = (c1 * sr2 + c2 * pz) * inv_den;
}

// =============================================================================
// Device 64-Bit SWAR Othello Bitboard Ops (Shared by Layer-0 AND GPU MCTS!)
// =============================================================================
__device__ __forceinline__ uint64_t d_sh_bb(uint64_t x, int d) {
    constexpr uint64_t kNA = 0xFEFEFEFEFEFEFEFEULL, kNH = 0x7F7F7F7F7F7F7F7FULL;
    switch (d) {
        case 0: return (x & kNH) << 1; case 1: return (x & kNA) >> 1;
        case 2: return x << 8;         case 3: return x >> 8;
        case 4: return (x & kNH) << 9; case 5: return (x & kNA) << 7;
        case 6: return (x & kNH) >> 7; default: return (x & kNA) >> 9;
    }
}
__device__ __forceinline__ uint64_t d_legal_bb(uint64_t my, uint64_t opp) {
    constexpr uint64_t kNA = 0xFEFEFEFEFEFEFEFEULL, kNH = 0x7F7F7F7F7F7F7F7FULL;
    const uint64_t dm[8] = {kNA, kNH, ~0ULL, ~0ULL, kNA, kNH, kNA, kNH};
    const uint64_t em = ~(my | opp);
    uint64_t lg = 0ULL;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        uint64_t mo = opp & dm[d], f = mo & d_sh_bb(my, d);
        #pragma unroll
        for (int s = 0; s < 5; ++s) f |= mo & d_sh_bb(f, d);
        lg |= em & d_sh_bb(f, d);
    }
    return lg;
}
__device__ __forceinline__ uint64_t d_flips_and_rays(uint64_t my, uint64_t opp, int sq, int& rays_out) {
    constexpr uint64_t kNA = 0xFEFEFEFEFEFEFEFEULL, kNH = 0x7F7F7F7F7F7F7F7FULL;
    const uint64_t dm[8] = {kNA, kNH, ~0ULL, ~0ULL, kNA, kNH, kNA, kNH};
    const uint64_t p = 1ULL << sq;
    uint64_t fl = 0ULL;
    int rays = 0;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        uint64_t mo = opp & dm[d], f = mo & d_sh_bb(p, d);
        #pragma unroll
        for (int s = 0; s < 5; ++s) f |= mo & d_sh_bb(f, d);
        if (d_sh_bb(f, d) & my) { fl |= f; ++rays; }
    }
    rays_out = rays;
    return fl;
}
__device__ __forceinline__ uint64_t d_flips_only(uint64_t my, uint64_t opp, int sq) {
    int dummy;
    return d_flips_and_rays(my, opp, sq, dummy);
}
__device__ __forceinline__ uint64_t d_neighbors8(uint64_t x) {
    constexpr uint64_t kNA = 0xFEFEFEFEFEFEFEFEULL, kNH = 0x7F7F7F7F7F7F7F7FULL;
    const uint64_t lr = ((x & kNH) << 1) | ((x & kNA) >> 1);
    const uint64_t xlr = x | lr;
    return lr | (xlr << 8) | (xlr >> 8);
}
__device__ __forceinline__ uint64_t d_edge_wedge(uint64_t leg, uint64_t other) {
    constexpr uint64_t kHE = 0x7E0000000000007EULL, kVE = 0x0081818181818100ULL;
    return leg & ((((other << 1) & (other >> 1)) & kHE) | (((other << 8) & (other >> 8)) & kVE));
}
__device__ __forceinline__ int d_cor_edge_chain(uint64_t bb) {
    constexpr int kC[4] = {0, 7, 56, 63}, kD1[4] = {1, -1, 1, -1}, kD2[4] = {8, 8, -8, -8};
    int cnt = 0;
    for (int c = 0; c < 4; ++c) if ((bb >> kC[c]) & 1ULL) {
        for (int k = 1; k <= 6; ++k) { if ((bb >> (kC[c] + k * kD1[c])) & 1ULL) ++cnt; else break; }
        for (int k = 1; k <= 6; ++k) { if ((bb >> (kC[c] + k * kD2[c])) & 1ULL) ++cnt; else break; }
    }
    return cnt;
}
__device__ __forceinline__ uint64_t d_stab2d_bb(uint64_t mine) {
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
__device__ __forceinline__ void d_gauge_links(uint64_t my_bb, uint64_t opp_bb, int sq,
                                              uint64_t& lo, uint64_t& lm, uint64_t& lb) {
    static constexpr int8_t kDR[8] = {-1, -1, -1,  0, 0,  1, 1, 1};
    static constexpr int8_t kDC[8] = {-1,  0,  1, -1, 1, -1, 0, 1};
    const int r0 = sq >> 3, c0 = sq & 7;
    lo = 0ULL; lm = 0ULL; lb = 0ULL;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        const int dr = kDR[d], dc = kDC[d];
        int r = r0 + dr, c = c0 + dc;
        if ((r | c) & ~7) continue;
        const uint64_t b1 = 1ULL << ((r << 3) | c);
        bool sm = (my_bb & b1) != 0ULL, so = (opp_bb & b1) != 0ULL;
        if (!(sm | so)) continue;
        for (;;) {
            r += dr; c += dc;
            if ((r | c) & ~7) break;
            const uint64_t bj = 1ULL << ((r << 3) | c);
            if (sm && so) lb |= bj; else if (so) lo |= bj; else lm |= bj;
            const bool jm = (my_bb & bj) != 0ULL, jo = (opp_bb & bj) != 0ULL;
            if (!(jm | jo)) break;
            sm |= jm; so |= jo;
        }
    }
}

// =============================================================================
// Fused Kernel 1: Layer-0 SWAR + Packed 2-Bit Gauge Codes + Head-Major FP16 S0!
// Launch <<<B_max, 128>>> (Warps 2-3 overlap pack_gauge & 1-ply lookahead; 2x parallel 12-head embed!)
// =============================================================================
__global__ void k_mars_l0_embed_ptx(
    const uint64_t* bb_my, const uint64_t* bb_opp, const int* d_batch_n,
    const float* tile_orb, const float* hopf_w,
    float* ded_feat, float* phase_phi, uint32_t* gcode_out,
    uint64_t* leg_my_out, uint64_t* leg_opp_out,
    uint2* S0_out, uint2* Scur_out) {
    const int b = blockIdx.x;
    if (b >= *d_batch_n) return;
    const int tid = threadIdx.x;
    const uint64_t my_bb = bb_my[b], opp_bb = bb_opp[b], em_bb = ~(my_bb | opp_bb);

    __shared__ uint64_t s_leg_m, s_leg_o, s_st_m, s_st_o, s_wdg_m, s_wdg_o;
    __shared__ uint8_t  s_csz[64], s_raw[64];
    __shared__ int      s_cur_st, s_cur_fr_m, s_cur_pm_diff;
    alignas(16) __shared__ float s_hopf[kHopfFeats * kD];  // 5.18 KB L1-fast!
    __shared__ float s_df[64][kHopfFeats + 1];             // 4.86 KB (stride 19 -> zero bank conflicts!)

    // Vectorized 128-bit load of hopf_w across all 128 threads (only 3 iters/thread!)
    const float4* hw4 = reinterpret_cast<const float4*>(hopf_w);
    float4* shw4 = reinterpret_cast<float4*>(s_hopf);
    for (int idx = tid; idx < (kHopfFeats * kD) / 4; idx += 128) shw4[idx] = hw4[idx];

    if (tid < 64) {
        s_csz[tid] = 0;
        const uint64_t bit = 1ULL << tid;
        s_raw[tid] = (my_bb & bit) ? 1u : ((opp_bb & bit) ? 2u : 0u);
        if (tid == 0) {
            const uint64_t lm0 = d_legal_bb(my_bb, opp_bb);
            s_leg_m = lm0;
            leg_my_out[b] = lm0;
            const int emp = __popcll(em_bb);
            const float u = fminf(1.0f, fmaxf(0.0f, float(emp) / 60.0f));
            float* ph = phase_phi + b * kPhaseDim;
            ph[0] = 1.0f; ph[1] = u; ph[2] = u * u;
            ph[3] = (emp & 1) ? 1.0f : -1.0f;
        } else if (tid == 1) {
            const uint64_t lo0 = d_legal_bb(opp_bb, my_bb);
            s_leg_o = lo0;
            leg_opp_out[b] = lo0;
        } else if (tid == 2) {
            uint64_t stm = d_stab2d_bb(my_bb);
            s_st_m = stm; s_cur_st = __popcll(stm);
        } else if (tid == 3) {
            s_st_o = d_stab2d_bb(opp_bb);
        } else if (tid == 5) {
            s_cur_fr_m    = __popcll(my_bb & d_neighbors8(em_bb));
            s_cur_pm_diff = __popcll(em_bb & d_neighbors8(opp_bb)) - __popcll(em_bb & d_neighbors8(my_bb));
        } else if (tid == 6) {
            phase_phi[b * kPhaseDim + 6] = fmaxf(-1.0f, fminf(1.0f, float(d_cor_edge_chain(my_bb) - d_cor_edge_chain(opp_bb)) * (1.0f / 16.0f)));
        }
    } else {
        // Warps 2-3 (tid 64..127) pack all 64 gauge codes IN PARALLEL with legal/stab2d!
        const int sq = tid - 64;
        uint64_t lo, lm, lb;
        d_gauge_links(my_bb, opp_bb, sq, lo, lm, lb);
        #pragma unroll
        for (int ln = 0; ln < 4; ++ln) {
            const uint32_t o16 = uint32_t(lo >> (ln * 16)) & 0xFFFFu;
            const uint32_t m16 = uint32_t(lm >> (ln * 16)) & 0xFFFFu;
            const uint32_t b16 = uint32_t(lb >> (ln * 16)) & 0xFFFFu;
            uint32_t gc = 0u;
            if ((o16 | m16 | b16) != 0u) {
                #pragma unroll
                for (int t = 0; t < 16; ++t) {
                    const uint32_t c = ((o16 >> t) & 1u) | (((m16 >> t) & 1u) << 1) | (((b16 >> t) & 1u) * 3u);
                    gc |= c << (2 * t);
                }
            }
            // Tile-major coalesced layout [b][ln:0..3][sq:0..63]!
            gcode_out[(size_t(b) * 4 + ln) * 64 + sq] = gc;
        }
    }
    __syncthreads();

    if (tid == 4) {
        constexpr uint64_t kNA = 0xFEFEFEFEFEFEFEFEULL, kNH = 0x7F7F7F7F7F7F7F7FULL;
        int odd_r = 0, even_r = 0, my_only = 0, opp_only = 0, shr = 0, my_odd = 0, opp_odd = 0;
        uint64_t rem = em_bb;
        while (rem) {
            uint64_t comp = rem & (~rem + 1ULL);
            for (;;) {
                uint64_t grow = comp | (em_bb & (((comp & kNH) << 1) | ((comp & kNA) >> 1) | (comp << 8) | (comp >> 8)));
                if (grow == comp) break;
                comp = grow;
            }
            const uint8_t sz = uint8_t(__popcll(comp));
            const bool is_odd = (sz & 1u) != 0u;
            const bool hm = (comp & s_leg_m) != 0ULL, ho = (comp & s_leg_o) != 0ULL;
            if (is_odd) ++odd_r; else ++even_r;
            if (hm && !ho) { ++my_only; if (is_odd) ++my_odd; }
            else if (ho && !hm) { ++opp_only; if (is_odd) ++opp_odd; }
            else if (hm && ho) { ++shr; }
            rem ^= comp;
            uint64_t c = comp;
            while (c) { const int sq = __ffsll(c) - 1; c &= c - 1; s_csz[sq] = sz; }
        }
        float* ph = phase_phi + b * kPhaseDim;
        ph[4]  = fminf(float(odd_r), 8.0f) * 0.125f;
        ph[7]  = fminf(float(even_r), 8.0f) * 0.125f;
        ph[8]  = fmaxf(-1.0f, fminf(1.0f, float(my_only - opp_only) * (1.0f / 6.0f)));
        ph[9]  = fminf(float(shr), 6.0f) * (1.0f / 6.0f);
        ph[10] = fmaxf(-1.0f, fminf(1.0f, float(my_odd - opp_odd) * 0.25f));
    } else if (tid == 0) {
        float* ph = phase_phi + b * kPhaseDim;
        ph[5]  = fmaxf(-1.0f, fminf(1.0f, float(__popcll(s_leg_m & ~s_leg_o) - __popcll(s_leg_o & ~s_leg_m)) * (1.0f / 12.0f)));
        ph[11] = ((s_leg_m & 0x8100000000000081ULL) != 0ULL) ? 1.0f : 0.0f;
        ph[12] = ((s_leg_o & 0x8100000000000081ULL) != 0ULL) ? 1.0f : 0.0f;
        s_wdg_m = d_edge_wedge(s_leg_m, opp_bb);
        s_wdg_o = d_edge_wedge(s_leg_o, my_bb);
    } else if (tid >= 64) {
        // Warps 2-3 overlap 1-ply opponent lookahead (cf0..cf6) IN PARALLEL with Thread 4's flood-fill!
        const int sq = tid - 64;
        const uint64_t bit = 1ULL << sq;
        const int leg_my = (s_leg_m & bit) ? 1 : 0, leg_opp = (s_leg_o & bit) ? 1 : 0;
        int rm = 0, fm = 0, ro = 0, fo = 0;
        float cf0 = 0, cf1 = 0, cf2 = 0, cf3 = 0, cf4 = 0, cf5 = 0, cf6 = 0;
        if (leg_my) {
            const uint64_t fl = d_flips_and_rays(my_bb, opp_bb, sq, rm);
            fm = __popcll(fl);
            const uint64_t n_my = my_bb | bit | fl, n_opp = opp_bb & ~fl, n_emp = ~(n_my | n_opp);
            const uint64_t oleg = d_legal_bb(n_opp, n_my);
            const int om = __popcll(oleg);
            cf0 = fminf(float(om), 16.0f) * (1.0f / 16.0f);
            cf1 = (om == 0) ? 1.0f : 0.0f;
            cf2 = ((oleg & 0x8100000000000081ULL) != 0ULL) ? 1.0f : 0.0f;
            int mxo = 0; uint64_t m = oleg;
            while (m) { int osq = __ffsll(m) - 1; m &= m - 1; mxo = max(mxo, __popcll(d_flips_only(n_opp, n_my, osq))); }
            cf3 = fminf(float(mxo), 18.0f) * (1.0f / 18.0f);
            cf4 = fminf(float(max(0, __popcll(d_stab2d_bb(n_my)) - s_cur_st)), 8.0f) * 0.125f;
            cf5 = fmaxf(-1.0f, fminf(1.0f, float(__popcll(n_my & d_neighbors8(n_emp)) - s_cur_fr_m) * 0.125f));
            cf6 = fmaxf(-1.0f, fminf(1.0f, float((__popcll(n_emp & d_neighbors8(n_opp)) - __popcll(n_emp & d_neighbors8(n_my))) - s_cur_pm_diff) * (1.0f / 12.0f)));
        }
        if (leg_opp) fo = __popcll(d_flips_and_rays(opp_bb, my_bb, sq, ro));
        s_df[sq][0]  = float(leg_my); s_df[sq][1] = float(leg_opp);
        s_df[sq][2]  = fminf(float(fm), 18.0f) * (1.0f / 18.0f);
        s_df[sq][3]  = fminf(float(fo), 18.0f) * (1.0f / 18.0f);
        s_df[sq][4]  = fminf(float(rm), 4.0f) * 0.25f;
        s_df[sq][5]  = fminf(float(ro), 4.0f) * 0.25f;
        s_df[sq][9]  = cf0; s_df[sq][10] = cf1; s_df[sq][11] = cf2; s_df[sq][12] = cf3;
        s_df[sq][13] = cf4; s_df[sq][14] = cf5; s_df[sq][15] = cf6;
        s_df[sq][16] = float(leg_my && !leg_opp) - float(leg_opp && !leg_my);
    }
    __syncthreads();

    if (tid < 64) {
        const uint64_t bit = 1ULL << tid;
        const uint8_t raw = s_raw[tid];
        s_df[tid][6]  = (raw == 1u) ? float((s_st_m & bit) != 0ULL) : ((raw == 2u) ? float((s_st_o & bit) != 0ULL) : 0.0f);
        s_df[tid][7]  = (raw == 0u && (s_csz[tid] & 1u)) ? 1.0f : 0.0f;
        s_df[tid][8]  = (raw == 0u) ? (log1pf(float(s_csz[tid])) * (1.0f / 4.2f)) : 0.0f;
        s_df[tid][17] = float((s_wdg_m & bit) != 0ULL) - float((s_wdg_o & bit) != 0ULL);
        float* df_dst = ded_feat + size_t(b * 64 + tid) * kHopfFeats;
        #pragma unroll
        for (int k = 0; k < kHopfFeats; ++k) df_dst[k] = s_df[tid][k];
    }
    __syncthreads();

    // 2x-Parallel Fused S0 Embedding: Warps 0-1 -> heads 0..11, Warps 2-3 -> heads 12..23 (100%-coalesced bursts!)
    const int sq = tid & 63;
    const int h0 = (tid >> 6) * 12;
    float f[kHopfFeats];
    #pragma unroll
    for (int k = 0; k < kHopfFeats; ++k) f[k] = s_df[sq][k];
    const float* base = tile_orb + (s_raw[sq] * kOrbits + d_sq_orbit[sq]) * kD;
    uint2* s0_b = S0_out + size_t(b) * kH * 64;
    uint2* sc_b = Scur_out + size_t(b) * kH * 64;
    #pragma unroll
    for (int h = h0; h < h0 + 12; ++h) {
        const int d0 = h * 3;
        float e0 = base[d0], e1 = base[d0 + 1], e2 = base[d0 + 2];
        #pragma unroll
        for (int k = 0; k < kHopfFeats; ++k) {
            const float fk = f[k];
            if (fk != 0.0f) {
                const float* hw = s_hopf + k * kD + d0;
                e0 += hw[0] * fk; e1 += hw[1] * fk; e2 += hw[2] * fk;
            }
        }
        const float inv = ptx_rsqrt(e0*e0 + e1*e1 + e2*e2 + 1e-8f);
        const uint2 sp = ptx_pack_spin(e0 * inv, e1 * inv, e2 * inv);
        s0_b[h * 64 + sq] = sp;
        sc_b[h * 64 + sq] = sp;
    }
}

#if MARS_ATTN_TC == 2
// =============================================================================
// Kernel 2 (PURE FP16-ACC 330-TFLOPS TENSOR CORE FLASH-ATTN):
// ZERO FP32 conversions inside the tile loop! 2x faster Ada Tensor Core pipe!
// Launch <<<max_B * kH, 128>>>
// =============================================================================
__global__ void __launch_bounds__(128, MARS_ATTN_MINBLK) k_mars_attn_ptx(
    const uint2* __restrict__ S_in, const int* __restrict__ d_batch_n,
    const float* __restrict__ Mqk_log2, const float* __restrict__ Vmat, const __half* __restrict__ Efull_log2,
    const uint32_t* __restrict__ gcode, const float* __restrict__ wg_log2,
    const float* __restrict__ com_a, const float* __restrict__ gam_a,
    uint2* __restrict__ S_mid_out) {
    const int b = blockIdx.x / kH, h = blockIdx.x % kH;
    if (b >= *d_batch_n) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tg = lane & 3;
    const int r0  = wid * 16 + gid;
    const int r1  = r0 + 8;

    alignas(16) __shared__ __half  s_K[64][4];
    alignas(16) __shared__ __half  s_SV[4][66];
    alignas(16) __shared__ __half2 s_wg2[16];

    if (tid < 64) {
        float x0, x1, x2;
        ptx_unpack_spin(S_in[size_t(b * kH + h) * 64 + tid], x0, x1, x2);
        const __half hx0 = __float2half(x0), hx1 = __float2half(x1), hx2 = __float2half(x2);
        s_K[tid][0] = hx0; s_K[tid][1] = hx1; s_K[tid][2] = hx2; s_K[tid][3] = __float2half(0.0f);
        s_SV[0][tid] = __float2half(1.0f); s_SV[1][tid] = hx0; s_SV[2][tid] = hx1; s_SV[3][tid] = hx2;
    } else if (tid < 80) {
        const int idx = tid - 64;
        const float w[4] = {0.0f, wg_log2[h * 3 + 0], wg_log2[h * 3 + 1], wg_log2[h * 3 + 2]};
        s_wg2[idx] = __floats2half2_rn(w[idx & 3], w[(idx >> 2) & 3]);
    }
    __syncthreads();

    uint32_t qa0 = 0u, qa1 = 0u;
    if (tg < 2) {
        const float* mq = Mqk_log2 + h * 9;
        const float s0x = __half2float(s_K[r0][0]), s0y = __half2float(s_K[r0][1]), s0z = __half2float(s_K[r0][2]);
        const float s1x = __half2float(s_K[r1][0]), s1y = __half2float(s_K[r1][1]), s1z = __half2float(s_K[r1][2]);
        if (tg == 0) {
            qa0 = ptx_pack_f16x2(mq[0]*s0x + mq[1]*s0y + mq[2]*s0z, mq[3]*s0x + mq[4]*s0y + mq[5]*s0z);
            qa1 = ptx_pack_f16x2(mq[0]*s1x + mq[1]*s1y + mq[2]*s1z, mq[3]*s1x + mq[4]*s1y + mq[5]*s1z);
        } else {
            qa0 = ptx_pack_f16x2(mq[6]*s0x + mq[7]*s0y + mq[8]*s0z, 0.0f);
            qa1 = ptx_pack_f16x2(mq[6]*s1x + mq[7]*s1y + mq[8]*s1z, 0.0f);
        }
    }

    const float4* ef4 = reinterpret_cast<const float4*>(Efull_log2);
    const int sh0 = tg * 4, sh1 = 16 + tg * 4;
    __half2 hmx0 = __float2half2_rn(-65000.0f), hmx1 = __float2half2_rn(-65000.0f);
    uint32_t acc0 = 0u, acc1 = 0u;

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int j0 = t * 16;
        alignas(16) __half2 eh[4];
        *reinterpret_cast<float4*>(eh) = ef4[((h * 4 + wid) * 4 + t) * 32 + lane];
        const uint32_t gc0 = gcode[(size_t(b) * 4 + t) * 64 + r0];
        const uint32_t gc1 = gcode[(size_t(b) * 4 + t) * 64 + r1];
        if (gc0) {
            eh[0] = ptx_hadd2(eh[0], s_wg2[(gc0 >> sh0) & 15u]);
            eh[2] = ptx_hadd2(eh[2], s_wg2[(gc0 >> sh1) & 15u]);
        }
        if (gc1) {
            eh[1] = ptx_hadd2(eh[1], s_wg2[(gc1 >> sh0) & 15u]);
            eh[3] = ptx_hadd2(eh[3], s_wg2[(gc1 >> sh1) & 15u]);
        }
        uint32_t z0 = *reinterpret_cast<const uint32_t*>(&eh[0]);
        uint32_t z1 = *reinterpret_cast<const uint32_t*>(&eh[1]);
        uint32_t z2 = *reinterpret_cast<const uint32_t*>(&eh[2]);
        uint32_t z3 = *reinterpret_cast<const uint32_t*>(&eh[3]);

        const uint32_t kb_lo = (tg < 2) ? *reinterpret_cast<const uint32_t*>(&s_K[j0 + gid][tg * 2]) : 0u;
        const uint32_t kb_hi = (tg < 2) ? *reinterpret_cast<const uint32_t*>(&s_K[j0 + 8 + gid][tg * 2]) : 0u;
        ptx_mma_m16n8k16_f16(z0, z1, qa0, qa1, 0u, 0u, kb_lo, 0u, z0, z1);
        ptx_mma_m16n8k16_f16(z2, z3, qa0, qa1, 0u, 0u, kb_hi, 0u, z2, z3);

        __half2 m0 = ptx_hmax2(*reinterpret_cast<const __half2*>(&z0), *reinterpret_cast<const __half2*>(&z2));
        __half2 m1 = ptx_hmax2(*reinterpret_cast<const __half2*>(&z1), *reinterpret_cast<const __half2*>(&z3));
        m0 = ptx_hmax2(m0, __lowhigh2highlow(m0));
        m1 = ptx_hmax2(m1, __lowhigh2highlow(m1));
        uint32_t u0 = *reinterpret_cast<const uint32_t*>(&m0);
        uint32_t u1 = *reinterpret_cast<const uint32_t*>(&m1);
        u0 = __shfl_xor_sync(0xffffffffu, u0, 1); m0 = ptx_hmax2(m0, *reinterpret_cast<const __half2*>(&u0));
        u0 = __shfl_xor_sync(0xffffffffu, *reinterpret_cast<const uint32_t*>(&m0), 2); m0 = ptx_hmax2(m0, *reinterpret_cast<const __half2*>(&u0));
        u1 = __shfl_xor_sync(0xffffffffu, u1, 1); m1 = ptx_hmax2(m1, *reinterpret_cast<const __half2*>(&u1));
        u1 = __shfl_xor_sync(0xffffffffu, *reinterpret_cast<const uint32_t*>(&m1), 2); m1 = ptx_hmax2(m1, *reinterpret_cast<const __half2*>(&u1));

        if (t > 0) {
            const __half2 nmx0 = ptx_hmax2(hmx0, m0);
            const __half2 nmx1 = ptx_hmax2(hmx1, m1);
            const __half2 sc0  = ptx_hex2_2(ptx_hsub2(hmx0, nmx0));
            const __half2 sc1  = ptx_hex2_2(ptx_hsub2(hmx1, nmx1));
            const __half2 a0s  = ptx_hmul2(*reinterpret_cast<const __half2*>(&acc0), sc0);
            const __half2 a1s  = ptx_hmul2(*reinterpret_cast<const __half2*>(&acc1), sc1);
            acc0 = *reinterpret_cast<const uint32_t*>(&a0s);
            acc1 = *reinterpret_cast<const uint32_t*>(&a1s);
            hmx0 = nmx0; hmx1 = nmx1;
        } else {
            hmx0 = m0; hmx1 = m1;
        }

        const __half2 p0 = ptx_hex2_2(ptx_hsub2(*reinterpret_cast<const __half2*>(&z0), hmx0));
        const __half2 p1 = ptx_hex2_2(ptx_hsub2(*reinterpret_cast<const __half2*>(&z1), hmx1));
        const __half2 p2 = ptx_hex2_2(ptx_hsub2(*reinterpret_cast<const __half2*>(&z2), hmx0));
        const __half2 p3 = ptx_hex2_2(ptx_hsub2(*reinterpret_cast<const __half2*>(&z3), hmx1));
        const uint32_t vb0 = (gid < 4) ? *reinterpret_cast<const uint32_t*>(&s_SV[gid][j0 + tg * 2]) : 0u;
        const uint32_t vb1 = (gid < 4) ? *reinterpret_cast<const uint32_t*>(&s_SV[gid][j0 + 8 + tg * 2]) : 0u;
        ptx_mma_m16n8k16_f16(acc0, acc1,
                             *reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1),
                             *reinterpret_cast<const uint32_t*>(&p2), *reinterpret_cast<const uint32_t*>(&p3),
                             vb0, vb1, acc0, acc1);
    }

    const uint32_t sh0_u = __shfl_xor_sync(0xffffffffu, acc0, 1);
    const uint32_t sh1_u = __shfl_xor_sync(0xffffffffu, acc1, 1);
    if (tg < 2) {
        const int sq = (tg == 0) ? r0 : r1;
        const float2 lo_f = __half22float2(*reinterpret_cast<const __half2*>((tg == 0) ? &acc0 : &sh1_u));
        const float2 hi_f = __half22float2(*reinterpret_cast<const __half2*>((tg == 0) ? &sh0_u : &acc1));
        const float inv = ptx_rcp(lo_f.x);
        const float ux  = lo_f.y * inv, uy = hi_f.x * inv, uz = hi_f.y * inv;
        const float* vm = Vmat + h * 9;
        const float bx = vm[0]*ux + vm[1]*uy + vm[2]*uz;
        const float by = vm[3]*ux + vm[4]*uy + vm[5]*uz;
        const float bz = vm[6]*ux + vm[7]*uy + vm[8]*uz;
        const float x0 = __half2float(s_K[sq][0]), x1 = __half2float(s_K[sq][1]), x2 = __half2float(s_K[sq][2]);
        float o0, o1, o2;
        d_s2_llg_ptx(x0, x1, x2, bx, by, bz, com_a[h], gam_a[h], o0, o1, o2);
        S_mid_out[size_t(b * kH + h) * 64 + sq] = ptx_pack_spin(o0, o1, o2);
    }
}
#elif MARS_ATTN_TC == 1
// =============================================================================
// Kernel 2 (TENSOR CORE FLASH-ATTN): 128-Thread Register-to-Register m16n8k16 MMA!
// BOTH Q@K^T + Efull + wg (2 MMAs/tile) AND P@[1, Sx, Sy, Sz] (1 MMA/tile) run
// 100% on Ada FP16 Tensor Cores with FP32 accumulation & ZERO SMEM round-trip!
// Launch <<<max_B * kH, 128>>>
// =============================================================================
__global__ void __launch_bounds__(128, MARS_ATTN_MINBLK) k_mars_attn_ptx(
    const uint2* __restrict__ S_in, const int* __restrict__ d_batch_n,
    const float* __restrict__ Mqk_log2, const float* __restrict__ Vmat, const __half* __restrict__ Efull_log2,
    const uint32_t* __restrict__ gcode, const float* __restrict__ wg_log2,
    const float* __restrict__ com_a, const float* __restrict__ gam_a,
    uint2* __restrict__ S_mid_out) {
    const int b = blockIdx.x / kH, h = blockIdx.x % kH;
    if (b >= *d_batch_n) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tg = lane & 3;
    const int r0  = wid * 16 + gid;
    const int r1  = r0 + 8;

    alignas(16) __shared__ __half  s_K[64][4];
    alignas(16) __shared__ __half  s_SV[4][66];
    alignas(16) __shared__ __half2 s_wg2[16];

    if (tid < 64) {
        float x0, x1, x2;
        ptx_unpack_spin(S_in[size_t(b * kH + h) * 64 + tid], x0, x1, x2);
        const __half hx0 = __float2half(x0), hx1 = __float2half(x1), hx2 = __float2half(x2);
        s_K[tid][0] = hx0; s_K[tid][1] = hx1; s_K[tid][2] = hx2; s_K[tid][3] = __float2half(0.0f);
        s_SV[0][tid] = __float2half(1.0f); s_SV[1][tid] = hx0; s_SV[2][tid] = hx1; s_SV[3][tid] = hx2;
    } else if (tid < 80) {
        const int idx = tid - 64;
        const float w[4] = {0.0f, wg_log2[h * 3 + 0], wg_log2[h * 3 + 1], wg_log2[h * 3 + 2]};
        s_wg2[idx] = __floats2half2_rn(w[idx & 3], w[(idx >> 2) & 3]);
    }
    __syncthreads();

    uint32_t qa0 = 0u, qa1 = 0u;
    if (tg < 2) {
        const float* mq = Mqk_log2 + h * 9;
        const float s0x = __half2float(s_K[r0][0]), s0y = __half2float(s_K[r0][1]), s0z = __half2float(s_K[r0][2]);
        const float s1x = __half2float(s_K[r1][0]), s1y = __half2float(s_K[r1][1]), s1z = __half2float(s_K[r1][2]);
        if (tg == 0) {
            qa0 = ptx_pack_f16x2(mq[0]*s0x + mq[1]*s0y + mq[2]*s0z, mq[3]*s0x + mq[4]*s0y + mq[5]*s0z);
            qa1 = ptx_pack_f16x2(mq[0]*s1x + mq[1]*s1y + mq[2]*s1z, mq[3]*s1x + mq[4]*s1y + mq[5]*s1z);
        } else {
            qa0 = ptx_pack_f16x2(mq[6]*s0x + mq[7]*s0y + mq[8]*s0z, 0.0f);
            qa1 = ptx_pack_f16x2(mq[6]*s1x + mq[7]*s1y + mq[8]*s1z, 0.0f);
        }
    }

    const float4* ef4 = reinterpret_cast<const float4*>(Efull_log2);
    const int sh0 = tg * 4, sh1 = 16 + tg * 4;
    float mx0 = -1e30f, mx1 = -1e30f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int j0 = t * 16;
        alignas(16) __half2 eh[4];
        *reinterpret_cast<float4*>(eh) = ef4[((h * 4 + wid) * 4 + t) * 32 + lane];
        const uint32_t gc0 = gcode[(size_t(b) * 4 + t) * 64 + r0];
        const uint32_t gc1 = gcode[(size_t(b) * 4 + t) * 64 + r1];
        eh[0] = ptx_hadd2(eh[0], s_wg2[(gc0 >> sh0) & 15u]);
        eh[1] = ptx_hadd2(eh[1], s_wg2[(gc1 >> sh0) & 15u]);
        eh[2] = ptx_hadd2(eh[2], s_wg2[(gc0 >> sh1) & 15u]);
        eh[3] = ptx_hadd2(eh[3], s_wg2[(gc1 >> sh1) & 15u]);
        const float2 f0 = __half22float2(eh[0]), f1 = __half22float2(eh[1]);
        const float2 f2 = __half22float2(eh[2]), f3 = __half22float2(eh[3]);
        float c0 = f0.x, c1 = f0.y, c2 = f1.x, c3 = f1.y;
        float c4 = f2.x, c5 = f2.y, c6 = f3.x, c7 = f3.y;

        const uint32_t kb_lo = (tg < 2) ? *reinterpret_cast<const uint32_t*>(&s_K[j0 + gid][tg * 2]) : 0u;
        const uint32_t kb_hi = (tg < 2) ? *reinterpret_cast<const uint32_t*>(&s_K[j0 + 8 + gid][tg * 2]) : 0u;
        ptx_mma_m16n8k16(c0, c1, c2, c3, qa0, qa1, 0u, 0u, kb_lo, 0u, c0, c1, c2, c3);
        ptx_mma_m16n8k16(c4, c5, c6, c7, qa0, qa1, 0u, 0u, kb_hi, 0u, c4, c5, c6, c7);

        float m0 = fmaxf(fmaxf(c0, c1), fmaxf(c4, c5));
        float m1 = fmaxf(fmaxf(c2, c3), fmaxf(c6, c7));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
        const float mx0_new = fmaxf(mx0, m0);
        const float mx1_new = fmaxf(mx1, m1);
        if (t > 0) {
            const float sc0 = ptx_ex2(mx0 - mx0_new);
            const float sc1 = ptx_ex2(mx1 - mx1_new);
            acc0 *= sc0; acc1 *= sc0; acc2 *= sc1; acc3 *= sc1;
        }
        mx0 = mx0_new; mx1 = mx1_new;

        const __half2 p0 = ptx_hex2_2(__floats2half2_rn(c0 - mx0, c1 - mx0));
        const __half2 p1 = ptx_hex2_2(__floats2half2_rn(c2 - mx1, c3 - mx1));
        const __half2 p2 = ptx_hex2_2(__floats2half2_rn(c4 - mx0, c5 - mx0));
        const __half2 p3 = ptx_hex2_2(__floats2half2_rn(c6 - mx1, c7 - mx1));
        const uint32_t vb0 = (gid < 4) ? *reinterpret_cast<const uint32_t*>(&s_SV[gid][j0 + tg * 2]) : 0u;
        const uint32_t vb1 = (gid < 4) ? *reinterpret_cast<const uint32_t*>(&s_SV[gid][j0 + 8 + tg * 2]) : 0u;
        ptx_mma_m16n8k16(acc0, acc1, acc2, acc3,
                         *reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1),
                         *reinterpret_cast<const uint32_t*>(&p2), *reinterpret_cast<const uint32_t*>(&p3),
                         vb0, vb1, acc0, acc1, acc2, acc3);
    }

    const float sh_a0 = __shfl_xor_sync(0xffffffffu, acc0, 1);
    const float sh_a1 = __shfl_xor_sync(0xffffffffu, acc1, 1);
    const float sh_a2 = __shfl_xor_sync(0xffffffffu, acc2, 1);
    const float sh_a3 = __shfl_xor_sync(0xffffffffu, acc3, 1);
    if (tg < 2) {
        const int sq = (tg == 0) ? r0 : r1;
        const float inv = ptx_rcp((tg == 0) ? acc0 : sh_a2);
        const float ux  = ((tg == 0) ? acc1  : sh_a3) * inv;
        const float uy  = ((tg == 0) ? sh_a0 : acc2)  * inv;
        const float uz  = ((tg == 0) ? sh_a1 : acc3)  * inv;
        const float* vm = Vmat + h * 9;
        const float bx = vm[0]*ux + vm[1]*uy + vm[2]*uz;
        const float by = vm[3]*ux + vm[4]*uy + vm[5]*uz;
        const float bz = vm[6]*ux + vm[7]*uy + vm[8]*uz;
        const float x0 = __half2float(s_K[sq][0]), x1 = __half2float(s_K[sq][1]), x2 = __half2float(s_K[sq][2]);
        float o0, o1, o2;
        d_s2_llg_ptx(x0, x1, x2, bx, by, bz, com_a[h], gam_a[h], o0, o1, o2);
        S_mid_out[size_t(b * kH + h) * 64 + sq] = ptx_pack_spin(o0, o1, o2);
    }
}
#else
// =============================================================================
// Kernel 2: 64-Thread kAttnBpg-Board Tile-Outer Register-Reuse Efull Flash-Attention!
// Loads Efull_log2[h][t] ONCE per tile and reuses across kAttnBpg boards in registers
// while keeping register pressure <= 64 regs/thread (reloads x0..x2 from SMEM, no t-unroll!).
// Launch <<<((B_max + kAttnBpg - 1) / kAttnBpg) * kH, 64>>>
// =============================================================================
__global__ void __launch_bounds__(64, MARS_ATTN_MINBLK) k_mars_attn_ptx(
    const uint2* __restrict__ S_in, const int* __restrict__ d_batch_n,
    const float* __restrict__ Mqk_log2, const float* __restrict__ Vmat, const __half* __restrict__ Efull_log2,
    const uint32_t* __restrict__ gcode, const float* __restrict__ wg_log2,
    const float* __restrict__ com_a, const float* __restrict__ gam_a,
    uint2* __restrict__ S_mid_out) {
    const int grp = blockIdx.x / kH, h = blockIdx.x % kH;
    const int bn = *d_batch_n;
    const int b0 = grp * kAttnBpg;
    if (b0 >= bn) return;
    const int n_act = min(kAttnBpg, bn - b0);
    const int i = threadIdx.x;

    __shared__ __half2 s_Sx[kAttnBpg][32], s_Sy[kAttnBpg][32], s_Sz[kAttnBpg][32], s_wg2[16];
    if (i < 16) {
        const float w[4] = {0.0f, wg_log2[h * 3 + 0], wg_log2[h * 3 + 1], wg_log2[h * 3 + 2]};
        s_wg2[i] = __floats2half2_rn(w[i & 3], w[(i >> 2) & 3]);
    }
    const float* mq = Mqk_log2 + h * 9;
    const float4* ef4 = reinterpret_cast<const float4*>(Efull_log2);

    __half2 hq0[kAttnBpg], hq1[kAttnBpg], hq2[kAttnBpg];
    #pragma unroll
    for (int db = 0; db < kAttnBpg; ++db) {
        if (db < n_act) {
            const int bh = (b0 + db) * kH + h;
            float x0, x1, x2;
            ptx_unpack_spin(S_in[size_t(bh) * 64 + i], x0, x1, x2);
            hq0[db] = __float2half2_rn(mq[0]*x0 + mq[1]*x1 + mq[2]*x2);
            hq1[db] = __float2half2_rn(mq[3]*x0 + mq[4]*x1 + mq[5]*x2);
            hq2[db] = __float2half2_rn(mq[6]*x0 + mq[7]*x1 + mq[8]*x2);
            const float nx0 = __shfl_xor_sync(0xffffffffu, x0, 1);
            const float nx1 = __shfl_xor_sync(0xffffffffu, x1, 1);
            const float nx2 = __shfl_xor_sync(0xffffffffu, x2, 1);
            if ((i & 1) == 0) {
                const int p = i >> 1;
                s_Sx[db][p] = __floats2half2_rn(x0, nx0);
                s_Sy[db][p] = __floats2half2_rn(x1, nx1);
                s_Sz[db][p] = __floats2half2_rn(x2, nx2);
            }
        }
    }
    __syncthreads();

    __half2 hmx[kAttnBpg], hsm[kAttnBpg], hu0[kAttnBpg], hu1[kAttnBpg], hu2[kAttnBpg];
    const __half2 hzero = __float2half2_rn(0.0f);
    #pragma unroll
    for (int db = 0; db < kAttnBpg; ++db) {
        hmx[db] = __float2half2_rn(-65000.0f); hsm[db] = hzero; hu0[db] = hzero; hu1[db] = hzero; hu2[db] = hzero;
    }

    // TILE-OUTER: pure FP16x2 cross-tile acc; branchless gauge add; full t-unroll at BPG=1 folds SMEM offsets!
#if MARS_ATTN_BPG == 1
    #pragma unroll
#else
    #pragma unroll 1
#endif
    for (int t = 0; t < 4; ++t) {
        const int p0 = t * 8;
        alignas(16) __half2 h2[8];
        *reinterpret_cast<float4*>(h2)     = ef4[((h * 4 + t) * 2 + 0) * 64 + i];
        *reinterpret_cast<float4*>(h2 + 4) = ef4[((h * 4 + t) * 2 + 1) * 64 + i];

        #pragma unroll
        for (int db = 0; db < kAttnBpg; ++db) {
            if (db >= n_act) break;
            const uint32_t gc = gcode[(size_t(b0 + db) * 4 + t) * 64 + i];
            __half2 z2[8];
            __half2 mx2 = __float2half2_rn(-65000.0f);
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                __half2 v = ptx_hadd2(h2[p], s_wg2[(gc >> (p * 4)) & 15u]);
                v = ptx_hfma2(hq0[db], s_Sx[db][p0 + p], v);
                v = ptx_hfma2(hq1[db], s_Sy[db][p0 + p], v);
                v = ptx_hfma2(hq2[db], s_Sz[db][p0 + p], v);
                z2[p] = v;
                mx2 = ptx_hmax2(mx2, v);
            }
            mx2 = ptx_hmax2(mx2, __lowhigh2highlow(mx2));
            if (t > 0) {
                const __half2 nmx = ptx_hmax2(hmx[db], mx2);
                const __half2 sc  = ptx_hex2_2(ptx_hsub2(hmx[db], nmx));
                hsm[db] = ptx_hmul2(hsm[db], sc);
                hu0[db] = ptx_hmul2(hu0[db], sc);
                hu1[db] = ptx_hmul2(hu1[db], sc);
                hu2[db] = ptx_hmul2(hu2[db], sc);
                hmx[db] = nmx;
            } else {
                hmx[db] = mx2;
            }

            const __half2 cur_mx = hmx[db];
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const __half2 e2 = ptx_hex2_2(ptx_hsub2(z2[p], cur_mx));
                hsm[db] = ptx_hadd2(hsm[db], e2);
                hu0[db] = ptx_hfma2(e2, s_Sx[db][p0 + p], hu0[db]);
                hu1[db] = ptx_hfma2(e2, s_Sy[db][p0 + p], hu1[db]);
                hu2[db] = ptx_hfma2(e2, s_Sz[db][p0 + p], hu2[db]);
            }
        }
    }

    const float* vm = Vmat + h * 9;
    const float ca = com_a[h], ga = gam_a[h];
    const int p_self = i >> 1;
    const bool is_hi = (i & 1) != 0;
    #pragma unroll
    for (int db = 0; db < kAttnBpg; ++db) {
        if (db >= n_act) break;
        const int bh = (b0 + db) * kH + h;
        const float x0 = is_hi ? __high2float(s_Sx[db][p_self]) : __low2float(s_Sx[db][p_self]);
        const float x1 = is_hi ? __high2float(s_Sy[db][p_self]) : __low2float(s_Sy[db][p_self]);
        const float x2 = is_hi ? __high2float(s_Sz[db][p_self]) : __low2float(s_Sz[db][p_self]);
        const float2 fsm = __half22float2(hsm[db]);
        const float2 fu0 = __half22float2(hu0[db]), fu1 = __half22float2(hu1[db]), fu2 = __half22float2(hu2[db]);
        const float inv = ptx_rcp(fsm.x + fsm.y);
        const float ux = (fu0.x + fu0.y) * inv, uy = (fu1.x + fu1.y) * inv, uz = (fu2.x + fu2.y) * inv;
        const float bx = vm[0]*ux + vm[1]*uy + vm[2]*uz;
        const float by = vm[3]*ux + vm[4]*uy + vm[5]*uz;
        const float bz = vm[6]*ux + vm[7]*uy + vm[8]*uz;
        float o0, o1, o2;
        d_s2_llg_ptx(x0, x1, x2, bx, by, bz, ca, ga, o0, o1, o2);
        S_mid_out[size_t(bh) * 64 + i] = ptx_pack_spin(o0, o1, o2);
    }
}
#endif

// =============================================================================
// Kernel 3: Precompute ax_s0 = S0 @ P_in_s0^T via Coalesced Head-Major Load + PTX Tensor Cores!
// Launch <<<B_max, 128>>> (Zero bank conflicts via kSMemStride=82!)
// =============================================================================
__global__ void k_mars_axs0_ptx(
    const uint2* S0, const int* d_batch_n,
    const __half* pin_s0_h, float* ax_s0_out) {
    const int b = blockIdx.x;
    if (b >= *d_batch_n) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tg = lane & 3;

    alignas(16) __shared__ __half s_W[kRax * kDPad];
    alignas(16) __shared__ __half s_S[64 * kSMemStride];
    const uint4* w4 = reinterpret_cast<const uint4*>(pin_s0_h);
    uint4* sw4 = reinterpret_cast<uint4*>(s_W);
    for (int idx = tid; idx < (kRax * kDPad) / 8; idx += 128) sw4[idx] = w4[idx];
    d_load_hm_to_smem_128(S0 + size_t(b) * kH * 64, s_S, tid);
    __syncthreads();

    const int sq0 = wid * 16;
    constexpr int kRaxN = kRax / 8;
    float c[kRaxN][4]{};
    #pragma unroll
    for (int k0 = 0; k0 < 80; k0 += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_S[(sq0 + gid)     * kSMemStride + k0 + tg * 2]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_S[(sq0 + gid + 8) * kSMemStride + k0 + tg * 2]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_S[(sq0 + gid)     * kSMemStride + k0 + tg * 2 + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_S[(sq0 + gid + 8) * kSMemStride + k0 + tg * 2 + 8]);

        #pragma unroll
        for (int nb = 0; nb < kRaxN; ++nb) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_W[(nb * 8 + gid) * 80 + k0 + tg * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_W[(nb * 8 + gid) * 80 + k0 + tg * 2 + 8]);
            ptx_mma_m16n8k16(c[nb][0], c[nb][1], c[nb][2], c[nb][3], a0, a1, a2, a3, b0, b1, c[nb][0], c[nb][1], c[nb][2], c[nb][3]);
        }
    }
    float* dst = ax_s0_out + size_t(b) * 64 * kRax;
    #pragma unroll
    for (int nb = 0; nb < kRaxN; ++nb) {
        dst[(sq0 + gid)     * kRax + nb * 8 + tg * 2 + 0] = c[nb][0];
        dst[(sq0 + gid)     * kRax + nb * 8 + tg * 2 + 1] = c[nb][1];
        dst[(sq0 + gid + 8) * kRax + nb * 8 + tg * 2 + 0] = c[nb][2];
        dst[(sq0 + gid + 8) * kRax + nb * 8 + tg * 2 + 1] = c[nb][3];
    }
}

// Fused Dual-Stage Persistent-Weight AxS0 (kBpb=1 or 2 boards/block!): computes BOTH Stage 0 & Stage 1 S0 @ P_in_s0^T!
template <int kBpb>
__global__ void k_mars_axs0_both_ptx(
    const uint2* S0, const int* d_batch_n,
    const __half* pin_s0_0, const __half* pin_s0_1,
    float* ax_s0_0, float* ax_s0_1) {
    const int bn = *d_batch_n;
    const int b0 = blockIdx.x * kBpb;
    if (b0 >= bn) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tg = lane & 3;

    alignas(16) __shared__ __half s_W0[kRax * kDPad];
    alignas(16) __shared__ __half s_W1[kRax * kDPad];
    alignas(16) __shared__ __half s_S[64 * kSMemStride];
    const uint4* w04 = reinterpret_cast<const uint4*>(pin_s0_0);
    const uint4* w14 = reinterpret_cast<const uint4*>(pin_s0_1);
    uint4* sw04 = reinterpret_cast<uint4*>(s_W0);
    uint4* sw14 = reinterpret_cast<uint4*>(s_W1);
    for (int idx = tid; idx < (kRax * kDPad) / 8; idx += 128) {
        sw04[idx] = w04[idx];
        sw14[idx] = w14[idx];
    }

    const int sq0 = wid * 16;
    constexpr int kRaxN = kRax / 8;
    #pragma unroll 1
    for (int db = 0; db < kBpb; ++db) {
        const int b = b0 + db;
        if (b >= bn) break;
        if (db > 0) __syncthreads();
        d_load_hm_to_smem_128(S0 + size_t(b) * kH * 64, s_S, tid);
        __syncthreads();

        float c0[kRaxN][4]{}, c1[kRaxN][4]{};
        #pragma unroll
        for (int k0 = 0; k0 < 80; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_S[(sq0 + gid)     * kSMemStride + k0 + tg * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_S[(sq0 + gid + 8) * kSMemStride + k0 + tg * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_S[(sq0 + gid)     * kSMemStride + k0 + tg * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_S[(sq0 + gid + 8) * kSMemStride + k0 + tg * 2 + 8]);
            #pragma unroll
            for (int nb = 0; nb < kRaxN; ++nb) {
                const uint32_t b0h = *reinterpret_cast<const uint32_t*>(&s_W0[(nb * 8 + gid) * 80 + k0 + tg * 2]);
                const uint32_t b1h = *reinterpret_cast<const uint32_t*>(&s_W0[(nb * 8 + gid) * 80 + k0 + tg * 2 + 8]);
                ptx_mma_m16n8k16(c0[nb][0], c0[nb][1], c0[nb][2], c0[nb][3], a0, a1, a2, a3, b0h, b1h, c0[nb][0], c0[nb][1], c0[nb][2], c0[nb][3]);
                const uint32_t d0h = *reinterpret_cast<const uint32_t*>(&s_W1[(nb * 8 + gid) * 80 + k0 + tg * 2]);
                const uint32_t d1h = *reinterpret_cast<const uint32_t*>(&s_W1[(nb * 8 + gid) * 80 + k0 + tg * 2 + 8]);
                ptx_mma_m16n8k16(c1[nb][0], c1[nb][1], c1[nb][2], c1[nb][3], a0, a1, a2, a3, d0h, d1h, c1[nb][0], c1[nb][1], c1[nb][2], c1[nb][3]);
            }
        }
        float* dst0 = ax_s0_0 + size_t(b) * 64 * kRax;
        float* dst1 = ax_s0_1 + size_t(b) * 64 * kRax;
        #pragma unroll
        for (int nb = 0; nb < kRaxN; ++nb) {
            dst0[(sq0 + gid)     * kRax + nb * 8 + tg * 2 + 0] = c0[nb][0];
            dst0[(sq0 + gid)     * kRax + nb * 8 + tg * 2 + 1] = c0[nb][1];
            dst0[(sq0 + gid + 8) * kRax + nb * 8 + tg * 2 + 0] = c0[nb][2];
            dst0[(sq0 + gid + 8) * kRax + nb * 8 + tg * 2 + 1] = c0[nb][3];
            dst1[(sq0 + gid)     * kRax + nb * 8 + tg * 2 + 0] = c1[nb][0];
            dst1[(sq0 + gid)     * kRax + nb * 8 + tg * 2 + 1] = c1[nb][1];
            dst1[(sq0 + gid + 8) * kRax + nb * 8 + tg * 2 + 0] = c1[nb][2];
            dst1[(sq0 + gid + 8) * kRax + nb * 8 + tg * 2 + 1] = c1[nb][3];
        }
    }
}

// =============================================================================
// Kernel 4: Persistent-Weight (kBpb=1 or 2 boards/block!) Register-to-Register PTX Reaction MLP + Mix-LLG!
// Templated on <kDhidT, kDhidPadT, kBpb>: loads stage weights into SMEM ONCE per kBpb boards!
// =============================================================================
template <int kDhidT, int kDhidPadT, int kBpb = 1>
__global__ void k_mars_react_llg_ptx(
    const uint2* S_mid, const float* ax_s0, const int* d_batch_n,
    const __half* pin_mid_h, const __half* wup_h, const float* b_up,
    const __half* wdn_h, const float* b_dn, const __half* qout_h, const float* b_out,
    const float* com_m, const float* gam_m,
    uint2* S_out) {
    const int bn = *d_batch_n;
    const int b0 = blockIdx.x * kBpb;
    if (b0 >= bn) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tg = lane & 3;
    constexpr int kRaxN  = kRax / 8;       // 2
    constexpr int kRaxK  = kRax / 16;      // 1
    constexpr int kDhidK = kDhidPadT / 16; // 3 (H2/H4: d_hid=48) or 4 (H1/H3: d_hid=56)

    alignas(16) __shared__ __half s_pin[kRax * 80];
    alignas(16) __shared__ __half s_wup[kDhidT * kRax];
    alignas(16) __shared__ __half s_wdn[kRax * kDhidPadT];
    alignas(16) __shared__ __half s_qout[kD * kRax];
    __shared__ float  s_bup[kDhidT], s_bdn[kRax], s_bout[kD], s_cm[kH], s_gm[kH];
    alignas(16) __shared__ __half s_Sm[64 * kSMemStride];
    __shared__ float  s_bm[4][16][25];

    // Load stage weights into SMEM ONCE and reuse across all kBpb boards!
    for (int idx = tid; idx < (kRax * 80) / 8;        idx += 128) reinterpret_cast<uint4*>(s_pin)[idx]  = reinterpret_cast<const uint4*>(pin_mid_h)[idx];
    for (int idx = tid; idx < (kDhidT * kRax) / 8;    idx += 128) reinterpret_cast<uint4*>(s_wup)[idx]  = reinterpret_cast<const uint4*>(wup_h)[idx];
    for (int idx = tid; idx < (kRax * kDhidPadT) / 8; idx += 128) reinterpret_cast<uint4*>(s_wdn)[idx]  = reinterpret_cast<const uint4*>(wdn_h)[idx];
    for (int idx = tid; idx < (kD * kRax) / 8;        idx += 128) reinterpret_cast<uint4*>(s_qout)[idx] = reinterpret_cast<const uint4*>(qout_h)[idx];
    if (tid < kDhidT) s_bup[tid]  = b_up[tid];
    if (tid < kRax)   s_bdn[tid]  = b_dn[tid];
    if (tid < kD)     s_bout[tid] = b_out[tid];
    if (tid < kH)     { s_cm[tid] = com_m[tid]; s_gm[tid] = gam_m[tid]; }

    const int sq0 = wid * 16;
    #pragma unroll 1
    for (int db = 0; db < kBpb; ++db) {
        const int b = b0 + db;
        if (b >= bn) break;
        if (db > 0) __syncthreads();
        d_load_hm_to_smem_128(S_mid + size_t(b) * kH * 64, s_Sm, tid);
        __syncthreads();

        const float* ax0_p = ax_s0 + size_t(b) * 64 * kRax;

#if MARS_REACT_F16
        // 330-TFLOPS FP16-Acc Ada Tensor-Core Reaction MLP (ZERO intermediate float<->half2 packs!)
        uint32_t ax_h[kRaxN][2];
        #pragma unroll
        for (int nb = 0; nb < kRaxN; ++nb) {
            ax_h[nb][0] = ptx_pack_f16x2(ax0_p[(sq0 + gid)     * kRax + nb * 8 + tg * 2 + 0],
                                         ax0_p[(sq0 + gid)     * kRax + nb * 8 + tg * 2 + 1]);
            ax_h[nb][1] = ptx_pack_f16x2(ax0_p[(sq0 + gid + 8) * kRax + nb * 8 + tg * 2 + 0],
                                         ax0_p[(sq0 + gid + 8) * kRax + nb * 8 + tg * 2 + 1]);
        }
        #pragma unroll
        for (int k0 = 0; k0 < 80; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Sm[(sq0 + gid)     * kSMemStride + k0 + tg * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Sm[(sq0 + gid + 8) * kSMemStride + k0 + tg * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Sm[(sq0 + gid)     * kSMemStride + k0 + tg * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Sm[(sq0 + gid + 8) * kSMemStride + k0 + tg * 2 + 8]);
            #pragma unroll
            for (int nb = 0; nb < kRaxN; ++nb) {
                const uint32_t b0h = *reinterpret_cast<const uint32_t*>(&s_pin[(nb * 8 + gid) * 80 + k0 + tg * 2]);
                const uint32_t b1h = *reinterpret_cast<const uint32_t*>(&s_pin[(nb * 8 + gid) * 80 + k0 + tg * 2 + 8]);
                ptx_mma_m16n8k16_f16(ax_h[nb][0], ax_h[nb][1], a0, a1, a2, a3, b0h, b1h, ax_h[nb][0], ax_h[nb][1]);
            }
        }
        uint32_t dn_h[kRaxN][2];
        #pragma unroll
        for (int nb = 0; nb < kRaxN; ++nb) {
            const __half2 bv = __floats2half2_rn(s_bdn[nb * 8 + tg * 2 + 0], s_bdn[nb * 8 + tg * 2 + 1]);
            const __half2 d0 = ptx_hadd2(*reinterpret_cast<const __half2*>(&ax_h[nb][0]), bv);
            const __half2 d1 = ptx_hadd2(*reinterpret_cast<const __half2*>(&ax_h[nb][1]), bv);
            dn_h[nb][0] = *reinterpret_cast<const uint32_t*>(&d0);
            dn_h[nb][1] = *reinterpret_cast<const uint32_t*>(&d1);
        }
        #pragma unroll
        for (int kc = 0; kc < kDhidK; ++kc) {
            const int n_lo = kc * 16;
            const int n_hi = kc * 16 + 8;
            uint32_t h00 = ptx_pack_f16x2(s_bup[n_lo + tg * 2 + 0], s_bup[n_lo + tg * 2 + 1]);
            uint32_t h01 = h00;
            {
                const uint32_t bu0 = *reinterpret_cast<const uint32_t*>(&s_wup[(n_lo + gid) * kRax + tg * 2]);
                const uint32_t bu1 = *reinterpret_cast<const uint32_t*>(&s_wup[(n_lo + gid) * kRax + tg * 2 + 8]);
                ptx_mma_m16n8k16_f16(h00, h01, ax_h[0][0], ax_h[0][1], ax_h[1][0], ax_h[1][1], bu0, bu1, h00, h01);
            }
            const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&h00));
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
            const uint32_t ha0 = ptx_pack_f16x2(ptx_silu(f00.x), ptx_silu(f00.y));
            const uint32_t ha1 = ptx_pack_f16x2(ptx_silu(f01.x), ptx_silu(f01.y));
            uint32_t ha2 = 0u, ha3 = 0u;
            if (n_hi < kDhidT) {
                uint32_t h10 = ptx_pack_f16x2(s_bup[n_hi + tg * 2 + 0], s_bup[n_hi + tg * 2 + 1]);
                uint32_t h11 = h10;
                const uint32_t bu2 = *reinterpret_cast<const uint32_t*>(&s_wup[(n_hi + gid) * kRax + tg * 2]);
                const uint32_t bu3 = *reinterpret_cast<const uint32_t*>(&s_wup[(n_hi + gid) * kRax + tg * 2 + 8]);
                ptx_mma_m16n8k16_f16(h10, h11, ax_h[0][0], ax_h[0][1], ax_h[1][0], ax_h[1][1], bu2, bu3, h10, h11);
                const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&h10));
                const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&h11));
                ha2 = ptx_pack_f16x2(ptx_silu(f10.x), ptx_silu(f10.y));
                ha3 = ptx_pack_f16x2(ptx_silu(f11.x), ptx_silu(f11.y));
            }
            #pragma unroll
            for (int nb = 0; nb < kRaxN; ++nb) {
                const uint32_t bd0 = *reinterpret_cast<const uint32_t*>(&s_wdn[(nb * 8 + gid) * kDhidPadT + n_lo + tg * 2]);
                const uint32_t bd1 = *reinterpret_cast<const uint32_t*>(&s_wdn[(nb * 8 + gid) * kDhidPadT + n_lo + tg * 2 + 8]);
                ptx_mma_m16n8k16_f16(dn_h[nb][0], dn_h[nb][1], ha0, ha1, ha2, ha3, bd0, bd1, dn_h[nb][0], dn_h[nb][1]);
            }
        }
        uint2* so_hm = S_out + size_t(b) * kH * 64;
        #pragma unroll
        for (int grp = 0; grp < 3; ++grp) {
            const int d_base = grp * 24;
            #pragma unroll
            for (int nt = 0; nt < 3; ++nt) {
                const int d0 = d_base + nt * 8;
                uint32_t bm0 = ptx_pack_f16x2(s_bout[d0 + tg * 2 + 0], s_bout[d0 + tg * 2 + 1]);
                uint32_t bm1 = bm0;
                const uint32_t bq0 = *reinterpret_cast<const uint32_t*>(&s_qout[(d0 + gid) * kRax + tg * 2]);
                const uint32_t bq1 = *reinterpret_cast<const uint32_t*>(&s_qout[(d0 + gid) * kRax + tg * 2 + 8]);
                ptx_mma_m16n8k16_f16(bm0, bm1, dn_h[0][0], dn_h[0][1], dn_h[1][0], dn_h[1][1], bq0, bq1, bm0, bm1);
                const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&bm0));
                const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&bm1));
                s_bm[wid][gid][nt * 8 + tg * 2 + 0]     = fb0.x;
                s_bm[wid][gid][nt * 8 + tg * 2 + 1]     = fb0.y;
                s_bm[wid][gid + 8][nt * 8 + tg * 2 + 0] = fb1.x;
                s_bm[wid][gid + 8][nt * 8 + tg * 2 + 1] = fb1.y;
            }
            __syncwarp();
            const int sq_l = lane & 15;
            const int sq   = sq0 + sq_l;
            const int h_sub0 = (lane >> 4) * 4;
            const int h_base = grp * 8 + h_sub0;
            const __half* sm_p = s_Sm + sq * kSMemStride;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int h  = h_base + k;
                const int hd = h * 3;
                const int ld = (h_sub0 + k) * 3;
                float o0, o1, o2;
                d_s2_llg_ptx(__half2float(sm_p[hd]), __half2float(sm_p[hd + 1]), __half2float(sm_p[hd + 2]),
                             s_bm[wid][sq_l][ld], s_bm[wid][sq_l][ld + 1], s_bm[wid][sq_l][ld + 2],
                             s_cm[h], s_gm[h], o0, o1, o2);
                so_hm[h * 64 + sq] = ptx_pack_spin(o0, o1, o2);
            }
            __syncwarp();
        }
#else
        float ax[kRaxN][4];
        #pragma unroll
        for (int nb = 0; nb < kRaxN; ++nb) {
            ax[nb][0] = ax0_p[(sq0 + gid)     * kRax + nb * 8 + tg * 2 + 0];
            ax[nb][1] = ax0_p[(sq0 + gid)     * kRax + nb * 8 + tg * 2 + 1];
            ax[nb][2] = ax0_p[(sq0 + gid + 8) * kRax + nb * 8 + tg * 2 + 0];
            ax[nb][3] = ax0_p[(sq0 + gid + 8) * kRax + nb * 8 + tg * 2 + 1];
        }

        #pragma unroll
        for (int k0 = 0; k0 < 80; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Sm[(sq0 + gid)     * kSMemStride + k0 + tg * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Sm[(sq0 + gid + 8) * kSMemStride + k0 + tg * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Sm[(sq0 + gid)     * kSMemStride + k0 + tg * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Sm[(sq0 + gid + 8) * kSMemStride + k0 + tg * 2 + 8]);

            #pragma unroll
            for (int nb = 0; nb < kRaxN; ++nb) {
                const uint32_t b0h = *reinterpret_cast<const uint32_t*>(&s_pin[(nb * 8 + gid) * 80 + k0 + tg * 2]);
                const uint32_t b1h = *reinterpret_cast<const uint32_t*>(&s_pin[(nb * 8 + gid) * 80 + k0 + tg * 2 + 8]);
                ptx_mma_m16n8k16(ax[nb][0], ax[nb][1], ax[nb][2], ax[nb][3], a0, a1, a2, a3, b0h, b1h, ax[nb][0], ax[nb][1], ax[nb][2], ax[nb][3]);
            }
        }

        uint32_t ax_a[kRaxK][4];
        #pragma unroll
        for (int rk = 0; rk < kRaxK; ++rk) {
            ax_a[rk][0] = ptx_pack_f16x2(ax[2 * rk][0],     ax[2 * rk][1]);
            ax_a[rk][1] = ptx_pack_f16x2(ax[2 * rk][2],     ax[2 * rk][3]);
            ax_a[rk][2] = ptx_pack_f16x2(ax[2 * rk + 1][0], ax[2 * rk + 1][1]);
            ax_a[rk][3] = ptx_pack_f16x2(ax[2 * rk + 1][2], ax[2 * rk + 1][3]);
        }

        float dn[kRaxN][4];
        #pragma unroll
        for (int nb = 0; nb < kRaxN; ++nb) {
            const float bv0 = s_bdn[nb * 8 + tg * 2 + 0];
            const float bv1 = s_bdn[nb * 8 + tg * 2 + 1];
            dn[nb][0] = ax[nb][0] + bv0; dn[nb][1] = ax[nb][1] + bv1;
            dn[nb][2] = ax[nb][2] + bv0; dn[nb][3] = ax[nb][3] + bv1;
        }

        #pragma unroll
        for (int kc = 0; kc < kDhidK; ++kc) {
            const int n_lo = kc * 16;
            const int n_hi = kc * 16 + 8;
            float h00 = s_bup[n_lo + tg * 2 + 0], h01 = s_bup[n_lo + tg * 2 + 1];
            float h02 = h00, h03 = h01;
            #pragma unroll
            for (int rk = 0; rk < kRaxK; ++rk) {
                const uint32_t bu0 = *reinterpret_cast<const uint32_t*>(&s_wup[(n_lo + gid) * kRax + rk * 16 + tg * 2]);
                const uint32_t bu1 = *reinterpret_cast<const uint32_t*>(&s_wup[(n_lo + gid) * kRax + rk * 16 + tg * 2 + 8]);
                ptx_mma_m16n8k16(h00, h01, h02, h03, ax_a[rk][0], ax_a[rk][1], ax_a[rk][2], ax_a[rk][3], bu0, bu1, h00, h01, h02, h03);
            }
            const uint32_t ha0 = ptx_pack_f16x2(ptx_silu(h00), ptx_silu(h01));
            const uint32_t ha1 = ptx_pack_f16x2(ptx_silu(h02), ptx_silu(h03));

            uint32_t ha2 = 0u, ha3 = 0u;
            if (n_hi < kDhidT) {
                float h10 = s_bup[n_hi + tg * 2 + 0], h11 = s_bup[n_hi + tg * 2 + 1];
                float h12 = h10, h13 = h11;
                #pragma unroll
                for (int rk = 0; rk < kRaxK; ++rk) {
                    const uint32_t bu2 = *reinterpret_cast<const uint32_t*>(&s_wup[(n_hi + gid) * kRax + rk * 16 + tg * 2]);
                    const uint32_t bu3 = *reinterpret_cast<const uint32_t*>(&s_wup[(n_hi + gid) * kRax + rk * 16 + tg * 2 + 8]);
                    ptx_mma_m16n8k16(h10, h11, h12, h13, ax_a[rk][0], ax_a[rk][1], ax_a[rk][2], ax_a[rk][3], bu2, bu3, h10, h11, h12, h13);
                }
                ha2 = ptx_pack_f16x2(ptx_silu(h10), ptx_silu(h11));
                ha3 = ptx_pack_f16x2(ptx_silu(h12), ptx_silu(h13));
            }
            #pragma unroll
            for (int nb = 0; nb < kRaxN; ++nb) {
                const uint32_t bd0 = *reinterpret_cast<const uint32_t*>(&s_wdn[(nb * 8 + gid) * kDhidPadT + n_lo + tg * 2]);
                const uint32_t bd1 = *reinterpret_cast<const uint32_t*>(&s_wdn[(nb * 8 + gid) * kDhidPadT + n_lo + tg * 2 + 8]);
                ptx_mma_m16n8k16(dn[nb][0], dn[nb][1], dn[nb][2], dn[nb][3], ha0, ha1, ha2, ha3, bd0, bd1, dn[nb][0], dn[nb][1], dn[nb][2], dn[nb][3]);
            }
        }

        uint32_t dn_a[kRaxK][4];
        #pragma unroll
        for (int rk = 0; rk < kRaxK; ++rk) {
            dn_a[rk][0] = ptx_pack_f16x2(dn[2 * rk][0],     dn[2 * rk][1]);
            dn_a[rk][1] = ptx_pack_f16x2(dn[2 * rk][2],     dn[2 * rk][3]);
            dn_a[rk][2] = ptx_pack_f16x2(dn[2 * rk + 1][0], dn[2 * rk + 1][1]);
            dn_a[rk][3] = ptx_pack_f16x2(dn[2 * rk + 1][2], dn[2 * rk + 1][3]);
        }

        uint2* so_hm = S_out + size_t(b) * kH * 64;
        #pragma unroll
        for (int grp = 0; grp < 3; ++grp) {
            const int d_base = grp * 24;
            #pragma unroll
            for (int nt = 0; nt < 3; ++nt) {
                const int d0 = d_base + nt * 8;
                float bm0 = s_bout[d0 + tg * 2 + 0], bm1 = s_bout[d0 + tg * 2 + 1];
                float bm2 = bm0, bm3 = bm1;
                #pragma unroll
                for (int rk = 0; rk < kRaxK; ++rk) {
                    const uint32_t bq0 = *reinterpret_cast<const uint32_t*>(&s_qout[(d0 + gid) * kRax + rk * 16 + tg * 2]);
                    const uint32_t bq1 = *reinterpret_cast<const uint32_t*>(&s_qout[(d0 + gid) * kRax + rk * 16 + tg * 2 + 8]);
                    ptx_mma_m16n8k16(bm0, bm1, bm2, bm3, dn_a[rk][0], dn_a[rk][1], dn_a[rk][2], dn_a[rk][3], bq0, bq1, bm0, bm1, bm2, bm3);
                }
                s_bm[wid][gid][nt * 8 + tg * 2 + 0]     = bm0;
                s_bm[wid][gid][nt * 8 + tg * 2 + 1]     = bm1;
                s_bm[wid][gid + 8][nt * 8 + tg * 2 + 0] = bm2;
                s_bm[wid][gid + 8][nt * 8 + tg * 2 + 1] = bm3;
            }
            __syncwarp();
            const int sq_l = lane & 15;
            const int sq   = sq0 + sq_l;
            const int h_sub0 = (lane >> 4) * 4;
            const int h_base = grp * 8 + h_sub0;
            const __half* sm_p = s_Sm + sq * kSMemStride;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int h  = h_base + k;
                const int hd = h * 3;
                const int ld = (h_sub0 + k) * 3;
                float o0, o1, o2;
                d_s2_llg_ptx(__half2float(sm_p[hd]), __half2float(sm_p[hd + 1]), __half2float(sm_p[hd + 2]),
                             s_bm[wid][sq_l][ld], s_bm[wid][sq_l][ld + 1], s_bm[wid][sq_l][ld + 2],
                             s_cm[h], s_gm[h], o0, o1, o2);
                so_hm[h * 64 + sq] = ptx_pack_spin(o0, o1, o2);
            }
            __syncwarp();
        }
#endif
    }
}

// =============================================================================
// Kernel 5: Persistent-Rmat (kVcBpg boards/block) Coalesced 2-Level Kadanoff V-Cycle
// Launch <<<((B_max + kVcBpg - 1) / kVcBpg) * kH, 64>>> (4x fewer Rmat loads!)
// =============================================================================
__global__ void k_mars_vcycle_fused_ptx(
    const uint2* S_in, const uint64_t* leg_my_bb, const int* d_batch_n,
    const float* Rmat_vc, const float* Rmat, const float* w_vc,
    const float* com_vc, const float* gam_vc,
    uint2* S_out) {
    const int grp = blockIdx.x / kH, h = blockIdx.x % kH, i = threadIdx.x;
    const int bn = *d_batch_n;
    const int b0 = grp * kVcBpg;
    if (b0 >= bn) return;
    const int wid = i >> 5, lane = i & 31;

    __shared__ float s_S[64][4], s_M[kVcNodes][3], s_w[kVcChans], s_rm[kNumSlots][9], s_red[2][6];
    if (i < kVcChans) s_w[i] = w_vc[h * kVcChans + i];
    for (int idx = i; idx < kNumSlots * 9; idx += 64) {
        const int sl = idx / 9, k = idx % 9;
        s_rm[sl][k] = (sl < kVcCorSlots) ? Rmat_vc[(sl * kH + h) * 9 + k] : Rmat[(sl * kH + h) * 9 + k];
    }
    const float cvc = com_vc[h], gvc = gam_vc[h];
    __syncthreads();

    #pragma unroll 1
    for (int db = 0; db < kVcBpg; ++db) {
        const int b = b0 + db;
        if (b >= bn) break;
        if (db > 0) __syncthreads();
        const int bh = b * kH + h;

        float x0, x1, x2;
        ptx_unpack_spin(S_in[size_t(bh) * 64 + i], x0, x1, x2);
        s_S[i][0] = x0; s_S[i][1] = x1; s_S[i][2] = x2;

        // Parallel warp reduction for M[15] (leg_my) and M[16] (global) in 10 cycles! (STACK-2 drops M_opp_leg!)
        const uint64_t lm = leg_my_bb[b];
        const float fm = ((lm >> i) & 1ULL) ? 1.0f : 0.0f;
        float gx0 = x0, gx1 = x1, gx2 = x2;
        float mx0 = fm * x0, mx1 = fm * x1, mx2 = fm * x2;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gx0 += __shfl_xor_sync(0xffffffffu, gx0, off); gx1 += __shfl_xor_sync(0xffffffffu, gx1, off); gx2 += __shfl_xor_sync(0xffffffffu, gx2, off);
            mx0 += __shfl_xor_sync(0xffffffffu, mx0, off); mx1 += __shfl_xor_sync(0xffffffffu, mx1, off); mx2 += __shfl_xor_sync(0xffffffffu, mx2, off);
        }
        if (lane == 0) {
            s_red[wid][0] = mx0; s_red[wid][1] = mx1; s_red[wid][2] = mx2;
            s_red[wid][3] = gx0; s_red[wid][4] = gx1; s_red[wid][5] = gx2;
        }
        __syncthreads();

        if (i < kNumRegs) {
            const int len = d_reg_len[i];
            const float inv = 1.0f / float(len);
            float a0 = 0, a1 = 0, a2 = 0;
            for (int k = 0; k < len; ++k) {
                const int sq = d_reg_sq[i][k], sl = d_reg_slot[i][k];
                const float* m = s_rm[sl];
                const float sx0 = s_S[sq][0], sx1 = s_S[sq][1], sx2 = s_S[sq][2];
                a0 += m[0]*sx0 + m[1]*sx1 + m[2]*sx2;
                a1 += m[3]*sx0 + m[4]*sx1 + m[5]*sx2;
                a2 += m[6]*sx0 + m[7]*sx1 + m[8]*sx2;
            }
            s_M[i][0] = a0 * inv; s_M[i][1] = a1 * inv; s_M[i][2] = a2 * inv;
        } else if (i == 15) {
            const int n = __popcll(lm);
            const float inv = (n > 0) ? ptx_rcp(float(n)) : 0.0f;
            s_M[15][0] = (s_red[0][0] + s_red[1][0]) * inv;
            s_M[15][1] = (s_red[0][1] + s_red[1][1]) * inv;
            s_M[15][2] = (s_red[0][2] + s_red[1][2]) * inv;
        } else if (i == 16) {
            s_M[16][0] = (s_red[0][3] + s_red[1][3]) * (1.0f / 64.0f);
            s_M[16][1] = (s_red[0][4] + s_red[1][4]) * (1.0f / 64.0f);
            s_M[16][2] = (s_red[0][5] + s_red[1][5]) * (1.0f / 64.0f);
        }
        __syncthreads();

        float b0_f = 0, b1_f = 0, b2_f = 0;
        #pragma unroll
        for (int c = 0; c < kVcChans; ++c) {
            const float wc = s_w[c];
            const int n0 = d_vc_idx[i][c][0], n1 = d_vc_idx[i][c][1];
            const float w0 = d_vc_wt[i][c][0], w1 = d_vc_wt[i][c][1];
            b0_f += wc * (w0 * s_M[n0][0] + w1 * s_M[n1][0]);
            b1_f += wc * (w0 * s_M[n0][1] + w1 * s_M[n1][1]);
            b2_f += wc * (w0 * s_M[n0][2] + w1 * s_M[n1][2]);
        }
        float o0, o1, o2;
        d_s2_llg_ptx(x0, x1, x2, b0_f, b1_f, b2_f, cvc, gvc, o0, o1, o2);
        S_out[size_t(bh) * 64 + i] = ptx_pack_spin(o0, o1, o2);
    }
}

// =============================================================================
// Kernel 6: Mars v4 Unified Fused Kadanoff + M_raw/M_fin Policy + Macro PDE + Open Value!
// Templated <kPolHidT, kValModeT, kPolCtxModeT, kRvT, kRmT> -> 4 dedicated zero-branch sm_89 kernels:
//   Spec 1 (H1_PureLin):   <16, 0, 0, 4, 4> (41.1 KB SMEM, ZERO M_fin@B_pol matmul!)
//   Spec 2 (H2_FiLMRes):   <16, 1, 1, 6, 6> (43.0 KB SMEM, FiLM-SiLU res + g_reg + u_val!)
//   Spec 3 (H3_DualStd):   <20, 2, 2, 6, 6> (44.3 KB SMEM, mean+std 648d + g_dual!)
//   Spec 4 (H4_Synthesis): <16, 3, 3, 4, 2> (43.0 KB SMEM, 664d mean+std+mnorm + decoup V_val/V_mar + float4 vec!)
// Launch <<<B_max, 128>>>
// =============================================================================
template <int kPolHidT, int kValModeT, int kPolCtxModeT, int kRvT, int kRmT>
__global__ void k_mars_v4_macro_readout_fused_ptx(
    const uint2* S, const float* ded_feat, const float* phase_phi, const int* d_batch_n,
    const float* Rmat, int Km,
    const float* m_type, const float* m_mqk_l2, const float* m_vmat, const float* m_em_l2,
    const float* m_com_a, const float* m_gam_a, const float* m_com_m, const float* m_gam_m,
    const __half* m_pin_mid_h, const __half* m_pin_s0_h, const float* m_pphi,
    const __half* m_wup_h, const float* m_bup, const __half* m_wdn_h, const float* m_bdn,
    const __half* m_qout_h, const float* m_bout,
    const float* V_thin, const float* V_mar, const float* W_vp, const float* W_vphi, const float* b_v2,
    const float* W_mp, const float* W_mphi, const float* b_m2,
    const float* W_vfg, const float* W_vfb, const float* W_v2r, const float* W_m2r,
    float mar_blend, float mar_scale,
    const __half* W_self_h, const __half* B_pol_h,
    const float* Cp_qin, const float* Cp_qout, const float* Cp_e, const float* Cp_dc,
    const float* alpha_reg, const float* W_pmfin,
    const float* W_pskip, const float* b_p1, const float* W_pfg,
    const float* W_p2, const float* b_p2, const float* w_pass, const float* b_pass,
    const float* w_leg, const float* c_leg, float alpha_leg,
    float* logits_out, float* val_out) {
    const int b = blockIdx.x, tid = threadIdx.x;
    if (b >= *d_batch_n) return;
    const int wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tg = lane & 3;
    constexpr bool kHasStd    = (kValModeT == 2 || kValModeT == 3);
    constexpr bool kHasMnorm  = (kValModeT != 2);
    constexpr bool kHasVmar   = (kValModeT == 0 || kValModeT == 3);
    constexpr bool kHasVfilm  = (kValModeT == 1 || kValModeT == 3);
    constexpr bool kHasMfilm  = (kValModeT == 1);
    constexpr bool kHasUval   = (kPolCtxModeT == 1 || kPolCtxModeT == 3);
    constexpr int  kMnormOff  = kHasStd ? (9 * kD) : (6 * kD);
    constexpr int  kValFeatT  = kMnormOff + (kHasMnorm ? kMnormDim : 0);
    constexpr int  kPolHidPadT = (kPolHidT <= 16) ? 16 : 24;
    constexpr int  kPolNTiles  = kPolHidPadT / 8;

    alignas(16) __shared__ __half s_S[64 * kSMemStride];        // 10.50 KB
    union alignas(16) WeightStage {
        __half wself[kPolHidPadT * kDPad];                      // 2.56 / 3.84 KB (Step 0)
        __half bpol[kRpbPad * kDPad];                           // 5.12 KB (Step 1a-1b & Step 3a-3b)
        struct {
            __half pin[16 * kDPad];                             // 2.56 KB
            __half wup[kDhidMPad * 16];                         // 1.02 KB
            __half wdn[16 * kDhidMPad];                         // 1.02 KB
            __half qout[kD * 16];                               // 2.30 KB
        } mw;                                                   // 6.91 KB (Step 1c..Step 2)
    };
    __shared__ WeightStage s_u;
    alignas(16) __shared__ __half s_mreg_h[16 * kSMemStride];   //  2.62 KB
    alignas(16) __shared__ __half s_m_ax_h[16 * 18];            //  0.58 KB
    alignas(16) __shared__ __half s_m_hid_h[16 * 34];           //  1.09 KB
    alignas(16) __shared__ __half s_m_dn_h[16 * 18];            //  0.58 KB
    __shared__ float s_pself[64][kPolHidT];                     //  4.10 / 5.12 KB
    __shared__ float s_mreg[16][kD];                            //  4.61 KB (M_raw -> M_0 -> M_cur -> M_fin)
    union alignas(16) ScratchStage {
        struct {
            float mglb_tmp[4][kD];                              //  1.15 KB (Step 1a-1b)
            float mn_h[4][kH];                                  //  0.38 KB (Step 1b-1c)
        } pre;
        float mmid[kNumRegs][kD];                               //  4.32 KB (Step 2)
        float z[kValFeatT];                                     //  1.79 / 2.59 / 2.66 KB (Step 3, 16B aligned!)
    };
    __shared__ ScratchStage s_sc_u;
    __shared__ float s_mraw_b[16][kRpbPad];                     //  2.05 KB (M_raw @ B_pol^T)
    __shared__ float s_mfin_b[kPolCtxModeT == 0 ? 1 : 16][kRpbPad];
    __shared__ float s_m_ax0[16][16], s_m_ax[16][16], s_ax_phi[16];
    __shared__ float s_mglb[kD], s_wleg[kD], s_mnorm[kMnormDim];
    __shared__ float s_u_val[kRvT], s_u_mar[kHasVmar ? kRmT : 1];
    __shared__ float s_phi[kPhaseDim], s_sc[kPolHidT], s_pmfin[kPolHidT];
    __shared__ float s_pq[4][kPolHidT], s_pe[4][kPolHidT], s_pdc[3][kPolHidT];

    d_load_hm_to_smem_128(S + size_t(b) * kH * 64, s_S, tid);
    for (int idx = tid; idx < (kPolHidPadT * kDPad) / 8; idx += 128)
        reinterpret_cast<uint4*>(s_u.wself)[idx] = reinterpret_cast<const uint4*>(W_self_h)[idx];
    if (tid < kPhaseDim) s_phi[tid] = phase_phi[b * kPhaseDim + tid];
    if (tid < kD)        s_wleg[tid] = w_leg[tid];
    if (tid < 15) {
        uint32_t* zp = reinterpret_cast<uint32_t*>(s_mreg_h + tid * kSMemStride + kD);
        zp[0] = 0u; zp[1] = 0u; zp[2] = 0u; zp[3] = 0u;
    }
    if (tid < 40) reinterpret_cast<uint32_t*>(s_mreg_h + 15 * kSMemStride)[tid] = 0u;
    __syncthreads();

    // Step 0 (ALL 4 WARPS): s_pself[64][kPolHidT] = S[64, 72] @ W_self[kPolHidPadT, 72]^T!
    {
        const int sq0 = wid * 16;
        float c[kPolNTiles][4]{};
        #pragma unroll
        for (int k0 = 0; k0 < 80; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_S[(sq0 + gid)     * kSMemStride + k0 + tg * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_S[(sq0 + gid + 8) * kSMemStride + k0 + tg * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_S[(sq0 + gid)     * kSMemStride + k0 + tg * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_S[(sq0 + gid + 8) * kSMemStride + k0 + tg * 2 + 8]);
            #pragma unroll
            for (int nt = 0; nt < kPolNTiles; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_u.wself[(nt * 8 + gid) * 80 + k0 + tg * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_u.wself[(nt * 8 + gid) * 80 + k0 + tg * 2 + 8]);
                ptx_mma_m16n8k16(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b0, b1, c[nt][0], c[nt][1], c[nt][2], c[nt][3]);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < kPolNTiles; ++nt) {
            const int c0 = nt * 8 + tg * 2;
            if (c0 < kPolHidT) {
                s_pself[sq0 + gid][c0]     = c[nt][0];
                s_pself[sq0 + gid + 8][c0] = c[nt][2];
            }
            if (c0 + 1 < kPolHidT) {
                s_pself[sq0 + gid][c0 + 1]     = c[nt][1];
                s_pself[sq0 + gid + 8][c0 + 1] = c[nt][3];
            }
        }
    }
    __syncthreads();  // Done with s_u.wself -> stage s_u.bpol to project M_raw!

    // Step 1a: Stage B_pol + Kadanoff 64->15 into RAW M_raw (s_mreg + s_mreg_h) + M_glb + ax_phi!
    for (int idx = tid; idx < (kRpbPad * kDPad) / 8; idx += 128)
        reinterpret_cast<uint4*>(s_u.bpol)[idx] = reinterpret_cast<const uint4*>(B_pol_h)[idx];
    for (int idx = tid; idx < 456; idx += 128) {
        if (idx < 360) {
            const int reg = idx / kH, h = idx % kH;
            const int len = d_reg_len[reg];
            const float inv_l = 1.0f / float(len);
            float a0 = 0, a1 = 0, a2 = 0;
            for (int k = 0; k < len; ++k) {
                const int sq = d_reg_sq[reg][k], sl = d_reg_slot[reg][k];
                const float* m = Rmat + (sl * kH + h) * 9;
                const __half* sh = s_S + sq * kSMemStride + h * 3;
                const float s0 = __half2float(sh[0]), s1 = __half2float(sh[1]), s2 = __half2float(sh[2]);
                a0 += m[0]*s0 + m[1]*s1 + m[2]*s2;
                a1 += m[3]*s0 + m[4]*s1 + m[5]*s2;
                a2 += m[6]*s0 + m[7]*s1 + m[8]*s2;
            }
            const float r0 = a0 * inv_l, r1 = a1 * inv_l, r2 = a2 * inv_l;
            s_mreg[reg][h * 3 + 0] = r0; s_mreg[reg][h * 3 + 1] = r1; s_mreg[reg][h * 3 + 2] = r2;
            __half* mh = s_mreg_h + reg * kSMemStride + h * 3;
            mh[0] = __float2half(r0); mh[1] = __float2half(r1); mh[2] = __float2half(r2);
        } else {
            const int t = idx - 360, chk = t / kH, h = t % kH;
            const int sq_lo = chk * 16;
            float g0 = 0, g1 = 0, g2 = 0;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const __half* s = s_S + (sq_lo + k) * kSMemStride + h * 3;
                g0 += __half2float(s[0]); g1 += __half2float(s[1]); g2 += __half2float(s[2]);
            }
            s_sc_u.pre.mglb_tmp[chk][h * 3] = g0;
            s_sc_u.pre.mglb_tmp[chk][h * 3 + 1] = g1;
            s_sc_u.pre.mglb_tmp[chk][h * 3 + 2] = g2;
        }
    }
    if (tid < 16) {
        if (tid < kRaxM) {
            float ap = 0.0f;
            const float* pp = m_pphi + tid * kPhaseDim;
            #pragma unroll
            for (int p = 0; p < kPhaseDim; ++p) ap += pp[p] * s_phi[p];
            s_ax_phi[tid] = ap;
        } else {
            s_ax_phi[tid] = 0.0f;
        }
    }
    __syncthreads();

    // Step 1b: Project M_raw @ B_pol^T -> s_mraw_b[16][32] + reduce M_glb + pre-macro ||M_raw|| norms!
    {
        float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        const int n0 = wid * 8;
        #pragma unroll
        for (int k0 = 0; k0 < 80; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_mreg_h[(gid)     * kSMemStride + k0 + tg * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_mreg_h[(gid + 8) * kSMemStride + k0 + tg * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_mreg_h[(gid)     * kSMemStride + k0 + tg * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_mreg_h[(gid + 8) * kSMemStride + k0 + tg * 2 + 8]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_u.bpol[(n0 + gid) * 80 + k0 + tg * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_u.bpol[(n0 + gid) * 80 + k0 + tg * 2 + 8]);
            ptx_mma_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
        }
        s_mraw_b[gid][n0 + tg * 2 + 0]     = c0;
        s_mraw_b[gid][n0 + tg * 2 + 1]     = c1;
        s_mraw_b[gid + 8][n0 + tg * 2 + 0] = c2;
        s_mraw_b[gid + 8][n0 + tg * 2 + 1] = c3;
    }
    if (tid < kD) {
        s_mglb[tid] = (s_sc_u.pre.mglb_tmp[0][tid] + s_sc_u.pre.mglb_tmp[1][tid]
                     + s_sc_u.pre.mglb_tmp[2][tid] + s_sc_u.pre.mglb_tmp[3][tid]) * (1.0f / 64.0f);
    }
    if constexpr (kValModeT != 2) {
        if (tid < kH) {
            const int h = tid, d0 = h * 3;
            auto norm3 = [&](int reg) {
                const float x = s_mreg[reg][d0], y = s_mreg[reg][d0 + 1], z = s_mreg[reg][d0 + 2];
                return sqrtf(x*x + y*y + z*z + 1e-8f);
            };
            float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f;
            for (int c = 0; c < 4; ++c) { n0 += norm3(c); n1 += norm3(4 + c); n2 += norm3(8 + c); }
            s_sc_u.pre.mn_h[0][h] = n0 * 0.25f;
            s_sc_u.pre.mn_h[1][h] = n1 * 0.25f;
            s_sc_u.pre.mn_h[2][h] = n2 * 0.25f;
            s_sc_u.pre.mn_h[3][h] = (norm3(12) + norm3(13)) * 0.50f;
        }
    }
    __syncthreads();

    // Step 1c: Finish s_mnorm[16] + Transform M_raw -> M_0 on S^2 + Stage macro weights s_u.mw!
    if constexpr (kValModeT != 2) {
        if (tid < kMnormGrp) {
            constexpr int gsize = kH / kMnormGrp;  // 6
            for (int t = 0; t < 4; ++t) {
                float acc = 0.0f;
                for (int k = 0; k < gsize; ++k) acc += s_sc_u.pre.mn_h[t][tid * gsize + k];
                s_mnorm[t * kMnormGrp + tid] = acc * (1.0f / float(gsize));
            }
        }
    }
    for (int idx = tid; idx < (16 * kDPad) / 8; idx += 128)
        reinterpret_cast<uint4*>(s_u.mw.pin)[idx]  = reinterpret_cast<const uint4*>(m_pin_s0_h)[idx];
    for (int idx = tid; idx < (kDhidMPad * 16) / 8; idx += 128)
        reinterpret_cast<uint4*>(s_u.mw.wup)[idx]  = reinterpret_cast<const uint4*>(m_wup_h)[idx];
    for (int idx = tid; idx < (16 * kDhidMPad) / 8; idx += 128)
        reinterpret_cast<uint4*>(s_u.mw.wdn)[idx]  = reinterpret_cast<const uint4*>(m_wdn_h)[idx];
    for (int idx = tid; idx < (kD * 16) / 8; idx += 128)
        reinterpret_cast<uint4*>(s_u.mw.qout)[idx] = reinterpret_cast<const uint4*>(m_qout_h)[idx];
    for (int idx = tid; idx < 360; idx += 128) {
        const int reg = idx / kH, h = idx % kH, d0 = h * 3;
        const int rt = d_reg_type[reg];
        const float* tb = m_type + (rt * kH + h) * 3;
        const float x = s_mreg[reg][d0] + tb[0], y = s_mreg[reg][d0 + 1] + tb[1], z = s_mreg[reg][d0 + 2] + tb[2];
        const float inv_n = ptx_rsqrt(x*x + y*y + z*z + 1e-10f);
        const float m0 = x * inv_n, m1 = y * inv_n, m2 = z * inv_n;
        s_mreg[reg][d0] = m0; s_mreg[reg][d0 + 1] = m1; s_mreg[reg][d0 + 2] = m2;
        __half* mh = s_mreg_h + reg * kSMemStride + d0;
        mh[0] = __float2half(m0); mh[1] = __float2half(m1); mh[2] = __float2half(m2);
    }
    __syncthreads();

    // Step 1d: Tensor-Core ax0[16][16] = M0_h[16x80] @ pin_s0_h[16x80]^T + ax_phi!
    if (wid < 2) {
        const int n0 = wid * 8;
        float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        #pragma unroll
        for (int k0 = 0; k0 < 80; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_mreg_h[(gid)     * kSMemStride + k0 + tg * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_mreg_h[(gid + 8) * kSMemStride + k0 + tg * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_mreg_h[(gid)     * kSMemStride + k0 + tg * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_mreg_h[(gid + 8) * kSMemStride + k0 + tg * 2 + 8]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_u.mw.pin[(n0 + gid) * 80 + k0 + tg * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_u.mw.pin[(n0 + gid) * 80 + k0 + tg * 2 + 8]);
            ptx_mma_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
        }
        const int col0 = n0 + tg * 2;
        const float p0 = s_ax_phi[col0], p1 = s_ax_phi[col0 + 1];
        s_m_ax0[gid][col0]     = c0 + p0; s_m_ax0[gid][col0 + 1]     = c1 + p1;
        s_m_ax0[gid + 8][col0] = c2 + p0; s_m_ax0[gid + 8][col0 + 1] = c3 + p1;
    }
    __syncthreads();
    for (int idx = tid; idx < (16 * kDPad) / 8; idx += 128)
        reinterpret_cast<uint4*>(s_u.mw.pin)[idx] = reinterpret_cast<const uint4*>(m_pin_mid_h)[idx];
    __syncthreads();

    // Step 2: Open 15-Region Macro-Spinor LLG PDE (Km ticks: Half-Warp Shuffle Attn + Tensor-Core Reaction!)
    const int hw = lane >> 4, i_reg = lane & 15, base_lane = hw * 16;
    const unsigned hmask = (hw == 0) ? 0x0000FFFFu : 0xFFFF0000u;
    for (int km = 0; km < Km; ++km) {
        #pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            const int h = (wid * 2 + hw) + pass * 8, d0 = h * 3;
            const float* mq = m_mqk_l2 + h * 9;
            const float* vm = m_vmat   + h * 9;
            const float* eh = m_em_l2  + h * kMacroOrbs;
            const float mi0 = (i_reg < kNumRegs) ? s_mreg[i_reg][d0]     : 0.0f;
            const float mi1 = (i_reg < kNumRegs) ? s_mreg[i_reg][d0 + 1] : 0.0f;
            const float mi2 = (i_reg < kNumRegs) ? s_mreg[i_reg][d0 + 2] : 0.0f;
            const float qi0 = mq[0]*mi0 + mq[1]*mi1 + mq[2]*mi2;
            const float qi1 = mq[3]*mi0 + mq[4]*mi1 + mq[5]*mi2;
            const float qi2 = mq[6]*mi0 + mq[7]*mi1 + mq[8]*mi2;
            float z[kNumRegs], mx = -1e30f;
            #pragma unroll
            for (int j = 0; j < kNumRegs; ++j) {
                const float mj0 = __shfl_sync(hmask, mi0, base_lane + j);
                const float mj1 = __shfl_sync(hmask, mi1, base_lane + j);
                const float mj2 = __shfl_sync(hmask, mi2, base_lane + j);
                if (i_reg < kNumRegs) {
                    const float v = qi0*mj0 + qi1*mj1 + qi2*mj2 + eh[d_macro_orb[i_reg][j]];
                    z[j] = v;
                    mx = fmaxf(mx, v);
                }
            }
            float sm = 0.0f, u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
            #pragma unroll
            for (int j = 0; j < kNumRegs; ++j) {
                const float mj0 = __shfl_sync(hmask, mi0, base_lane + j);
                const float mj1 = __shfl_sync(hmask, mi1, base_lane + j);
                const float mj2 = __shfl_sync(hmask, mi2, base_lane + j);
                if (i_reg < kNumRegs) {
                    const float w = ptx_ex2(z[j] - mx);
                    sm += w;
                    u0 += w * mj0; u1 += w * mj1; u2 += w * mj2;
                }
            }
            if (i_reg < kNumRegs) {
                const float ism = ptx_rcp(sm);
                u0 *= ism; u1 *= ism; u2 *= ism;
                const float b0 = vm[0]*u0 + vm[1]*u1 + vm[2]*u2;
                const float b1 = vm[3]*u0 + vm[4]*u1 + vm[5]*u2;
                const float b2 = vm[6]*u0 + vm[7]*u1 + vm[8]*u2;
                float o0, o1, o2;
                d_s2_llg_ptx(mi0, mi1, mi2, b0, b1, b2, m_com_a[h], m_gam_a[h], o0, o1, o2);
                s_sc_u.mmid[i_reg][d0] = o0; s_sc_u.mmid[i_reg][d0 + 1] = o1; s_sc_u.mmid[i_reg][d0 + 2] = o2;
                __half* mh = s_mreg_h + i_reg * kSMemStride + d0;
                mh[0] = __float2half(o0); mh[1] = __float2half(o1); mh[2] = __float2half(o2);
            }
        }
        __syncthreads();

        if (wid < 2) {
            const int n0 = wid * 8;
            float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            #pragma unroll
            for (int k0 = 0; k0 < 80; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_mreg_h[(gid)     * kSMemStride + k0 + tg * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_mreg_h[(gid + 8) * kSMemStride + k0 + tg * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_mreg_h[(gid)     * kSMemStride + k0 + tg * 2 + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_mreg_h[(gid + 8) * kSMemStride + k0 + tg * 2 + 8]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_u.mw.pin[(n0 + gid) * 80 + k0 + tg * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_u.mw.pin[(n0 + gid) * 80 + k0 + tg * 2 + 8]);
                ptx_mma_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
            }
            const int col0 = n0 + tg * 2;
            const float v0 = (col0     < kRaxM) ? (c0 + s_m_ax0[gid][col0])         : 0.0f;
            const float v1 = (col0 + 1 < kRaxM) ? (c1 + s_m_ax0[gid][col0 + 1])     : 0.0f;
            const float v2 = (col0     < kRaxM) ? (c2 + s_m_ax0[gid + 8][col0])     : 0.0f;
            const float v3 = (col0 + 1 < kRaxM) ? (c3 + s_m_ax0[gid + 8][col0 + 1]) : 0.0f;
            s_m_ax[gid][col0]     = v0; s_m_ax[gid][col0 + 1]     = v1;
            s_m_ax[gid + 8][col0] = v2; s_m_ax[gid + 8][col0 + 1] = v3;
            *reinterpret_cast<uint32_t*>(&s_m_ax_h[(gid)     * 18 + col0]) = ptx_pack_f16x2(v0, v1);
            *reinterpret_cast<uint32_t*>(&s_m_ax_h[(gid + 8) * 18 + col0]) = ptx_pack_f16x2(v2, v3);
        }
        __syncthreads();

        {
            const int n0 = wid * 8;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_m_ax_h[(gid)     * 18 + tg * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_m_ax_h[(gid + 8) * 18 + tg * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_m_ax_h[(gid)     * 18 + tg * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_m_ax_h[(gid + 8) * 18 + tg * 2 + 8]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_u.mw.wup[(n0 + gid) * 16 + tg * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_u.mw.wup[(n0 + gid) * 16 + tg * 2 + 8]);
            float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            ptx_mma_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
            const int col0 = n0 + tg * 2;
            const float bu0 = m_bup[col0], bu1 = m_bup[col0 + 1];
            *reinterpret_cast<uint32_t*>(&s_m_hid_h[(gid)     * 34 + col0]) = ptx_pack_f16x2(ptx_silu(c0 + bu0), ptx_silu(c1 + bu1));
            *reinterpret_cast<uint32_t*>(&s_m_hid_h[(gid + 8) * 34 + col0]) = ptx_pack_f16x2(ptx_silu(c2 + bu0), ptx_silu(c3 + bu1));
        }
        __syncthreads();

        if (wid < 2) {
            const int n0 = wid * 8;
            float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            #pragma unroll
            for (int k0 = 0; k0 < kDhidMPad; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_m_hid_h[(gid)     * 34 + k0 + tg * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_m_hid_h[(gid + 8) * 34 + k0 + tg * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_m_hid_h[(gid)     * 34 + k0 + tg * 2 + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_m_hid_h[(gid + 8) * 34 + k0 + tg * 2 + 8]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_u.mw.wdn[(n0 + gid) * kDhidMPad + k0 + tg * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_u.mw.wdn[(n0 + gid) * kDhidMPad + k0 + tg * 2 + 8]);
                ptx_mma_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
            }
            const int col0 = n0 + tg * 2;
            const float bd0 = m_bdn[col0], bd1 = m_bdn[col0 + 1];
            const float v0 = (col0     < kRaxM) ? (c0 + s_m_ax[gid][col0]         + bd0) : 0.0f;
            const float v1 = (col0 + 1 < kRaxM) ? (c1 + s_m_ax[gid][col0 + 1]     + bd1) : 0.0f;
            const float v2 = (col0     < kRaxM) ? (c2 + s_m_ax[gid + 8][col0]     + bd0) : 0.0f;
            const float v3 = (col0 + 1 < kRaxM) ? (c3 + s_m_ax[gid + 8][col0 + 1] + bd1) : 0.0f;
            *reinterpret_cast<uint32_t*>(&s_m_dn_h[(gid)     * 18 + col0]) = ptx_pack_f16x2(v0, v1);
            *reinterpret_cast<uint32_t*>(&s_m_dn_h[(gid + 8) * 18 + col0]) = ptx_pack_f16x2(v2, v3);
        }
        __syncthreads();

        {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_m_dn_h[(gid)     * 18 + tg * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_m_dn_h[(gid + 8) * 18 + tg * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_m_dn_h[(gid)     * 18 + tg * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_m_dn_h[(gid + 8) * 18 + tg * 2 + 8]);
            for (int nt = wid; nt < 9; nt += 4) {
                const int n0 = nt * 8;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_u.mw.qout[(n0 + gid) * 16 + tg * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_u.mw.qout[(n0 + gid) * 16 + tg * 2 + 8]);
                float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                ptx_mma_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
                const int col0 = n0 + tg * 2;
                const float bo0 = m_bout[col0], bo1 = m_bout[col0 + 1];
                s_mreg[gid][col0]     = c0 + bo0; s_mreg[gid][col0 + 1]     = c1 + bo1;
                s_mreg[gid + 8][col0] = c2 + bo0; s_mreg[gid + 8][col0 + 1] = c3 + bo1;
            }
        }
        __syncthreads();

        for (int idx = tid; idx < kNumRegs * kH; idx += 128) {
            const int reg = idx / kH, h = idx % kH, d0 = h * 3;
            float o0, o1, o2;
            d_s2_llg_ptx(s_sc_u.mmid[reg][d0], s_sc_u.mmid[reg][d0 + 1], s_sc_u.mmid[reg][d0 + 2],
                         s_mreg[reg][d0], s_mreg[reg][d0 + 1], s_mreg[reg][d0 + 2],
                         m_com_m[h], m_gam_m[h], o0, o1, o2);
            s_mreg[reg][d0] = o0; s_mreg[reg][d0 + 1] = o1; s_mreg[reg][d0 + 2] = o2;
        }
        __syncthreads();
    }

    // Step 3a: Build Value Feature Vector s_sc_u.z[kValFeatT] (+ Re-stage B_pol & M_fin_h if pol_ctx_mode != 0)!
    if constexpr (kPolCtxModeT != 0) {
        for (int idx = tid; idx < (kRpbPad * kDPad) / 8; idx += 128)
            reinterpret_cast<uint4*>(s_u.bpol)[idx] = reinterpret_cast<const uint4*>(B_pol_h)[idx];
        for (int idx = tid; idx < kNumRegs * kD; idx += 128) {
            const int reg = idx / kD, d = idx % kD;
            s_mreg_h[reg * kSMemStride + d] = __float2half(s_mreg[reg][d]);
        }
    }
    if (tid < kD) {
        const float mu0 = 0.25f * (s_mreg[0][tid] + s_mreg[1][tid] + s_mreg[2][tid] + s_mreg[3][tid]);
        const float mu1 = 0.25f * (s_mreg[4][tid] + s_mreg[5][tid] + s_mreg[6][tid] + s_mreg[7][tid]);
        const float mu2 = 0.25f * (s_mreg[8][tid] + s_mreg[9][tid] + s_mreg[10][tid] + s_mreg[11][tid]);
        s_sc_u.z[0 * kD + tid] = mu0;
        s_sc_u.z[1 * kD + tid] = mu1;
        s_sc_u.z[2 * kD + tid] = mu2;
        s_sc_u.z[3 * kD + tid] = 0.50f * (s_mreg[12][tid] + s_mreg[13][tid]);
        s_sc_u.z[4 * kD + tid] = s_mreg[14][tid];
        s_sc_u.z[5 * kD + tid] = s_mglb[tid];
        if constexpr (kHasStd) {
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float d0 = s_mreg[c][tid] - mu0;     v0 += d0 * d0;
                const float d1 = s_mreg[4 + c][tid] - mu1; v1 += d1 * d1;
                const float d2 = s_mreg[8 + c][tid] - mu2; v2 += d2 * d2;
            }
            s_sc_u.z[6 * kD + tid] = sqrtf(0.25f * v0 + 1e-6f);
            s_sc_u.z[7 * kD + tid] = sqrtf(0.25f * v1 + 1e-6f);
            s_sc_u.z[8 * kD + tid] = sqrtf(0.25f * v2 + 1e-6f);
        }
    }
    if constexpr (kHasMnorm) {
        if (tid < kMnormDim) s_sc_u.z[kMnormOff + tid] = s_mnorm[tid];
    }
    __syncthreads();

    // Step 3b: M_fin @ B_pol^T (for H2/H3/H4) + 128-bit float4 Warp-Parallel Value Projection V_thin @ z!
    if constexpr (kPolCtxModeT != 0) {
        float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        const int n0 = wid * 8;
        #pragma unroll
        for (int k0 = 0; k0 < 80; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_mreg_h[(gid)     * kSMemStride + k0 + tg * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_mreg_h[(gid + 8) * kSMemStride + k0 + tg * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_mreg_h[(gid)     * kSMemStride + k0 + tg * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_mreg_h[(gid + 8) * kSMemStride + k0 + tg * 2 + 8]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_u.bpol[(n0 + gid) * 80 + k0 + tg * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_u.bpol[(n0 + gid) * 80 + k0 + tg * 2 + 8]);
            ptx_mma_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
        }
        s_mfin_b[gid][n0 + tg * 2 + 0]     = c0;
        s_mfin_b[gid][n0 + tg * 2 + 1]     = c1;
        s_mfin_b[gid + 8][n0 + tg * 2 + 0] = c2;
        s_mfin_b[gid + 8][n0 + tg * 2 + 1] = c3;
    }
    {
        constexpr int kValFeat4 = kValFeatT / 4;
        const float4* z4 = reinterpret_cast<const float4*>(s_sc_u.z);
        for (int r = wid; r < kRvT; r += 4) {
            float acc = 0.0f;
            const float4* vr4 = reinterpret_cast<const float4*>(V_thin + r * kValFeatT);
            for (int f4 = lane; f4 < kValFeat4; f4 += 32) {
                const float4 w = __ldg(&vr4[f4]);
                const float4 z = z4[f4];
                acc += w.x * z.x + w.y * z.y + w.z * z.z + w.w * z.w;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
            if (lane == 0) s_u_val[r] = acc;
        }
        if constexpr (kHasVmar) {
            if (mar_blend > 0.0f) {
                for (int r = wid; r < kRmT; r += 4) {
                    float am = 0.0f;
                    const float4* mr4 = reinterpret_cast<const float4*>(V_mar + r * kValFeatT);
                    for (int f4 = lane; f4 < kValFeat4; f4 += 32) {
                        const float4 w = __ldg(&mr4[f4]);
                        const float4 z = z4[f4];
                        am += w.x * z.x + w.y * z.y + w.z * z.z + w.w * z.w;
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) am += __shfl_xor_sync(0xffffffffu, am, off);
                    if (lane == 0) s_u_mar[r] = am;
                }
            }
        }
    }
    __syncthreads();

    // Step 3c: Policy Region Projections (M_raw / gated M_raw+M_fin) + Phase Gain s_sc + Global u_val s_pmfin!
    for (int idx = tid; idx < 4 * kPolHidT; idx += 128) {
        const int q = idx / kPolHidT, j = idx % kPolHidT;
        const float *cqi = Cp_qin + j * kRpbPad, *cqo = Cp_qout + j * kRpbPad;
        const float *ce  = Cp_e   + j * kRpbPad, *cdc = Cp_dc   + j * kRpbPad;
        float aq = 0.0f, ae = 0.0f, adc = 0.0f;
        if constexpr (kPolCtxModeT == 0) {
            #pragma unroll
            for (int r = 0; r < kRpbPad; ++r) {
                aq += cqi[r] * s_mraw_b[q][r] + cqo[r] * s_mraw_b[4 + q][r];
                ae += ce[r]  * s_mraw_b[8 + q][r];
                if (q < 3) adc += cdc[r] * s_mraw_b[12 + q][r];
            }
        } else {
            const float a0 = alpha_reg[0 * kPolHidT + j];
            const float a1 = alpha_reg[1 * kPolHidT + j];
            const float a2 = alpha_reg[2 * kPolHidT + j];
            const float a3 = alpha_reg[3 * kPolHidT + j];
            const float o0 = 1.0f - a0, o1 = 1.0f - a1, o2 = 1.0f - a2, o3 = 1.0f - a3;
            #pragma unroll
            for (int r = 0; r < kRpbPad; ++r) {
                aq += cqi[r] * (o0 * s_mraw_b[q][r]     + a0 * s_mfin_b[q][r])
                    + cqo[r] * (o1 * s_mraw_b[4 + q][r] + a1 * s_mfin_b[4 + q][r]);
                ae += ce[r]  * (o2 * s_mraw_b[8 + q][r] + a2 * s_mfin_b[8 + q][r]);
                if (q < 3) adc += cdc[r] * (o3 * s_mraw_b[12 + q][r] + a3 * s_mfin_b[12 + q][r]);
            }
        }
        s_pq[q][j] = aq;
        s_pe[q][j] = ae;
        if (q < 3) s_pdc[q][j] = adc;
    }
    if (tid < kPolHidT) {
        float fg = 0.0f;
        #pragma unroll
        for (int p = 0; p < kPhaseDim; ++p) fg += W_pfg[tid * kPhaseDim + p] * s_phi[p];
        s_sc[tid] = 1.0f + tanhf(fg);
        if constexpr (kHasUval) {
            float uv = 0.0f;
            #pragma unroll
            for (int r = 0; r < kRvT; ++r) uv += W_pmfin[tid * kRvT + r] * s_u_val[r];
            s_pmfin[tid] = uv;
        } else {
            s_pmfin[tid] = 0.0f;
        }
    }
    __syncthreads();

    // Step 4: Threads 0..63 compute 64 square logits while Thread 64 computes Value + Pass Logit!
    if (tid < 64) {
        const __half2* Si2 = reinterpret_cast<const __half2*>(s_S + tid * kSMemStride);
        const float* dfi = ded_feat + size_t(b * 64 + tid) * kHopfFeats;
        const float sk0 = dfi[8], sk1 = dfi[11], sk2 = dfi[14], sk3 = dfi[15], sk4 = dfi[17];
        const int qi = d_sq_q_idx[tid];
        const int ec = d_sq_e_cnt[tid], e0 = d_sq_e_idx[tid][0] - 8, e1 = d_sq_e_idx[tid][1] - 8;
        const int dc = d_sq_dc_cnt[tid], d0 = d_sq_dc_idx[tid][0] - 12, d1 = d_sq_dc_idx[tid][1] - 12;

        float lg = b_p2[0];
        #pragma unroll
        for (int j = 0; j < kPolHidT; ++j) {
            const float* wps = W_pskip + j * kPolSkip;
            float u = b_p1[j] + s_pself[tid][j] + s_pmfin[j]
                    + wps[0]*sk0 + wps[1]*sk1 + wps[2]*sk2 + wps[3]*sk3 + wps[4]*sk4;
            if (qi >= 0) u += s_pq[qi][j];
            if (ec == 1) u += s_pe[e0][j];
            else if (ec == 2) u += 0.5f * (s_pe[e0][j] + s_pe[e1][j]);
            if (dc == 1) u += s_pdc[d0][j];
            else if (dc == 2) u += 0.5f * (s_pdc[d0][j] + s_pdc[d1][j]);
            const float z = s_sc[j] * u;
            lg += W_p2[j] * ptx_silu(z);
        }
        float z_leg = c_leg[0] * s_phi[0] + c_leg[1] * s_phi[1] + c_leg[2] * s_phi[2];
        #pragma unroll 4
        for (int d2 = 0; d2 < kD / 2; ++d2) {
            const float2 sv = __half22float2(Si2[d2]);
            z_leg += s_wleg[d2 * 2] * sv.x + s_wleg[d2 * 2 + 1] * sv.y;
        }
        logits_out[b * 65 + tid] = lg - alpha_leg * ptx_sp(-z_leg);
    } else if (tid == 64) {
        float vr = b_v2[0];
        for (int p = 0; p < kPhaseDim; ++p) vr += W_vphi[p] * s_phi[p];
        float mr = b_m2[0];
        if (mar_blend > 0.0f) {
            for (int p = 0; p < kPhaseDim; ++p) mr += W_mphi[p] * s_phi[p];
        }
        for (int r = 0; r < kRvT; ++r) {
            const float* vp = W_vp + r * (1 + kPhaseDim);
            float wv = vp[0];
            for (int p = 0; p < kPhaseDim; ++p) wv += vp[1 + p] * s_phi[p];
            vr += wv * s_u_val[r];
            if constexpr (kHasVfilm) {
                float fg = 0.0f, fb = 0.0f;
                const float* wfgr = W_vfg + r * kPhaseDim;
                const float* wfbr = W_vfb + r * kPhaseDim;
                for (int p = 0; p < kPhaseDim; ++p) { fg += wfgr[p] * s_phi[p]; fb += wfbr[p] * s_phi[p]; }
                const float zr = (1.0f + tanhf(fg)) * s_u_val[r] + fb;
                const float hr = ptx_silu(zr);
                vr += W_v2r[r] * hr;
                if constexpr (kHasMfilm) {
                    if (mar_blend > 0.0f) mr += W_m2r[r] * hr;
                }
            }
        }
        if (mar_blend > 0.0f) {
            for (int r = 0; r < kRmT; ++r) {
                const float* mp = W_mp + r * (1 + kPhaseDim);
                float wm = mp[0];
                for (int p = 0; p < kPhaseDim; ++p) wm += mp[1 + p] * s_phi[p];
                const float um = kHasVmar ? s_u_mar[r] : s_u_val[r];
                mr += wm * um;
            }
        }
        float v_out = tanhf(vr);
        if (mar_blend > 0.0f) {
            const float m_val = tanhf(tanhf(mr) * (64.0f / mar_scale));
            v_out = (1.0f - mar_blend) * v_out + mar_blend * m_val;
        }
        val_out[b] = v_out;
        float plg = b_pass[0];
        for (int d = 0; d < kD; ++d) plg += w_pass[d] * s_mglb[d];
        logits_out[b * 65 + 64] = plg;
    }
}

// =============================================================================
// GPU-resident multi-warp MCTS tree (selection/expansion kernels).
// GPU-side tree state avoids PCIe traffic during kernels, but host-side
// Search still synchronizes once per graph launch to read done_flag.
// Eval-cache reads are only safe because graph steps run serially on one
// stream; writes are protected by cache_lock (not a tear-free lock-free cache).
// =============================================================================
constexpr int kMaxNodes   = 4194304;
constexpr int kMaxTrees   = 4;
constexpr int kMaxDepth   = 80;
constexpr int kMaxBatch   = 256;
constexpr int kCacheBits  = 21;
constexpr int kCacheSize  = 1 << kCacheBits;  // 2,097,152 cached (my,opp) -> (val, priors)!
constexpr int kCacheMask  = kCacheSize - 1;

struct GpuRootSnap {
    int32_t top1_n, top2_n, root_n, total_sims;
    float   top1_q, top2_q;
};

struct alignas(16) GpuEdge {
    float   prior;
    float   w;
    int32_t n;
    int32_t vl;
};

struct GpuEvalCacheEntry {
    uint64_t my, opp;
    float    val;
    float    logits[65];
};

struct GpuMctsTree {
    uint64_t* my         = nullptr;  // [kMaxNodes]
    uint64_t* opp        = nullptr;  // [kMaxNodes]
    uint8_t*  num_moves  = nullptr;  // [kMaxNodes]
    uint8_t*  is_term    = nullptr;  // [kMaxNodes]
    int32_t*  node_state = nullptr;  // [kMaxNodes] 0=unexpanded, 1=claimed, 2=expanded
    uint8_t*  moves      = nullptr;  // [kMaxNodes * kMaxMoves]
    int32_t*  child      = nullptr;  // [kMaxNodes * kMaxMoves] -1=empty, -2=allocating, >=0=id
    GpuEdge*  edges      = nullptr;  // [kMaxNodes * kMaxMoves] 16-byte aligned (ONE 128-bit load!)
    int32_t*  node_n     = nullptr;  // [kMaxNodes] visits + in-flight VL
    int32_t*  node_done  = nullptr;  // [kMaxNodes] completed visits (for exact parent_q FPU!)
    float*    node_w     = nullptr;  // [kMaxNodes] cumulative value from node's perspective
    float*    node_v     = nullptr;  // [kMaxNodes] raw Mars neural value at node
    float*    term_val   = nullptr;  // [kMaxNodes]

    // Per-batch selection state (100% VRAM! Supports T=1..4 root-parallel trees sharing 1M eval cache!)
    int32_t   num_trees  = 1;
    int32_t*  root_id    = nullptr;  // [kMaxTrees]
    int32_t*  node_cnt   = nullptr;  // [kMaxTrees]
    int32_t*  total_sims = nullptr;
    int32_t*  cache_hits = nullptr;
    int32_t*  batch_n    = nullptr;
    int32_t*  batch_cnt  = nullptr;
    int32_t*  batch_sum  = nullptr;
    int32_t*  done_flag  = nullptr;
    int32_t*  sel_tries  = nullptr;
    int32_t*  root_only  = nullptr;
    int32_t*  root_plan_n = nullptr;
    uint8_t*  root_plan  = nullptr;
    uint64_t* t_start_ns = nullptr;
    uint64_t* budget_ns  = nullptr;
    int32_t*  max_sims_d = nullptr;
    int32_t*  leaf_node  = nullptr;
    int32_t*  path_len   = nullptr;
    int32_t*  path_node  = nullptr;
    uint8_t*  path_edge  = nullptr;
    uint64_t* batch_my   = nullptr;
    uint64_t* batch_opp  = nullptr;
    int32_t*  best_move  = nullptr;
    float*    root_q     = nullptr;
    int32_t*  pv_moves   = nullptr;
    int32_t*  pv_len     = nullptr;
    GpuRootSnap* snap    = nullptr;

    GpuEvalCacheEntry* cache = nullptr;
    uint32_t* cache_lock     = nullptr;
    std::vector<void*> owned;

    GpuMctsTree() = default;
    GpuMctsTree(const GpuMctsTree&) = delete;
    GpuMctsTree& operator=(const GpuMctsTree&) = delete;
    ~GpuMctsTree() { Free(); }
    void Free() {
        for (void* p : owned) if (p) cudaFree(p);
        owned.clear();
    }

    void Alloc() {
        auto am = [&](auto*& p, size_t n) {
            if (n == 0) { p = nullptr; return; }
            CUDA_CHECK(cudaMalloc(&p, n * sizeof(*p)));
            owned.push_back(static_cast<void*>(p));
        };
        am(my, kMaxNodes); am(opp, kMaxNodes); am(num_moves, kMaxNodes); am(is_term, kMaxNodes); am(node_state, kMaxNodes);
        am(moves, size_t(kMaxNodes) * kMaxMoves); am(child, size_t(kMaxNodes) * kMaxMoves);
        am(edges, size_t(kMaxNodes) * kMaxMoves);
        am(node_n, kMaxNodes); am(node_done, kMaxNodes); am(node_w, kMaxNodes); am(node_v, kMaxNodes); am(term_val, kMaxNodes);
        am(root_id, kMaxTrees); am(node_cnt, kMaxTrees); am(total_sims, 1); am(cache_hits, 1); am(batch_n, 1);
        am(batch_cnt, 1); am(batch_sum, 1); am(done_flag, 1);
        am(sel_tries, 1); am(root_only, 1); am(root_plan_n, 1); am(root_plan, kMaxBatch);
        am(t_start_ns, 1); am(budget_ns, 1); am(max_sims_d, 1);
        am(leaf_node, kMaxBatch); am(path_len, kMaxBatch);
        am(path_node, size_t(kMaxBatch) * kMaxDepth); am(path_edge, size_t(kMaxBatch) * kMaxDepth);
        am(batch_my, kMaxBatch); am(batch_opp, kMaxBatch);
        am(best_move, 1); am(root_q, 1); am(pv_moves, 8); am(pv_len, 1); am(snap, 1);
        am(cache, kCacheSize);
        am(cache_lock, kCacheSize);
        // Initialize control/tree-root state so the first --reuse-tree search
        // never reads uninitialized VRAM (node_cnt/root_id are read before
        // k_mcts_reset_root decides whether reuse is possible).
        auto zm = [](auto* p, size_t n) { if (p && n) CUDA_CHECK(cudaMemset(p, 0, n * sizeof(*p))); };
        zm(node_cnt, kMaxTrees); zm(root_id, kMaxTrees); zm(total_sims, 1); zm(cache_hits, 1);
        zm(batch_n, 1); zm(batch_cnt, 1); zm(batch_sum, 1); zm(done_flag, 1);
        zm(sel_tries, 1); zm(root_only, 1); zm(root_plan_n, 1); zm(root_plan, kMaxBatch);
        zm(t_start_ns, 1); zm(budget_ns, 1); zm(max_sims_d, 1);
        zm(leaf_node, kMaxBatch); zm(path_len, kMaxBatch);
        zm(path_node, size_t(kMaxBatch) * kMaxDepth); zm(path_edge, size_t(kMaxBatch) * kMaxDepth);
        zm(batch_my, kMaxBatch); zm(batch_opp, kMaxBatch);
        zm(best_move, 1); zm(root_q, 1); zm(pv_moves, 8); zm(pv_len, 1); zm(snap, 1);
        CUDA_CHECK(cudaMemset(cache, 0, size_t(kCacheSize) * sizeof(GpuEvalCacheEntry)));
        CUDA_CHECK(cudaMemset(cache_lock, 0, size_t(kCacheSize) * sizeof(uint32_t)));
    }
};

__device__ __forceinline__ uint32_t d_hash_board(uint64_t my, uint64_t opp) {
    uint64_t h = my * 0x9e3779b97f4a7c15ULL ^ (opp * 0xbf58476d1ce4e5b9ULL);
    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27; h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return uint32_t(h) & uint32_t(kCacheMask);
}

// Warp-Parallel Node Init (zeroes ONLY active [0..nm-1] edges -> 3.6x fewer global writes; multi-SM coherent!)
__device__ __forceinline__ void d_init_node_warp(GpuMctsTree t, int nid, uint64_t m, uint64_t o, int lane) {
    const size_t base = size_t(nid) * kMaxMoves;
    int nm = 0;
    if (lane == 0) {
        t.my[nid] = m; t.opp[nid] = o; t.node_n[nid] = 0; t.node_done[nid] = 0; t.node_w[nid] = 0.0f; t.node_v[nid] = 0.0f;
        const uint64_t leg = d_legal_bb(m, o);
        if (leg != 0ULL) {
            t.is_term[nid] = 0; t.node_state[nid] = 0;
            int cnt = 0;
            uint64_t rem = leg;
            while (rem && cnt < kMaxMoves) {
                const int sq = __ffsll(rem) - 1; rem &= rem - 1;
                t.moves[base + cnt] = uint8_t(sq);
                ++cnt;
            }
            t.num_moves[nid] = uint8_t(cnt);
            nm = cnt;
        } else if (d_legal_bb(o, m) != 0ULL) {
            t.is_term[nid] = 0; t.node_state[nid] = 0;
            t.num_moves[nid] = 1;
            t.moves[base] = 64;
            nm = 1;
        } else {
            t.is_term[nid] = 1; t.node_state[nid] = 2; t.num_moves[nid] = 0;
            const int diff = __popcll(m) - __popcll(o);
            t.term_val[nid] = (diff > 0) ? 1.0f : ((diff < 0) ? -1.0f : 0.0f);
            t.node_v[nid]   = t.term_val[nid];
            nm = 0;
        }
    }
    nm = __shfl_sync(0xffffffffu, nm, 0);
    if (lane < nm) {
        t.child[base + lane] = -1;
        *reinterpret_cast<uint4*>(&t.edges[base + lane]) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (lane + 32 < nm) {
        t.child[base + lane + 32] = -1;
        *reinterpret_cast<uint4*>(&t.edges[base + lane + 32]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __threadfence();
    __syncwarp();
}

// Warp-Parallel Logit Softmax Expansion (ALL 32 lanes cooperate; multi-SM L2-coherent loads!)
__device__ __forceinline__ void d_expand_from_logits_warp(GpuMctsTree t, int nid, const float* lg, float val, int lane, float inv_pol_temp = 1.0f) {
    const int nm = int(ptx_ldcg_u8(&t.num_moves[nid]));
    const size_t base = size_t(nid) * kMaxMoves;
    if (lane == 0) t.node_v[nid] = val;
    if (nm <= 0) return;
    if (nm == 1) {
        if (lane == 0) {
            t.edges[base].prior = 1.0f;
            __threadfence();
            atomicExch(&t.node_state[nid], 2);
        }
        return;
    }
    float v0 = -1e30f, v1 = -1e30f;
    if (lane < nm)      v0 = ptx_ldcg_f32(&lg[ptx_ldcg_u8(&t.moves[base + lane])]);
    if (lane + 32 < nm) v1 = ptx_ldcg_f32(&lg[ptx_ldcg_u8(&t.moves[base + lane + 32])]);
    float mx = fmaxf(v0, v1);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    const float sc = kLog2E * inv_pol_temp;
    const float e0 = (lane < nm)      ? ptx_ex2((v0 - mx) * sc) : 0.0f;
    const float e1 = (lane + 32 < nm) ? ptx_ex2((v1 - mx) * sc) : 0.0f;
    float sm = e0 + e1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, off);
    const float inv = ptx_rcp(fmaxf(sm, 1e-12f));
    if (lane < nm)      t.edges[base + lane].prior      = e0 * inv;
    if (lane + 32 < nm) t.edges[base + lane + 32].prior = e1 * inv;
    __threadfence();
    __syncwarp();
    if (lane == 0) atomicExch(&t.node_state[nid], 2);
}

__global__ void k_mcts_reset_root(GpuMctsTree t, uint64_t my, uint64_t opp,
                                  int max_sims, uint64_t budget_ns, int reuse_if_match) {
    const int tr = blockIdx.x;
    if (tr >= t.num_trees) return;
    const int lane = threadIdx.x;
    const int stride = kMaxNodes / t.num_trees;
    const int base_n = tr * stride;
    const int lim_n  = base_n + stride;
    int need_init = 0;
    if (lane == 0) {
        if (tr == 0) {
            *t.t_start_ns = ptx_globaltimer_ns();
            *t.budget_ns  = budget_ns;
            *t.max_sims_d = max_sims;
            *t.total_sims = 0;
            *t.cache_hits = 0;
            *t.batch_n    = 0;
            *t.batch_cnt  = 0;
            *t.batch_sum  = 0;
            *t.done_flag  = 0;
        }

        bool reused = false;
        const int ncnt = t.node_cnt[tr];
        const int used = ncnt - base_n;
        if (reuse_if_match && ncnt > base_n && ncnt <= lim_n && used > 0 && used < (stride * 7) / 8) {
            const int r = t.root_id[tr];
            if (r >= base_n && r < lim_n) {
                if (t.my[r] == my && t.opp[r] == opp) reused = true;
                else {
                    const int nm = int(t.num_moves[r]);
                    for (int k = 0; k < nm && !reused; ++k) {
                        const int c1 = t.child[size_t(r) * kMaxMoves + k];
                        if (c1 < base_n || c1 >= lim_n) continue;
                        if (t.my[c1] == my && t.opp[c1] == opp) { t.root_id[tr] = c1; reused = true; break; }
                        const int nm2 = int(t.num_moves[c1]);
                        for (int j = 0; j < nm2 && !reused; ++j) {
                            const int c2 = t.child[size_t(c1) * kMaxMoves + j];
                            if (c2 < base_n || c2 >= lim_n) continue;
                            if (t.my[c2] == my && t.opp[c2] == opp) { t.root_id[tr] = c2; reused = true; break; }
                            const int nm3 = int(t.num_moves[c2]);
                            if (nm3 <= 2) {
                                for (int q = 0; q < nm3; ++q) {
                                    const int c3 = t.child[size_t(c2) * kMaxMoves + q];
                                    if (c3 >= base_n && c3 < lim_n && t.my[c3] == my && t.opp[c3] == opp) {
                                        t.root_id[tr] = c3; reused = true; break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (!reused) { t.root_id[tr] = base_n; t.node_cnt[tr] = base_n + 1; need_init = 1; }
    }
    need_init = __shfl_sync(0xffffffffu, need_init, 0);
    if (need_init) d_init_node_warp(t, base_n, my, opp, lane);
}

// Step 0 of each MCTS batch inside CUDA Graph: check %globaltimer + max_sims + reset batch_n!
__global__ void k_mcts_prep_batch(GpuMctsTree t) {
    if (threadIdx.x != 0) return;
    *t.batch_n   = 0;
    *t.sel_tries = 0;
    if (*t.done_flag) return;
    const uint64_t b_ns = *t.budget_ns;
    if (b_ns > 0ULL && (ptx_globaltimer_ns() - *t.t_start_ns) >= b_ns) { *t.done_flag = 1; return; }
    const int ms = *t.max_sims_d;
    if (ms > 0 && *t.total_sims >= ms) { *t.done_flag = 1; return; }
    const int stride = kMaxNodes / t.num_trees;
    // Reserve the worst-case node growth of a batch (one allocation per
    // selected leaf per depth in the conservative bound) plus slack; the old
    // kMaxBatch+16 margin was smaller than worst-case in-batch growth.
    const int guard = kMaxBatch * kMaxDepth + 16;
    for (int tr = 0; tr < t.num_trees; ++tr) {
        if (t.node_cnt[tr] >= (tr + 1) * stride - guard) { *t.done_flag = 1; return; }
    }
}

// =============================================================================
// MULTI-SM SINGLE-TREE COHERENT PUCT SELECTION (<<<sel_sms, warps_per_sm*32>>>)
// Spreads ONE unified deep tree's PUCT traversal + SWAR legal/flips across 8-16 SMs!
// ZERO tree splitting, 100% L2-coherent (ld.global.cg + __threadfence() + global atomics)!
// =============================================================================
__global__ void __launch_bounds__(512, 1) k_mcts_select_single_multism(GpuMctsTree t, int B_target, float c_puct, float vl_weight, float fpu_red, float inv_pol_temp) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (*t.done_flag) return;
    const int root = t.root_id[0];
    const int max_sims = *t.max_sims_d;

    __shared__ int     s_root_unexp;
    __shared__ int     s_pn[16][kMaxDepth];
    __shared__ uint8_t s_pe[16][kMaxDepth];
    if (threadIdx.x == 0) {
        s_root_unexp = (ptx_ldcg_i32(&t.node_state[root]) == 0 && ptx_ldcg_u8(&t.is_term[root]) == 0) ? 1 : 0;
    }
    __syncthreads();
    if (s_root_unexp) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            if (atomicCAS(&t.node_state[root], 0, 1) == 0) {
                const int slot = atomicAdd(t.batch_n, 1);
                if (slot >= 0 && slot < min(B_target, kMaxBatch)) {
                    t.leaf_node[slot] = root; t.path_len[slot] = 0;
                    t.batch_my[slot] = t.my[root]; t.batch_opp[slot] = t.opp[root];
                } else {
                    atomicAdd(t.batch_n, -1);
                    atomicExch(&t.node_state[root], 0);
                }
            }
        }
        return;
    }

    int*     p_nodes = s_pn[wid];
    uint8_t* p_edges = s_pe[wid];
    const int root_done = ptx_ldcg_i32(&t.node_done[root]);
    const int eff_B     = min(B_target, max(12, (root_done >> 2) + 12));
    const int max_tries = eff_B * 5 + 48;

    for (;;) {
        int go = 0;
        if (lane == 0) {
            const int bn = ptx_ldcg_i32(t.batch_n);
            const int ts = ptx_ldcg_i32(t.total_sims);
            if (bn < eff_B && (max_sims <= 0 || (ts + bn) < max_sims)) {
                if (atomicAdd(t.sel_tries, 1) < max_tries) go = 1;
            }
        }
        go = __shfl_sync(0xffffffffu, go, 0);
        if (!go) break;

        int cur = root;
        int depth = 0;
        int abort_flag = 0;

        while (depth < kMaxDepth) {
            const int st = ptx_ldcg_i32(&t.node_state[cur]);
            if (st != 2 || ptx_ldcg_u8(&t.is_term[cur])) break;

            const int nm     = int(ptx_ldcg_u8(&t.num_moves[cur]));
            const int tot_n  = ptx_ldcg_i32(&t.node_n[cur]);
            const int done_n = ptx_ldcg_i32(&t.node_done[cur]);
            const float pq   = (done_n > 0) ? (ptx_ldcg_f32(&t.node_w[cur]) * ptx_rcp(float(done_n)))
                                            : ptx_ldcg_f32(&t.node_v[cur]);
            const float fpu    = fminf(1.0f, fmaxf(-1.0f, pq - fpu_red));
            const float sqrt_n = sqrtf(float(max(1, tot_n)));
            const size_t base  = size_t(cur) * kMaxMoves;

            float best_sc = -1e30f;
            int   best_k  = -1;
            if (lane < nm) {
                const uint4 raw = ptx_ldcg_u4(&t.edges[base + lane]);
                const float pr = __uint_as_float(raw.x), ew = __uint_as_float(raw.y);
                const int   en = int(raw.z), evl = int(raw.w);
                const int   nv = en + evl;
                const float q  = (en > 0) ? ((ew - vl_weight * float(evl)) * ptx_rcp(float(nv))) : ((evl > 0) ? -1.0f : fpu);
                best_sc = q + c_puct * pr * sqrt_n * ptx_rcp(1.0f + float(nv));
                best_k  = lane;
            }
            if (lane + 32 < nm) {
                const int k2 = lane + 32;
                const uint4 raw = ptx_ldcg_u4(&t.edges[base + k2]);
                const float pr = __uint_as_float(raw.x), ew = __uint_as_float(raw.y);
                const int   en = int(raw.z), evl = int(raw.w);
                const int   nv = en + evl;
                const float q  = (en > 0) ? ((ew - vl_weight * float(evl)) * ptx_rcp(float(nv))) : ((evl > 0) ? -1.0f : fpu);
                const float sc2 = q + c_puct * pr * sqrt_n * ptx_rcp(1.0f + float(nv));
                if (sc2 > best_sc) { best_sc = sc2; best_k = k2; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float o_sc = __shfl_xor_sync(0xffffffffu, best_sc, off);
                const int   o_k  = __shfl_xor_sync(0xffffffffu, best_k,  off);
                if (o_sc > best_sc || (o_sc == best_sc && o_k < best_k)) { best_sc = o_sc; best_k = o_k; }
            }
            const int chosen = __shfl_sync(0xffffffffu, best_k, 0);
            if (chosen < 0) { abort_flag = 1; break; }

            int nxt = -1;
            int init_child = 0;
            uint64_t nm_bb = 0ULL, no_bb = 0ULL;
            if (lane == 0) {
                p_nodes[depth] = cur;
                p_edges[depth] = uint8_t(chosen);
                const size_t eidx = base + chosen;
                atomicAdd(&t.edges[eidx].vl, 1);
                atomicAdd(&t.node_n[cur], 1);

                nxt = ptx_ldcg_i32(&t.child[eidx]);
                if (nxt == -1) {
                    const int prev = atomicCAS(&t.child[eidx], -1, -2);
                    if (prev == -1) {
                        const int nc = atomicAdd(&t.node_cnt[0], 1);
                        if (nc < kMaxNodes) {
                            nxt = nc;
                            init_child = 1;
                            const uint64_t cm = ptx_ldcg_u64(&t.my[cur]), co = ptx_ldcg_u64(&t.opp[cur]);
                            const int mv = int(ptx_ldcg_u8(&t.moves[eidx]));
                            if (mv == 64) { nm_bb = co; no_bb = cm; }
                            else {
                                const uint64_t fl = d_flips_only(cm, co, mv);
                                nm_bb = co & ~fl;
                                no_bb = cm | (1ULL << mv) | fl;
                            }
                        } else {
                            atomicExch(&t.child[eidx], -1);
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
            abort_flag = __shfl_sync(0xffffffffu, abort_flag, 0);
            if (abort_flag) { ++depth; break; }
            init_child = __shfl_sync(0xffffffffu, init_child, 0);
            nxt        = __shfl_sync(0xffffffffu, nxt,        0);
            if (init_child) {
                nm_bb = __shfl_sync(0xffffffffu, nm_bb, 0);
                no_bb = __shfl_sync(0xffffffffu, no_bb, 0);
                d_init_node_warp(t, nxt, nm_bb, no_bb, lane);
                if (lane == 0) {
                    __threadfence();
                    atomicExch(&t.child[base + chosen], nxt);
                }
                __syncwarp();
            }
            cur = nxt;
            ++depth;
        }

        int cache_hit_h = -1;
        float cache_val = 0.0f;
        if (lane == 0) {
            if (abort_flag) {
                for (int d = depth - 1; d >= 0; --d) {
                    const size_t eidx = size_t(p_nodes[d]) * kMaxMoves + p_edges[d];
                    atomicAdd(&t.edges[eidx].vl, -1);
                    atomicAdd(&t.node_n[p_nodes[d]], -1);
                }
            } else if (ptx_ldcg_u8(&t.is_term[cur])) {
                float v = ptx_ldcg_f32(&t.term_val[cur]);
                atomicAdd(&t.node_done[cur], 1);
                atomicAdd(&t.node_w[cur], v);
                for (int d = depth - 1; d >= 0; --d) {
                    v = -v;
                    const int pn = p_nodes[d];
                    const size_t eidx = size_t(pn) * kMaxMoves + p_edges[d];
                    atomicAdd(&t.edges[eidx].vl, -1);
                    atomicAdd(&t.edges[eidx].n,   1);
                    atomicAdd(&t.edges[eidx].w,   v);
                    atomicAdd(&t.node_done[pn],   1);
                    atomicAdd(&t.node_w[pn],      v);
                }
                atomicAdd(t.total_sims, 1);
            } else {
                const int prev = atomicCAS(&t.node_state[cur], 0, 1);
                if (prev == 0) {
                    const uint64_t lm = ptx_ldcg_u64(&t.my[cur]), lo = ptx_ldcg_u64(&t.opp[cur]);
                    const uint32_t h  = d_hash_board(lm, lo);
                    if (ptx_ldcg_u64(&t.cache[h].my) == lm && ptx_ldcg_u64(&t.cache[h].opp) == lo && (lm | lo) != 0ULL) {
                        cache_hit_h = int(h);
                        cache_val   = ptx_ldcg_f32(&t.cache[h].val);
                    } else {
                        const int slot = atomicAdd(t.batch_n, 1);
                        if (slot < eff_B) {
                            t.leaf_node[slot] = cur;
                            t.path_len[slot]  = depth;
                            for (int d = 0; d < depth; ++d) {
                                t.path_node[slot * kMaxDepth + d] = p_nodes[d];
                                t.path_edge[slot * kMaxDepth + d] = p_edges[d];
                            }
                            t.batch_my[slot]  = lm;
                            t.batch_opp[slot] = lo;
                        } else {
                            atomicAdd(t.batch_n, -1);
                            atomicExch(&t.node_state[cur], 0);
                            for (int d = depth - 1; d >= 0; --d) {
                                const size_t eidx = size_t(p_nodes[d]) * kMaxMoves + p_edges[d];
                                atomicAdd(&t.edges[eidx].vl, -1);
                                atomicAdd(&t.node_n[p_nodes[d]], -1);
                            }
                        }
                    }
                } else {
                    for (int d = depth - 1; d >= 0; --d) {
                        const size_t eidx = size_t(p_nodes[d]) * kMaxMoves + p_edges[d];
                        atomicAdd(&t.edges[eidx].vl, -1);
                        atomicAdd(&t.node_n[p_nodes[d]], -1);
                    }
                }
            }
        }
        cache_hit_h = __shfl_sync(0xffffffffu, cache_hit_h, 0);
        if (cache_hit_h >= 0) {
            cache_val = __shfl_sync(0xffffffffu, cache_val, 0);
            d_expand_from_logits_warp(t, cur, t.cache[cache_hit_h].logits, cache_val, lane, inv_pol_temp);
            if (lane == 0) {
                float v = cache_val;
                atomicAdd(&t.node_done[cur], 1);
                atomicAdd(&t.node_w[cur], v);
                for (int d = depth - 1; d >= 0; --d) {
                    v = -v;
                    const int pn = p_nodes[d];
                    const size_t eidx = size_t(pn) * kMaxMoves + p_edges[d];
                    atomicAdd(&t.edges[eidx].vl, -1);
                    atomicAdd(&t.edges[eidx].n,   1);
                    atomicAdd(&t.edges[eidx].w,   v);
                    atomicAdd(&t.node_done[pn],   1);
                    atomicAdd(&t.node_w[pn],      v);
                }
                atomicAdd(t.total_sims, 1);
                atomicAdd(t.cache_hits, 1);
            }
        }
    }
}

// =============================================================================
// MULTI-TREE ROOT-PARALLEL COHERENT PUCT SELECTION (<<<T, sel_warps*32>>>, T=1..4 SMs!)
// Each tree tr runs on its own SM with lower VL (B/T) + shared 1M GPU eval cache!
// =============================================================================
__global__ void __launch_bounds__(1024, 1) k_mcts_select_parallel(GpuMctsTree t, int B_target, float c_puct, float vl_weight, float fpu_red, float inv_pol_temp) {
    const int tr = blockIdx.x;
    if (tr >= t.num_trees) return;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (*t.done_flag) return;
    const int root = t.root_id[tr];
    const int stride = kMaxNodes / t.num_trees;
    const int node_lim = (tr + 1) * stride;
    const int max_sims = *t.max_sims_d;

    // Diversified exploration across parallel trees (deep main-line + wide refutation search!)
    float c_puct_tr = c_puct;
    float fpu_tr    = fpu_red;
    if (t.num_trees == 2) {
        c_puct_tr = c_puct * ((tr == 0) ? 0.90f : 1.15f);
        fpu_tr    = fmaxf(0.05f, fpu_red + ((tr == 0) ? -0.03f : 0.03f));
    } else if (t.num_trees >= 4) {
        static constexpr float kCm[4] = {0.82f, 0.96f, 1.12f, 1.28f};
        static constexpr float kFd[4] = {-0.04f, -0.01f, 0.02f, 0.05f};
        c_puct_tr = c_puct * kCm[tr & 3];
        fpu_tr    = fmaxf(0.05f, fpu_red + kFd[tr & 3]);
    }

    __shared__ int     s_root_unexp;
    __shared__ int     s_tries;
    __shared__ int     s_tree_bn;
    __shared__ int     s_pn[32][kMaxDepth];
    __shared__ uint8_t s_pe[32][kMaxDepth];
    if (threadIdx.x == 0) {
        s_root_unexp = (ptx_ldcg_i32(&t.node_state[root]) == 0 && ptx_ldcg_u8(&t.is_term[root]) == 0) ? 1 : 0;
        s_tries = 0;
        s_tree_bn = 0;
    }
    __syncthreads();
    if (s_root_unexp) {
        if (threadIdx.x == 0) {
            if (atomicCAS(&t.node_state[root], 0, 1) == 0) {
                const int slot = atomicAdd(t.batch_n, 1);
                if (slot >= 0 && slot < min(B_target, kMaxBatch)) {
                    t.leaf_node[slot] = root; t.path_len[slot] = 0;
                    t.batch_my[slot] = ptx_ldcg_u64(&t.my[root]);
                    t.batch_opp[slot] = ptx_ldcg_u64(&t.opp[root]);
                } else {
                    atomicAdd(t.batch_n, -1);
                    atomicExch(&t.node_state[root], 0);
                }
            }
        }
        return;
    }

    int*     p_nodes = s_pn[wid];
    uint8_t* p_edges = s_pe[wid];
    const int root_done = *reinterpret_cast<volatile int32_t*>(&t.node_done[root]);
    const int B_tree    = max(1, B_target / t.num_trees);
    const int eff_B     = min(B_tree, max(12, (root_done >> 2) + 12));
    const int max_tries = eff_B * ((t.num_trees >= 4) ? 10 : ((t.num_trees >= 2) ? 7 : 4)) + 48;

    for (;;) {
        int go = 0;
        if (lane == 0) {
            const int tbn = *reinterpret_cast<volatile int32_t*>(&s_tree_bn);
            const int bn  = *reinterpret_cast<volatile int32_t*>(t.batch_n);
            const int ts  = *reinterpret_cast<volatile int32_t*>(t.total_sims);
            if (tbn < eff_B && bn < B_target && (max_sims <= 0 || (ts + bn) < max_sims)) {
                if (atomicAdd(&s_tries, 1) < max_tries) go = 1;
            }
        }
        go = __shfl_sync(0xffffffffu, go, 0);
        if (!go) break;

        int cur = root;
        int depth = 0;
        int abort_flag = 0;

        while (depth < kMaxDepth) {
            const int st = *reinterpret_cast<volatile int32_t*>(&t.node_state[cur]);
            if (st != 2 || t.is_term[cur]) break;

            const int nm     = int(t.num_moves[cur]);
            const int tot_n  = *reinterpret_cast<volatile int32_t*>(&t.node_n[cur]);
            const int done_n = *reinterpret_cast<volatile int32_t*>(&t.node_done[cur]);
            const float pq   = (done_n > 0) ? (*reinterpret_cast<volatile float*>(&t.node_w[cur]) * ptx_rcp(float(done_n)))
                                            : (*reinterpret_cast<volatile float*>(&t.node_v[cur]));
            const float fpu    = fminf(1.0f, fmaxf(-1.0f, pq - fpu_tr));
            const float sqrt_n = sqrtf(float(max(1, tot_n)));
            const size_t base  = size_t(cur) * kMaxMoves;
            const bool is_root_div = (cur == root && t.num_trees > 1);

            float best_sc = -1e30f;
            int   best_k  = -1;
            if (lane < nm) {
                const uint4 raw = ptx_ldcg_u4(&t.edges[base + lane]);
                float pr = __uint_as_float(raw.x);
                if (is_root_div) pr *= 1.0f + 0.025f * (float(((tr * 19 + lane * 31 + 7) & 15) - 7.5f) * (1.0f / 7.5f));
                const float ew = __uint_as_float(raw.y);
                const int   en = int(raw.z), evl = int(raw.w);
                const int nv = en + evl;
                const float q = (en > 0) ? ((ew - vl_weight * float(evl)) * ptx_rcp(float(nv))) : ((evl > 0) ? -1.0f : fpu);
                best_sc = q + c_puct_tr * pr * sqrt_n * ptx_rcp(1.0f + float(nv));
                best_k  = lane;
            }
            if (lane + 32 < nm) {
                const int k2 = lane + 32;
                const uint4 raw = ptx_ldcg_u4(&t.edges[base + k2]);
                float pr = __uint_as_float(raw.x);
                if (is_root_div) pr *= 1.0f + 0.025f * (float(((tr * 19 + k2 * 31 + 7) & 15) - 7.5f) * (1.0f / 7.5f));
                const float ew = __uint_as_float(raw.y);
                const int   en = int(raw.z), evl = int(raw.w);
                const int nv = en + evl;
                const float q = (en > 0) ? ((ew - vl_weight * float(evl)) * ptx_rcp(float(nv))) : ((evl > 0) ? -1.0f : fpu);
                const float sc2 = q + c_puct_tr * pr * sqrt_n * ptx_rcp(1.0f + float(nv));
                if (sc2 > best_sc) { best_sc = sc2; best_k = k2; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float o_sc = __shfl_xor_sync(0xffffffffu, best_sc, off);
                const int   o_k  = __shfl_xor_sync(0xffffffffu, best_k,  off);
                if (o_sc > best_sc || (o_sc == best_sc && o_k < best_k)) { best_sc = o_sc; best_k = o_k; }
            }
            const int chosen = __shfl_sync(0xffffffffu, best_k, 0);
            if (chosen < 0) { abort_flag = 1; break; }

            int nxt = -1;
            int init_child = 0;
            uint64_t nm_bb = 0ULL, no_bb = 0ULL;
            if (lane == 0) {
                p_nodes[depth] = cur;
                p_edges[depth] = uint8_t(chosen);
                const size_t eidx = base + chosen;
                atomicAdd(&t.edges[eidx].vl, 1);
                atomicAdd(&t.node_n[cur], 1);

                nxt = *reinterpret_cast<volatile int32_t*>(&t.child[eidx]);
                if (nxt == -1) {
                    const int prev = atomicCAS(&t.child[eidx], -1, -2);
                    if (prev == -1) {
                        const int nc = atomicAdd(&t.node_cnt[tr], 1);
                        if (nc < node_lim) {
                            nxt = nc;
                            init_child = 1;
                            const uint64_t cm = ptx_ldcg_u64(&t.my[cur]), co = ptx_ldcg_u64(&t.opp[cur]);
                            const int mv = int(ptx_ldcg_u8(&t.moves[eidx]));
                            if (mv == 64) { nm_bb = co; no_bb = cm; }
                            else {
                                const uint64_t fl = d_flips_only(cm, co, mv);
                                nm_bb = co & ~fl;
                                no_bb = cm | (1ULL << mv) | fl;
                            }
                        } else {
                            atomicExch(&t.child[eidx], -1);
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
            abort_flag = __shfl_sync(0xffffffffu, abort_flag, 0);
            if (abort_flag) { ++depth; break; }
            init_child = __shfl_sync(0xffffffffu, init_child, 0);
            nxt        = __shfl_sync(0xffffffffu, nxt,        0);
            if (init_child) {
                nm_bb = __shfl_sync(0xffffffffu, nm_bb, 0);
                no_bb = __shfl_sync(0xffffffffu, no_bb, 0);
                d_init_node_warp(t, nxt, nm_bb, no_bb, lane);
                if (lane == 0) {
                    // Child/node init is visible across SMs; use global fence
                    // just like the single-tree selector.
                    __threadfence();
                    atomicExch(&t.child[base + chosen], nxt);
                }
                __syncwarp();
            }
            cur = nxt;
            ++depth;
        }

        // Check terminal / shared 1M cache hit / queue batch slot (warp-parallel on cache hit!)
        int cache_hit_h = -1;
        float cache_val = 0.0f;
        if (lane == 0) {
            if (abort_flag) {
                for (int d = depth - 1; d >= 0; --d) {
                    const size_t eidx = size_t(p_nodes[d]) * kMaxMoves + p_edges[d];
                    atomicAdd(&t.edges[eidx].vl, -1);
                    atomicAdd(&t.node_n[p_nodes[d]], -1);
                }
            } else if (ptx_ldcg_u8(&t.is_term[cur])) {
                float v = ptx_ldcg_f32(&t.term_val[cur]);
                atomicAdd(&t.node_done[cur], 1);
                atomicAdd(&t.node_w[cur], v);
                for (int d = depth - 1; d >= 0; --d) {
                    v = -v;
                    const int pn = p_nodes[d];
                    const size_t eidx = size_t(pn) * kMaxMoves + p_edges[d];
                    atomicAdd(&t.edges[eidx].vl, -1);
                    atomicAdd(&t.edges[eidx].n,   1);
                    atomicAdd(&t.edges[eidx].w,   v);
                    atomicAdd(&t.node_done[pn],   1);
                    atomicAdd(&t.node_w[pn],      v);
                }
                atomicAdd(t.total_sims, 1);
            } else {
                const int prev = atomicCAS(&t.node_state[cur], 0, 1);
                if (prev == 0) {
                    const uint64_t lm = ptx_ldcg_u64(&t.my[cur]), lo = ptx_ldcg_u64(&t.opp[cur]);
                    const uint32_t h  = d_hash_board(lm, lo);
                    if (ptx_ldcg_u64(&t.cache[h].my) == lm && ptx_ldcg_u64(&t.cache[h].opp) == lo && (lm | lo) != 0ULL) {
                        cache_hit_h = int(h);
                        cache_val   = ptx_ldcg_f32(&t.cache[h].val);
                    } else {
                        const int local_s = atomicAdd(&s_tree_bn, 1);
                        if (local_s < eff_B) {
                            const int slot = atomicAdd(t.batch_n, 1);
                            if (slot < B_target) {
                                t.leaf_node[slot] = cur;
                                t.path_len[slot]  = depth;
                                for (int d = 0; d < depth; ++d) {
                                    t.path_node[slot * kMaxDepth + d] = p_nodes[d];
                                    t.path_edge[slot * kMaxDepth + d] = p_edges[d];
                                }
                                t.batch_my[slot]  = lm;
                                t.batch_opp[slot] = lo;
                            } else {
                                atomicAdd(t.batch_n, -1);
                                atomicAdd(&s_tree_bn, -1);
                                atomicExch(&t.node_state[cur], 0);
                                for (int d = depth - 1; d >= 0; --d) {
                                    const size_t eidx = size_t(p_nodes[d]) * kMaxMoves + p_edges[d];
                                    atomicAdd(&t.edges[eidx].vl, -1);
                                    atomicAdd(&t.node_n[p_nodes[d]], -1);
                                }
                            }
                        } else {
                            atomicAdd(&s_tree_bn, -1);
                            atomicExch(&t.node_state[cur], 0);
                            for (int d = depth - 1; d >= 0; --d) {
                                const size_t eidx = size_t(p_nodes[d]) * kMaxMoves + p_edges[d];
                                atomicAdd(&t.edges[eidx].vl, -1);
                                atomicAdd(&t.node_n[p_nodes[d]], -1);
                            }
                        }
                    }
                } else {
                    for (int d = depth - 1; d >= 0; --d) {
                        const size_t eidx = size_t(p_nodes[d]) * kMaxMoves + p_edges[d];
                        atomicAdd(&t.edges[eidx].vl, -1);
                        atomicAdd(&t.node_n[p_nodes[d]], -1);
                    }
                }
            }
        }
        cache_hit_h = __shfl_sync(0xffffffffu, cache_hit_h, 0);
        if (cache_hit_h >= 0) {
            cache_val = __shfl_sync(0xffffffffu, cache_val, 0);
            d_expand_from_logits_warp(t, cur, t.cache[cache_hit_h].logits, cache_val, lane, inv_pol_temp);
            if (lane == 0) {
                float v = cache_val;
                atomicAdd(&t.node_done[cur], 1);
                atomicAdd(&t.node_w[cur], v);
                for (int d = depth - 1; d >= 0; --d) {
                    v = -v;
                    const int pn = p_nodes[d];
                    const size_t eidx = size_t(pn) * kMaxMoves + p_edges[d];
                    atomicAdd(&t.edges[eidx].vl, -1);
                    atomicAdd(&t.edges[eidx].n,   1);
                    atomicAdd(&t.edges[eidx].w,   v);
                    atomicAdd(&t.node_done[pn],   1);
                    atomicAdd(&t.node_w[pn],      v);
                }
                atomicAdd(t.total_sims, 1);
                atomicAdd(t.cache_hits, 1);
            }
        }
    }
}

// Parallel Expand (Warp 0) + Coalesced Cache Store + Parallel Backprop (Warp 1) (<<<max_B, 64>>>)
__global__ void k_mcts_expand_backprop_parallel(GpuMctsTree t, const float* d_logits, const float* d_val, float inv_pol_temp) {
    const int b = blockIdx.x, tid = threadIdx.x;
    const int bn = *t.batch_n;
    if (b == 0 && tid == 0 && bn > 0) {
        *t.batch_cnt += 1;
        *t.batch_sum += bn;
    }
    if (b >= bn) return;
    const int nid = t.leaf_node[b];
    const float* lg = d_logits + b * 65;
    const float val = d_val[b];

    __shared__ int s_got_lock;
    const bool need_exp = (!t.is_term[nid] && t.node_state[nid] == 1);
    if (need_exp) {
        const uint64_t lm = t.my[nid], lo = t.opp[nid];
        const uint32_t h  = d_hash_board(lm, lo);
        if (tid == 0) s_got_lock = (atomicCAS(&t.cache_lock[h], 0u, 1u) == 0u) ? 1 : 0;
        __syncthreads();
        if (s_got_lock) {
            t.cache[h].logits[tid] = lg[tid];
            if (tid == 0) { t.cache[h].logits[64] = lg[64]; t.cache[h].val = val; }
            __syncthreads();
            if (tid == 0) { __threadfence(); t.cache[h].my = lm; t.cache[h].opp = lo; __threadfence(); atomicExch(&t.cache_lock[h], 0u); }
        }
        if (tid < 32) d_expand_from_logits_warp(t, nid, lg, val, tid, inv_pol_temp);
    }
    // Warp 1 (tid == 32) runs backprop CONCURRENTLY with Warp 0's softmax expand!
    if (tid == 32) {
        const int plen = t.path_len[b];
        float v = val;
        atomicAdd(&t.node_done[nid], 1);
        atomicAdd(&t.node_w[nid], v);
        for (int d = plen - 1; d >= 0; --d) {
            v = -v;
            const int pn = t.path_node[b * kMaxDepth + d];
            const int pe = int(t.path_edge[b * kMaxDepth + d]);
            const size_t eidx = size_t(pn) * kMaxMoves + pe;
            atomicAdd(&t.edges[eidx].vl, -1);
            atomicAdd(&t.edges[eidx].n,   1);
            atomicAdd(&t.edges[eidx].w,   v);
            atomicAdd(&t.node_done[pn],   1);
            atomicAdd(&t.node_w[pn],      v);
        }
        atomicAdd(t.total_sims, 1);
    }
}

__global__ void k_mcts_root_snap(GpuMctsTree t) {
    if (threadIdx.x != 0) return;
    const int root0 = t.root_id[0];
    const int nm = int(t.num_moves[root0]);
    int n1 = -1, n2 = -1, r_done = 0;
    float q1 = 0.0f, q2 = 0.0f;
    for (int tr = 0; tr < t.num_trees; ++tr) r_done += t.node_done[t.root_id[tr]];
    for (int k = 0; k < nm; ++k) {
        int en = 0; float ew = 0.0f;
        for (int tr = 0; tr < t.num_trees; ++tr) {
            const GpuEdge e = t.edges[size_t(t.root_id[tr]) * kMaxMoves + k];
            en += e.n; ew += e.w;
        }
        const float q = (en > 0) ? (ew / float(en)) : -2.0f;
        if (en > n1 || (en == n1 && q > q1)) {
            n2 = n1; q2 = q1;
            n1 = en; q1 = q;
        } else if (en > n2 || (en == n2 && q > q2)) {
            n2 = en; q2 = q;
        }
    }
    GpuRootSnap s{};
    s.top1_n = max(0, n1); s.top2_n = max(0, n2);
    s.root_n = r_done; s.total_sims = *t.total_sims;
    s.top1_q = q1; s.top2_q = q2;
    *t.snap = s;
}

__global__ void k_mcts_pick_best(GpuMctsTree t, int use_lcb) {
    if (threadIdx.x != 0) return;
    const int root0 = t.root_id[0];
    const int nm = int(t.num_moves[root0]);
    if (nm <= 0) { *t.best_move = -1; *t.root_q = t.term_val[root0]; *t.pv_len = 0; return; }
    int tot_n[kMaxMoves];
    float tot_w[kMaxMoves];
    int max_n = 0;
    for (int k = 0; k < nm; ++k) {
        int en = 0; float ew = 0.0f;
        for (int tr = 0; tr < t.num_trees; ++tr) {
            const GpuEdge e = t.edges[size_t(t.root_id[tr]) * kMaxMoves + k];
            en += e.n; ew += e.w;
        }
        tot_n[k] = en; tot_w[k] = ew;
        max_n = max(max_n, en);
    }
    int best_k = 0, best_n = -1;
    float best_q = -1e30f;
    if (max_n <= 0) {
        float best_p = -1e30f;
        for (int k = 0; k < nm; ++k) {
            const float pr = t.edges[size_t(root0) * kMaxMoves + k].prior;
            if (pr > best_p) { best_p = pr; best_k = k; }
        }
        best_q = t.node_v[root0];
    } else if (use_lcb) {
        const int min_n = max(1, max_n >> 2);
        float best_lcb = -1e30f;
        for (int k = 0; k < nm; ++k) {
            if (tot_n[k] < min_n) continue;
            const float q = tot_w[k] / float(tot_n[k]);
            const float lcb = q - 1.25f * rsqrtf(float(tot_n[k]));
            if (lcb > best_lcb || (lcb == best_lcb && tot_n[k] > best_n)) {
                best_lcb = lcb; best_q = q; best_n = tot_n[k]; best_k = k;
            }
        }
    } else {
        for (int k = 0; k < nm; ++k) {
            const float pr = t.edges[size_t(root0) * kMaxMoves + k].prior;
            const float q = (tot_n[k] > 0) ? (tot_w[k] / float(tot_n[k])) : (-1e6f + pr);
            if (tot_n[k] > best_n || (tot_n[k] == best_n && q > best_q)) { best_n = tot_n[k]; best_q = q; best_k = k; }
        }
    }
    const int mv = int(t.moves[size_t(root0) * kMaxMoves + best_k]);
    *t.best_move = (mv == 64) ? -1 : mv;
    *t.root_q    = best_q;
    // Extract up to 8-ply Principal Variation from tree 0
    int pvl = 0;
    t.pv_moves[pvl++] = (mv == 64) ? -1 : mv;
    int cur = t.child[size_t(root0) * kMaxMoves + best_k];
    while (cur >= 0 && cur < kMaxNodes && pvl < 8) {
        const int cnm = int(t.num_moves[cur]);
        if (cnm <= 0) break;
        int ck = -1, cn = 0;
        for (int k = 0; k < cnm; ++k) {
            const int en = t.edges[size_t(cur) * kMaxMoves + k].n;
            if (en > cn) { cn = en; ck = k; }
        }
        if (ck < 0) break;
        const int cmv = int(t.moves[size_t(cur) * kMaxMoves + ck]);
        t.pv_moves[pvl++] = (cmv == 64) ? -1 : cmv;
        cur = t.child[size_t(cur) * kMaxMoves + ck];
    }
    *t.pv_len = pvl;
}

// =============================================================================
// GPU-MCTS Searcher (CUDA Graph batches + explicit host-side sync/readback)
// =============================================================================
class MarsGpuMctsEngine {
public:
    MarsGpuWeights W;
    GpuMctsTree    T;
    int max_B = 64;
    int num_trees = 1;
    int sel_sms = 128;
    int sel_wpb = 0;
    int graph_steps = 8;  // configurable select->eval->backprop cycles per graph launch (>=1)
    float c_puct = 1.25f;
    float vl_weight = 1.0f;
    float fpu_red = 0.15f;
    float inv_pol_temp = 1.0f;
    float mar_blend = 0.0f;
    float mar_scale = 8.5f;

    cudaStream_t     stream = nullptr;
    cudaGraph_t      graph  = nullptr;
    cudaGraphExec_t  gexec  = nullptr;
    cudaGraph_t      fwd_graph = nullptr;
    cudaGraphExec_t  fwd_exec  = nullptr;
    int              graph_max_sims = 0;

    // Pinned host buffers for batched GPU-AZ self-play evals and small seeding calls.
    // Both host and device capacities are clamped to kMaxBatch in this engine.
    uint64_t *h_fb_my = nullptr, *h_fb_opp = nullptr;
    int32_t  *h_fb_n  = nullptr;
    float    *h_fb_logits = nullptr, *h_fb_val = nullptr;

    std::vector<void*> owned_dev;
    std::vector<void*> owned_host;

    // Device inference scratch buffers (Head-Major uint2 [B, 24, 64] FP16 states + 4B packed gcode!)
    float    *d_ded_feat = nullptr, *d_phi = nullptr;
    uint32_t *d_gcode    = nullptr;
    uint64_t *d_leg_my   = nullptr, *d_leg_opp = nullptr;
    uint2    *d_S0 = nullptr, *d_Scur = nullptr, *d_Smid = nullptr, *d_Sout = nullptr;
    float    *d_ax_s0[kStages]{};
    float    *d_logits = nullptr, *d_val = nullptr;

    // Pinned host tiny control buffers
    int32_t *h_best_mv = nullptr, *h_sims = nullptr, *h_hits = nullptr, *h_ncnt = nullptr, *h_pv = nullptr, *h_pv_len = nullptr;
    int32_t *h_done = nullptr, *h_bcnt = nullptr, *h_bsum = nullptr;
    float   *h_root_q  = nullptr;
    GpuRootSnap *h_snap = nullptr;

    static int ClampBatch(int b) { return std::clamp(b, 1, kMaxBatch); }
    static int ClampTrees(int t, int b) { return std::clamp(t, 1, std::max(1, std::min(kMaxTrees, ClampBatch(b)))); }

    MarsGpuMctsEngine(const std::string& ckpt_path, int batch_size = 64, int g_steps = 8,
                      float cpuct = 1.25f, float vlw = 1.0f, float fpu_r = 0.15f, float pol_t = 1.0f,
                      float m_blend = 0.0f, float m_scale = 8.5f, int n_trees = 1, int n_sel_sms = 128, int n_sel_wpb = 0)
        : max_B(ClampBatch(batch_size)),
          num_trees(ClampTrees(n_trees, batch_size)),
          sel_sms(std::clamp(n_sel_sms, 1, 128)),
          sel_wpb(std::clamp(n_sel_wpb, 0, 16)),
          graph_steps(std::clamp(g_steps, 1, 1024)),
          c_puct(std::isfinite(cpuct) && cpuct >= 0.0f ? cpuct : 1.25f),
          vl_weight(std::isfinite(vlw) && vlw >= 0.0f ? vlw : 1.0f),
          fpu_red(std::isfinite(fpu_r) ? fpu_r : 0.15f),
          inv_pol_temp(1.0f / std::max(0.1f, std::isfinite(pol_t) ? pol_t : 1.0f)),
          mar_blend(std::isfinite(m_blend) ? std::clamp(m_blend, 0.0f, 1.0f) : 0.0f),
          mar_scale(std::isfinite(m_scale) && m_scale > 0.0f ? m_scale : 8.5f) {
        W.LoadFromCkpt(ckpt_path);
        T.num_trees = num_trees;
        T.Alloc();
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaFuncSetAttribute(k_mars_react_llg_ptx<48, 48, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        CUDA_CHECK(cudaFuncSetAttribute(k_mars_react_llg_ptx<48, 48, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        CUDA_CHECK(cudaFuncSetAttribute(k_mars_react_llg_ptx<56, 64, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        CUDA_CHECK(cudaFuncSetAttribute(k_mars_react_llg_ptx<56, 64, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        CUDA_CHECK(cudaFuncSetAttribute(k_mars_v4_macro_readout_fused_ptx<16, 0, 0, 4, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        CUDA_CHECK(cudaFuncSetAttribute(k_mars_v4_macro_readout_fused_ptx<16, 1, 1, 6, 6>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        CUDA_CHECK(cudaFuncSetAttribute(k_mars_v4_macro_readout_fused_ptx<20, 2, 2, 6, 6>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        CUDA_CHECK(cudaFuncSetAttribute(k_mars_v4_macro_readout_fused_ptx<16, 3, 3, 4, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));

        auto dev_alloc = [&](auto** pp, size_t bytes) {
            CUDA_CHECK(cudaMalloc(pp, bytes));
            owned_dev.push_back(static_cast<void*>(*pp));
        };
        auto host_alloc = [&](auto** pp, size_t bytes) {
            CUDA_CHECK(cudaMallocHost(pp, bytes));
            owned_host.push_back(static_cast<void*>(*pp));
            std::memset(static_cast<void*>(*pp), 0, bytes);
        };
        const size_t M = size_t(max_B) * 64;
        const size_t HM = size_t(max_B) * kH * 64;
        dev_alloc(&d_ded_feat, M * kHopfFeats * 4);
        dev_alloc(&d_phi,      size_t(max_B) * kPhaseDim * 4);
        dev_alloc(&d_gcode,    M * 4 * sizeof(uint32_t));
        dev_alloc(&d_leg_my,   size_t(max_B) * sizeof(uint64_t));
        dev_alloc(&d_leg_opp,  size_t(max_B) * sizeof(uint64_t));
        dev_alloc(&d_S0,       HM * sizeof(uint2));
        dev_alloc(&d_Scur,     HM * sizeof(uint2));
        dev_alloc(&d_Smid,     HM * sizeof(uint2));
        dev_alloc(&d_Sout,     HM * sizeof(uint2));
        for (int st = 0; st < kStages; ++st) dev_alloc(&d_ax_s0[st], M * kRax * 4);
        dev_alloc(&d_logits,   size_t(max_B) * 65 * 4);
        dev_alloc(&d_val,      size_t(max_B) * 4);

        const size_t fb_cap = size_t(std::max(max_B, kMaxMoves + 1));
        host_alloc(&h_best_mv, 4);
        host_alloc(&h_pv, 8 * 4);
        host_alloc(&h_pv_len, 4);
        host_alloc(&h_sims,    4);
        host_alloc(&h_hits,    4);
        host_alloc(&h_ncnt,    size_t(kMaxTrees) * 4);
        host_alloc(&h_done,    4);
        host_alloc(&h_bcnt,    4);
        host_alloc(&h_bsum,    4);
        host_alloc(&h_root_q,  4);
        host_alloc(&h_snap,    sizeof(GpuRootSnap));
        host_alloc(&h_fb_my,     fb_cap * 8);
        host_alloc(&h_fb_opp,    fb_cap * 8);
        host_alloc(&h_fb_n,      4);
        host_alloc(&h_fb_logits, fb_cap * 65 * 4);
        host_alloc(&h_fb_val,    fb_cap * 4);
    }

    ~MarsGpuMctsEngine() {
        if (gexec)     { cudaGraphExecDestroy(gexec);     gexec = nullptr; }
        if (graph)     { cudaGraphDestroy(graph);         graph = nullptr; }
        if (fwd_exec)  { cudaGraphExecDestroy(fwd_exec);  fwd_exec = nullptr; }
        if (fwd_graph) { cudaGraphDestroy(fwd_graph);     fwd_graph = nullptr; }
        if (stream)    { cudaStreamDestroy(stream);       stream = nullptr; }
        for (void* p : owned_dev) if (p) cudaFree(p);
        owned_dev.clear();
        for (void* p : owned_host) if (p) cudaFreeHost(p);
        owned_host.clear();
    }
    MarsGpuMctsEngine(const MarsGpuMctsEngine&) = delete;
    MarsGpuMctsEngine& operator=(const MarsGpuMctsEngine&) = delete;

    void LaunchReact(cudaStream_t s, int st, const uint2* mid_in, uint2* out_buf) {
        if (MARS_REACT_BPB == 2 && max_B >= 256) {
            const int g2 = (max_B + 1) / 2;
            if (W.d_hid == 48) {
                k_mars_react_llg_ptx<48, 48, 2><<<g2, 128, 0, s>>>(
                    mid_in, d_ax_s0[st], T.batch_n,
                    W.d_pin_mid_h[st], W.d_wup_h[st], W.d_bup[st],
                    W.d_wdn_h[st], W.d_bdn[st], W.d_qout_h[st], W.d_bout[st],
                    W.d_com_m[st], W.d_gam_m[st], out_buf);
            } else {
                k_mars_react_llg_ptx<56, 64, 2><<<g2, 128, 0, s>>>(
                    mid_in, d_ax_s0[st], T.batch_n,
                    W.d_pin_mid_h[st], W.d_wup_h[st], W.d_bup[st],
                    W.d_wdn_h[st], W.d_bdn[st], W.d_qout_h[st], W.d_bout[st],
                    W.d_com_m[st], W.d_gam_m[st], out_buf);
            }
        } else {
            if (W.d_hid == 48) {
                k_mars_react_llg_ptx<48, 48, 1><<<max_B, 128, 0, s>>>(
                    mid_in, d_ax_s0[st], T.batch_n,
                    W.d_pin_mid_h[st], W.d_wup_h[st], W.d_bup[st],
                    W.d_wdn_h[st], W.d_bdn[st], W.d_qout_h[st], W.d_bout[st],
                    W.d_com_m[st], W.d_gam_m[st], out_buf);
            } else {
                k_mars_react_llg_ptx<56, 64, 1><<<max_B, 128, 0, s>>>(
                    mid_in, d_ax_s0[st], T.batch_n,
                    W.d_pin_mid_h[st], W.d_wup_h[st], W.d_bup[st],
                    W.d_wdn_h[st], W.d_bdn[st], W.d_qout_h[st], W.d_bout[st],
                    W.d_com_m[st], W.d_gam_m[st], out_buf);
            }
        }
    }

    void LaunchMacroReadout(cudaStream_t s, const uint2* s_in) {
        if (W.spec_id == 4) {
            k_mars_v4_macro_readout_fused_ptx<16, 3, 3, 4, 2><<<max_B, 128, 0, s>>>(
                s_in, d_ded_feat, d_phi, T.batch_n, W.d_rmat, W.Km,
                W.d_m_type, W.d_m_mqk_log2, W.d_m_vmat, W.d_m_emacro_log2,
                W.d_m_com_a, W.d_m_gam_a, W.d_m_com_m, W.d_m_gam_m,
                W.d_m_pin_mid_h, W.d_m_pin_s0_h, W.d_m_pphi,
                W.d_m_wup_h, W.d_m_bup, W.d_m_wdn_h, W.d_m_bdn, W.d_m_qout_h, W.d_m_bout,
                W.d_vthin, W.d_vmar, W.d_wvp, W.d_wvphi, W.d_bv2,
                W.d_wmp, W.d_wmphi, W.d_bm2, W.d_wvfg, W.d_wvfb, W.d_wv2r, W.d_wm2r,
                mar_blend, mar_scale,
                W.d_wp_self_h, W.d_bpol_h, W.d_cp_qin, W.d_cp_qout, W.d_cp_e, W.d_cp_dc,
                W.d_alpha_reg, W.d_wpmfin,
                W.d_wpskip, W.d_bp1, W.d_wpfg,
                W.d_wp2, W.d_bp2, W.d_wpass, W.d_bpass,
                W.d_wleg, W.d_cleg, W.alpha_leg,
                d_logits, d_val);
        } else if (W.spec_id == 2) {
            k_mars_v4_macro_readout_fused_ptx<16, 1, 1, 6, 6><<<max_B, 128, 0, s>>>(
                s_in, d_ded_feat, d_phi, T.batch_n, W.d_rmat, W.Km,
                W.d_m_type, W.d_m_mqk_log2, W.d_m_vmat, W.d_m_emacro_log2,
                W.d_m_com_a, W.d_m_gam_a, W.d_m_com_m, W.d_m_gam_m,
                W.d_m_pin_mid_h, W.d_m_pin_s0_h, W.d_m_pphi,
                W.d_m_wup_h, W.d_m_bup, W.d_m_wdn_h, W.d_m_bdn, W.d_m_qout_h, W.d_m_bout,
                W.d_vthin, W.d_vmar, W.d_wvp, W.d_wvphi, W.d_bv2,
                W.d_wmp, W.d_wmphi, W.d_bm2, W.d_wvfg, W.d_wvfb, W.d_wv2r, W.d_wm2r,
                mar_blend, mar_scale,
                W.d_wp_self_h, W.d_bpol_h, W.d_cp_qin, W.d_cp_qout, W.d_cp_e, W.d_cp_dc,
                W.d_alpha_reg, W.d_wpmfin,
                W.d_wpskip, W.d_bp1, W.d_wpfg,
                W.d_wp2, W.d_bp2, W.d_wpass, W.d_bpass,
                W.d_wleg, W.d_cleg, W.alpha_leg,
                d_logits, d_val);
        } else if (W.spec_id == 3) {
            k_mars_v4_macro_readout_fused_ptx<20, 2, 2, 6, 6><<<max_B, 128, 0, s>>>(
                s_in, d_ded_feat, d_phi, T.batch_n, W.d_rmat, W.Km,
                W.d_m_type, W.d_m_mqk_log2, W.d_m_vmat, W.d_m_emacro_log2,
                W.d_m_com_a, W.d_m_gam_a, W.d_m_com_m, W.d_m_gam_m,
                W.d_m_pin_mid_h, W.d_m_pin_s0_h, W.d_m_pphi,
                W.d_m_wup_h, W.d_m_bup, W.d_m_wdn_h, W.d_m_bdn, W.d_m_qout_h, W.d_m_bout,
                W.d_vthin, W.d_vmar, W.d_wvp, W.d_wvphi, W.d_bv2,
                W.d_wmp, W.d_wmphi, W.d_bm2, W.d_wvfg, W.d_wvfb, W.d_wv2r, W.d_wm2r,
                mar_blend, mar_scale,
                W.d_wp_self_h, W.d_bpol_h, W.d_cp_qin, W.d_cp_qout, W.d_cp_e, W.d_cp_dc,
                W.d_alpha_reg, W.d_wpmfin,
                W.d_wpskip, W.d_bp1, W.d_wpfg,
                W.d_wp2, W.d_bp2, W.d_wpass, W.d_bpass,
                W.d_wleg, W.d_cleg, W.alpha_leg,
                d_logits, d_val);
        } else {
            k_mars_v4_macro_readout_fused_ptx<16, 0, 0, 4, 4><<<max_B, 128, 0, s>>>(
                s_in, d_ded_feat, d_phi, T.batch_n, W.d_rmat, W.Km,
                W.d_m_type, W.d_m_mqk_log2, W.d_m_vmat, W.d_m_emacro_log2,
                W.d_m_com_a, W.d_m_gam_a, W.d_m_com_m, W.d_m_gam_m,
                W.d_m_pin_mid_h, W.d_m_pin_s0_h, W.d_m_pphi,
                W.d_m_wup_h, W.d_m_bup, W.d_m_wdn_h, W.d_m_bdn, W.d_m_qout_h, W.d_m_bout,
                W.d_vthin, W.d_vmar, W.d_wvp, W.d_wvphi, W.d_bv2,
                W.d_wmp, W.d_wmphi, W.d_bm2, W.d_wvfg, W.d_wvfb, W.d_wv2r, W.d_wm2r,
                mar_blend, mar_scale,
                W.d_wp_self_h, W.d_bpol_h, W.d_cp_qin, W.d_cp_qout, W.d_cp_e, W.d_cp_dc,
                W.d_alpha_reg, W.d_wpmfin,
                W.d_wpskip, W.d_bp1, W.d_wpfg,
                W.d_wp2, W.d_bp2, W.d_wpass, W.d_bpass,
                W.d_wleg, W.d_cleg, W.alpha_leg,
                d_logits, d_val);
        }
    }

    // Emit one complete Mars v4 Head-Major FP16x2-SIMD + TensorCore+PTX forward pass on `stream`!
    void EnqueueMarsForward(cudaStream_t s) {
        const int attn_grid = MARS_ATTN_TC ? (max_B * kH) : (((max_B + kAttnBpg - 1) / kAttnBpg) * kH);
        const int attn_tpb  = MARS_ATTN_TC ? 128 : 64;
        const int vc_grid   = ((max_B + kVcBpg   - 1) / kVcBpg)   * kH;
        k_mars_l0_embed_ptx<<<max_B, 128, 0, s>>>(
            T.batch_my, T.batch_opp, T.batch_n, W.d_tile_orb, W.d_hopf,
            d_ded_feat, d_phi, d_gcode, d_leg_my, d_leg_opp, d_S0, d_Scur);
        if (W.K1 > 0 && W.K2 > 0) {
            if (max_B >= 256) k_mars_axs0_both_ptx<2><<<(max_B + 1) / 2, 128, 0, s>>>(d_S0, T.batch_n, W.d_pin_s0_h[0], W.d_pin_s0_h[1], d_ax_s0[0], d_ax_s0[1]);
            else              k_mars_axs0_both_ptx<1><<<max_B, 128, 0, s>>>(d_S0, T.batch_n, W.d_pin_s0_h[0], W.d_pin_s0_h[1], d_ax_s0[0], d_ax_s0[1]);
        } else {
            if (W.K1 > 0) k_mars_axs0_ptx<<<max_B, 128, 0, s>>>(d_S0, T.batch_n, W.d_pin_s0_h[0], d_ax_s0[0]);
            if (W.K2 > 0) k_mars_axs0_ptx<<<max_B, 128, 0, s>>>(d_S0, T.batch_n, W.d_pin_s0_h[1], d_ax_s0[1]);
        }

        uint2* cur = d_Scur;
        uint2* nxt = d_Sout;
        const int Ktot = W.K1 + W.K2;
        for (int k = 0; k < Ktot; ++k) {
            const int st = (k < W.K1) ? 0 : 1;
            k_mars_attn_ptx<<<attn_grid, attn_tpb, 0, s>>>(
                cur, T.batch_n, W.d_mqk_log2[st], W.d_vmat[st], W.d_efull_log2[st],
                d_gcode, W.d_wg_log2[st], W.d_com_a[st], W.d_gam_a[st], d_Smid);
            LaunchReact(s, st, d_Smid, nxt);
            std::swap(cur, nxt);
            if (k == W.K1 - 1 && W.K1 > 0 && W.K2 > 0) {
                k_mars_vcycle_fused_ptx<<<vc_grid, 64, 0, s>>>(
                    cur, d_leg_my, T.batch_n, W.d_rmat_vc, W.d_rmat, W.d_wvc,
                    W.d_com_vc, W.d_gam_vc, nxt);
                std::swap(cur, nxt);
            }
        }
        LaunchMacroReadout(s, cur);
    }

    // Build reusable CUDA Graph ONCE (Multi-SM Single-Tree or Multi-Tree Coherent Select -> PTX Mars Fwd -> Parallel Expand+Backprop!)
    void EnsureGraph() {
        if (gexec) return;
        const int B_tree = std::max(1, max_B / num_trees);
        const int sel_warps = std::min(B_tree, 32);
        // Default keeps the documented one-warp-per-SM selection at B=256/sel_sms=128.
        const int wpb = (sel_wpb > 0) ? std::clamp(sel_wpb, 1, 16)
                                      : std::clamp(max_B / (4 * sel_sms), 1, 16);
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int s = 0; s < graph_steps; ++s) {
            k_mcts_prep_batch<<<1, 1, 0, stream>>>(T);
            if (num_trees == 1 && sel_sms > 1) {
                k_mcts_select_single_multism<<<sel_sms, wpb * 32, 0, stream>>>(T, max_B, c_puct, vl_weight, fpu_red, inv_pol_temp);
            } else {
                k_mcts_select_parallel<<<num_trees, sel_warps * 32, 0, stream>>>(T, max_B, c_puct, vl_weight, fpu_red, inv_pol_temp);
            }
            EnqueueMarsForward(stream);
            k_mcts_expand_backprop_parallel<<<max_B, 64, 0, stream>>>(T, d_logits, d_val, inv_pol_temp);
        }
        k_mcts_root_snap<<<1, 1, 0, stream>>>(T);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
    }

    void ClearCache() {
        CUDA_CHECK(cudaMemsetAsync(T.cache, 0, size_t(kCacheSize) * sizeof(GpuEvalCacheEntry), stream));
        CUDA_CHECK(cudaMemsetAsync(T.cache_lock, 0, size_t(kCacheSize) * sizeof(uint32_t), stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void EnsureFwdGraph() {
        if (fwd_exec) return;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        CUDA_CHECK(cudaMemcpyAsync(T.batch_my,  h_fb_my,  size_t(max_B) * 8, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(T.batch_opp, h_fb_opp, size_t(max_B) * 8, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(T.batch_n,   h_fb_n,   4,                 cudaMemcpyHostToDevice, stream));
        EnqueueMarsForward(stream);
        CUDA_CHECK(cudaMemcpyAsync(h_fb_logits, d_logits, size_t(max_B) * 65 * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_fb_val,    d_val,    size_t(max_B) * 4,      cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamEndCapture(stream, &fwd_graph));
        CUDA_CHECK(cudaGraphInstantiate(&fwd_exec, fwd_graph, nullptr, nullptr, 0));
    }

    // CUDA-Graph pinned H2D -> PTX Fwd -> D2H for parallel-game GPU-AZ self-play.
    void EvalBatchFast(int B) {
        if (B <= 0) return;
        if (B > max_B)
            throw std::runtime_error("EvalBatchFast: batch " + std::to_string(B) +
                                     " exceeds engine max_B " + std::to_string(max_B));
        EnsureFwdGraph();
        *h_fb_n = B;
        CUDA_CHECK(cudaGraphLaunch(fwd_exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Evaluate a raw batch of (my, opp) boards for parity & throughput benchmarking.
    // Arbitrary B is chunked into max_B device batches.
    void EvalBatchRaw(const uint64_t* h_my, const uint64_t* h_opp, int B, float* h_logits, float* h_val) {
        if (B <= 0) return;
        if (!h_my || !h_opp || !h_logits || !h_val)
            throw std::runtime_error("EvalBatchRaw: null buffer");
        for (int off = 0; off < B; off += max_B) {
            const int ch = std::min(max_B, B - off);
            CUDA_CHECK(cudaMemcpyAsync(T.batch_my,  h_my  + off, size_t(ch) * 8, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(T.batch_opp, h_opp + off, size_t(ch) * 8, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(T.batch_n,   &ch,         4,              cudaMemcpyHostToDevice, stream));
            EnqueueMarsForward(stream);
            CUDA_CHECK(cudaMemcpyAsync(h_logits + size_t(off) * 65, d_logits, size_t(ch) * 65 * 4, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_val    + off,              d_val,    size_t(ch) * 4,      cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }

    struct SearchStats { int best_move = -1; float root_q = 0; int sims = 0; int cache_hits = 0; int nodes = 0; double fill = 0; double ms = 0; int pv_len = 0; int pv_moves[8]{}; };

    SearchStats Search(const Othello8State& st, int max_sims, double time_budget_ms, bool reuse_tree = false, bool use_lcb = false,
                       bool smart_time = false, double min_ms = 0.0, double max_ms = 0.0, double* time_bank_ms = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        EnsureGraph();
        // Reject NaN/negative budgets: zero time with zero sims is handled as
        // an immediate root-prior choice rather than an unbounded graph loop.
        const double base_ms = (std::isfinite(time_budget_ms) && time_budget_ms > 0.0) ? time_budget_ms : 0.0;
        const double hard_cap_ms = (smart_time && std::isfinite(max_ms) && max_ms > base_ms) ? max_ms : base_ms;
        const double min_ms_s = (std::isfinite(min_ms) && min_ms >= 0.0) ? std::min(min_ms, hard_cap_ms) : 0.0;
        double cur_target_ms = base_ms;
        // Leave 0.8 ms safety margin inside GPU %globaltimer so total wall-clock stays <= hard_cap_ms.
        const uint64_t b_ns = (hard_cap_ms > 1.5) ? uint64_t((hard_cap_ms - 0.8) * 1e6)
                                                   : uint64_t(std::max(0.0, hard_cap_ms) * 1e6);
        k_mcts_reset_root<<<num_trees, 32, 0, stream>>>(T, st.my, st.opp, max_sims, b_ns, reuse_tree ? 1 : 0);
        // Root expansion across all T trees if new
        k_mcts_prep_batch<<<1, 1, 0, stream>>>(T);
        k_mcts_select_parallel<<<num_trees, 32, 0, stream>>>(T, num_trees, c_puct, vl_weight, fpu_red, inv_pol_temp);
        EnqueueMarsForward(stream);
        k_mcts_expand_backprop_parallel<<<num_trees, 64, 0, stream>>>(T, d_logits, d_val, inv_pol_temp);

        // Terminal/no-legal positions need no graph loop; sub-0.25 ms budgets use
        // the root neural eval as the full budget. Non-positive budgets with no
        // sim limit also return immediately (never spin with b_ns == 0 / max_sims == 0).
        const bool no_legal = (st.LegalMask() == 0ULL);
        const bool skip_loop = no_legal || (max_sims <= 0 && hard_cap_ms <= 0.24);
        for (; !skip_loop;) {
            CUDA_CHECK(cudaGraphLaunch(gexec, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_done, T.done_flag, 4, cudaMemcpyDeviceToHost, stream));
            if (smart_time) {
                CUDA_CHECK(cudaMemcpyAsync(h_snap, T.snap, sizeof(GpuRootSnap), cudaMemcpyDeviceToHost, stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (*h_done) break;
            if (smart_time && max_sims <= 0) {
                const double elapsed = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                const int n1 = h_snap->top1_n, n2 = h_snap->top2_n;
                const float q1 = h_snap->top1_q, q2 = h_snap->top2_q;
                const bool q_finite = std::isfinite(q1) && std::isfinite(q2);
                // 1) Mathematical early-stop only when a real second move has
                // visits (n2 > 0); n2 == 0 is an under-explored tree, not a
                // proven uncatchable move.
                if (elapsed >= min_ms_s && h_snap->root_n >= 1600) {
                    const double rate = (h_snap->total_sims > 200 && elapsed > 2.0) ? (double(h_snap->total_sims) / elapsed) : 320.0;
                    const double rem_sims = rate * std::max(0.0, cur_target_ms - elapsed);
                    const bool uncatchable = (n1 > 0 && n2 > 0 && q_finite &&
                                              double(n1) > double(n2) + 0.85 * rem_sims && q1 >= q2 - 0.015f);
                    const bool decided = (elapsed >= min_ms_s + 4.0 && q_finite &&
                                          std::fabs(q1) > 0.90f && n2 > 0 && n1 >= 2 * std::max(1, n2));
                    if (uncatchable || decided) {
                        if (time_bank_ms && elapsed < base_ms) {
                            const double bank_cap = std::max(140.0, 1.20 * base_ms);
                            const double max_add  = std::max(38.0,  0.32 * base_ms);
                            *time_bank_ms = std::min(bank_cap, *time_bank_ms + std::min(base_ms - elapsed, max_add));
                        }
                        break;
                    }
                }
                // 2) Target reached: dynamically extend ONLY on live, razor-close turning-point fights using banked time!
                if (elapsed >= cur_target_ms - 1.0) {
                    const bool close_fight = (n2 > 0 && q_finite && std::fabs(q1) < 0.72f) &&
                                             (double(n2) >= 0.42 * double(std::max(1, n1)) ||
                                              (n2 > 0 && q2 > q1 + 0.015f));
                    const double min_ext = std::max(14.0, 0.12 * base_ms);
                    const double max_ext = std::max(35.0, 0.30 * base_ms);
                    if (close_fight && cur_target_ms < hard_cap_ms && time_bank_ms && *time_bank_ms >= min_ext) {
                        const double ext = std::min({*time_bank_ms, hard_cap_ms - cur_target_ms, max_ext});
                        cur_target_ms += ext;
                        *time_bank_ms -= ext;
                    } else {
                        break;
                    }
                }
            }
        }

        k_mcts_pick_best<<<1, 1, 0, stream>>>(T, use_lcb ? 1 : 0);
        CUDA_CHECK(cudaMemcpyAsync(h_best_mv, T.best_move,  4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_pv,      T.pv_moves, 8 * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_pv_len,  T.pv_len,     4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_root_q,  T.root_q,     4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_sims,    T.total_sims, 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_hits,    T.cache_hits, 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_ncnt,    T.node_cnt,   size_t(num_trees) * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_bcnt,    T.batch_cnt,  4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_bsum,    T.batch_sum,  4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        SearchStats r;
        r.best_move  = *h_best_mv;
        r.pv_len     = std::clamp(*h_pv_len, 0, 8);
        for (int k = 0; k < r.pv_len; ++k) r.pv_moves[k] = h_pv[k];
        r.root_q     = *h_root_q;
        r.sims       = *h_sims;
        r.cache_hits = *h_hits;
        int total_nodes = 0;
        const int stride = kMaxNodes / std::max(1, num_trees);
        for (int tr = 0; tr < num_trees; ++tr) total_nodes += std::max(0, h_ncnt[tr] - tr * stride);
        r.nodes      = total_nodes;
        r.fill       = (*h_bcnt > 0) ? (double(*h_bsum) / double(*h_bcnt)) : 0.0;
        r.ms         = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return r;
    }
};

// =============================================================================
// Exact Bitboard Endgame Solver (opt-in ONLY: --solver-empties / --wdl-empties)
//   - Disabled when solver_empties == 0 && wdl_empties == 0 (pure MCTS mode).
//   - LegalMovesAvx2 uses 4-lane AVX2 vector shifts; FlipsAvx2 is a hybrid of
//     AVX2 positive rays + scalar LZCNT negative rays (not pure Kogge-Stone).
//   - Unrolled leaves Eval1, Eval2, Eval3, Eval4, Eval5 cover the bottom 5
//     empties (zero LegalMoves calls there).
//   - Exact StabilityCutoff; exact WDL mode; default num_threads = 16.
//   - 64-byte cache-line 2-way atomic-seqlock TT: 4M buckets x 2 = 8M entries
//     (256 MB), plus a separate 1M-bucket x 2 = 2M-entry MPC table (64 MB).
//   - Multi-ProbCut (--mpc-empties / mpc_z > 0) is opt-in and approximate; the
//     exact score guarantee holds only with mpc_z == 0.
//   - SolveBestMove/SolveWdlBestMove accept optional timeouts for clock-aware
//     callers; timeout returns the best completed/ordered legal move safely.
// =============================================================================
struct ExactEndgameSolver {
    using Clock = std::chrono::steady_clock;
    static inline Clock::time_point DeadlineAfterMs(double timeout_ms) {
        if (!(std::isfinite(timeout_ms) && timeout_ms > 0.0)) return Clock::time_point::max();
        const double clamped_ms = std::min(timeout_ms, 1e7); // finite upper bound (10,000 s)
        int64_t us = int64_t(clamped_ms * 1000.0);
        if (us < 1) us = 1;
        return Clock::now() + std::chrono::microseconds(us);
    }
    static_assert(std::atomic<uint64_t>::is_always_lock_free, "TT seq/key atomics must be lock-free");
    static_assert(std::atomic<int8_t>::is_always_lock_free, "TT bound atomic must be lock-free");
    static_assert(std::atomic<uint8_t>::is_always_lock_free, "TT emp atomic must be lock-free");
    struct alignas(32) TTEntry {
        std::atomic<uint64_t> seq;
        std::atomic<uint64_t> my, opp;
        std::atomic<int8_t> lo, hi, best_sq;
        std::atomic<uint8_t> emp;
        TTEntry() noexcept : seq(0), my(0), opp(0), lo(-64), hi(64), best_sq(-1), emp(0) {}
    };
    struct alignas(64) TTBucket {
        TTEntry slot[2];  // slot[0] = depth-preferred (highest emp), slot[1] = always-replace!
    };
    static_assert(sizeof(TTEntry) == 32, "TTEntry must stay 32 bytes (seqlock cache layout)");
    static_assert(alignof(TTEntry) == 32, "TTEntry alignment must stay 32 bytes");
    static_assert(sizeof(TTBucket) == 64, "TTBucket must stay one 64-byte cache line");
    static_assert(alignof(TTBucket) == 64, "TTBucket alignment must stay one cache line");
    static constexpr size_t kTTBuckets = 1u << 22;  // 4M buckets x 2 = 8M entries (256 MB, 1 cache line/bucket!)
    static constexpr uint64_t kCorners = 0x8100000000000081ULL;
    static constexpr uint64_t kQuad[4] = {
        0x000000000F0F0F0FULL, 0x00000000F0F0F0F0ULL,
        0x0F0F0F0F00000000ULL, 0xF0F0F0F000000000ULL
    };
    struct alignas(64) RayTables {
        alignas(32) uint64_t pos_ray[64][4];  // +1, +8, +7, +9 (bit index strictly increasing!)
        alignas(32) uint64_t neg_ray[64][4];  // -1, -8, -7, -9 (bit index strictly decreasing!)
        uint64_t adj8[64];
        uint64_t quad_of_sq[64];
        // BMI2 PEXT 1-empty leaf LUTs (~17 KB total, 100% L1D-resident -> ~6-cycle Eval1!)
        uint64_t line_m[64][4];   // full line bitmask through sq (horiz, vert, diag+9, diag+7)
        uint8_t  lp[64][4];       // table row in 0..33 (0 = dummy zero row for len < 3)
        uint8_t  row_sh[64];      // (sq >> 3) * 8
        uint8_t  f1_my[34][256];  // # opp discs flipped if my plays sq along line
        uint8_t  f1_op[34][256];  // # my discs flipped if opp plays sq along line

        void Init() {
            static constexpr int kPosDr[4] = {0, 1, 1, 1};
            static constexpr int kPosDc[4] = {1, 0, -1, 1};
            static constexpr int kNegDr[4] = {0, -1, -1, -1};
            static constexpr int kNegDc[4] = {-1, 0, 1, -1};
            std::memset(f1_my, 0, sizeof(f1_my));
            std::memset(f1_op, 0, sizeof(f1_op));
            int row_id[9][8]{};
            int cur_row = 1;
            for (int len = 3; len <= 8; ++len) {
                for (int pos = 0; pos < len; ++pos) {
                    const int rid = cur_row++;
                    row_id[len][pos] = rid;
                    for (int b = 0; b < 256; ++b) {
                        uint8_t fm = 0, fo = 0;
                        // my plays at pos (opp = 0, my = 1)
                        int k = pos + 1;
                        while (k < len && !((b >> k) & 1)) ++k;
                        if (k < len) fm += uint8_t(k - pos - 1);
                        k = pos - 1;
                        while (k >= 0 && !((b >> k) & 1)) --k;
                        if (k >= 0) fm += uint8_t(pos - 1 - k);
                        // opp plays at pos (my = 1, opp = 0)
                        k = pos + 1;
                        while (k < len && ((b >> k) & 1)) ++k;
                        if (k < len) fo += uint8_t(k - pos - 1);
                        k = pos - 1;
                        while (k >= 0 && ((b >> k) & 1)) --k;
                        if (k >= 0) fo += uint8_t(pos - 1 - k);
                        f1_my[rid][b] = fm;
                        f1_op[rid][b] = fo;
                    }
                }
            }
            for (int sq = 0; sq < 64; ++sq) {
                const int r = sq >> 3, c = sq & 7;
                row_sh[sq] = uint8_t(r * 8);
                quad_of_sq[sq] = kQuad[((r >= 4) ? 2 : 0) | ((c >= 4) ? 1 : 0)];
                uint64_t adj = 0ULL;
                for (int dr = -1; dr <= 1; ++dr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        if (dr == 0 && dc == 0) continue;
                        const int nr = r + dr, nc = c + dc;
                        if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) adj |= 1ULL << (nr * 8 + nc);
                    }
                }
                adj8[sq] = adj;
                for (int d = 0; d < 4; ++d) {
                    uint64_t pr = 0ULL; int pc = 0;
                    for (int k = 1; k < 8; ++k) {
                        const int nr = r + k * kPosDr[d], nc = c + k * kPosDc[d];
                        if (nr < 0 || nr >= 8 || nc < 0 || nc >= 8) break;
                        pr |= 1ULL << (nr * 8 + nc); ++pc;
                    }
                    pos_ray[sq][d] = (pc >= 2) ? pr : 0ULL;

                    uint64_t nr_m = 0ULL; int nc_cnt = 0;
                    for (int k = 1; k < 8; ++k) {
                        const int nr = r + k * kNegDr[d], nc = c + k * kNegDc[d];
                        if (nr < 0 || nr >= 8 || nc < 0 || nc >= 8) break;
                        nr_m |= 1ULL << (nr * 8 + nc); ++nc_cnt;
                    }
                    neg_ray[sq][d] = (nc_cnt >= 2) ? nr_m : 0ULL;
                }
                // Build 4 full-line masks (in strictly increasing bit-index order!) for BMI2 PEXT Eval1!
                static constexpr int kLDr[4] = {0, 1, 1, 1};
                static constexpr int kLDc[4] = {1, 0, 1, -1};
                for (int d = 0; d < 4; ++d) {
                    int r0 = r, c0 = c;
                    while (r0 - kLDr[d] >= 0 && r0 - kLDr[d] < 8 && c0 - kLDc[d] >= 0 && c0 - kLDc[d] < 8) {
                        r0 -= kLDr[d]; c0 -= kLDc[d];
                    }
                    uint64_t lm = 0ULL; int len = 0, pos = 0;
                    for (int rr = r0, cc = c0; rr >= 0 && rr < 8 && cc >= 0 && cc < 8; rr += kLDr[d], cc += kLDc[d]) {
                        if (rr == r && cc == c) pos = len;
                        lm |= 1ULL << (rr * 8 + cc);
                        ++len;
                    }
                    if (len >= 3) {
                        line_m[sq][d] = lm;
                        lp[sq][d] = uint8_t(row_id[len][pos]);
                    } else {
                        line_m[sq][d] = 0ULL;
                        lp[sq][d] = 0;
                    }
                }
            }
        }
    };
    inline static RayTables kRays{};
    static void InitRays() { static bool inited = false; if (!inited) { kRays.Init(); inited = true; } }
    static inline const RayTables& Rays() { return kRays; }
    // Corner-aware X-square & C-square penalties (only penalize when adjacent corner is EMPTY!)
    static inline int StaticSqBonus(int sq, uint64_t occ) {
        const uint64_t bit = 1ULL << sq;
        if (bit & kCorners) return 360;
        switch (sq) {
            case 9:  return (occ & (1ULL << 0))  ? 20 : -140;
            case 14: return (occ & (1ULL << 7))  ? 20 : -140;
            case 49: return (occ & (1ULL << 56)) ? 20 : -140;
            case 54: return (occ & (1ULL << 63)) ? 20 : -140;
            case 1: case 8:   return (occ & (1ULL << 0))  ? 30 : -70;
            case 6: case 15:  return (occ & (1ULL << 7))  ? 30 : -70;
            case 48: case 57: return (occ & (1ULL << 56)) ? 30 : -70;
            case 55: case 62: return (occ & (1ULL << 63)) ? 30 : -70;
            default: return 0;
        }
    }
    std::vector<TTBucket> tt;
    std::vector<TTBucket> mpc_tt;  // Separate TT for MPC bounds (emp >= 12): NEVER contaminates exact `tt`!
    static constexpr size_t kMpcTTBuckets = 1u << 20;  // 1M buckets x 2 = 2M entries (64 MB)
    int num_threads = 16;
    std::atomic<uint64_t> nodes{0};

    explicit ExactEndgameSolver(int threads = 16) : tt(kTTBuckets), mpc_tt(kMpcTTBuckets), num_threads(std::max(1, threads)) { InitRays(); }

    // Acquire the per-slot seqlock by moving the monotonic sequence to odd.
    // The release fence after the acquire CAS orders the odd marker before any
    // payload stores (StoreStore ordering required on ARM64), while UnlockEntry
    // publishes completed payload with a release store.
    static inline void LockEntry(TTEntry& e, uint64_t& s1) {
        for (;;) {
            uint64_t s = e.seq.load(std::memory_order_relaxed);
            if (s & 1ULL) continue;
            if (e.seq.compare_exchange_weak(s, s + 1ULL, std::memory_order_acquire,
                                            std::memory_order_relaxed)) {
                s1 = s;
                break;
            }
        }
        std::atomic_thread_fence(std::memory_order_release);
    }
    static inline void UnlockEntry(TTEntry& e, uint64_t s1) {
        e.seq.store(s1 + 2ULL, std::memory_order_release);
    }
    static inline void ResetSlotLocked(TTEntry& e) {
        e.my.store(0, std::memory_order_relaxed);
        e.opp.store(0, std::memory_order_relaxed);
        e.lo.store(-64, std::memory_order_relaxed);
        e.hi.store(64, std::memory_order_relaxed);
        e.best_sq.store(-1, std::memory_order_relaxed);
        e.emp.store(0, std::memory_order_relaxed);
    }
    static inline void ClearSlot(TTEntry& e) {
        // Fast path: already empty/default. Re-check seq with acquire fence so a
        // concurrent writer cannot be missed.
        const uint64_t s0 = e.seq.load(std::memory_order_relaxed);
        if (!(s0 & 1ULL) &&
            e.my.load(std::memory_order_relaxed) == 0 &&
            e.opp.load(std::memory_order_relaxed) == 0 &&
            int(e.lo.load(std::memory_order_relaxed)) == -64 &&
            int(e.hi.load(std::memory_order_relaxed)) == 64 &&
            int(e.best_sq.load(std::memory_order_relaxed)) == -1 &&
            int(e.emp.load(std::memory_order_relaxed)) == 0) {
            std::atomic_thread_fence(std::memory_order_acquire);
            if (e.seq.load(std::memory_order_relaxed) == s0) return;
        }
        uint64_t s1 = 0;
        LockEntry(e, s1);
        ResetSlotLocked(e);
        UnlockEntry(e, s1);
    }

    void ClearTT() {
        for (auto& b : tt) {
            for (int k = 0; k < 2; ++k) ClearSlot(b.slot[k]);
        }
        for (auto& b : mpc_tt) {
            for (int k = 0; k < 2; ++k) ClearSlot(b.slot[k]);
        }
    }

    // AVX2 4-Lane Simultaneous Kogge-Stone Legal Moves (ALL 8 directions in ~16 SIMD ops!)
    static inline uint64_t LegalMovesAvx2(uint64_t P, uint64_t O) {
        const __m256i PP   = _mm256_set1_epi64x(static_cast<int64_t>(P));
        const __m256i OO   = _mm256_set1_epi64x(static_cast<int64_t>(O));
        const __m256i mask = _mm256_set_epi64x(
            static_cast<int64_t>(0x007E7E7E7E7E7E00ULL),
            static_cast<int64_t>(0x007E7E7E7E7E7E00ULL),
            static_cast<int64_t>(0x00FFFFFFFFFFFF00ULL),
            static_cast<int64_t>(0x7E7E7E7E7E7E7E7EULL));
        const __m256i sh1 = _mm256_set_epi64x(9, 7, 8, 1);
        const __m256i sh2 = _mm256_set_epi64x(18, 14, 16, 2);
        const __m256i mO  = _mm256_and_si256(OO, mask);

        __m256i f   = _mm256_and_si256(mO, _mm256_sllv_epi64(PP, sh1));
        f           = _mm256_or_si256(f, _mm256_and_si256(mO, _mm256_sllv_epi64(f, sh1)));
        __m256i mO2 = _mm256_and_si256(mO, _mm256_sllv_epi64(mO, sh1));
        f           = _mm256_or_si256(f, _mm256_and_si256(mO2, _mm256_sllv_epi64(f, sh2)));
        f           = _mm256_or_si256(f, _mm256_and_si256(mO2, _mm256_sllv_epi64(f, sh2)));
        __m256i mf  = _mm256_sllv_epi64(f, sh1);

        __m256i b    = _mm256_and_si256(mO, _mm256_srlv_epi64(PP, sh1));
        b            = _mm256_or_si256(b, _mm256_and_si256(mO, _mm256_srlv_epi64(b, sh1)));
        __m256i mO2b = _mm256_and_si256(mO, _mm256_srlv_epi64(mO, sh1));
        b            = _mm256_or_si256(b, _mm256_and_si256(mO2b, _mm256_srlv_epi64(b, sh2)));
        b            = _mm256_or_si256(b, _mm256_and_si256(mO2b, _mm256_srlv_epi64(b, sh2)));
        __m256i mb   = _mm256_srlv_epi64(b, sh1);

        __m256i all = _mm256_or_si256(mf, mb);
        __m128i or2 = _mm_or_si128(_mm256_castsi256_si128(all), _mm256_extracti128_si256(all, 1));
        const uint64_t res = static_cast<uint64_t>(_mm_cvtsi128_si64(or2)) |
                             static_cast<uint64_t>(_mm_extract_epi64(or2, 1));
        return res & ~(P | O);
    }

    // Hybrid AVX2 Positive-Ray + Parallel-LZCNT Negative-Ray Flips (~4 cycles, 3x faster than Kogge-Stone!)
    static inline uint64_t FlipsAvx2(uint64_t P, uint64_t O, int sq) {
        const RayTables& R = Rays();
        if (!(O & R.adj8[sq])) return 0ULL;
        const __m256i ray  = _mm256_load_si256(reinterpret_cast<const __m256i*>(R.pos_ray[sq]));
        const __m256i PP   = _mm256_set1_epi64x(static_cast<int64_t>(P));
        const __m256i OO   = _mm256_set1_epi64x(static_cast<int64_t>(O));
        const __m256i z    = _mm256_setzero_si256();
        const __m256i one  = _mm256_set1_epi64x(1);
        const __m256i notO = _mm256_andnot_si256(OO, ray);
        const __m256i lsb  = _mm256_and_si256(notO, _mm256_sub_epi64(z, notO));
        const __m256i miss = _mm256_cmpeq_epi64(_mm256_and_si256(lsb, PP), z);
        const __m256i pf   = _mm256_andnot_si256(miss, _mm256_and_si256(_mm256_sub_epi64(lsb, one), ray));
        const __m128i por2 = _mm_or_si128(_mm256_castsi256_si128(pf), _mm256_extracti128_si256(pf, 1));
        uint64_t fl = static_cast<uint64_t>(_mm_cvtsi128_si64(por2)) |
                      static_cast<uint64_t>(_mm_extract_epi64(por2, 1));

        const uint64_t notO_s = ~O;
        const uint64_t* nr = R.neg_ray[sq];
        auto neg_flip = [&](uint64_t rm) -> uint64_t {
            const uint64_t no = notO_s & rm;
            const uint64_t hb = (0x8000000000000000ULL >> __builtin_clzll(no | 1ULL)) & rm;
            const uint64_t hit = -uint64_t((hb & P) != 0);
            return hit & (~(hb | (hb - 1))) & rm;
        };
        fl |= neg_flip(nr[0]) | neg_flip(nr[1]) | neg_flip(nr[2]) | neg_flip(nr[3]);
        return fl;
    }

    // 100%-Exact Unconditional Stability Count (sound lower bound -> exact upper/lower score bounds!)
    static inline int StableCount(uint64_t p, uint64_t occ) {
        uint64_t fh = occ;
        fh &= fh >> 4; fh &= fh >> 2; fh &= fh >> 1;
        fh = (fh & 0x0101010101010101ULL) * 0xFFULL;
        uint64_t fv = occ;
        fv &= fv >> 32; fv &= fv >> 16; fv &= fv >> 8;
        fv = (fv & 0xFFULL) * 0x0101010101010101ULL;

        uint64_t s = p & (kCorners | (fh & 0xFF000000000000FFULL) | (fv & 0x8181818181818181ULL));
        if (!s) return 0;
        for (;;) {
            const uint64_t h_ok  = fh | ((s & 0x7F7F7F7F7F7F7F7FULL) << 1) | ((s & 0xFEFEFEFEFEFEFEFEULL) >> 1) | 0x8181818181818181ULL;
            const uint64_t v_ok  = fv | (s << 8) | (s >> 8) | 0xFF000000000000FFULL;
            const uint64_t d7_ok = ((s & 0x00FEFEFEFEFEFEFEULL) << 7) | ((s & 0x7F7F7F7F7F7F7F00ULL) >> 7) | 0xFF818181818181FFULL;
            const uint64_t d9_ok = ((s & 0x007F7F7F7F7F7F7FULL) << 9) | ((s & 0xFEFEFEFEFEFEFE00ULL) >> 9) | 0xFF818181818181FFULL;
            const uint64_t ns = s | (p & h_ok & v_ok & d7_ok & d9_ok);
            if (ns == s) break;
            s = ns;
        }
        return __builtin_popcountll(s);
    }

    static inline size_t Hash(uint64_t m, uint64_t o) {
        uint64_t h = m * 0x9e3779b97f4a7c15ULL ^ (o * 0xbf58476d1ce4e5b9ULL);
        h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL; h ^= h >> 27;
        return size_t(h) & (kTTBuckets - 1);
    }

    // Reader half of the seqlock. All payload loads are relaxed atomics; the
    // acquire seq load + acquire fence before the re-check reject torn entries.
    // The monotonic 64-bit sequence is never reset, avoiding ABA.
    static inline bool ReadSlot(const TTEntry& e, uint64_t my, uint64_t opp, int& lo, int& hi, int& bsq) {
        const uint64_t s1 = e.seq.load(std::memory_order_acquire);
        if (s1 & 1ULL) return false;
        const uint64_t em = e.my.load(std::memory_order_relaxed);
        const uint64_t eo = e.opp.load(std::memory_order_relaxed);
        const int elo  = int(e.lo.load(std::memory_order_relaxed));
        const int ehi  = int(e.hi.load(std::memory_order_relaxed));
        const int ebsq = int(e.best_sq.load(std::memory_order_relaxed));
        std::atomic_thread_fence(std::memory_order_acquire);
        if (e.seq.load(std::memory_order_relaxed) != s1) return false;
        if (em != my || eo != opp) return false;
        if (elo > ehi) return false; // never consume an inverted bound interval
        lo = elo; hi = ehi; bsq = ebsq;
        return true;
    }

    inline bool ProbeTT(size_t h, uint64_t my, uint64_t opp, int& lo, int& hi, int& bsq, bool is_mpc = false) const {
        const TTBucket& bk = tt[h];
        if (ReadSlot(bk.slot[0], my, opp, lo, hi, bsq)) return true;
        if (ReadSlot(bk.slot[1], my, opp, lo, hi, bsq)) return true;
        if (is_mpc) {
            const TTBucket& mbk = mpc_tt[h & (kMpcTTBuckets - 1)];
            if (ReadSlot(mbk.slot[0], my, opp, lo, hi, bsq)) return true;
            if (ReadSlot(mbk.slot[1], my, opp, lo, hi, bsq)) return true;
        }
        return false;
    }

    // Merge bounds only when lo <= hi. Returns false if intersecting the
    // stored interval with [new_lo, new_hi] would invert it (possible across
    // MPC bound writes); caller then replaces with valid new bounds.
    static inline bool MergeSlotLocked(TTEntry& e, int new_lo, int new_hi, int bsq, uint8_t emp) {
        int lo = int(e.lo.load(std::memory_order_relaxed));
        int hi = int(e.hi.load(std::memory_order_relaxed));
        int b  = int(e.best_sq.load(std::memory_order_relaxed));
        int em = int(e.emp.load(std::memory_order_relaxed));
        if (new_lo > lo) lo = new_lo;
        if (new_hi < hi) hi = new_hi;
        if (lo > hi) return false;
        if (bsq >= 0) b = bsq;
        if (int(emp) > em) em = int(emp);
        e.lo.store(int8_t(lo), std::memory_order_relaxed);
        e.hi.store(int8_t(hi), std::memory_order_relaxed);
        e.best_sq.store(int8_t(b), std::memory_order_relaxed);
        e.emp.store(uint8_t(em), std::memory_order_relaxed);
        return true;
    }

    static inline void ReplacePayloadLocked(TTEntry& e, int new_lo, int new_hi, int bsq, uint8_t emp) {
        int b  = int(e.best_sq.load(std::memory_order_relaxed));
        int em = int(e.emp.load(std::memory_order_relaxed));
        if (bsq >= 0) b = bsq;
        if (int(emp) > em) em = int(emp);
        e.lo.store(int8_t(new_lo), std::memory_order_relaxed);
        e.hi.store(int8_t(new_hi), std::memory_order_relaxed);
        e.best_sq.store(int8_t(b), std::memory_order_relaxed);
        e.emp.store(uint8_t(em), std::memory_order_relaxed);
    }

    static inline void WriteSlotLocked(TTEntry& e, uint64_t my, uint64_t opp,
                                       int new_lo, int new_hi, int bsq, uint8_t emp) {
        if (e.my.load(std::memory_order_relaxed) == my &&
            e.opp.load(std::memory_order_relaxed) == opp) {
            if (MergeSlotLocked(e, new_lo, new_hi, bsq, emp)) return;
            if (new_lo <= new_hi) ReplacePayloadLocked(e, new_lo, new_hi, bsq, emp);
            else                  ResetSlotLocked(e);
            return;
        }
        if (new_lo > new_hi) return; // refuse an invalid bound interval
        e.my.store(my, std::memory_order_relaxed);
        e.opp.store(opp, std::memory_order_relaxed);
        e.lo.store(int8_t(new_lo), std::memory_order_relaxed);
        e.hi.store(int8_t(new_hi), std::memory_order_relaxed);
        e.best_sq.store(int8_t(bsq), std::memory_order_relaxed);
        e.emp.store(emp, std::memory_order_relaxed);
    }

    static inline void WriteSlot(TTEntry& e, uint64_t my, uint64_t opp,
                                 int new_lo, int new_hi, int bsq, uint8_t emp) {
        uint64_t s1 = 0;
        LockEntry(e, s1);
        WriteSlotLocked(e, my, opp, new_lo, new_hi, bsq, emp);
        UnlockEntry(e, s1);
    }

    inline void StoreTT(size_t h, uint64_t my, uint64_t opp, int new_lo, int new_hi,
                        int bsq, int emp, bool is_mpc = false) {
        TTBucket& bk = (is_mpc && emp >= 12) ? mpc_tt[h & (kMpcTTBuckets - 1)] : tt[h];
        // Lock both slots in slot order (writers only, so no deadlock) and do
        // every key comparison/insertion/replacement under the locks; this
        // prevents duplicate same-key insertion in both slots or dropped writes.
        uint64_t s0 = 0, s1 = 0;
        LockEntry(bk.slot[0], s0);
        if (bk.slot[0].my.load(std::memory_order_relaxed) == my &&
            bk.slot[0].opp.load(std::memory_order_relaxed) == opp) {
            WriteSlotLocked(bk.slot[0], my, opp, new_lo, new_hi, bsq, uint8_t(emp));
            UnlockEntry(bk.slot[0], s0);
            return;
        }
        LockEntry(bk.slot[1], s1);
        if (bk.slot[1].my.load(std::memory_order_relaxed) == my &&
            bk.slot[1].opp.load(std::memory_order_relaxed) == opp) {
            WriteSlotLocked(bk.slot[1], my, opp, new_lo, new_hi, bsq, uint8_t(emp));
            UnlockEntry(bk.slot[1], s1);
            UnlockEntry(bk.slot[0], s0);
            return;
        }
        const int e0 = int(bk.slot[0].emp.load(std::memory_order_relaxed));
        if (emp >= e0) WriteSlotLocked(bk.slot[0], my, opp, new_lo, new_hi, bsq, uint8_t(emp));
        else           WriteSlotLocked(bk.slot[1], my, opp, new_lo, new_hi, bsq, uint8_t(emp));
        UnlockEntry(bk.slot[1], s1);
        UnlockEntry(bk.slot[0], s0);
    }

    // Ultra-fast BMI2 Hardware PEXT 1-empty leaf (~6 CPU cycles, ZERO FlipsAvx2, 100% L1D LUT!)
    static inline int Eval1(uint64_t my, uint64_t /*opp*/, int sq) {
        const RayTables& R = Rays();
        const int n_my = __builtin_popcountll(my);
        const uint32_t b0 = uint32_t((my >> R.row_sh[sq]) & 0xFFULL);
        const uint32_t b1 = uint32_t(_pext_u64(my, R.line_m[sq][1]));
        const uint32_t b2 = uint32_t(_pext_u64(my, R.line_m[sq][2]));
        const uint32_t b3 = uint32_t(_pext_u64(my, R.line_m[sq][3]));
        const int fm = int(R.f1_my[R.lp[sq][0]][b0]) + int(R.f1_my[R.lp[sq][1]][b1])
                     + int(R.f1_my[R.lp[sq][2]][b2]) + int(R.f1_my[R.lp[sq][3]][b3]);
        if (fm) return 2 * (n_my + fm) - 62;
        const int fo = int(R.f1_op[R.lp[sq][0]][b0]) + int(R.f1_op[R.lp[sq][1]][b1])
                     + int(R.f1_op[R.lp[sq][2]][b2]) + int(R.f1_op[R.lp[sq][3]][b3]);
        if (fo) return 2 * (n_my - fo) - 64;
        return 2 * n_my - 63;
    }

    // Ultra-fast LAZY 2-empty leaf (skips f1 / of1 completely on ~65% immediate beta cutoffs!)
    static inline int Eval2(uint64_t my, uint64_t opp, int alpha, int beta, int e0, int e1, uint64_t& loc_nodes) {
        ++loc_nodes;
        const uint64_t f0 = FlipsAvx2(my, opp, e0);
        if (f0) {
            const int v0 = -Eval1(opp & ~f0, my | (1ULL << e0) | f0, e1);
            if (v0 >= beta) return v0;
            const uint64_t f1 = FlipsAvx2(my, opp, e1);
            if (!f1) return v0;
            const int v1 = -Eval1(opp & ~f1, my | (1ULL << e1) | f1, e0);
            return (v1 > v0) ? v1 : v0;
        }
        const uint64_t f1 = FlipsAvx2(my, opp, e1);
        if (f1) return -Eval1(opp & ~f1, my | (1ULL << e1) | f1, e0);

        const uint64_t of0 = FlipsAvx2(opp, my, e0);
        if (of0) {
            const int v0 = -Eval1(my & ~of0, opp | (1ULL << e0) | of0, e1);
            if (v0 >= -alpha) return -v0;
            const uint64_t of1 = FlipsAvx2(opp, my, e1);
            if (!of1) return -v0;
            const int v1 = -Eval1(my & ~of1, opp | (1ULL << e1) | of1, e0);
            return -((v1 > v0) ? v1 : v0);
        }
        const uint64_t of1 = FlipsAvx2(opp, my, e1);
        if (of1) return Eval1(my & ~of1, opp | (1ULL << e1) | of1, e0);
        return __builtin_popcountll(my) - __builtin_popcountll(opp);
    }

    // Ultra-fast 3-empty leaf (ZERO LegalMoves!)
    static inline int Eval3(uint64_t my, uint64_t opp, int alpha, int beta, int e0, int e1, int e2, bool prev_pass, uint64_t& loc_nodes) {
        ++loc_nodes;
        int best = -65;
        bool played = false;
        const int es[3] = {e0, e1, e2};
        const int r0[3] = {e1, e0, e0};
        const int r1[3] = {e2, e2, e1};
        for (int k = 0; k < 3; ++k) {
            const uint64_t fl = FlipsAvx2(my, opp, es[k]);
            if (fl) {
                played = true;
                const uint64_t nm = my | (1ULL << es[k]) | fl, no = opp & ~fl;
                const int v = -Eval2(no, nm, -beta, -alpha, r0[k], r1[k], loc_nodes);
                if (v > best) best = v;
                if (v > alpha) { alpha = v; if (alpha >= beta) return best; }
            }
        }
        if (played) return best;
        if (prev_pass) return __builtin_popcountll(my) - __builtin_popcountll(opp);
        return -Eval3(opp, my, -beta, -alpha, e0, e1, e2, true, loc_nodes);
    }

    // Ultra-fast 4-empty leaf (ZERO LegalMoves, register-passed empties + incremental odd-quadrant parity!)
    static inline int Eval4Direct(uint64_t my, uint64_t opp, int alpha, int beta,
                                  int e0, int e1, int e2, int e3, uint64_t odd_m, bool prev_pass, uint64_t& loc_nodes) {
        ++loc_nodes;
        int e[4] = {e0, e1, e2, e3};
        if (odd_m) {
            int pos = 0;
            for (int k = 0; k < 4; ++k) {
                if ((1ULL << e[k]) & odd_m) {
                    if (k != pos) std::swap(e[k], e[pos]);
                    ++pos;
                }
            }
        }
        int best = -65;
        bool played = false;
        static constexpr int kRem[4][3] = {{1,2,3},{0,2,3},{0,1,3},{0,1,2}};
        for (int k = 0; k < 4; ++k) {
            const uint64_t fl = FlipsAvx2(my, opp, e[k]);
            if (fl) {
                played = true;
                const uint64_t nm = my | (1ULL << e[k]) | fl, no = opp & ~fl;
                const int v = -Eval3(no, nm, -beta, -alpha, e[kRem[k][0]], e[kRem[k][1]], e[kRem[k][2]], false, loc_nodes);
                if (v > best) best = v;
                if (v > alpha) { alpha = v; if (alpha >= beta) return best; }
            }
        }
        if (played) return best;
        if (prev_pass) return __builtin_popcountll(my) - __builtin_popcountll(opp);
        return -Eval4Direct(opp, my, -beta, -alpha, e0, e1, e2, e3, odd_m, true, loc_nodes);
    }

    static inline int Eval4(uint64_t my, uint64_t opp, int alpha, int beta, uint64_t emp_bb, bool prev_pass, uint64_t& loc_nodes) {
        uint64_t rem = emp_bb;
        const int e0 = __builtin_ctzll(rem); rem &= rem - 1;
        const int e1 = __builtin_ctzll(rem); rem &= rem - 1;
        const int e2 = __builtin_ctzll(rem); rem &= rem - 1;
        const int e3 = __builtin_ctzll(rem);
        return Eval4Direct(my, opp, alpha, beta, e0, e1, e2, e3, OddParityMask(emp_bb), prev_pass, loc_nodes);
    }

    // Ultra-fast 5-empty leaf (ZERO LegalMoves + incremental odd-quadrant XOR + register-passed empties to Eval4Direct!)
    static inline int Eval5(uint64_t my, uint64_t opp, int alpha, int beta, uint64_t emp_bb, bool prev_pass, uint64_t& loc_nodes) {
        ++loc_nodes;
        int e[5];
        uint64_t rem = emp_bb;
        e[0] = __builtin_ctzll(rem); rem &= rem - 1;
        e[1] = __builtin_ctzll(rem); rem &= rem - 1;
        e[2] = __builtin_ctzll(rem); rem &= rem - 1;
        e[3] = __builtin_ctzll(rem); rem &= rem - 1;
        e[4] = __builtin_ctzll(rem);
        const uint64_t odd_m = OddParityMask(emp_bb);
        int pos = 0;
        if (odd_m) {
            for (int k = 0; k < 5; ++k) {
                if ((1ULL << e[k]) & odd_m) {
                    if (k != pos) std::swap(e[k], e[pos]);
                    ++pos;
                }
            }
        }
        for (int k = pos; k < 5; ++k) {
            if ((1ULL << e[k]) & kCorners) {
                if (k != pos) std::swap(e[k], e[pos]);
                ++pos;
            }
        }
        static constexpr int kRem5[5][4] = {{1,2,3,4},{0,2,3,4},{0,1,3,4},{0,1,2,4},{0,1,2,3}};
        const RayTables& R = Rays();
        int best = -65;
        bool played = false;
        for (int k = 0; k < 5; ++k) {
            const uint64_t fl = FlipsAvx2(my, opp, e[k]);
            if (fl) {
                played = true;
                const uint64_t nm = my | (1ULL << e[k]) | fl, no = opp & ~fl;
                const int v = -Eval4Direct(no, nm, -beta, -alpha,
                                           e[kRem5[k][0]], e[kRem5[k][1]], e[kRem5[k][2]], e[kRem5[k][3]],
                                           odd_m ^ R.quad_of_sq[e[k]], false, loc_nodes);
                if (v > best) best = v;
                if (v > alpha) { alpha = v; if (alpha >= beta) return best; }
            }
        }
        if (played) return best;
        if (prev_pass) return __builtin_popcountll(my) - __builtin_popcountll(opp);
        return -Eval5(opp, my, -beta, -alpha, emp_bb, true, loc_nodes);
    }

    // Regression-fitted fast bitboard endgame eval (returns 16 * predicted_disc_diff, RMSE ~11.7d in ~20 ns!)
    static inline int FastDiscEval16(uint64_t my, uint64_t opp, int emp) {
        const uint64_t occ   = my | opp;
        const uint64_t my_l  = LegalMovesAvx2(my, opp);
        const uint64_t opp_l = LegalMovesAvx2(opp, my);
        if (!my_l && !opp_l) return 16 * (__builtin_popcountll(my) - __builtin_popcountll(opp));
        const int d_cor  = __builtin_popcountll(my & kCorners) - __builtin_popcountll(opp & kCorners);
        const int d_stab = StableCount(my, occ) - StableCount(opp, occ);
        const int d_mob  = __builtin_popcountll(my_l) - __builtin_popcountll(opp_l);
        const int d_cmob = __builtin_popcountll(my_l & kCorners) - __builtin_popcountll(opp_l & kCorners);
        const int d_disc = __builtin_popcountll(my) - __builtin_popcountll(opp);
        int d_x = 0, d_c = 0;
        if (!(occ & (1ULL << 0)))  { d_x += int((my >> 9) & 1) - int((opp >> 9) & 1);   d_c += __builtin_popcountll(my & 0x102ULL) - __builtin_popcountll(opp & 0x102ULL); }
        if (!(occ & (1ULL << 7)))  { d_x += int((my >> 14) & 1) - int((opp >> 14) & 1); d_c += __builtin_popcountll(my & 0x8040ULL) - __builtin_popcountll(opp & 0x8040ULL); }
        if (!(occ & (1ULL << 56))) { d_x += int((my >> 49) & 1) - int((opp >> 49) & 1); d_c += __builtin_popcountll(my & 0x0201000000000000ULL) - __builtin_popcountll(opp & 0x0201000000000000ULL); }
        if (!(occ & (1ULL << 63))) { d_x += int((my >> 54) & 1) - int((opp >> 54) & 1); d_c += __builtin_popcountll(my & 0x4080000000000000ULL) - __builtin_popcountll(opp & 0x4080000000000000ULL); }
        if (emp <= 17) {
            return -34 + 41 * d_cor + 23 * d_stab - 16 * d_x - 10 * d_c + 50 * d_mob + 43 * d_cmob - 4 * d_disc;
        }
        return -50 + 104 * d_cor + 27 * d_stab - 39 * d_x - 23 * d_c + 44 * d_mob + 59 * d_cmob - 12 * d_disc;
    }

    static inline bool AbortRequested(const std::atomic<bool>* abort_flag, Clock::time_point deadline) {
        if (!abort_flag) return false;
        if (abort_flag->load(std::memory_order_relaxed)) return true;
        // Poll the clock with stride; the abort flag is still checked every node.
        static thread_local uint32_t poll = 0;
        if ((poll++ & 255u) != 0u) return false;
        if (Clock::now() >= deadline) {
            const_cast<std::atomic<bool>*>(abort_flag)->store(true, std::memory_order_relaxed);
            return true;
        }
        return false;
    }

    // Fast depth-d shallow alpha-beta in 16x disc units (used for both move ordering & calibrated Multi-ProbCut!)
    // Timeout-aware even at shallow nodes so MPC/ordering cannot overrun the move clock.
    static inline int ShallowEvalAB16(uint64_t my, uint64_t opp, int alpha16, int beta16, int d, int emp,
                                      bool prev_pass = false, const std::atomic<bool>* abort_flag = nullptr,
                                      Clock::time_point deadline = Clock::time_point::max()) {
        if (AbortRequested(abort_flag, deadline)) return 0;
        if (emp == 0) return 16 * (__builtin_popcountll(my) - __builtin_popcountll(opp));
        if (d <= 0) return FastDiscEval16(my, opp, emp);
        const uint64_t leg = LegalMovesAvx2(my, opp);
        if (!leg) {
            if (prev_pass) return 16 * (__builtin_popcountll(my) - __builtin_popcountll(opp));
            return -ShallowEvalAB16(opp, my, -beta16, -alpha16, d, emp, true, abort_flag, deadline);
        }
        // Quick corner-first ordering for shallow cutoffs
        uint64_t ord[2] = { leg & kCorners, leg & ~kCorners };
        int best = -2048;
        for (int g = 0; g < 2; ++g) {
            uint64_t rem = ord[g];
            while (rem) {
                const int sq = __builtin_ctzll(rem); rem &= rem - 1;
                if (AbortRequested(abort_flag, deadline)) return 0;
                const uint64_t fl = FlipsAvx2(my, opp, sq);
                const int v = -ShallowEvalAB16(opp & ~fl, my | (1ULL << sq) | fl, -beta16, -alpha16,
                                               d - 1, emp - 1, false, abort_flag, deadline);
                if (AbortRequested(abort_flag, deadline)) return 0;
                if (v > best) best = v;
                if (v > alpha16) { alpha16 = v; if (alpha16 >= beta16) return best; }
            }
        }
        return best;
    }

    // 2-ply shallow move ordering score for child (opp to move on n_opp, n_my)
    static inline int ShallowOrder2(uint64_t n_opp, uint64_t n_my, int sq, uint64_t occ, uint64_t odd_m,
                                    const std::atomic<bool>* abort_flag = nullptr,
                                    Clock::time_point deadline = Clock::time_point::max()) {
        if (AbortRequested(abort_flag, deadline)) return 0;
        const uint64_t ol = LegalMovesAvx2(n_opp, n_my);
        if (!ol) return 3000 + StaticSqBonus(sq, occ);
        const int mob_pen = 32 * __builtin_popcountll(ol) + 110 * __builtin_popcountll(ol & kCorners);
        int worst_for_me = -100000;
        const uint64_t occ2 = n_opp | n_my;
        uint64_t rr = ol;
        while (rr) {
            if (AbortRequested(abort_flag, deadline)) return 0;
            const int rsq = __builtin_ctzll(rr); rr &= rr - 1;
            const uint64_t rfl = FlipsAvx2(n_opp, n_my, rsq);
            const uint64_t gm = n_my & ~rfl, go = n_opp | (1ULL << rsq) | rfl;
            const uint64_t ml2 = LegalMovesAvx2(gm, go);
            int opp_sc = StaticSqBonus(rsq, occ2) - 40 * __builtin_popcountll(ml2) - 120 * __builtin_popcountll(ml2 & kCorners);
            if (!ml2) opp_sc += 1800;
            if (opp_sc > worst_for_me) worst_for_me = opp_sc;
        }
        return StaticSqBonus(sq, occ) + (((1ULL << sq) & odd_m) ? 70 : 0) - mob_pen - worst_for_me;
    }

    static inline int ShallowAB(uint64_t my, uint64_t opp, int alpha, int beta, int d,
                                const std::atomic<bool>* abort_flag = nullptr,
                                Clock::time_point deadline = Clock::time_point::max()) {
        return ShallowEvalAB16(my, opp, alpha, beta, d, __builtin_popcountll(~(my | opp)), false,
                               abort_flag, deadline);
    }
    static inline uint64_t OddParityMask(uint64_t emp_bb) {
        uint64_t m = 0ULL;
        if (__builtin_popcountll(emp_bb & kQuad[0]) & 1) m |= kQuad[0];
        if (__builtin_popcountll(emp_bb & kQuad[1]) & 1) m |= kQuad[1];
        if (__builtin_popcountll(emp_bb & kQuad[2]) & 1) m |= kQuad[2];
        if (__builtin_popcountll(emp_bb & kQuad[3]) & 1) m |= kQuad[3];
        return m;
    }

    // Serial NegaMax with optional Multi-ProbCut (mpc_z == 0.0 -> exact; NEVER pollutes exact TT when mpc_z > 0!)
    int NegaMax(uint64_t my, uint64_t opp, int alpha, int beta, int emp, bool prev_pass, uint64_t& loc_nodes,
                float mpc_z = 0.0f, const std::atomic<bool>* abort_flag = nullptr,
                Clock::time_point deadline = Clock::time_point::max()) {
        if (AbortRequested(abort_flag, deadline)) return 0;
        if (emp == 0) { ++loc_nodes; return __builtin_popcountll(my) - __builtin_popcountll(opp); }
        const uint64_t emp_bb = ~(my | opp);
        if (emp == 1) { ++loc_nodes; return Eval1(my, opp, __builtin_ctzll(emp_bb)); }
        if (emp == 2) {
            const int e0 = __builtin_ctzll(emp_bb);
            const int e1 = __builtin_ctzll(emp_bb & (emp_bb - 1));
            return Eval2(my, opp, alpha, beta, e0, e1, loc_nodes);
        }
        if (emp == 3) {
            const int e0 = __builtin_ctzll(emp_bb);
            const uint64_t r1 = emp_bb & (emp_bb - 1);
            const int e1 = __builtin_ctzll(r1);
            const int e2 = __builtin_ctzll(r1 & (r1 - 1));
            return Eval3(my, opp, alpha, beta, e0, e1, e2, prev_pass, loc_nodes);
        }
        if (emp == 4) return Eval4(my, opp, alpha, beta, emp_bb, prev_pass, loc_nodes);
        if (emp == 5) return Eval5(my, opp, alpha, beta, emp_bb, prev_pass, loc_nodes);
        ++loc_nodes;

        const uint64_t leg = LegalMovesAvx2(my, opp);
        if (!leg) {
            if (prev_pass) return __builtin_popcountll(my) - __builtin_popcountll(opp);
            return -NegaMax(opp, my, -beta, -alpha, emp, true, loc_nodes, mpc_z, abort_flag, deadline);
        }

        const uint64_t occ = my | opp;
        // Exact Stability Cutoff with O(1) popcnt necessary guard (skips ~90% of impossible StableCount loops!)
        if (emp >= 6) {
            if (2 * __builtin_popcountll(opp) > 64 - beta) {
                const int ub = 64 - 2 * StableCount(opp, occ);
                if (ub <= alpha) return ub;
                if (ub < beta)   beta = ub;
            }
            if (2 * __builtin_popcountll(my) > 64 + alpha) {
                const int lb = 2 * StableCount(my, occ) - 64;
                if (lb >= beta) return lb;
                if (lb > alpha) alpha = lb;
            }
            if (alpha >= beta) return alpha;
        }

        // Fast emp == 6 path: ZERO TT DRAM traffic + parity/corner ordering directly into Eval5!
        if (emp == 6) {
            const uint64_t odd_m = OddParityMask(emp_bb);
            uint64_t ord[3] = { leg & odd_m, leg & ~odd_m & kCorners, leg & ~odd_m & ~kCorners };
            int best = -65;
            for (int g = 0; g < 3; ++g) {
                uint64_t rem = ord[g];
                while (rem) {
                    const int sq = __builtin_ctzll(rem); rem &= rem - 1;
                    const uint64_t fl = FlipsAvx2(my, opp, sq);
                    const int val = -Eval5(opp & ~fl, my | (1ULL << sq) | fl, -beta, -alpha, emp_bb ^ (1ULL << sq), false, loc_nodes);
                    if (AbortRequested(abort_flag, deadline)) return 0;
                    if (val > best) best = val;
                    if (val > alpha) { alpha = val; if (alpha >= beta) return best; }
                }
            }
            return best;
        }

        const int orig_a = alpha, orig_b = beta;
        const bool is_mpc = (mpc_z > 0.0f);
        int tt_mv = -1;
        const size_t h = Hash(my, opp);
        {
            int tlo, thi, tbsq;
            if (ProbeTT(h, my, opp, tlo, thi, tbsq, is_mpc)) {
                if (tlo >= beta) return tlo;
                if (thi <= alpha) return thi;
                if (tlo == thi) return tlo;
                if (tlo > alpha) alpha = tlo;
                if (thi < beta)  beta  = thi;
                tt_mv = tbsq;
            }
        }

        // Calibrated Multi-ProbCut (ONLY when mpc_z > 0 AND emp >= 12; stores only to separate mpc_tt!)
        if (is_mpc && emp >= 12) {
            const int sd = (emp >= 17) ? 4 : 2;
            const double sigma = (sd == 4) ? (4.8 + 0.28 * double(emp - 4)) : (6.8 + 0.35 * double(emp - 2));
            const int margin = int(std::ceil(double(mpc_z) * sigma * 16.0));
            const int b16 = beta * 16 + margin;
            if (b16 <= 1024) {
                const int s16 = ShallowEvalAB16(my, opp, b16 - 1, b16, sd, emp, false, abort_flag, deadline);
                if (AbortRequested(abort_flag, deadline)) return 0;
                if (s16 >= b16) {
                    StoreTT(h, my, opp, beta, 64, tt_mv, emp, true);
                    return beta;
                }
            }
            const int a16 = alpha * 16 - margin;
            if (a16 >= -1024) {
                const int s16 = ShallowEvalAB16(my, opp, a16, a16 + 1, sd, emp, false, abort_flag, deadline);
                if (AbortRequested(abort_flag, deadline)) return 0;
                if (s16 <= a16) {
                    StoreTT(h, my, opp, -64, alpha, tt_mv, emp, true);
                    return alpha;
                }
            }
        }

        // FAST-PATH: Try TT move FIRST before generating/scoring/probing all remaining children!
        int best = -65, best_sq = -1;
        uint64_t rem = leg;
        bool searched_first = false;
        if (tt_mv >= 0 && (leg & (1ULL << tt_mv))) {
            const uint64_t fl = FlipsAvx2(my, opp, tt_mv);
            const int val = -NegaMax(opp & ~fl, my | (1ULL << tt_mv) | fl, -beta, -alpha, emp - 1, false, loc_nodes, mpc_z, abort_flag, deadline);
            if (AbortRequested(abort_flag, deadline)) return 0;
            best = val; best_sq = tt_mv; searched_first = true;
            if (val > alpha) alpha = val;
            if (alpha >= beta) {
                StoreTT(h, my, opp, best, 64, tt_mv, emp, is_mpc);
                return best;
            }
            rem ^= (1ULL << tt_mv);
            if (!rem) {
                StoreTT(h, my, opp, (best > orig_a) ? best : -64, (best < orig_b) ? best : 64, best_sq, emp, is_mpc);
                return best;
            }
        }

        // Fast emp == 7 path: parity + corners + static bonus (skip expensive per-child LegalMoves!)
        if (emp == 7) {
            const uint64_t odd_m = OddParityMask(emp_bb);
            int mvs[36], scs[36], nm = 0;
            while (rem) {
                const int sq = __builtin_ctzll(rem); rem &= rem - 1;
                int sc = StaticSqBonus(sq, occ) + (((1ULL << sq) & odd_m) ? 180 : 0);
                mvs[nm] = sq; scs[nm] = sc; ++nm;
            }
            for (int i = 1; i < nm; ++i) {
                const int mv = mvs[i], sc = scs[i];
                int j = i - 1;
                while (j >= 0 && scs[j] < sc) { mvs[j + 1] = mvs[j]; scs[j + 1] = scs[j]; --j; }
                mvs[j + 1] = mv; scs[j + 1] = sc;
            }
            for (int i = 0; i < nm; ++i) {
                const int sq = mvs[i];
                const uint64_t fl = FlipsAvx2(my, opp, sq);
                const uint64_t nm_b = my | (1ULL << sq) | fl, no_b = opp & ~fl;
                int val;
                if (!searched_first && i == 0) {
                    val = -NegaMax(no_b, nm_b, -beta, -alpha, 6, false, loc_nodes, mpc_z, abort_flag, deadline);
                } else {
                    val = -NegaMax(no_b, nm_b, -alpha - 1, -alpha, 6, false, loc_nodes, mpc_z, abort_flag, deadline);
                    if (AbortRequested(abort_flag, deadline)) return 0;
                    if (val > alpha && val < beta) val = -NegaMax(no_b, nm_b, -beta, -val, 6, false, loc_nodes, mpc_z, abort_flag, deadline);
                }
                if (AbortRequested(abort_flag, deadline)) return 0;
                if (val > best) { best = val; best_sq = sq; }
                if (val > alpha) { alpha = val; if (alpha >= beta) break; }
            }
            StoreTT(h, my, opp, (best > orig_a) ? best : -64, (best < orig_b) ? best : 64, best_sq, 7, is_mpc);
            return best;
        }

        // Move ordering (Edax Fastest-First) + Full ETTC (beta cutoffs AND fail-low pruning for emp >= 8!)
        int mvs[36], scs[36], nm = 0;
        uint64_t ch_my[36], ch_opp[36];
        const uint64_t odd_m = (emp <= 14) ? OddParityMask(emp_bb) : 0ULL;
        while (rem) {
            const int sq = __builtin_ctzll(rem); rem &= rem - 1;
            const uint64_t fl = FlipsAvx2(my, opp, sq);
            const uint64_t n_my = my | (1ULL << sq) | fl, n_opp = opp & ~fl;

            int clo, chi, cbsq;
            if (ProbeTT(Hash(n_opp, n_my), n_opp, n_my, clo, chi, cbsq, is_mpc)) {
                if (-chi >= beta) {
                    StoreTT(h, my, opp, -chi, 64, sq, emp, is_mpc);
                    return -chi;
                }
                if (-clo <= alpha) {
                    if (-clo > best) { best = -clo; best_sq = sq; }
                    continue;  // 100%-exact fail-low prune: cannot beat alpha!
                }
                int sc = 6000 - 40 * chi - 20 * clo;
                mvs[nm] = sq; scs[nm] = sc; ch_my[nm] = n_my; ch_opp[nm] = n_opp; ++nm;
                continue;
            }
            int sc = StaticSqBonus(sq, occ) / 2;
            if ((1ULL << sq) & odd_m) sc += 120;
            const uint64_t opp_leg = LegalMovesAvx2(n_opp, n_my);
            if (!opp_leg) sc += 4000;  // Opponent forced to pass!
            else {
                sc -= 128 * __builtin_popcountll(opp_leg);
                sc -= 96 * __builtin_popcountll(opp_leg & kCorners);
                if (emp <= 14) sc -= 32 * __builtin_popcountll(opp_leg & odd_m);
            }
            mvs[nm] = sq; scs[nm] = sc; ch_my[nm] = n_my; ch_opp[nm] = n_opp; ++nm;
        }
        for (int i = 1; i < nm; ++i) {
            const int mv = mvs[i], sc = scs[i];
            const uint64_t cm = ch_my[i], co = ch_opp[i];
            int j = i - 1;
            while (j >= 0 && scs[j] < sc) {
                mvs[j + 1] = mvs[j]; scs[j + 1] = scs[j];
                ch_my[j + 1] = ch_my[j]; ch_opp[j + 1] = ch_opp[j];
                --j;
            }
            mvs[j + 1] = mv; scs[j + 1] = sc; ch_my[j + 1] = cm; ch_opp[j + 1] = co;
        }

        for (int i = 0; i < nm; ++i) {
            int val;
            if (!searched_first && i == 0) {
                val = -NegaMax(ch_opp[i], ch_my[i], -beta, -alpha, emp - 1, false, loc_nodes, mpc_z, abort_flag, deadline);
            } else {
                val = -NegaMax(ch_opp[i], ch_my[i], -alpha - 1, -alpha, emp - 1, false, loc_nodes, mpc_z, abort_flag, deadline);
                if (AbortRequested(abort_flag, deadline)) return 0;
                if (val > alpha && val < beta) val = -NegaMax(ch_opp[i], ch_my[i], -beta, -val, emp - 1, false, loc_nodes, mpc_z, abort_flag, deadline);
            }
            if (AbortRequested(abort_flag, deadline)) return 0;
            if (val > best) { best = val; best_sq = mvs[i]; }
            if (val > alpha) alpha = val;
            if (alpha >= beta) break;
        }
        const int nlo = (best > orig_a) ? best : -64;
        const int nhi = (best < orig_b) ? best : 64;
        StoreTT(h, my, opp, nlo, nhi, best_sq, emp, is_mpc);
        return best;
    }

    // Recursive Work-Stealing OpenMP Task YBWC (splits cleanly at ANY node with emp >= 14!)
    int NegaMaxTask(uint64_t my, uint64_t opp, int alpha, int beta, int emp, bool prev_pass,
                    const std::atomic<bool>* abort_flag = nullptr,
                    std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::time_point::max(),
                    const float* ply1_vals = nullptr, float mpc_z = 0.0f) {
        if (AbortRequested(abort_flag, deadline)) return 0;
        if (emp < 14 || num_threads <= 1) {
            // Serial/shallow subsearch is timeout-aware at every node (including emp < 10/5).
            uint64_t ln = 0;
            const int v = NegaMax(my, opp, alpha, beta, emp, prev_pass, ln, mpc_z, abort_flag, deadline);
            nodes.fetch_add(ln, std::memory_order_relaxed);
            if (AbortRequested(abort_flag, deadline)) return 0;
            return v;
        }
        const uint64_t leg = LegalMovesAvx2(my, opp);
        if (!leg) {
            if (prev_pass) return __builtin_popcountll(my) - __builtin_popcountll(opp);
            return -NegaMaxTask(opp, my, -beta, -alpha, emp, true, abort_flag, deadline, nullptr, mpc_z);
        }
        // Stability cutoff with O(1) popcnt necessary guard!
        {
            const uint64_t occ = my | opp;
            if (2 * __builtin_popcountll(opp) > 64 - beta) {
                const int ub = 64 - 2 * StableCount(opp, occ);
                if (ub <= alpha) return ub;
                if (ub < beta)   beta = ub;
            }
            if (2 * __builtin_popcountll(my) > 64 + alpha) {
                const int lb = 2 * StableCount(my, occ) - 64;
                if (lb >= beta) return lb;
                if (lb > alpha) alpha = lb;
            }
            if (alpha >= beta) return alpha;
        }
        const size_t h = Hash(my, opp);
        const bool is_mpc = (mpc_z > 0.0f);
        int tt_mv = -1, orig_a = alpha, orig_b = beta;
        {
            int tlo, thi, tbsq;
            if (ProbeTT(h, my, opp, tlo, thi, tbsq, is_mpc)) {
                if (tlo >= beta) return tlo;
                if (thi <= alpha) return thi;
                if (tlo == thi) return tlo;
                if (tlo > alpha) alpha = tlo;
                if (thi < beta)  beta  = thi;
                tt_mv = tbsq;
            }
        }
        // Calibrated Multi-ProbCut (ONLY when mpc_z > 0; stores only to separate mpc_tt!)
        if (is_mpc && emp >= 14) {
            const int sd = (emp >= 21) ? 5 : 4;
            const double sigma = (sd == 5) ? (4.0 + 0.24 * double(emp - 5)) : (4.8 + 0.28 * double(emp - 4));
            const int margin = int(std::ceil(double(mpc_z) * sigma * 16.0));
            const int b16 = beta * 16 + margin;
            if (b16 <= 1024) {
                const int s16 = ShallowEvalAB16(my, opp, b16 - 1, b16, sd, emp, false, abort_flag, deadline);
                if (AbortRequested(abort_flag, deadline)) return 0;
                if (s16 >= b16) {
                    StoreTT(h, my, opp, beta, 64, tt_mv, emp, true);
                    return beta;
                }
            }
            const int a16 = alpha * 16 - margin;
            if (a16 >= -1024) {
                const int s16 = ShallowEvalAB16(my, opp, a16, a16 + 1, sd, emp, false, abort_flag, deadline);
                if (AbortRequested(abort_flag, deadline)) return 0;
                if (s16 <= a16) {
                    StoreTT(h, my, opp, -64, alpha, tt_mv, emp, true);
                    return alpha;
                }
            }
        }

        // FAST-PATH: Try TT move FIRST (parallel YBWC!) before scoring/ETTC on remaining children!
        int best = -65, best_sq = -1;
        uint64_t rem = leg;
        bool searched_first = false;
        if (tt_mv >= 0 && (leg & (1ULL << tt_mv))) {
            const uint64_t fl = FlipsAvx2(my, opp, tt_mv);
            best = -NegaMaxTask(opp & ~fl, my | (1ULL << tt_mv) | fl, -beta, -alpha, emp - 1, false, abort_flag, deadline, nullptr, mpc_z);
            if (AbortRequested(abort_flag, deadline)) return 0;
            best_sq = tt_mv; searched_first = true;
            if (best > alpha) alpha = best;
            if (alpha >= beta) {
                StoreTT(h, my, opp, best, 64, tt_mv, emp, is_mpc);
                return best;
            }
            rem ^= (1ULL << tt_mv);
            if (!rem) {
                StoreTT(h, my, opp, (best > orig_a) ? best : -64, (best < orig_b) ? best : 64, best_sq, emp, is_mpc);
                return best;
            }
        }

        int mvs[36], scs[36], nm = 0;
        uint64_t ch_my[36], ch_opp[36];
        const uint64_t odd_m = (emp <= 14) ? OddParityMask(~(my | opp)) : 0ULL;
        while (rem) {
            const int sq = __builtin_ctzll(rem); rem &= rem - 1;
            const uint64_t fl = FlipsAvx2(my, opp, sq);
            const uint64_t n_my = my | (1ULL << sq) | fl, n_opp = opp & ~fl;
            int clo, chi, cbsq;
            if (ProbeTT(Hash(n_opp, n_my), n_opp, n_my, clo, chi, cbsq, is_mpc)) {
                if (-chi >= beta) {
                    StoreTT(h, my, opp, -chi, 64, sq, emp, is_mpc);
                    return -chi;
                }
                if (-clo <= alpha) {
                    if (-clo > best) { best = -clo; best_sq = sq; }
                    continue;  // 100%-exact fail-low prune!
                }
                int sc = 6000 - 40 * chi - 20 * clo;
                mvs[nm] = sq; scs[nm] = sc; ch_my[nm] = n_my; ch_opp[nm] = n_opp; ++nm;
                continue;
            }
            int sc = 0;
            if (ply1_vals && ply1_vals[sq] > -1.5f) {
                sc = int(10000.0f * (-ply1_vals[sq]));  // 93%-accurate Mars GPU reply value ordering!
            } else if (emp >= 19) {
                sc = -ShallowAB(n_opp, n_my, -100000, 100000, 2, abort_flag, deadline);
                if (AbortRequested(abort_flag, deadline)) return 0;
            } else if (emp >= 17) {
                sc = ShallowOrder2(n_opp, n_my, sq, my | opp, odd_m, abort_flag, deadline);
                if (AbortRequested(abort_flag, deadline)) return 0;
            } else {
                const uint64_t bit = 1ULL << sq;
                sc += StaticSqBonus(sq, my | opp) / 2;
                if (bit & odd_m) sc += 120;
                const uint64_t ol = LegalMovesAvx2(n_opp, n_my);
                if (!ol) sc += 4000;
                else sc -= 128 * __builtin_popcountll(ol) + 96 * __builtin_popcountll(ol & kCorners);
            }
            mvs[nm] = sq; scs[nm] = sc; ch_my[nm] = n_my; ch_opp[nm] = n_opp; ++nm;
        }
        if (AbortRequested(abort_flag, deadline)) return 0;
        if (nm == 0) {
            StoreTT(h, my, opp, (best > orig_a) ? best : -64, (best < orig_b) ? best : 64, best_sq, emp, is_mpc);
            return best;
        }
        for (int i = 1; i < nm; ++i) {
            const int mv = mvs[i], sc = scs[i];
            const uint64_t cm = ch_my[i], co = ch_opp[i];
            int j = i - 1;
            while (j >= 0 && scs[j] < sc) {
                mvs[j + 1] = mvs[j]; scs[j + 1] = scs[j];
                ch_my[j + 1] = ch_my[j]; ch_opp[j + 1] = ch_opp[j];
                --j;
            }
            mvs[j + 1] = mv; scs[j + 1] = sc; ch_my[j + 1] = cm; ch_opp[j + 1] = co;
        }

        // YBWC: If TT move wasn't searched yet, search Move 0 first to establish tight alpha bound!
        int start_i = 0;
        if (!searched_first) {
            best = -NegaMaxTask(ch_opp[0], ch_my[0], -beta, -alpha, emp - 1, false, abort_flag, deadline, nullptr, mpc_z);
            if (AbortRequested(abort_flag, deadline)) return 0;
            best_sq = mvs[0];
            if (best > alpha) alpha = best;
            if (alpha >= beta || nm == 1) {
                StoreTT(h, my, opp, (best > orig_a) ? best : -64, (best < orig_b) ? best : 64, best_sq, emp, is_mpc);
                return best;
            }
            start_i = 1;
        }

        std::atomic<int> shared_a{alpha};
        std::atomic<bool> cutoff{false};
        std::atomic_flag lock = ATOMIC_FLAG_INIT;

        #pragma omp taskgroup
        {
            for (int i = start_i; i < nm; ++i) {
                const uint64_t cm = ch_my[i], co = ch_opp[i];
                const int mv = mvs[i];
                #pragma omp task firstprivate(cm, co, mv, beta, emp, abort_flag, deadline, mpc_z) shared(shared_a, cutoff, lock, best, best_sq)
                {
                    if (!cutoff.load(std::memory_order_acquire) &&
                        !(abort_flag && abort_flag->load(std::memory_order_relaxed))) {
                        int a = shared_a.load(std::memory_order_acquire);
                        if (a < beta) {
                            int val = -NegaMaxTask(co, cm, -a - 1, -a, emp - 1, false, abort_flag, deadline, nullptr, mpc_z);
                            if (val > a && val < beta && !cutoff.load(std::memory_order_acquire) &&
                                !(abort_flag && abort_flag->load(std::memory_order_relaxed))) {
                                val = -NegaMaxTask(co, cm, -beta, -val, emp - 1, false, abort_flag, deadline, nullptr, mpc_z);
                            }
                            if (!(abort_flag && abort_flag->load(std::memory_order_relaxed))) {
                                while (lock.test_and_set(std::memory_order_acquire)) {}
                                if (val > best) { best = val; best_sq = mv; }
                                int cur = shared_a.load(std::memory_order_relaxed);
                                if (val > cur) {
                                    shared_a.store(val, std::memory_order_release);
                                    if (val >= beta) cutoff.store(true, std::memory_order_release);
                                }
                                lock.clear(std::memory_order_release);
                            }
                        }
                    }
                }
            }
        }
        if (AbortRequested(abort_flag, deadline)) return 0;
        StoreTT(h, my, opp, (best > orig_a) ? best : -64, (best < orig_b) ? best : 64, best_sq, emp, is_mpc);
        return best;
    }

    int SortRootMoves(const Othello8State& st, const float* policy_logits,
                      int mvs[36], uint64_t ch_my[36], uint64_t ch_opp[36],
                      const float* child_vals = nullptr) const {
        const uint64_t leg = LegalMovesAvx2(st.my, st.opp);
        if (!leg) return 0;
        const int emp = __builtin_popcountll(~(st.my | st.opp));
        int tt_mv = -1;
        if (emp >= 6) {
            int tlo, thi, tbsq;
            if (ProbeTT(Hash(st.my, st.opp), st.my, st.opp, tlo, thi, tbsq)) tt_mv = tbsq;
        }
        float scs[36];
        int nm = 0;
        const uint64_t occ = st.my | st.opp;
        const uint64_t odd_m = OddParityMask(~occ);
        uint64_t rem = leg;
        while (rem) {
            const int sq = __builtin_ctzll(rem); rem &= rem - 1;
            const uint64_t fl = FlipsAvx2(st.my, st.opp, sq);
            const uint64_t n_my = st.my | (1ULL << sq) | fl, n_opp = st.opp & ~fl;
            float sc = (sq == tt_mv) ? 1e6f : 0.0f;
            if (child_vals) {
                // Direct 93%-accurate L20 value head on every child (higher -val = better for us!)
                sc += 10000.0f * (-child_vals[nm]);
                if (policy_logits) sc += 100.0f * policy_logits[sq];
            } else if (policy_logits) {
                sc += 500.0f * policy_logits[sq];
            } else {
                const uint64_t bit = 1ULL << sq;
                sc += float(StaticSqBonus(sq, occ));
                if (bit & odd_m) sc += 80.0f;
                const uint64_t ol = LegalMovesAvx2(n_opp, n_my);
                if (!ol) sc += 2500.0f;
                else sc -= 48.0f * __builtin_popcountll(ol) + 144.0f * __builtin_popcountll(ol & kCorners);
            }
            mvs[nm] = sq; scs[nm] = sc; ch_my[nm] = n_my; ch_opp[nm] = n_opp; ++nm;
        }
        for (int i = 1; i < nm; ++i) {
            const int mv = mvs[i]; const float sc = scs[i];
            const uint64_t cm = ch_my[i], co = ch_opp[i];
            int j = i - 1;
            while (j >= 0 && scs[j] < sc) {
                mvs[j + 1] = mvs[j]; scs[j + 1] = scs[j];
                ch_my[j + 1] = ch_my[j]; ch_opp[j + 1] = ch_opp[j];
                --j;
            }
            mvs[j + 1] = mv; scs[j + 1] = sc; ch_my[j + 1] = cm; ch_opp[j + 1] = co;
        }
        return nm;
    }

    // Exact full-score endgame solve via WDL-seeded Aspiration (returns optimal move & disc diff).
    // timeout_ms <= 0 => unbounded legacy behavior; timeout_ms > 0 stops at deadline and
    // returns the best completed/ordered legal move (with *out_timed_out=true).
    int SolveBestMove(const Othello8State& st, int& out_score, const float* policy_logits = nullptr,
                      const float* child_vals = nullptr, double timeout_ms = 0.0,
                      bool* out_timed_out = nullptr) {
        if (out_timed_out) *out_timed_out = false;
        nodes.store(0, std::memory_order_relaxed);
        int mvs[36]; uint64_t ch_my[36], ch_opp[36];
        const int nm = SortRootMoves(st, policy_logits, mvs, ch_my, ch_opp, child_vals);
        if (nm == 0) { out_score = 0; return -1; }
        const int emp = __builtin_popcountll(~(st.my | st.opp));

        const bool timed = std::isfinite(timeout_ms) && timeout_ms > 0.0;
        std::atomic<bool> abort_flag{false};
        const std::atomic<bool>* abp = timed ? &abort_flag : nullptr;
        const Clock::time_point deadline = timed ? DeadlineAfterMs(timeout_ms)
                                                 : Clock::time_point::max();

        if (num_threads <= 1 || emp < 12 || nm == 1) {
            uint64_t ln = 0;
            int alpha = -65, best_sq = mvs[0];
            bool any = false;
            for (int i = 0; i < nm; ++i) {
                if (AbortRequested(abp, deadline)) { if (out_timed_out) *out_timed_out = true; break; }
                int v;
                if (i == 0) {
                    v = -NegaMax(ch_opp[i], ch_my[i], -65, -alpha, emp - 1, false, ln, 0.0f, abp, deadline);
                } else {
                    v = -NegaMax(ch_opp[i], ch_my[i], -alpha - 1, -alpha, emp - 1, false, ln, 0.0f, abp, deadline);
                    if (AbortRequested(abp, deadline)) { if (out_timed_out) *out_timed_out = true; break; }
                    if (v > alpha) v = -NegaMax(ch_opp[i], ch_my[i], -65, -v, emp - 1, false, ln, 0.0f, abp, deadline);
                }
                if (AbortRequested(abp, deadline)) { if (out_timed_out) *out_timed_out = true; break; }
                if (!any || v > alpha) { alpha = v; best_sq = mvs[i]; any = true; }
            }
            nodes.store(ln, std::memory_order_relaxed);
            out_score = any ? alpha : 0;
            return best_sq;
        }

        // For emp >= 16: seed TT + PV move with ultra-fast WDL (-1, +1) pass first (within timeout).
        int init_a = -65, init_b = 65;
        if (emp >= 16) {
            if (AbortRequested(abp, deadline)) { if (out_timed_out) *out_timed_out = true; out_score = 0; return mvs[0]; }
            double wdl_timeout = 0.0;
            if (timed) {
                const double rem_ms = std::chrono::duration<double, std::milli>(deadline - Clock::now()).count();
                if (rem_ms <= 0.0) {
                    if (out_timed_out) *out_timed_out = true;
                    out_score = 0;
                    return mvs[0];
                }
                wdl_timeout = rem_ms;
            }
            int wdl = 0;
            int wmv = SolveWdlBestMove(st, wdl, policy_logits, wdl_timeout, child_vals);
            // Re-place WDL best move at index 0 if it is a legal root move.
            if (wmv >= 0 && wmv < 64 && (st.LegalMask() & (1ULL << wmv))) {
                for (int i = 1; i < nm; ++i) {
                    if (mvs[i] == wmv) {
                        std::swap(mvs[0], mvs[i]);
                        std::swap(ch_my[0], ch_my[i]);
                        std::swap(ch_opp[0], ch_opp[i]);
                        break;
                    }
                }
            }
            const uint64_t root_leg = st.LegalMask();
            const bool aborted_after_wdl = AbortRequested(abp, deadline);
            if (aborted_after_wdl || wdl == -2) {
                if (aborted_after_wdl || timed) {
                    if (out_timed_out) *out_timed_out = true;
                }
                out_score = 0;
                return (wmv >= 0 && wmv < 64 && (root_leg & (1ULL << wmv))) ? wmv : mvs[0];
            }
            // Only accept a proven draw when WDL did not time out.
            if (wdl == 0 && !aborted_after_wdl) {
                out_score = 0;
                return mvs[0];  // Exact 0 draw already proven (wmv moved to index 0).
            }
            if (wdl > 0) init_a = 1;
            else         init_b = -1;
        }

        int best_val = -65, best_sq = mvs[0], best_idx = 0;
        bool best_valid = false;
        #pragma omp parallel num_threads(num_threads)
        {
            #pragma omp single
            {
                int v0 = -NegaMaxTask(ch_opp[0], ch_my[0], -init_b, -init_a, emp - 1, false, abp, deadline);
                if (!AbortRequested(abp, deadline)) {
                    if (v0 < init_a || v0 > init_b) {
                        v0 = -NegaMaxTask(ch_opp[0], ch_my[0], -65, 65, emp - 1, false, abp, deadline);
                    }
                }
                if (!AbortRequested(abp, deadline)) {
                    best_val = v0; best_sq = mvs[0]; best_idx = 0; best_valid = true;
                }
                if (best_valid) {
                    std::atomic<int> shared_a{std::max(best_val, init_a - 1)};
                    std::atomic_flag lock = ATOMIC_FLAG_INIT;
                    #pragma omp taskgroup
                    {
                        for (int i = 1; i < nm; ++i) {
                            const uint64_t cm = ch_my[i], co = ch_opp[i];
                            const int mv = mvs[i], idx = i;
                            #pragma omp task firstprivate(cm, co, mv, idx, emp, init_b, abp, deadline) shared(shared_a, lock, best_val, best_sq, best_idx, best_valid)
                            {
                                if (!AbortRequested(abp, deadline)) {
                                    int a = shared_a.load(std::memory_order_acquire);
                                    if (a < init_b) {
                                        int v = -NegaMaxTask(co, cm, -a - 1, -a, emp - 1, false, abp, deadline);
                                        if (!AbortRequested(abp, deadline) && v > a) {
                                            v = -NegaMaxTask(co, cm, -init_b, -v, emp - 1, false, abp, deadline);
                                        }
                                        if (!AbortRequested(abp, deadline)) {
                                            while (lock.test_and_set(std::memory_order_acquire)) {}
                                            if (!best_valid || v > best_val || (v == best_val && idx < best_idx)) {
                                                best_val = v; best_sq = mv; best_idx = idx; best_valid = true;
                                            }
                                            if (v > shared_a.load(std::memory_order_relaxed)) {
                                                shared_a.store(v, std::memory_order_release);
                                            }
                                            lock.clear(std::memory_order_release);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        const bool aborted = AbortRequested(abp, deadline);
        if (aborted) { if (out_timed_out) *out_timed_out = true; }
        if (!best_valid) {
            out_score = 0;
            return mvs[0];
        }
        if (!aborted) {
            StoreTT(Hash(st.my, st.opp), st.my, st.opp, best_val, best_val, best_sq, emp);
        }
        out_score = best_val;
        return best_sq;
    }

    // Win/Draw/Loss Solve (alpha=-1, beta=+1) with optional timeout_ms and optional Multi-ProbCut (mpc_z > 0)!
    //   Returns out_wdl in {+1 (WIN), 0 (DRAW), -1 (ALL MOVES LOSE), -2 (TIMED OUT)}!
    int SolveWdlBestMove(const Othello8State& st, int& out_wdl, const float* policy_logits = nullptr,
                         double timeout_ms = 0.0, const float* child_vals = nullptr,
                         const float (*ply1_vals_by_sq)[64] = nullptr, float mpc_z = 0.0f) {
        nodes.store(0, std::memory_order_relaxed);
        int mvs[36]; uint64_t ch_my[36], ch_opp[36];
        const int nm = SortRootMoves(st, policy_logits, mvs, ch_my, ch_opp, child_vals);
        if (nm == 0) { out_wdl = 0; return -1; }
        const int emp = __builtin_popcountll(~(st.my | st.opp));

        const bool timed = std::isfinite(timeout_ms) && timeout_ms > 0.0;
        std::atomic<bool> abort_flag{false};
        const std::atomic<bool>* abp = timed ? &abort_flag : nullptr;
        const auto deadline = timed ? DeadlineAfterMs(timeout_ms)
                                    : std::chrono::steady_clock::time_point::max();

        int best_wdl = -2, best_sq = mvs[0];
        #pragma omp parallel num_threads(num_threads)
        {
            #pragma omp single
            {
                const float* p1_0 = ply1_vals_by_sq ? ply1_vals_by_sq[mvs[0]] : nullptr;
                const int v0 = -NegaMaxTask(ch_opp[0], ch_my[0], -1, 1, emp - 1, false, abp, deadline, p1_0, mpc_z);
                if (!abort_flag.load(std::memory_order_relaxed)) {
                    best_wdl = (v0 > 0) ? 1 : ((v0 == 0) ? 0 : -1);
                    best_sq  = mvs[0];

                    if (best_wdl < 1 && nm > 1) {
                        std::atomic<int> shared_a{best_wdl};
                        std::atomic<bool> won{false};
                        std::atomic_flag lock = ATOMIC_FLAG_INIT;
                        #pragma omp taskgroup
                        {
                            for (int i = 1; i < nm; ++i) {
                                const uint64_t cm = ch_my[i], co = ch_opp[i];
                                const int mv = mvs[i];
                                const float* p1_i = ply1_vals_by_sq ? ply1_vals_by_sq[mv] : nullptr;
                                #pragma omp task firstprivate(cm, co, mv, emp, abp, deadline, p1_i, mpc_z) shared(shared_a, won, lock, best_wdl, best_sq)
                                {
                                    if (!won.load(std::memory_order_acquire) &&
                                        !(abp && abp->load(std::memory_order_relaxed))) {
                                        int a = shared_a.load(std::memory_order_acquire);
                                        if (a < 1) {
                                            int v = -NegaMaxTask(co, cm, -1, -a, emp - 1, false, abp, deadline, p1_i, mpc_z);
                                            if (!(abp && abp->load(std::memory_order_relaxed))) {
                                                const int w = (v > 0) ? 1 : ((v == 0) ? 0 : -1);
                                                while (lock.test_and_set(std::memory_order_acquire)) {}
                                                if (w > best_wdl) {
                                                    best_wdl = w; best_sq = mv;
                                                    shared_a.store(w, std::memory_order_release);
                                                    if (w >= 1) won.store(true, std::memory_order_release);
                                                }
                                                lock.clear(std::memory_order_release);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        bool aborted = abort_flag.load(std::memory_order_relaxed);
        if (timed && !aborted && Clock::now() >= deadline) {
            abort_flag.store(true, std::memory_order_relaxed);
            aborted = true;
        }
        const uint64_t root_leg = st.LegalMask();
        const bool best_legal = (best_sq >= 0 && best_sq < 64 && (root_leg & (1ULL << best_sq)));
        const int fallback_mv = best_legal ? best_sq : mvs[0];
        if (aborted && best_wdl < 1) {
            // Draw/loss/unknown is not fully proven across all root moves after
            // an abort; never report a false PROVEN DRAW. Preserve a legal move.
            out_wdl = -2;
            return fallback_mv;
        }
        out_wdl = best_wdl;
        return fallback_mv;
    }

    // Independent unpruned/minimal single-thread reference minimax for soundness verification!
    static int RefMinimax(uint64_t my, uint64_t opp, int alpha, int beta, bool prev_pass) {
        const uint64_t leg = LegalMovesBitboard(my, opp);
        if (!leg) {
            if (prev_pass) return __builtin_popcountll(my) - __builtin_popcountll(opp);
            return -RefMinimax(opp, my, -beta, -alpha, true);
        }
        int best = -65;
        uint64_t rem = leg;
        while (rem) {
            const int sq = __builtin_ctzll(rem); rem &= rem - 1;
            const uint64_t fl = FlipsBitboard(my, opp, sq);
            const int v = -RefMinimax(opp & ~fl, my | (1ULL << sq) | fl, -beta, -alpha, false);
            if (v > best) best = v;
            if (v > alpha) { alpha = v; if (alpha >= beta) break; }
        }
        return best;
    }
};

// =============================================================================
// GPU-Batched Iterative-Deepening PVS Alpha-Beta with 2-Ply RTX 4090 Frontier Batching!
//   - Eliminates MCTS Q-averaging dilution & B=128 virtual-loss distortion completely!
//   - At depth==2: packs all ~64-128 grandchildren into ONE 0.18 ms CUDA-Graph EvalBatchFast call!
//   - Persistent 1M-entry CPU eval cache + 1M-entry AB TT + exact <=10-empty terminal transition!
// =============================================================================
struct MarsGpuAlphaBeta {
    struct AbTT {
        uint64_t my = 0, opp = 0;
        int32_t  score = 0;
        int8_t   depth = -1, flag = 0, best_sq = -1, pad = 0;
    };
    struct EvalCache {
        uint64_t my = 0, opp = 0;
        int32_t  score = 0;
        uint32_t valid = 0;
    };
    static constexpr size_t kAbTTSize = 1u << 20;
    static constexpr size_t kEvCacheSize = 1u << 20;
    static constexpr int kInf = 20000;
    static constexpr int kWinBase = 10000;

    MarsGpuMctsEngine& eng;
    ExactEndgameSolver* end_sol = nullptr;
    std::vector<AbTT> tt;
    std::vector<EvalCache> ecache;
    int killers[64][2]{};

    uint64_t gpu_batches = 0, gpu_evals = 0, cache_hits = 0, ab_nodes = 0;
    bool timed_out = false;
    std::atomic<bool> node_abort{false};
    std::chrono::steady_clock::time_point deadline;

    MarsGpuAlphaBeta(MarsGpuMctsEngine& e, ExactEndgameSolver* sol = nullptr)
        : eng(e), end_sol(sol), tt(kAbTTSize), ecache(kEvCacheSize) {}

    static inline size_t HashBoard(uint64_t m, uint64_t o, size_t mask) {
        uint64_t h = m * 0x9e3779b97f4a7c15ULL ^ (o * 0xbf58476d1ce4e5b9ULL);
        h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL; h ^= h >> 27;
        return size_t(h) & mask;
    }

    static inline int ExactDiscScore(int disc) {
        if (disc > 0) return kWinBase + disc;
        if (disc < 0) return -kWinBase + disc;
        return 0;
    }

    static inline int NeuralScore(float v) {
        int s = int(std::lround(std::clamp(v, -0.9999f, 0.9999f) * 9999.0f));
        return std::clamp(s, -9999, 9999);
    }

    inline bool ProbeEval(uint64_t my, uint64_t opp, int& out_sc) {
        const EvalCache& e = ecache[HashBoard(my, opp, kEvCacheSize - 1)];
        if (e.valid && e.my == my && e.opp == opp) {
            out_sc = e.score;
            ++cache_hits;
            return true;
        }
        return false;
    }

    inline void StoreEval(uint64_t my, uint64_t opp, int sc) {
        EvalCache& e = ecache[HashBoard(my, opp, kEvCacheSize - 1)];
        e.my = my; e.opp = opp; e.score = sc; e.valid = 1;
    }

    inline bool CheckDeadline() {
        if (timed_out) return true;
        if (std::chrono::steady_clock::now() >= deadline) {
            timed_out = true;
            return true;
        }
        return false;
    }

    // Batch-evaluate any uncached boards in `bm/bo[0..n-1]` using CUDA-Graph EvalBatchFast!
    // Arbitrary n is supported: misses are collected dynamically and evaluated in max_B chunks.
    void BatchEvalBoards(const uint64_t* bm, const uint64_t* bo, int n, int* out_sc) {
        if (n <= 0 || timed_out) return;
        if (CheckDeadline()) return;
        std::vector<int> miss_idx;
        miss_idx.reserve(size_t(n));
        for (int i = 0; i < n; ++i) {
            int sc = 0;
            if (ProbeEval(bm[i], bo[i], sc)) {
                out_sc[i] = sc;
            } else {
                miss_idx.push_back(i);
            }
        }
        const int nm = int(miss_idx.size());
        const int chunk_cap = std::max(1, eng.max_B);
        for (int off = 0; off < nm; off += chunk_cap) {
            if (CheckDeadline()) return;
            const int ch = std::min(chunk_cap, nm - off);
            for (int k = 0; k < ch; ++k) {
                const int idx = miss_idx[size_t(off + k)];
                eng.h_fb_my[k]  = bm[idx];
                eng.h_fb_opp[k] = bo[idx];
            }
            eng.EvalBatchFast(ch);
            ++gpu_batches;
            gpu_evals += uint64_t(ch);
            for (int k = 0; k < ch; ++k) {
                const int idx = miss_idx[size_t(off + k)];
                const int sc = NeuralScore(eng.h_fb_val[k]);
                out_sc[idx] = sc;
                StoreEval(bm[idx], bo[idx], sc);
            }
            if (CheckDeadline()) return;
        }
    }

    // Exact 1-ply frontier: evaluates all legal children in ONE GPU batch!
    int Eval1PlyBatch(uint64_t my, uint64_t opp, int& best_sq) {
        best_sq = -1;
        if (CheckDeadline()) return 0;
        const uint64_t leg = ExactEndgameSolver::LegalMovesAvx2(my, opp);
        if (!leg) {
            best_sq = -1;
            if (!ExactEndgameSolver::LegalMovesAvx2(opp, my))
                return ExactDiscScore(__builtin_popcountll(my) - __builtin_popcountll(opp));
            int sc = 0;
            if (!ProbeEval(opp, my, sc)) {
                if (CheckDeadline()) return 0;
                eng.h_fb_my[0] = opp; eng.h_fb_opp[0] = my;
                eng.EvalBatchFast(1); ++gpu_batches; ++gpu_evals;
                if (CheckDeadline()) return 0;
                sc = NeuralScore(eng.h_fb_val[0]);
                StoreEval(opp, my, sc);
            }
            return -sc;
        }
        int mvs[36], scs[36], nm = 0;
        uint64_t bm[36], bo[36];
        bool is_term[36];
        int term_sc[36];
        uint64_t rem = leg;
        while (rem) {
            const int sq = __builtin_ctzll(rem); rem &= rem - 1;
            const uint64_t fl = ExactEndgameSolver::FlipsAvx2(my, opp, sq);
            const uint64_t c_opp = my | (1ULL << sq) | fl;
            const uint64_t c_my  = opp & ~fl;
            mvs[nm] = sq;
            if (!ExactEndgameSolver::LegalMovesAvx2(c_my, c_opp) &&
                !ExactEndgameSolver::LegalMovesAvx2(c_opp, c_my)) {
                is_term[nm] = true;
                term_sc[nm] = ExactDiscScore(__builtin_popcountll(c_opp) - __builtin_popcountll(c_my));
            } else {
                is_term[nm] = false;
                bm[nm] = c_my; bo[nm] = c_opp;
            }
            ++nm;
        }
        // Pack only non-terminals
        uint64_t qm[36], qo[36]; int qidx[36], qn = 0;
        for (int i = 0; i < nm; ++i) if (!is_term[i]) { qm[qn] = bm[i]; qo[qn] = bo[i]; qidx[qn++] = i; }
        int qsc[36] = {};
        if (qn > 0) {
            BatchEvalBoards(qm, qo, qn, qsc);
            if (timed_out) { best_sq = -1; return 0; }
        }
        if (CheckDeadline()) { best_sq = -1; return 0; }
        for (int i = 0; i < nm; ++i) scs[i] = is_term[i] ? term_sc[i] : 0;
        for (int k = 0; k < qn; ++k) scs[qidx[k]] = -qsc[k];

        int best = std::numeric_limits<int>::min(); best_sq = mvs[0];
        for (int i = 0; i < nm; ++i) {
            if (scs[i] > best) { best = scs[i]; best_sq = mvs[i]; }
        }
        return best;
    }

    // Exact 2-ply frontier: enumerates and evaluates ALL grandchildren (no fixed
    // 512 cap and no kInf fallback). Grandchild counts above the old cap (e.g.
    // 522/532/533/596 legal positions) are chunked through BatchEvalBoards.
    int Eval2PlyBatch(uint64_t my, uint64_t opp, int& best_sq) {
        best_sq = -1;
        if (CheckDeadline()) return 0;
        const uint64_t leg = ExactEndgameSolver::LegalMovesAvx2(my, opp);
        if (!leg) {
            best_sq = -1;
            if (!ExactEndgameSolver::LegalMovesAvx2(opp, my))
                return ExactDiscScore(__builtin_popcountll(my) - __builtin_popcountll(opp));
            int dummy = -1;
            const int sc = -Eval1PlyBatch(opp, my, dummy);
            if (timed_out) return 0;
            return sc;
        }
        int mvs[36], nm = 0;
        std::vector<int> child_start, child_cnt, child_fixed;
        std::vector<uint8_t> child_is_fixed;
        child_start.reserve(36); child_cnt.reserve(36); child_fixed.reserve(36);
        child_is_fixed.reserve(36);

        std::vector<uint64_t> gm, go;
        std::vector<int> g_fixed;
        std::vector<uint8_t> g_is_fixed;
        gm.reserve(1200); go.reserve(1200); g_fixed.reserve(1200); g_is_fixed.reserve(1200);

        uint64_t rem = leg;
        while (rem) {
            const int sq = __builtin_ctzll(rem); rem &= rem - 1;
            const uint64_t fl = ExactEndgameSolver::FlipsAvx2(my, opp, sq);
            const uint64_t c_opp = my | (1ULL << sq) | fl;  // my's stones after move
            const uint64_t c_my  = opp & ~fl;               // opp's stones (opp to move!)
            mvs[nm] = sq;
            child_start.push_back(int(gm.size()));
            const uint64_t rleg = ExactEndgameSolver::LegalMovesAvx2(c_my, c_opp);
            if (!rleg) {
                if (!ExactEndgameSolver::LegalMovesAvx2(c_opp, c_my)) {
                    child_is_fixed.push_back(1);
                    child_fixed.push_back(ExactDiscScore(__builtin_popcountll(c_opp) - __builtin_popcountll(c_my)));
                    child_cnt.push_back(0);
                } else {
                    // Opp passes -> my to move on (c_opp, c_my)!
                    child_is_fixed.push_back(0);
                    child_fixed.push_back(0);
                    gm.push_back(c_opp); go.push_back(c_my);
                    g_is_fixed.push_back(0); g_fixed.push_back(0);
                    child_cnt.push_back(1);
                }
            } else {
                child_is_fixed.push_back(0);
                child_fixed.push_back(0);
                uint64_t rr = rleg;
                int cnt = 0;
                while (rr) {
                    const int rsq = __builtin_ctzll(rr); rr &= rr - 1;
                    const uint64_t rfl = ExactEndgameSolver::FlipsAvx2(c_my, c_opp, rsq);
                    const uint64_t g_my  = c_opp & ~rfl;                  // my to move!
                    const uint64_t g_opp = c_my | (1ULL << rsq) | rfl;    // opp's stones
                    const bool term = !ExactEndgameSolver::LegalMovesAvx2(g_my, g_opp) &&
                                      !ExactEndgameSolver::LegalMovesAvx2(g_opp, g_my);
                    gm.push_back(g_my); go.push_back(g_opp);
                    g_is_fixed.push_back(term ? 1 : 0);
                    g_fixed.push_back(term ? ExactDiscScore(__builtin_popcountll(g_my) - __builtin_popcountll(g_opp)) : 0);
                    ++cnt;
                }
                child_cnt.push_back(cnt);
            }
            ++nm;
        }

        // Batch-evaluate every non-terminal grandchild (chunked by eng.max_B inside BatchEvalBoards).
        std::vector<uint64_t> qm, qo;
        std::vector<int> qidx, qsc;
        qm.reserve(gm.size()); qo.reserve(gm.size()); qidx.reserve(gm.size());
        for (int g = 0; g < int(gm.size()); ++g) {
            if (!g_is_fixed[size_t(g)]) {
                qm.push_back(gm[size_t(g)]);
                qo.push_back(go[size_t(g)]);
                qidx.push_back(g);
            }
        }
        const int qn = int(qidx.size());
        if (qn > 0) {
            qsc.assign(size_t(qn), 0);
            BatchEvalBoards(qm.data(), qo.data(), qn, qsc.data());
            if (timed_out) { best_sq = -1; return 0; }
            for (int k = 0; k < qn; ++k) g_fixed[size_t(qidx[size_t(k)])] = qsc[size_t(k)];
        }
        if (CheckDeadline()) { best_sq = -1; return 0; }

        int best = std::numeric_limits<int>::min();
        best_sq = mvs[0];
        for (int i = 0; i < nm; ++i) {
            int csc;
            if (child_is_fixed[size_t(i)]) {
                csc = child_fixed[size_t(i)];
            } else {
                const int s0 = child_start[size_t(i)];
                const int s1 = s0 + child_cnt[size_t(i)];
                if (s1 <= s0) {
                    csc = 0;  // no legal reply; should only occur in handled fixed cases
                } else {
                    csc = std::numeric_limits<int>::max();
                    for (int g = s0; g < s1; ++g)
                        csc = std::min(csc, g_fixed[size_t(g)]);
                }
            }
            if (csc > best) { best = csc; best_sq = mvs[i]; }
        }
        return best;
    }

    int Pvs(uint64_t my, uint64_t opp, int alpha, int beta, int depth, int ply, bool prev_pass) {
        ++ab_nodes;
        if (timed_out) return 0;
        if ((ab_nodes & 31u) == 0 && std::chrono::steady_clock::now() >= deadline) {
            timed_out = true;
            return 0;
        }

        const int emp = __builtin_popcountll(~(my | opp));
        if (emp == 0) return ExactDiscScore(__builtin_popcountll(my) - __builtin_popcountll(opp));
        // Seamless transition to exact endgame solver inside Alpha-Beta, still
        // bounded by the alpha-beta search deadline.
        if (emp <= 10 && end_sol != nullptr) {
            uint64_t ln = 0;
            const int disc = end_sol->NegaMax(my, opp, -65, 65, emp, prev_pass, ln,
                                              0.0f, &node_abort, deadline);
            if (timed_out || node_abort.load(std::memory_order_relaxed)) {
                timed_out = true;
                return 0;
            }
            return ExactDiscScore(disc);
        }

        if (depth <= 1) {
            int bsq = -1;
            const int sc = Eval1PlyBatch(my, opp, bsq);
            if (timed_out) return 0;
            if (bsq >= 0) {
                AbTT& e = tt[HashBoard(my, opp, kAbTTSize - 1)];
                if (e.my != my || e.opp != opp || e.depth <= 1) {
                    e.my = my; e.opp = opp; e.score = sc; e.depth = 1; e.flag = 0; e.best_sq = int8_t(bsq);
                }
            }
            return sc;
        }
        if (depth == 2) {
            int bsq = -1;
            const int sc = Eval2PlyBatch(my, opp, bsq);
            if (timed_out) return 0;
            if (bsq >= 0) {
                AbTT& e = tt[HashBoard(my, opp, kAbTTSize - 1)];
                if (e.my != my || e.opp != opp || e.depth <= 2) {
                    e.my = my; e.opp = opp; e.score = sc; e.depth = 2; e.flag = 0; e.best_sq = int8_t(bsq);
                }
            }
            return sc;
        }

        const uint64_t leg = ExactEndgameSolver::LegalMovesAvx2(my, opp);
        if (!leg) {
            if (prev_pass) return ExactDiscScore(__builtin_popcountll(my) - __builtin_popcountll(opp));
            return -Pvs(opp, my, -beta, -alpha, depth, ply + 1, true);
        }

        const int orig_a = alpha;
        const size_t h = HashBoard(my, opp, kAbTTSize - 1);
        int tt_mv = -1;
        {
            const AbTT& e = tt[h];
            if (e.my == my && e.opp == opp && e.depth >= 0) {
                tt_mv = e.best_sq;
                if (e.depth >= depth) {
                    if (e.flag == 0) return e.score;
                    if (e.flag == 1 && e.score >= beta)  return e.score;
                    if (e.flag == 2 && e.score <= alpha) return e.score;
                }
            }
        }

        // Generate & order moves (TT best -> cached neural eval -> killer -> static+mobility!)
        int mvs[36], scs[36], nm = 0;
        uint64_t ch_my[36], ch_opp[36];
        const uint64_t occ = my | opp;
        uint64_t rem = leg;
        while (rem) {
            const int sq = __builtin_ctzll(rem); rem &= rem - 1;
            const uint64_t fl = ExactEndgameSolver::FlipsAvx2(my, opp, sq);
            const uint64_t n_my = my | (1ULL << sq) | fl, n_opp = opp & ~fl;
            int sc = 0;
            if (sq == tt_mv) sc = 2000000;
            else {
                int csc = 0;
                if (ProbeEval(n_opp, n_my, csc)) {
                    sc = 500000 - csc * 30;  // Higher -csc = better for my!
                } else {
                    if (ply < 64 && (sq == killers[ply][0] || sq == killers[ply][1])) sc += 50000;
                    sc += ExactEndgameSolver::StaticSqBonus(sq, occ);
                    const uint64_t ol = ExactEndgameSolver::LegalMovesAvx2(n_opp, n_my);
                    if (!ol) sc += 2500;
                    else sc -= 48 * __builtin_popcountll(ol) + 144 * __builtin_popcountll(ol & ExactEndgameSolver::kCorners);
                }
            }
            mvs[nm] = sq; scs[nm] = sc; ch_my[nm] = n_my; ch_opp[nm] = n_opp; ++nm;
        }
        // At high internal nodes (depth >= 4) without a TT move, batch-eval children in 0.15ms for 93% ordering!
        if (depth >= 4 && tt_mv < 0 && nm >= 2) {
            int cscs[36];
            BatchEvalBoards(ch_opp, ch_my, nm, cscs);
            if (timed_out) return 0;
            for (int i = 0; i < nm; ++i) scs[i] = 500000 - cscs[i] * 30;
        }
        for (int i = 1; i < nm; ++i) {
            const int mv = mvs[i], sc = scs[i];
            const uint64_t cm = ch_my[i], co = ch_opp[i];
            int j = i - 1;
            while (j >= 0 && scs[j] < sc) {
                mvs[j + 1] = mvs[j]; scs[j + 1] = scs[j];
                ch_my[j + 1] = ch_my[j]; ch_opp[j + 1] = ch_opp[j];
                --j;
            }
            mvs[j + 1] = mv; scs[j + 1] = sc; ch_my[j + 1] = cm; ch_opp[j + 1] = co;
        }

        int best = -kInf, best_sq = mvs[0];
        for (int i = 0; i < nm; ++i) {
            int val;
            if (i == 0) {
                val = -Pvs(ch_opp[i], ch_my[i], -beta, -alpha, depth - 1, ply + 1, false);
            } else {
                val = -Pvs(ch_opp[i], ch_my[i], -alpha - 1, -alpha, depth - 1, ply + 1, false);
                if (!timed_out && val > alpha && val < beta) {
                    val = -Pvs(ch_opp[i], ch_my[i], -beta, -val, depth - 1, ply + 1, false);
                }
            }
            if (timed_out) return 0;
            if (val > best) { best = val; best_sq = mvs[i]; }
            if (val > alpha) alpha = val;
            if (alpha >= beta) {
                if (ply < 64 && mvs[i] != killers[ply][0]) {
                    killers[ply][1] = killers[ply][0];
                    killers[ply][0] = mvs[i];
                }
                break;
            }
        }
        AbTT& e = tt[h];
        if (e.my != my || e.opp != opp || depth >= e.depth) {
            e.my = my; e.opp = opp; e.score = best; e.depth = int8_t(depth); e.best_sq = int8_t(best_sq);
            e.flag = (best <= orig_a) ? 2 : ((best >= beta) ? 1 : 0);
        }
        return best;
    }

    struct AbResult { int best_move = -1; int score = 0; int depth = 0; uint64_t batches = 0; uint64_t evals = 0; uint64_t hits = 0; double ms = 0; };

    AbResult Search(const Othello8State& st, double budget_ms) {
        const auto t0 = std::chrono::steady_clock::now();
        const double safe_budget_ms = (std::isfinite(budget_ms) && budget_ms > 0.0) ? budget_ms : 0.0;
        deadline = t0 + std::chrono::microseconds(
            int64_t(std::max(0.01, safe_budget_ms - 0.5) * 1000.0));
        gpu_batches = 0; gpu_evals = 0; cache_hits = 0; ab_nodes = 0; timed_out = false;
        node_abort.store(false, std::memory_order_relaxed);
        std::memset(killers, -1, sizeof(killers));

        const uint64_t leg = ExactEndgameSolver::LegalMovesAvx2(st.my, st.opp);
        if (!leg) return AbResult{-1, 0, 0, 0, 0, 0, 0.0};
        if (__builtin_popcountll(leg) == 1) return AbResult{__builtin_ctzll(leg), 0, 0, 0, 0, 0, 0.0};

        int mvs[36], nm = 0;
        uint64_t ch_my[36], ch_opp[36];
        uint64_t rem = leg;
        while (rem) {
            const int sq = __builtin_ctzll(rem); rem &= rem - 1;
            const uint64_t fl = ExactEndgameSolver::FlipsAvx2(st.my, st.opp, sq);
            mvs[nm] = sq;
            ch_my[nm]  = st.my | (1ULL << sq) | fl;
            ch_opp[nm] = st.opp & ~fl;
            ++nm;
        }
        // Depth-1 initial ordering via single GPU batch (0.15 ms), bounded by deadline.
        if (CheckDeadline()) {
            const double ms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return AbResult{mvs[0], 0, 0, gpu_batches, gpu_evals, cache_hits, ms};
        }
        int cscs[36] = {};
        BatchEvalBoards(ch_opp, ch_my, nm, cscs);
        if (timed_out) {
            const double ms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return AbResult{mvs[0], 0, 0, gpu_batches, gpu_evals, cache_hits, ms};
        }
        int root_sc[36];
        for (int i = 0; i < nm; ++i) root_sc[i] = -cscs[i];
        auto sort_root = [&]() {
            for (int i = 1; i < nm; ++i) {
                int mv = mvs[i], sc = root_sc[i]; uint64_t cm = ch_my[i], co = ch_opp[i];
                int j = i - 1;
                while (j >= 0 && root_sc[j] < sc) {
                    mvs[j + 1] = mvs[j]; root_sc[j + 1] = root_sc[j];
                    ch_my[j + 1] = ch_my[j]; ch_opp[j + 1] = ch_opp[j];
                    --j;
                }
                mvs[j + 1] = mv; root_sc[j + 1] = sc; ch_my[j + 1] = cm; ch_opp[j + 1] = co;
            }
        };
        sort_root();

        int best_move = mvs[0], best_score = root_sc[0], done_depth = 1;
        const int max_d = std::min(20, __builtin_popcountll(~(st.my | st.opp)));

        for (int d = 2; d <= max_d; ++d) {
            int alpha = (d >= 4) ? std::max(-kInf, best_score - 800) : -kInf;
            int beta  = (d >= 4) ? std::min( kInf, best_score + 800) :  kInf;

            for (int asp = 0; asp < 2; ++asp) {
                int cur_best = -kInf, cur_best_idx = 0;
                int a = alpha;

                for (int i = 0; i < nm; ++i) {
                    int val;
                    if (i == 0) {
                        val = -Pvs(ch_opp[i], ch_my[i], -beta, -a, d - 1, 1, false);
                    } else {
                        val = -Pvs(ch_opp[i], ch_my[i], -a - 1, -a, d - 1, 1, false);
                        if (!timed_out && val > a && val < beta) {
                            val = -Pvs(ch_opp[i], ch_my[i], -beta, -val, d - 1, 1, false);
                        }
                    }
                    if (timed_out) break;
                    if (val > cur_best) { cur_best = val; cur_best_idx = i; }
                    if (val > a) a = val;
                    if (a >= beta) break;
                }
                if (timed_out) {
                    // If we finished move 0 and found a strictly better move before timeout, still take it!
                    if (cur_best_idx > 0 && cur_best > best_score && cur_best > -kInf) {
                        best_move = mvs[cur_best_idx];
                    }
                    break;
                }
                if (cur_best <= alpha || cur_best >= beta) {
                    // Aspiration miss -> re-search full window
                    alpha = -kInf; beta = kInf;
                    continue;
                }
                best_move  = mvs[cur_best_idx];
                best_score = cur_best;
                done_depth = d;
                // Put new PV move at index 0 for next iteration!
                if (cur_best_idx != 0) {
                    std::swap(mvs[0], mvs[cur_best_idx]);
                    std::swap(ch_my[0], ch_my[cur_best_idx]);
                    std::swap(ch_opp[0], ch_opp[cur_best_idx]);
                }
                break;
            }
            if (timed_out || std::abs(best_score) >= kWinBase) break;
        }
        const double ms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return AbResult{best_move, best_score, done_depth, gpu_batches, gpu_evals, cache_hits, ms};
    }
};

struct Tier1Sample {
    uint64_t my, opp, legal_mask, near_mask;
    float value; uint8_t best_sq, empty_cnt, pad[2]; float policy[65];
};
static_assert(sizeof(Tier1Sample) == 304, "Tier1Sample size check");

// Binary GPU-AZ Self-Play Sample Format (magic 0x31425A41 = "AZB1", 296 bytes/sample)
// Format versions are distinguishable:
//   version 1 = legacy ambiguous direct targets (no longer written here)
//   version 2 = RunGpuSelfPlay direct root_q/final_disc targets
//   version 3 = RunGpuGumbelSelfPlay TD(lambda) Black-frame targets
struct AzSample {
    uint64_t my, opp;
    float    policy[65];
    float    root_q;
    float    final_disc;
    float    weight;
    uint8_t  ply, emp, is_full, pad;
    uint32_t pad2;
};
static_assert(sizeof(AzSample) == 296, "AzSample size check");

// =============================================================================
// High-Throughput Parallel-Game GPU-AZ Self-Play (G=256 concurrent trees, ZERO Virtual Loss!)
//   - KataGo playout cap randomization (full_sims=400 w/ Dirichlet noise vs fast_sims=64)
//   - Exact endgame termination when empties <= --exact-emp (default 10; uses exact NegaMax TT)
//   - Single pinned CUDA-Graph EvalBatchFast batch per step across G=eng.max_B concurrent games
// =============================================================================
struct AzNode {
    uint64_t my = 0, opp = 0;
    float    w = 0.0f, v = 0.0f;
    int32_t  n = 0, first_edge = -1;
    uint8_t  num_moves = 0, expanded = 0, is_term = 0, pad = 0;
};
struct AzEdge {
    float   p = 0.0f;
    int32_t child = -1;
    int8_t  mv = -1;
};

struct AzPending {
    uint64_t my, opp;
    float    policy[65];
    float    root_q;
    uint8_t  ply, emp, black_to_move;
};

struct AzGameSlot {
    Othello8State st = Othello8State::Initial();
    int ply = 0;
    bool is_full = false;
    int target_sims = 64;
    bool need_root_init = true;

    std::vector<AzNode> nodes;
    std::vector<AzEdge> edges;
    std::vector<AzPending> history;

    // Active leaf path for current batch step
    int path_len = 0;
    int path[80]{};
    bool needs_eval = false;
    bool has_leaf = false;

    std::mt19937 rng;

    void ResetMove(int full_sims, int fast_sims, float full_prob) {
        nodes.clear(); edges.clear();
        AzNode root; root.my = st.my; root.opp = st.opp;
        nodes.push_back(root);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        is_full = (u01(rng) < full_prob);
        target_sims = is_full ? full_sims : fast_sims;
        need_root_init = false;
    }

    void StartNewGame(int rand_open_plies) {
        st = Othello8State::Initial();
        ply = 0;
        history.clear();
        // Random opening plies (0..rand_open_plies) for broad opening coverage.
        // Clamp defensively so a negative/invalid CLI value cannot construct an
        // invalid uniform_int_distribution.
        const int ro = std::clamp(rand_open_plies, 0, 60);
        std::uniform_int_distribution<int> d_op(0, ro);
        const int n_rand = d_op(rng);
        for (int k = 0; k < n_rand && !st.IsTerminal(); ++k) {
            uint64_t lg = st.LegalMask();
            if (!lg) { st = st.Apply(-1); ++ply; continue; }
            int mvs[36], nm = 0;
            while (lg) { mvs[nm++] = __builtin_ctzll(lg); lg &= lg - 1; }
            st = st.Apply(mvs[rng() % nm]);
            ++ply;
        }
        need_root_init = true;
    }

    void Backprop(float leaf_v) {
        float v = leaf_v;
        for (int i = path_len - 1; i >= 0; --i) {
            AzNode& nd = nodes[size_t(path[i])];
            nd.n += 1;
            nd.w += v;
            v = -v;
        }
    }

    void SelectOne(float c_puct, float vscale = 5.8f) {
        needs_eval = false;
        has_leaf = false;
        path_len = 0;
        int cur = 0;
        for (int depth = 0; depth < 76; ++depth) {
            path[path_len++] = cur;
            AzNode& nd = nodes[size_t(cur)];
            if (nd.is_term) {
                Backprop(nd.v);
                has_leaf = true;
                return;
            }
            if (!nd.expanded) {
                needs_eval = true;
                has_leaf = true;
                return;
            }
            const float sqrt_n = std::sqrt(float(std::max(1, nd.n)));
            const float parent_q = (nd.n > 0) ? (nd.w / float(nd.n)) : 0.0f;
            const float fpu = (cur == 0) ? parent_q : (parent_q - 0.15f);
            int best_e = nd.first_edge;
            float best_sc = -1e30f;
            for (int e = nd.first_edge; e < nd.first_edge + nd.num_moves; ++e) {
                const AzEdge& ed = edges[size_t(e)];
                float q = fpu;
                int cn = 0;
                if (ed.child >= 0) {
                    const AzNode& ch = nodes[size_t(ed.child)];
                    cn = ch.n;
                    if (cn > 0) q = -(ch.w / float(cn));
                }
                const float sc = q + c_puct * ed.p * sqrt_n / (1.0f + float(cn));
                if (sc > best_sc) { best_sc = sc; best_e = e; }
            }
            if (edges[size_t(best_e)].child < 0) {
                const int8_t mv = edges[size_t(best_e)].mv;
                AzNode child;
                if (mv < 0) {
                    child.my = nd.opp; child.opp = nd.my;
                } else {
                    const uint64_t fl = ExactEndgameSolver::FlipsAvx2(nd.my, nd.opp, mv);
                    child.my = nd.opp & ~fl;
                    child.opp = nd.my | (1ULL << mv) | fl;
                }
                const uint64_t cleg = ExactEndgameSolver::LegalMovesAvx2(child.my, child.opp);
                if (!cleg && !ExactEndgameSolver::LegalMovesAvx2(child.opp, child.my)) {
                    child.is_term = 1;
                    const int diff = __builtin_popcountll(child.my) - __builtin_popcountll(child.opp);
                    child.v = std::tanh(float(diff) / vscale);
                }
                const int cid = int(nodes.size());
                edges[size_t(best_e)].child = cid;
                nodes.push_back(child);
                cur = cid;
            } else {
                cur = edges[size_t(best_e)].child;
            }
        }
        Backprop(0.0f);
        has_leaf = true;
    }

    void ExpandAndBackprop(const float* logits, float val, float dir_alpha, float dir_eps) {
        const int lid = path[path_len - 1];
        AzNode& nd = nodes[size_t(lid)];
        nd.v = val;
        nd.expanded = 1;
        const uint64_t leg = ExactEndgameSolver::LegalMovesAvx2(nd.my, nd.opp);
        nd.first_edge = int(edges.size());
        if (!leg) {
            nd.num_moves = 1;
            edges.push_back(AzEdge{1.0f, -1, -1});
        } else {
            int mvs[36], nm = 0;
            uint64_t m = leg;
            float mx = -1e30f;
            while (m) {
                const int sq = __builtin_ctzll(m); m &= m - 1;
                mvs[nm++] = sq;
                mx = std::max(mx, logits[sq]);
            }
            float ps[36], psum = 0.0f;
            for (int k = 0; k < nm; ++k) { ps[k] = std::exp(logits[mvs[k]] - mx); psum += ps[k]; }
            const float inv = (psum > 0.0f) ? (1.0f / psum) : (1.0f / float(nm));
            for (int k = 0; k < nm; ++k) ps[k] *= inv;

            // Mix Dirichlet noise at root for full-search moves!
            if (lid == 0 && is_full && nm > 1 && dir_eps > 0.0f) {
                std::gamma_distribution<float> gam(dir_alpha, 1.0f);
                float ns[36], nsum = 0.0f;
                for (int k = 0; k < nm; ++k) { ns[k] = gam(rng); nsum += ns[k]; }
                if (nsum > 0.0f) {
                    const float invn = 1.0f / nsum;
                    for (int k = 0; k < nm; ++k) ps[k] = (1.0f - dir_eps) * ps[k] + dir_eps * (ns[k] * invn);
                }
            }
            nd.num_moves = uint8_t(nm);
            for (int k = 0; k < nm; ++k) edges.push_back(AzEdge{ps[k], -1, int8_t(mvs[k])});
        }
        Backprop(val);
    }
};

static void RunGpuSelfPlay(MarsGpuMctsEngine& eng, const std::string& out_path,
                           int target_games, int full_sims, int fast_sims, float full_prob,
                           int exact_emp, float dir_alpha, float dir_eps, int rand_open, uint32_t seed,
                           float sp_vscale = 5.8f) {
    target_games = std::max(1, target_games);
    if (full_sims < 16)
        throw std::runtime_error("Self-play requires --full-sims >= 16 (a full game needs >=16 root visits)");
    full_sims = std::max(16, full_sims);
    fast_sims = std::max(1, fast_sims);
    full_prob = std::isfinite(full_prob) ? std::clamp(full_prob, 0.0f, 1.0f) : 0.25f;
    if (!(full_prob > 0.0f))
        throw std::runtime_error("Self-play requires --full-prob > 0 to emit full-search AZB samples");
    exact_emp = std::clamp(exact_emp, 0, 16);
    dir_alpha = (std::isfinite(dir_alpha) && dir_alpha > 0.0f) ? dir_alpha : 0.30f;
    dir_eps = (std::isfinite(dir_eps) && dir_eps > 0.0f) ? std::clamp(dir_eps, 0.0f, 1.0f) : 0.0f;
    sp_vscale = (std::isfinite(sp_vscale) && sp_vscale > 0.0f) ? sp_vscale : 5.8f;
    const int G = eng.max_B;
    const size_t n_g = static_cast<size_t>(G);
    std::vector<AzGameSlot> slots(n_g);
    for (int g = 0; g < G; ++g) {
        slots[size_t(g)].rng.seed(seed ^ uint32_t((g + 1) * 2654435761u));
        slots[size_t(g)].nodes.reserve(size_t(full_sims) + 64);
        slots[size_t(g)].edges.reserve(size_t(full_sims) * 14);
        slots[size_t(g)].StartNewGame(rand_open);
    }

    std::vector<AzSample> out_samples;
    out_samples.reserve(size_t(target_games) * 16);
    ExactEndgameSolver sp_solver(1);
    std::vector<int> map_g(n_g);
    int done_games = 0, b_wins = 0, w_wins = 0, draws = 0;
    uint64_t total_evals = 0;
    const auto t0 = std::chrono::steady_clock::now();

    auto finish_game = [&](AzGameSlot& s) {
        int disc_cur = 0;
        if (s.st.IsTerminal()) {
            disc_cur = __builtin_popcountll(s.st.my) - __builtin_popcountll(s.st.opp);
        } else {
            // Exact ground-truth endgame score at <= exact_emp empties (~0.04 ms via TT+parity NegaMax!)
            uint64_t ln = 0;
            const int emp = __builtin_popcountll(~(s.st.my | s.st.opp));
            disc_cur = sp_solver.NegaMax(s.st.my, s.st.opp, -65, 65, emp, s.st.passed_last, ln);
        }
        const int final_black = s.st.black_to_move ? disc_cur : -disc_cur;
        if (final_black > 0) ++b_wins;
        else if (final_black < 0) ++w_wins;
        else ++draws;
        for (const auto& h : s.history) {
            AzSample sm{};
            sm.my = h.my; sm.opp = h.opp;
            std::memcpy(sm.policy, h.policy, sizeof(sm.policy));
            sm.root_q = h.root_q;
            sm.final_disc = float(h.black_to_move ? final_black : -final_black);
            sm.weight = 1.0f;
            sm.ply = h.ply; sm.emp = h.emp; sm.is_full = 1; sm.pad = 0; sm.pad2 = 0;
            out_samples.push_back(sm);
        }
        ++done_games;
        s.StartNewGame(rand_open);
    };

    while (done_games < target_games) {
        // 1. Advance finished moves, forced moves, passes, and exact terminal endgames on CPU!
        for (int g = 0; g < G && done_games < target_games; ++g) {
            AzGameSlot& s = slots[size_t(g)];
            while (done_games < target_games) {
                const int emp = __builtin_popcountll(~(s.st.my | s.st.opp));
                if (s.st.IsTerminal() || emp <= exact_emp) {
                    finish_game(s);
                    continue;
                }
                const uint64_t leg = s.st.LegalMask();
                if (!leg) {
                    s.st = s.st.Apply(-1); ++s.ply; s.need_root_init = true;
                    continue;
                }
                if (__builtin_popcountll(leg) == 1) {
                    s.st = s.st.Apply(__builtin_ctzll(leg)); ++s.ply; s.need_root_init = true;
                    continue;
                }
                if (s.need_root_init) {
                    s.ResetMove(full_sims, fast_sims, full_prob);
                    break;
                }
                if (s.nodes[0].n >= s.target_sims) {
                    const AzNode& rt = s.nodes[0];
                    float pi[65]{};
                    int best_mv = -1, best_n = -1;
                    float best_q = rt.w / float(std::max(1, rt.n));
                    double nsum = 0.0;
                    for (int e = rt.first_edge; e < rt.first_edge + rt.num_moves; ++e) {
                        const AzEdge& ed = s.edges[size_t(e)];
                        const int cn = (ed.child >= 0) ? s.nodes[size_t(ed.child)].n : 0;
                        if (ed.mv >= 0) pi[ed.mv] = float(cn);
                        else            pi[64]    = float(cn);
                        nsum += double(cn);
                        if (cn > best_n) {
                            best_n = cn; best_mv = ed.mv;
                            if (ed.child >= 0 && cn > 0) best_q = -s.nodes[size_t(ed.child)].w / float(cn);
                        }
                    }
                    if (nsum > 0.0) for (int k = 0; k < 65; ++k) pi[k] /= float(nsum);

                    if (s.is_full && nsum >= 16.0) {
                        AzPending p{};
                        p.my = s.st.my; p.opp = s.st.opp;
                        std::memcpy(p.policy, pi, sizeof(pi));
                        // Use clean best-child minimax Q (unbiased by root Dirichlet exploration!)
                        p.root_q = (best_n >= 32) ? best_q : (rt.w / float(std::max(1, rt.n)));
                        p.ply = uint8_t(s.ply); p.emp = uint8_t(emp);
                        p.black_to_move = s.st.black_to_move ? 1 : 0;
                        s.history.push_back(p);
                    }
                    // 5-point fix: KataGo-style temperature sampling to ply 24 (kills 50-66% mode collapse!)
                    // T=1.0 for plies 0..14, T=0.5 for plies 15..24, greedy for plies 25+!
                    int chosen = best_mv;
                    if (s.ply < 25 && rt.num_moves > 1) {
                        const float inv_t = (s.ply < 15) ? 1.0f : 2.0f;
                        double wsum = 0.0, ws[36];
                        int mvs[36];
                        for (int k = 0; k < rt.num_moves; ++k) {
                            const AzEdge& ed = s.edges[size_t(rt.first_edge + k)];
                            const int cn = (ed.child >= 0) ? s.nodes[size_t(ed.child)].n : 0;
                            mvs[k] = ed.mv;
                            ws[k] = (cn > 0) ? std::pow(double(cn), double(inv_t)) : 0.0;
                            wsum += ws[k];
                        }
                        if (wsum > 0.0) {
                            std::uniform_real_distribution<double> u(0.0, wsum);
                            double r = u(s.rng), acc = 0.0;
                            for (int k = 0; k < rt.num_moves; ++k) {
                                acc += ws[k];
                                if (r <= acc) { chosen = mvs[k]; break; }
                            }
                        }
                    }
                    if (chosen < 0 || chosen >= 64 || !(leg & (1ULL << chosen))) {
                        if (best_mv >= 0 && best_mv < 64 && (leg & (1ULL << best_mv))) chosen = best_mv;
                        else chosen = __builtin_ctzll(leg);
                    }
                    s.st = s.st.Apply(chosen); ++s.ply; s.need_root_init = true;
                    continue;
                }
                break;
            }
        }
        if (done_games >= target_games) break;

        // 2. Parallel 8 P-core single-leaf selection (ZERO virtual loss!) across all G active games!
        #pragma omp parallel for num_threads(8) schedule(static)
        for (int g = 0; g < G; ++g) {
            slots[size_t(g)].SelectOne(eng.c_puct, sp_vscale);
        }

        // 3. Pack leaves into pinned batch -> ONE single CUDA-Graph EvalBatchFast call on RTX 4090!
        int nb = 0;
        for (int g = 0; g < G; ++g) {
            const AzGameSlot& s = slots[size_t(g)];
            if (s.needs_eval) {
                const AzNode& leaf = s.nodes[size_t(s.path[s.path_len - 1])];
                eng.h_fb_my[nb]  = leaf.my;
                eng.h_fb_opp[nb] = leaf.opp;
                map_g[nb++] = g;
            }
        }
        if (nb == 0) continue;
        eng.EvalBatchFast(nb);
        total_evals += uint64_t(nb);

        // 4. Parallel 8 P-core expand + backprop!
        #pragma omp parallel for num_threads(8) schedule(static)
        for (int bi = 0; bi < nb; ++bi) {
            slots[size_t(map_g[bi])].ExpandAndBackprop(
                eng.h_fb_logits + size_t(bi) * 65, eng.h_fb_val[bi], dir_alpha, dir_eps);
        }
    }

    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (out_samples.empty())
        throw std::runtime_error("Self-play produced no AZB samples; check --full-sims/--full-prob");
    std::ofstream f(out_path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + out_path + " for write");
    const uint32_t hdr[4] = {0x31425A41u, 2u, uint32_t(out_samples.size()), uint32_t(sizeof(AzSample))};
    f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    f.write(reinterpret_cast<const char*>(out_samples.data()), std::streamsize(out_samples.size() * sizeof(AzSample)));
    if (!f) throw std::runtime_error("Failed writing " + out_path);
    std::printf("[GPU-AZ SELFPLAY] %d games (%d B / %d W / %d D) -> %zu full-%ds samples in %.1fs (%.1f games/s, %.1f K evals/s) -> %s\n",
                done_games, b_wins, w_wins, draws, out_samples.size(), full_sims, dt,
                done_games / std::max(1e-6, dt), total_evals / (1000.0 * std::max(1e-6, dt)), out_path.c_str());
    std::fflush(stdout);
}

// =============================================================================
// Gumbel-MCTS Completed-Q Sequential Halving + Exact Solver-Anchored TD(lambda)
// (Danihelka et al., ICLR 2022 + mctx qtransform_completed_by_mix_value)
//   - ZERO raw visit-count 1-hot collapse: smooth Completed-Q target pi = softmax(logits + sigma(Q_hat))
//   - Guaranteed monotonic policy improvement at 64-128 sims/move across G=256 parallel games (ZERO VL!)
//   - Exact solver termination at emp <= exact_emp (CLI default 10; e.g. 12) + Black-frame backward TD(lambda)
// =============================================================================
struct GumbelGameSlot {
    Othello8State st = Othello8State::Initial();
    int ply = 0;
    bool need_root_init = true;
    bool root_ready = false;

    std::vector<AzNode> nodes;
    std::vector<AzEdge> edges;
    std::vector<AzPending> history;

    float root_logits[36]{};
    float root_priors[36]{};
    float root_g[36]{};
    float root_v = 0.0f;
    int   root_top1_raw = -1;

    int   cands[36]{};
    int   cur_m = 0;
    int   rem_sims = 0;
    int   round_idx = 0;
    int   round_target = 0;

    int  path_len = 0;
    int  path[80]{};
    bool needs_eval = false;
    bool has_leaf = false;

    std::mt19937 rng;

    void StartNewGame(int rand_open_plies) {
        st = Othello8State::Initial();
        ply = 0;
        history.clear();
        const int ro = std::clamp(rand_open_plies, 0, 60);
        std::uniform_int_distribution<int> d_op(std::max(0, ro - 2), ro);
        const int n_rand = d_op(rng);
        for (int k = 0; k < n_rand && !st.IsTerminal(); ++k) {
            uint64_t lg = st.LegalMask();
            if (!lg) { st = st.Apply(-1); ++ply; continue; }
            int mvs[36], nm = 0;
            while (lg) { mvs[nm++] = __builtin_ctzll(lg); lg &= lg - 1; }
            st = st.Apply(mvs[rng() % nm]);
            ++ply;
        }
        need_root_init = true;
        root_ready = false;
    }

    void ResetMove(int total_sims) {
        nodes.clear(); edges.clear();
        AzNode root; root.my = st.my; root.opp = st.opp;
        nodes.push_back(root);
        need_root_init = false;
        root_ready = false;
        cur_m = 0; rem_sims = total_sims; round_idx = 0; round_target = 0;
    }

    void SetupNextRound() {
        if (cur_m <= 1) {
            round_idx = 0;
            round_target = 0;
            rem_sims = 0;
            return;
        }
        if (rem_sims <= 0) {
            round_idx = 0;
            round_target = 0;
            return;
        }
        // Never schedule more candidates or simulations than remaining budget.
        if (cur_m > rem_sims) cur_m = rem_sims;
        if (cur_m <= 1) {
            round_idx = 0;
            round_target = 0;
            rem_sims = 0;
            return;
        }
        int r = 0;
        for (int t = cur_m; t > 1; t /= 2) ++r;
        const int pc = std::max(1, (r <= 1) ? (rem_sims / std::max(1, cur_m))
                                            : (rem_sims / std::max(1, r * cur_m)));
        round_idx = 0;
        round_target = std::min(cur_m * pc, rem_sims);
        rem_sims = std::max(0, rem_sims - round_target);
    }

    void Backprop(float leaf_v) {
        float v = leaf_v;
        for (int i = path_len - 1; i >= 0; --i) {
            AzNode& nd = nodes[size_t(path[i])];
            nd.n += 1;
            nd.w += v;
            v = -v;
        }
    }

    void SelectOne(float c_puct, float vscale) {
        needs_eval = false;
        has_leaf = false;
        path_len = 0;
        if (!root_ready) {
            path[path_len++] = 0;
            needs_eval = true;
            has_leaf = true;
            return;
        }
        if (cur_m <= 1 || round_idx >= round_target) return;

        // Depth 0: Deterministic Sequential Halving round-robin over active Gumbel candidates!
        path[path_len++] = 0;
        const int ce = cands[round_idx % cur_m];
        ++round_idx;

        // Copy node fields before any nodes.push_back: references into `nodes`
        // can be invalidated by vector reallocation.
        const int root_edge = nodes[0].first_edge + ce;
        const uint64_t root_my = nodes[0].my, root_opp = nodes[0].opp;
        if (edges[size_t(root_edge)].child < 0) {
            const int8_t mv = edges[size_t(root_edge)].mv;
            AzNode child;
            const uint64_t fl = ExactEndgameSolver::FlipsAvx2(root_my, root_opp, mv);
            child.my  = root_opp & ~fl;
            child.opp = root_my | (1ULL << mv) | fl;
            const uint64_t cleg = ExactEndgameSolver::LegalMovesAvx2(child.my, child.opp);
            if (!cleg && !ExactEndgameSolver::LegalMovesAvx2(child.opp, child.my)) {
                child.is_term = 1;
                const int diff = __builtin_popcountll(child.my) - __builtin_popcountll(child.opp);
                child.v = std::tanh(float(diff) / vscale);
            }
            const int cid = int(nodes.size());
            edges[size_t(root_edge)].child = cid;
            nodes.push_back(child);
        }
        int cur = edges[size_t(root_edge)].child;

        // Depth >= 1: Standard PUCT subtree descent!
        for (int depth = 1; depth < 76; ++depth) {
            path[path_len++] = cur;
            AzNode& nd = nodes[size_t(cur)];
            if (nd.is_term) { Backprop(nd.v); has_leaf = true; return; }
            if (!nd.expanded) { needs_eval = true; has_leaf = true; return; }
            const float sqrt_n = std::sqrt(float(std::max(1, nd.n)));
            const float parent_q = (nd.n > 0) ? (nd.w / float(nd.n)) : 0.0f;
            const float fpu = parent_q - 0.15f;
            int best_e = nd.first_edge;
            float best_sc = -1e30f;
            for (int e = nd.first_edge; e < nd.first_edge + nd.num_moves; ++e) {
                const AzEdge& ed = edges[size_t(e)];
                float q = fpu;
                int cn = 0;
                if (ed.child >= 0) {
                    const AzNode& ch = nodes[size_t(ed.child)];
                    cn = ch.n;
                    if (cn > 0) q = -(ch.w / float(cn));
                }
                const float sc = q + c_puct * ed.p * sqrt_n / (1.0f + float(cn));
                if (sc > best_sc) { best_sc = sc; best_e = e; }
            }
            if (edges[size_t(best_e)].child < 0) {
                const int8_t mv = edges[size_t(best_e)].mv;
                AzNode child;
                if (mv < 0) {
                    child.my = nd.opp; child.opp = nd.my;
                } else {
                    const uint64_t fl = ExactEndgameSolver::FlipsAvx2(nd.my, nd.opp, mv);
                    child.my  = nd.opp & ~fl;
                    child.opp = nd.my | (1ULL << mv) | fl;
                }
                const uint64_t cleg = ExactEndgameSolver::LegalMovesAvx2(child.my, child.opp);
                if (!cleg && !ExactEndgameSolver::LegalMovesAvx2(child.opp, child.my)) {
                    child.is_term = 1;
                    const int diff = __builtin_popcountll(child.my) - __builtin_popcountll(child.opp);
                    child.v = std::tanh(float(diff) / vscale);
                }
                const int cid = int(nodes.size());
                edges[size_t(best_e)].child = cid;
                nodes.push_back(child);
                cur = cid;
            } else {
                cur = edges[size_t(best_e)].child;
            }
        }
        Backprop(0.0f);
        has_leaf = true;
    }

    void ExpandAndBackprop(const float* logits, float val, int k_top) {
        const int kt = std::clamp(k_top, 1, 36);
        const int lid = path[path_len - 1];
        AzNode& nd = nodes[size_t(lid)];
        nd.v = val;
        nd.expanded = 1;
        const uint64_t leg = ExactEndgameSolver::LegalMovesAvx2(nd.my, nd.opp);
        nd.first_edge = int(edges.size());
        if (!leg) {
            nd.num_moves = 1;
            edges.push_back(AzEdge{1.0f, -1, -1});
        } else {
            int mvs[36], nm = 0;
            uint64_t m = leg;
            float mx = -1e30f;
            int raw_best_k = 0;
            while (m) {
                const int sq = __builtin_ctzll(m); m &= m - 1;
                if (logits[sq] > mx) { mx = logits[sq]; raw_best_k = nm; }
                mvs[nm++] = sq;
            }
            float ps[36], psum = 0.0f;
            for (int k = 0; k < nm; ++k) { ps[k] = std::exp(logits[mvs[k]] - mx); psum += ps[k]; }
            const float inv = (psum > 0.0f) ? (1.0f / psum) : (1.0f / float(nm));
            for (int k = 0; k < nm; ++k) ps[k] *= inv;
            nd.num_moves = uint8_t(nm);
            for (int k = 0; k < nm; ++k) edges.push_back(AzEdge{ps[k], -1, int8_t(mvs[k])});

            if (lid == 0) {
                root_v = val;
                root_top1_raw = mvs[raw_best_k];
                std::uniform_real_distribution<double> u01(1e-7, 1.0 - 1e-7);
                int ord[36];
                float gl[36];
                for (int k = 0; k < nm; ++k) {
                    root_logits[k] = logits[mvs[k]] - mx;
                    root_priors[k] = ps[k];
                    const double u = u01(rng);
                    root_g[k] = float(-std::log(-std::log(u)));
                    gl[k] = root_g[k] + root_logits[k];
                    ord[k] = k;
                }
                std::sort(ord, ord + nm, [&](int a, int b) { return gl[a] > gl[b]; });
                cur_m = std::max(1, std::min(kt, nm));
                for (int k = 0; k < cur_m; ++k) cands[k] = ord[k];
                root_ready = true;
                SetupNextRound();
            }
        }
        Backprop(val);
    }
};

static void RunGpuGumbelSelfPlay(MarsGpuMctsEngine& eng, const std::string& out_path,
                                 int target_games, int gumbel_sims, int k_top, float c_visit, float c_scale,
                                 int exact_emp, int rand_open, float td_lambda, float sp_vscale, uint32_t seed) {
    target_games = std::max(1, target_games);
    gumbel_sims = std::max(1, gumbel_sims);
    k_top = std::clamp(k_top, 1, 36);
    c_visit = (std::isfinite(c_visit) && c_visit > 0.0f) ? c_visit : 50.0f;
    c_scale = (std::isfinite(c_scale) && c_scale > 0.0f) ? c_scale : 0.10f;
    exact_emp = std::clamp(exact_emp, 0, 16);
    td_lambda = std::isfinite(td_lambda) ? std::clamp(td_lambda, 0.0f, 1.0f) : 0.85f;
    sp_vscale = (std::isfinite(sp_vscale) && sp_vscale > 0.0f) ? sp_vscale : 8.5f;
    const int G = eng.max_B;
    const size_t n_g = static_cast<size_t>(G);
    std::vector<GumbelGameSlot> slots(n_g);
    for (int g = 0; g < G; ++g) {
        slots[size_t(g)].rng.seed(seed ^ uint32_t((g + 1) * 2654435761u));
        slots[size_t(g)].nodes.reserve(size_t(gumbel_sims) + 64);
        slots[size_t(g)].edges.reserve(size_t(gumbel_sims) * 14);
        slots[size_t(g)].StartNewGame(rand_open);
    }

    std::vector<AzSample> out_samples;
    out_samples.reserve(size_t(target_games) * 44);
    ExactEndgameSolver sp_solver(1);
    std::vector<int> map_g(n_g);
    int done_games = 0, b_wins = 0, w_wins = 0, draws = 0;
    uint64_t total_evals = 0, total_moves = 0, top1_changed = 0;
    double sum_entropy = 0.0;
    const auto t0 = std::chrono::steady_clock::now();

    auto finish_game = [&](GumbelGameSlot& s) {
        int disc_cur = 0;
        if (s.st.IsTerminal()) {
            disc_cur = __builtin_popcountll(s.st.my) - __builtin_popcountll(s.st.opp);
        } else {
            uint64_t ln = 0;
            const int emp = __builtin_popcountll(~(s.st.my | s.st.opp));
            disc_cur = sp_solver.NegaMax(s.st.my, s.st.opp, -65, 65, emp, s.st.passed_last, ln);
        }
        const int final_black = s.st.black_to_move ? disc_cur : -disc_cur;
        if (final_black > 0) ++b_wins;
        else if (final_black < 0) ++w_wins;
        else ++draws;

        const size_t Hn = s.history.size();
        const size_t base_idx = out_samples.size();
        out_samples.resize(base_idx + Hn);
        // Exact Black-frame backward TD(lambda) anchored at exact minimax endgame disc margin!
        float y_val_b = std::tanh(float(final_black) / sp_vscale);
        float y_mar_b = float(final_black);
        for (int i = int(Hn) - 1; i >= 0; --i) {
            const auto& h = s.history[size_t(i)];
            const float sgn = h.black_to_move ? 1.0f : -1.0f;
            const float q_b = sgn * std::clamp(h.root_q, -0.995f, 0.995f);
            const float m_b = std::clamp(std::atanh(q_b) * sp_vscale, -64.0f, 64.0f);
            y_val_b = (1.0f - td_lambda) * q_b + td_lambda * y_val_b;
            y_mar_b = (1.0f - td_lambda) * m_b + td_lambda * y_mar_b;
            AzSample& sm = out_samples[base_idx + size_t(i)];
            sm.my = h.my; sm.opp = h.opp;
            std::memcpy(sm.policy, h.policy, sizeof(sm.policy));
            sm.root_q     = sgn * y_val_b;  // TD(lambda) calibrated value target for V_val
            sm.final_disc = sgn * y_mar_b;  // TD(lambda) disc-margin target in [-64, +64] for V_mar
            sm.weight = 1.0f; sm.ply = h.ply; sm.emp = h.emp; sm.is_full = 1; sm.pad = 0; sm.pad2 = 0;
        }
        ++done_games;
        s.StartNewGame(rand_open);
    };

    while (done_games < target_games) {
        for (int g = 0; g < G && done_games < target_games; ++g) {
            GumbelGameSlot& s = slots[size_t(g)];
            while (done_games < target_games) {
                const int emp = __builtin_popcountll(~(s.st.my | s.st.opp));
                if (s.st.IsTerminal() || emp <= exact_emp) {
                    finish_game(s);
                    continue;
                }
                const uint64_t leg = s.st.LegalMask();
                if (!leg) {
                    s.st = s.st.Apply(-1); ++s.ply; s.need_root_init = true; s.root_ready = false;
                    continue;
                }
                if (__builtin_popcountll(leg) == 1) {
                    s.st = s.st.Apply(__builtin_ctzll(leg)); ++s.ply; s.need_root_init = true; s.root_ready = false;
                    continue;
                }
                if (s.need_root_init) {
                    s.ResetMove(gumbel_sims);
                    break;
                }
                if (!s.root_ready) break;

                if (s.cur_m <= 0) s.cur_m = 1;
                if (s.round_idx >= s.round_target) {
                    const AzNode& rt = s.nodes[0];
                    const int nm = int(rt.num_moves);
                    int max_n = 0;
                    for (int k = 0; k < nm; ++k) {
                        const int cid = s.edges[size_t(rt.first_edge + k)].child;
                        if (cid >= 0) max_n = std::max(max_n, s.nodes[size_t(cid)].n);
                    }
                    const float sig_mult = (c_visit + float(max_n)) * c_scale * 0.5f;
                    float sc[36];
                    for (int i = 0; i < s.cur_m; ++i) {
                        const int k = s.cands[i];
                        const int cid = s.edges[size_t(rt.first_edge + k)].child;
                        const float qk = (cid >= 0 && s.nodes[size_t(cid)].n > 0)
                            ? (-s.nodes[size_t(cid)].w / float(s.nodes[size_t(cid)].n))
                            : s.root_v;
                        sc[k] = s.root_g[k] + s.root_logits[k] + sig_mult * (qk + 1.0f);
                    }
                    if (s.cur_m > 1) std::sort(s.cands, s.cands + s.cur_m, [&](int a, int b) { return sc[a] > sc[b]; });
                    const int win_k = s.cands[0];
                    s.cur_m = s.cur_m / 2;
                    if (s.cur_m <= 1 || s.rem_sims <= 0) {
                        // Compute exact Danihelka et al. Completed-Q policy target pi_target!
                        int sum_n = 0;
                        float sum_pi_vis = 0.0f, sum_pi_q = 0.0f;
                        for (int k = 0; k < nm; ++k) {
                            const int cid = s.edges[size_t(rt.first_edge + k)].child;
                            const int cn = (cid >= 0) ? s.nodes[size_t(cid)].n : 0;
                            if (cn > 0) {
                                const float qk = -s.nodes[size_t(cid)].w / float(cn);
                                sum_n += cn;
                                sum_pi_vis += s.root_priors[k];
                                sum_pi_q   += s.root_priors[k] * qk;
                            }
                        }
                        const float v_mix = (sum_n > 0 && sum_pi_vis > 1e-6f)
                            ? ((s.root_v + (float(sum_n) / sum_pi_vis) * sum_pi_q) / (1.0f + float(sum_n)))
                            : s.root_v;

                        float imp[36], mx_imp = -1e30f;
                        int imp_top_sq = -1;
                        for (int k = 0; k < nm; ++k) {
                            const int cid = s.edges[size_t(rt.first_edge + k)].child;
                            const int cn = (cid >= 0) ? s.nodes[size_t(cid)].n : 0;
                            const float q_hat = (cn > 0) ? (-s.nodes[size_t(cid)].w / float(cn)) : v_mix;
                            imp[k] = s.root_logits[k] + sig_mult * (q_hat + 1.0f);
                            if (imp[k] > mx_imp) { mx_imp = imp[k]; imp_top_sq = s.edges[size_t(rt.first_edge + k)].mv; }
                        }
                        float pi[65]{}, psum = 0.0f;
                        for (int k = 0; k < nm; ++k) {
                            const float e = std::exp(imp[k] - mx_imp);
                            pi[s.edges[size_t(rt.first_edge + k)].mv] = e;
                            psum += e;
                        }
                        double ent = 0.0;
                        if (psum > 0.0f) {
                            const float inv = 1.0f / psum;
                            for (int k = 0; k < nm; ++k) {
                                const int sq = s.edges[size_t(rt.first_edge + k)].mv;
                                pi[sq] *= inv;
                                if (pi[sq] > 1e-9f) ent -= double(pi[sq]) * std::log(double(pi[sq]));
                            }
                        }
                        sum_entropy += ent;
                        ++total_moves;
                        if (imp_top_sq != s.root_top1_raw) ++top1_changed;

                        const int win_edge = rt.first_edge + win_k;
                        const bool win_edge_ok = (rt.first_edge >= 0 && win_k >= 0 &&
                                                  win_k < int(rt.num_moves) &&
                                                  win_edge >= 0 && win_edge < int(s.edges.size()));
                        const int win_cid = win_edge_ok ? s.edges[size_t(win_edge)].child : -1;
                        const int win_n = (win_cid >= 0) ? s.nodes[size_t(win_cid)].n : 0;
                        const float win_q = (win_n >= 4) ? (-s.nodes[size_t(win_cid)].w / float(win_n)) : v_mix;

                        AzPending p{};
                        p.my = s.st.my; p.opp = s.st.opp;
                        std::memcpy(p.policy, pi, sizeof(pi));
                        p.root_q = win_q;
                        p.ply = uint8_t(s.ply); p.emp = uint8_t(emp);
                        p.black_to_move = s.st.black_to_move ? 1 : 0;
                        s.history.push_back(p);

                        int chosen = win_edge_ok ? s.edges[size_t(win_edge)].mv : -1;
                        if (chosen < 0 || chosen >= 64 || !(leg & (1ULL << chosen))) {
                            const int fb = rt.first_edge;
                            const int fb_mv = (fb >= 0 && fb < int(s.edges.size())) ? s.edges[size_t(fb)].mv : -1;
                            chosen = (fb_mv >= 0 && fb_mv < 64 && (leg & (1ULL << fb_mv)))
                                ? fb_mv : __builtin_ctzll(leg);
                        }
                        s.st = s.st.Apply(chosen); ++s.ply; s.need_root_init = true; s.root_ready = false;
                        continue;
                    }
                    s.SetupNextRound();
                }
                break;
            }
        }
        if (done_games >= target_games) break;

        #pragma omp parallel for num_threads(8) schedule(static)
        for (int g = 0; g < G; ++g) {
            slots[size_t(g)].SelectOne(eng.c_puct, sp_vscale);
        }

        int nb = 0;
        for (int g = 0; g < G; ++g) {
            const GumbelGameSlot& s = slots[size_t(g)];
            if (s.needs_eval) {
                const AzNode& leaf = s.nodes[size_t(s.path[s.path_len - 1])];
                eng.h_fb_my[nb]  = leaf.my;
                eng.h_fb_opp[nb] = leaf.opp;
                map_g[nb++] = g;
            }
        }
        if (nb == 0) continue;
        eng.EvalBatchFast(nb);
        total_evals += uint64_t(nb);

        #pragma omp parallel for num_threads(8) schedule(static)
        for (int bi = 0; bi < nb; ++bi) {
            slots[size_t(map_g[bi])].ExpandAndBackprop(
                eng.h_fb_logits + size_t(bi) * 65, eng.h_fb_val[bi], k_top);
        }
    }

    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (out_samples.empty())
        throw std::runtime_error("Gumbel self-play produced no AZB samples");
    std::ofstream f(out_path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + out_path + " for write");
    const uint32_t hdr[4] = {0x31425A41u, 3u, uint32_t(out_samples.size()), uint32_t(sizeof(AzSample))};
    f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    f.write(reinterpret_cast<const char*>(out_samples.data()), std::streamsize(out_samples.size() * sizeof(AzSample)));
    if (!f) throw std::runtime_error("Failed writing " + out_path);
    std::printf("[GUMBEL-TD SELFPLAY] %d games (%d B / %d W / %d D) -> %zu samples (sims=%d top=%d emp<=%d lam=%.2f) in %.1fs (%.1f gm/s, %.1f K eval/s) | H(pi)=%.2f top1_chg=%.1f%% -> %s\n",
                done_games, b_wins, w_wins, draws, out_samples.size(), gumbel_sims, k_top, exact_emp, td_lambda, dt,
                done_games / std::max(1e-6, dt), total_evals / (1000.0 * std::max(1e-6, dt)),
                sum_entropy / std::max(1.0, double(total_moves)),
                100.0 * double(top1_changed) / std::max(1.0, double(total_moves)), out_path.c_str());
    std::fflush(stdout);
}

static std::vector<Tier1Sample> LoadTier1(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open Tier1 probe: " + path);
    f.seekg(0, std::ios::end);
    const std::streamoff file_size = f.tellg();
    if (!f || file_size < 16)
        throw std::runtime_error("Malformed/truncated Tier1 probe: " + path);
    f.seekg(0, std::ios::beg);
    uint32_t hdr[4]{};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!f || f.gcount() != std::streamsize(sizeof(hdr)))
        throw std::runtime_error("Truncated Tier1 probe header: " + path);
    constexpr uint32_t kTier1Magic = 0x38544F53u;  // bytes "SOT8"-style probe magic
    if (hdr[0] != kTier1Magic)
        throw std::runtime_error("Bad Tier1 probe magic: " + path);
    if (hdr[1] != 1u)
        throw std::runtime_error("Unsupported Tier1 probe version: " + path);
    if (hdr[3] != uint32_t(sizeof(Tier1Sample)))
        throw std::runtime_error("Tier1 probe record size mismatch: " + path);
    constexpr uint64_t kMaxProbeSamples = 1000000ull;
    const uint64_t count = hdr[2];
    if (count == 0 || count > kMaxProbeSamples)
        throw std::runtime_error("Invalid/empty Tier1 probe count: " + path);
    const uint64_t expected_size = 16ull + count * uint64_t(sizeof(Tier1Sample));
    if (uint64_t(file_size) != expected_size)
        throw std::runtime_error("Tier1 probe size mismatch/trailing data: " + path);
    std::vector<Tier1Sample> out(size_t(count));
    f.read(reinterpret_cast<char*>(out.data()), std::streamsize(out.size() * sizeof(Tier1Sample)));
    if (!f || f.gcount() != std::streamsize(out.size() * sizeof(Tier1Sample)) ||
        f.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("Truncated Tier1 probe payload: " + path);
    static_assert(sizeof(Tier1Sample) == sizeof(marsv4::cpu::Tier1Sample),
                  "engine/CPU Tier1Sample layouts must match");
    for (size_t i = 0; i < out.size(); ++i) {
        const auto& s = out[i];
        marsv4::cpu::Tier1Sample cs{};
        cs.my = s.my; cs.opp = s.opp;
        cs.legal_mask = s.legal_mask; cs.near_mask = s.near_mask;
        cs.value = s.value; cs.best_sq = s.best_sq; cs.empty_cnt = s.empty_cnt;
        cs.pad[0] = s.pad[0]; cs.pad[1] = s.pad[1];
        std::memcpy(cs.policy, s.policy, sizeof(cs.policy));
        std::string why;
        if (!marsv4::cpu::ValidateTier1Sample(cs, &why)) {
            throw std::runtime_error("Malformed Tier1 probe record " + std::to_string(i) +
                                     " in " + path + ": " + why);
        }
    }
    return out;
}

}  // namespace marsv4_engine



// =============================================================================
// Mars v4 Clean Publication CLI Router
//   Subcommands: play | bench | eval | selfplay | test | train | gtp
//   STRICT ZERO-CUDA guarantee on --cpu paths (InitMarsGeoTables is lazy!).
// =============================================================================
namespace {

using namespace marsv4::othello8;
using namespace marsv4_engine;

static bool ParseStrictLongLong(const std::string& s, long long& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno == ERANGE || end == s.c_str() || *end != '\0') return false;
    out = v;
    return true;
}

static bool ParseStrictDouble(const std::string& s, double& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (errno == ERANGE || end == s.c_str() || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

static bool ParseStrictHexU64(const std::string& raw, uint64_t& out) {
    std::string s = raw;
    if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s = s.substr(2);
    if (s.empty() || s.size() > 16) return false;
    for (char c : s) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (!std::isxdigit(u)) return false;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 16);
    if (errno == ERANGE || end == s.c_str() || *end != '\0') return false;
    out = uint64_t(v);
    return true;
}

static bool ParseGtpColor(const std::string& tok, bool& is_black) {
    std::string s = tok;
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "b" || s == "black") { is_black = true; return true; }
    if (s == "w" || s == "white") { is_black = false; return true; }
    return false;
}

static std::vector<marsv4::cpu::Tier1Sample> LoadCpuTier1Strict(const std::string& path) {
    static_assert(sizeof(marsv4::cpu::Tier1Sample) == 304, "CPU Tier1Sample size check");
    auto src = marsv4_engine::LoadTier1(path);  // strict local loader (magic/version/size/finite)
    std::vector<marsv4::cpu::Tier1Sample> out;
    out.reserve(src.size());
    for (const auto& s : src) {
        marsv4::cpu::Tier1Sample d{};
        d.my = s.my; d.opp = s.opp; d.legal_mask = s.legal_mask; d.near_mask = s.near_mask;
        d.value = s.value; d.best_sq = s.best_sq; d.empty_cnt = s.empty_cnt;
        d.pad[0] = s.pad[0]; d.pad[1] = s.pad[1];
        std::memcpy(d.policy, s.policy, sizeof(d.policy));
        out.push_back(d);
    }
    return out;
}

struct ProbeParityStats {
    int n = 0;
    int legal_boards = 0;
    int top1_match = 0;
    double mean_dv = 0.0, max_dv = 0.0;
    double mean_dl = 0.0, max_dl = 0.0;
    bool finite = false;
    bool pass = false;
};

static ProbeParityStats CheckGpuCpuParity(const std::vector<Tier1Sample>& val,
                                          MarsGpuMctsEngine& eng,
                                          marsv4::cpu::CpuV4Model& cm) {
    ProbeParityStats st;
    st.n = int(val.size());
    if (st.n <= 0) return st;
    std::vector<uint64_t> hm(size_t(st.n)), ho(size_t(st.n));
    for (int i = 0; i < st.n; ++i) { hm[size_t(i)] = val[size_t(i)].my; ho[size_t(i)] = val[size_t(i)].opp; }
    std::vector<float> glgs(size_t(st.n) * 65), gvs(size_t(st.n));
    eng.EvalBatchRaw(hm.data(), ho.data(), st.n, glgs.data(), gvs.data());
    bool finite = true;
    double sum_dv = 0.0, sum_dl = 0.0;
    int dl_cnt = 0;
    for (int i = 0; i < st.n; ++i) {
        const float* lg = &glgs[size_t(i) * 65];
        if (!std::isfinite(gvs[size_t(i)])) finite = false;
        for (int q = 0; q < 65; ++q) if (!std::isfinite(lg[q])) finite = false;
        Othello8State s; s.my = hm[size_t(i)]; s.opp = ho[size_t(i)]; s.black_to_move = true; s.passed_last = false;
        float clgs[65]{};
        marsv4::cpu::CpuV4Model::DumpTap tap{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, clgs};
        const auto cpv = cm.Eval(s, 1.0f, &tap);
        if (!std::isfinite(cpv.value)) finite = false;
        for (int q = 0; q < 65; ++q) if (!std::isfinite(clgs[q])) finite = false;
        const double dv = std::fabs(double(gvs[size_t(i)]) - double(cpv.value));
        st.max_dv = std::max(st.max_dv, dv);
        sum_dv += dv;
        for (int q = 0; q < 65; ++q) {
            const double dl = std::fabs(double(lg[q]) - double(clgs[q]));
            st.max_dl = std::max(st.max_dl, dl);
            sum_dl += dl;
            ++dl_cnt;
        }
        const uint64_t leg = LegalMovesBitboard(s.my, s.opp);
        if (leg != 0ULL) {
            ++st.legal_boards;
            int cg = -1, cc = -1;
            float bg = -1e30f, bc = -1e30f;
            for (int sq = 0; sq < 64; ++sq) {
                if (!(leg & (1ULL << sq))) continue;
                if (lg[sq] > bg) { bg = lg[sq]; cg = sq; }
                if (clgs[sq] > bc) { bc = clgs[sq]; cc = sq; }
            }
            if (cg == cc && cg >= 0) ++st.top1_match;
        }
    }
    st.mean_dv = sum_dv / double(st.n);
    st.mean_dl = (dl_cnt > 0) ? (sum_dl / double(dl_cnt)) : 0.0;
    st.finite = finite;
    const bool top1_ok = (st.legal_boards > 0) &&
                         (st.top1_match * 100 >= 99 * st.legal_boards);  // <=1% Top-1 misses on legal-move boards
    st.pass = finite && top1_ok &&
              st.max_dv <= 0.02 && st.mean_dv <= 0.01 &&
              st.max_dl <= 0.5 && st.mean_dl <= 0.1;
    return st;
}

static const char* const kGtpCommands[] = {
    "protocol_version", "name", "version", "list_commands", "known_command",
    "boardsize", "clear_board", "showboard", "play", "genmove", "quit",
    "time_settings", "set_bb"
};
static bool IsKnownGtpCommand(const std::string& c) {
    for (const char* k : kGtpCommands) if (c == k) return true;
    return false;
}
static std::string GtpCommandListText() {
    std::string out;
    for (const char* k : kGtpCommands) {
        if (!out.empty()) out += '\n';
        out += k;
    }
    return out;
}

static float EstDiscMarginFromQ(float q) {
    const float qc = std::clamp(q, -0.9995f, 0.9995f);
    return std::clamp(8.5f * std::atanh(qc), -64.0f, 64.0f);
}

static std::string FormatPv(const int* pv, int len) {
    std::string out;
    for (int i = 0; i < len; ++i) {
        if (i > 0) out += ' ';
        out += SquareToCoord(pv[i]);
    }
    return out.empty() ? "-" : out;
}

static void PrintMainUsage() {
    std::printf(
        "Mars v4 — LOMG v11 FP32 Spinor Othello Engine & Trainer (Q1.15/INT8 CPU simulations only)\n"
        "Usage:\n"
        "  ./marsv4 play     [--movetime 50] [--human black|white] [--ckpt weights/marsv4_champion.mars] [--cpu] [--no-solver]\n"
        "  ./marsv4 bench    [--movetime 50] [--batch 256] [--ckpt weights/marsv4_champion.mars] [--probe data/othello8_val_probe_400.bin]\n"
        "  ./marsv4 eval     [--board <64-char X/O/.>] [--turn B|W] [--movetime 50] [--ckpt weights/marsv4_champion.mars] [--cpu]\n"
        "  ./marsv4 selfplay [--games 2] [--movetime 50] [--ckpt weights/marsv4_champion.mars] [--out <optional.azb>] [--cpu]\n"
        "  ./marsv4 test     [--cpu] [--full] [--ckpt weights/marsv4_champion.mars] [--probe data/othello8_val_probe_400.bin]\n"
        "  ./marsv4 train    --data data/eg_master_v4_clean_v4.egd4 --extra-val data/val_l22_clean.egd4 \\\n"
        "                    --probe data/othello8_val_probe_400.bin --opt mp2s|adamw --out weights/retrained.mars\n"
        "  ./marsv4 gtp      [--ckpt weights/marsv4_champion.mars] [--movetime 50] [--solver-empties N] [--wdl-empties N]\n"
        "                    (GTP solver thresholds default to 0/off unless the corresponding flag is passed)\n");
}

static bool RunDeterministicCpuTests(const std::string& ckpt_path, const std::string& probe_path,
                                     bool full_probe, int solver_threads) {
    (void)full_probe;  // probe parity always evaluates every board (fail closed)
    marsv4::cpu::InitHostGeoTables();
    ExactEndgameSolver::InitRays();
    bool ok = true;
    std::printf("=====================================================================================================\n");
    std::printf("MARS v4 DETERMINISTIC VERIFICATION SUITE (CPU Core — Zero GPU calls)\n");

    // 1. SWAR Bitboard & Perft(1..5)
    {
        static constexpr uint64_t kPerftRef[5] = {4ULL, 12ULL, 56ULL, 244ULL, 1396ULL};
        const Othello8State init = Othello8State::Initial();
        bool p_ok = true;
        for (int d = 1; d <= 5; ++d) if (PerftOthello8(init, d) != kPerftRef[d - 1]) p_ok = false;
        std::printf("  [1/6 Bitboard & Perft(1..5) ] 4, 12, 56, 244, 1396 -> [%s]\n", p_ok ? "PASS" : "FAIL");
        ok = ok && p_ok;
    }

    // 2. AVX2 4-lane Bitboard Parity + Hybrid AVX2/LZCNT Flips/Solver Soundness vs RefMinimax
    {
        std::mt19937 rng(20261221u);
        auto gen_board = [&](int target_emp) {
            for (int tries = 0; tries < 200; ++tries) {
                Othello8State s = Othello8State::Initial();
                while (!s.IsTerminal()) {
                    if (s.EmptyCount() == target_emp && s.LegalMask()) return s;
                    uint64_t lg = s.LegalMask();
                    if (!lg) { s = s.Apply(-1); continue; }
                    s = s.Apply(PickRandomMove(s, rng));
                }
            }
            return Othello8State::Initial();
        };
        int bb_err = 0;
        for (int k = 0; k < 2000; ++k) {
            Othello8State s = gen_board(4 + int(rng() % 52));
            if (LegalMovesBitboard(s.my, s.opp) != ExactEndgameSolver::LegalMovesAvx2(s.my, s.opp)) ++bb_err;
            uint64_t em = s.EmptyMask();
            while (em) {
                int sq = __builtin_ctzll(em); em &= em - 1;
                if (FlipsBitboard(s.my, s.opp, sq) != ExactEndgameSolver::FlipsAvx2(s.my, s.opp, sq)) ++bb_err;
            }
        }
        ExactEndgameSolver sol(std::min(4, std::max(1, solver_threads)));
        int wrong_sc = 0, wrong_mv = 0, wrong_wdl = 0, nchk = 0;
        for (int emp : {8, 10, 12}) {
            const int nb = (emp <= 10) ? 40 : 16;
            for (int k = 0; k < nb; ++k) {
                Othello8State s = gen_board(emp);
                if (!s.LegalMask()) continue;
                int sc_p = 0, wdl_p = 0;
                sol.ClearTT();
                const int mv_p = sol.SolveBestMove(s, sc_p);
                const int sc_ref = ExactEndgameSolver::RefMinimax(s.my, s.opp, -65, 65, false);
                sol.ClearTT();
                const int wmv_p = sol.SolveWdlBestMove(s, wdl_p);
                ++nchk;
                if (sc_p != sc_ref) ++wrong_sc;
                const uint64_t test_leg = s.LegalMask();
                if (mv_p >= 0 && mv_p < 64 && (test_leg & (1ULL << mv_p))) {
                    Othello8State af = s.Apply(mv_p);
                    if (-ExactEndgameSolver::RefMinimax(af.my, af.opp, -65, 65, false) != sc_ref) ++wrong_mv;
                } else {
                    ++wrong_mv;
                }
                const int ref_wdl = (sc_ref > 0) ? 1 : ((sc_ref < 0) ? -1 : 0);
                if (wmv_p >= 0 && wmv_p < 64 && (test_leg & (1ULL << wmv_p))) {
                    Othello8State waf = s.Apply(wmv_p);
                    const int wsc = -ExactEndgameSolver::RefMinimax(waf.my, waf.opp, -65, 65, false);
                    const int wwdl = (wsc > 0) ? 1 : ((wsc < 0) ? -1 : 0);
                    if (wdl_p != ref_wdl || wwdl != ref_wdl) ++wrong_wdl;
                } else {
                    ++wrong_wdl;
                }
            }
        }
        const bool pass = (bb_err == 0 && wrong_sc == 0 && wrong_mv == 0 && wrong_wdl == 0);
        std::printf("  [2/6 AVX2 Bitboard + Solver ] 2,000 bds bit_err=%d | %d exact bds err=%d/%d/%d -> [%s]\n",
                    bb_err, nchk, wrong_sc, wrong_mv, wrong_wdl, pass ? "PASS" : "FAIL");
        ok = ok && pass;
    }

    // 3. Exact 12-FLOP Dyadic Halving + 128-Loop S^2 Unitarity
    {
        const double s0[3] = {0.2672612419124244, -0.5345224838248488, 0.8017837257372732};
        const double B[3]  = {0.75, -1.10, 0.42};
        double s_full[3], s_h1[3], s_h2[3];
        cybernetics::S2LlgDyadicF64(s0, B, 0.90, 0.45, 1.25, 0, s_full);
        cybernetics::S2LlgDyadicF64(s0, B, 0.90, 0.45, 1.25, 1, s_h1);
        cybernetics::S2LlgDyadicF64(s_h1, B, 0.90, 0.45, 1.25, 1, s_h2);
        double err = 0.0;
        for (int i = 0; i < 3; ++i) err = std::max(err, std::fabs(s_full[i] - s_h2[i]));
        double sc[3] = {s0[0], s0[1], s0[2]}, sn[3], max_nerr = 0.0;
        for (int k = 0; k < 128; ++k) {
            cybernetics::S2LlgDyadicF64(sc, B, 0.90, 0.45, 1.25, 0, sn);
            max_nerr = std::max(max_nerr, std::fabs(std::sqrt(sn[0]*sn[0] + sn[1]*sn[1] + sn[2]*sn[2]) - 1.0));
            sc[0] = sn[0]; sc[1] = sn[1]; sc[2] = sn[2];
        }
        const bool pass = (err < 1e-14 && max_nerr < 1e-12);
        std::printf("  [3/6 S^2 Dyadic + Unitarity ] halving_err=%.2e | 128-loop |norm-1|=%.2e -> [%s]\n",
                    err, max_nerr, pass ? "PASS" : "FAIL");
        ok = ok && pass;
    }

    // 4. Checkpoint LOMG v11 Load
    marsv4::cpu::CpuV4Model cm;
    cm.Load(ckpt_path);
    {
        const bool pass = (cm.sp.id == 4 && cm.sp.total_params == 32666 &&
                           cm.sp.K1 == 3 && cm.sp.K2 == 6 && cm.sp.Km == 4);
        std::printf("  [4/6 LOMG v11 Checkpoint    ] %s | %d params (%.2f KB Q1.15 / %.2f KB INT8) K=%d+%d+Km%d -> [%s]\n",
                    cm.sp.name.c_str(), cm.sp.total_params,
                    cm.sp.total_params * 2.0 / 1024.0, cm.sp.total_params / 1024.0,
                    cm.sp.K1, cm.sp.K2, cm.sp.Km, pass ? "PASS" : "FAIL");
        ok = ok && pass;
    }

    // 5. Exact D4 Equivariance on CpuV4Model
    {
        std::mt19937 rng(20261225u);
        Othello8State s = Othello8State::Initial();
        for (int k = 0; k < 18 && !s.IsTerminal(); ++k) s = s.Apply(PickRandomMove(s, rng));
        float mar0 = 0.0f, lgs0[65]{};
        marsv4::cpu::CpuV4Model::DumpTap t0{nullptr, nullptr, nullptr, nullptr, nullptr, &mar0, lgs0};
        const PolicyValue pv0 = cm.Eval(s, 1.0f, &t0);
        double max_dv = 0.0, max_dm = 0.0, max_dl = 0.0;
        for (int sym = 1; sym < 8; ++sym) {
            Othello8State st = s;
            st.my = D4MapMask(sym, s.my); st.opp = D4MapMask(sym, s.opp);
            float mar1 = 0.0f, lgs1[65]{};
            marsv4::cpu::CpuV4Model::DumpTap t1{nullptr, nullptr, nullptr, nullptr, nullptr, &mar1, lgs1};
            const PolicyValue pv1 = cm.Eval(st, 1.0f, &t1);
            max_dv = std::max(max_dv, std::fabs(double(pv0.value) - double(pv1.value)));
            max_dm = std::max(max_dm, std::fabs(double(mar0) - double(mar1)));
            for (int sq = 0; sq < 64; ++sq) {
                max_dl = std::max(max_dl, std::fabs(double(lgs0[sq]) - double(lgs1[D4MapSq(sym, sq)])));
            }
        }
        const bool pass = (max_dv < 1e-4 && max_dm < 1e-4 && max_dl < 1e-3);
        std::printf("  [5/6 Exact D4 Equivariance  ] max|dV|=%.2e max|dM|=%.2e max|dLogit|=%.2e -> [%s]\n",
                    max_dv, max_dm, max_dl, pass ? "PASS" : "FAIL");
        ok = ok && pass;
    }

    // 6. Probe-400 CPU FP32 / Q1.15 / INT8 Parity (fail closed; all probe boards)
    {
        try {
            auto probe = LoadCpuTier1Strict(probe_path);
            const int n_eval = int(probe.size());
            auto qres = marsv4::cpu::RunQ15ParityV4(cm.sp, cm.P, probe);
            const bool finite = std::isfinite(qres.leg_fp32) && std::isfinite(qres.leg_q15) &&
                                std::isfinite(qres.leg_int8) && std::isfinite(qres.top1_fp32) &&
                                std::isfinite(qres.top1_q15) && std::isfinite(qres.top1_int8) &&
                                std::isfinite(qres.mae_fp32) && std::isfinite(qres.mae_q15) &&
                                std::isfinite(qres.mae_int8) && std::isfinite(qres.max_norm_err);
            const bool pass = qres.valid && n_eval > 0 && finite &&
                              qres.leg_fp32 >= 99.0 && qres.leg_q15 >= 99.0 && qres.leg_int8 >= 99.0 &&
                              qres.mae_fp32 >= 0.0 && qres.mae_fp32 <= 0.6 &&
                              std::fabs(qres.mae_q15 - qres.mae_fp32) <= 0.05 &&
                              std::fabs(qres.mae_int8 - qres.mae_fp32) <= 0.05 &&
                              std::fabs(qres.top1_q15 - qres.top1_fp32) <= 10.0 &&
                              std::fabs(qres.top1_int8 - qres.top1_fp32) <= 10.0 &&
                              qres.max_norm_err < 1e-3;
            std::printf("  [6/6 CPU FP32/Q1.15/INT8    ] n=%d Leg=%.1f%% MAE=%.3f/%.3f/%.3f -> [%s]\n",
                        n_eval, qres.leg_fp32, qres.mae_fp32, qres.mae_q15, qres.mae_int8, pass ? "PASS" : "FAIL");
            ok = ok && pass;
        } catch (const std::exception& e) {
            std::printf("  [6/6 CPU FP32/Q1.15/INT8    ] FAILED (probe error: %s) -> [FAIL]\n", e.what());
            ok = false;
        }
    }
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "train") {
        return marsv4_train_main(argc - 1, argv + 1);
    }

    std::string mode = "";
    int arg_start = 1;
    if (argc >= 2 && argv[1][0] != '-') {
        mode = argv[1];
        arg_start = 2;
    }
    if (mode == "help" || mode == "-h" || mode == "--help" || argc < 2) {
        PrintMainUsage();
        return 0;
    }

    std::string ckpt       = "weights/marsv4_champion.mars";
    std::string val_path   = "data/othello8_val_probe_400.bin";
    std::string sp_out     = "";
    std::string board_str  = "";
    std::string turn_str   = "B";
    std::string human_str  = "black";
    int batch_size = 256, num_trees = 1, sel_sms = 128, sel_wpb = 0, graph_steps = 8, max_sims = 0;
    int solver_empties = 16, wdl_empties = 23, mpc_empties = 0, solver_threads = 16;
    int sp_games = 2, sp_full_sims = 400, sp_fast_sims = 64, sp_exact_emp = 10, sp_rand_open = 4;
    int gumbel_sims = 64, gumbel_top = 8;
    float gumbel_cvisit = 50.0f, gumbel_cscale = 0.10f, td_lambda = 0.85f;
    float sp_full_prob = 0.25f, sp_dir_alpha = 0.30f, sp_dir_eps = 0.25f, sp_vscale = 8.5f;
    uint32_t sp_seed = 20261221u;
    double time_ms = 50.0, open_ms = -1.0, mid_ms = -1.0, late_mid_ms = -1.0, precliff_ms = -1.0, end_ms = -1.0, wdl_cap_frac = -1.0;
    float c_puct = 1.25f, vl_weight = 1.0f, fpu_red = 0.15f, pol_temp = 1.0f, mpc_z = 1.9f, mar_blend = 0.0f, mar_scale = 8.5f;
    bool reuse_tree = false, keep_gpu_warm = true, use_lcb = false, use_ab = false, smart_time = false;
    bool cpu_only = false, full_probe = false;
    bool solver_empties_set = false, wdl_empties_set = false, mpc_empties_set = false;

    bool cli_ok = true;
    std::string cli_err;
    auto cli_fail = [&](const std::string& msg) {
        if (cli_ok) { cli_ok = false; cli_err = msg; }
    };
    int arg_i = arg_start;
    auto next_val = [&](const char* opt, std::string& out) -> bool {
        if (arg_i + 1 >= argc) { cli_fail(std::string("missing value for ") + opt); return false; }
        out = argv[++arg_i];
        return true;
    };
    auto get_int = [&](const char* opt, int& dst, long long lo, long long hi) {
        std::string v;
        if (!next_val(opt, v)) return;
        long long x = 0;
        if (!ParseStrictLongLong(v, x) || x < lo || x > hi) {
            cli_fail(std::string("invalid value for ") + opt + ": " + v);
            return;
        }
        dst = int(x);
    };
    auto get_double = [&](const char* opt, double& dst) {
        std::string v;
        if (!next_val(opt, v)) return;
        double x = 0.0;
        if (!ParseStrictDouble(v, x)) {
            cli_fail(std::string("invalid value for ") + opt + ": " + v);
            return;
        }
        dst = x;
    };
    auto get_float = [&](const char* opt, float& dst) {
        double x = 0.0;
        get_double(opt, x);
        if (cli_ok) dst = float(x);
    };
    auto get_string = [&](const char* opt, std::string& dst) {
        std::string v;
        if (next_val(opt, v)) dst = v;
    };

    for (; arg_i < argc; ++arg_i) {
        const std::string a = argv[arg_i];
        if (a == "--help" || a == "-h") { PrintMainUsage(); return 0; }
        else if (a == "--bench") mode = "bench";
        else if (a == "--gtp") mode = "gtp";
        else if (a == "--play") mode = "play";
        else if (a == "--eval") mode = "eval";
        else if (a == "--test") mode = "test";
        else if (a == "--verify-solver") mode = "verify-solver";
        else if (a == "--selfplay") mode = "selfplay";
        else if (a == "--gumbel-selfplay") mode = "gumbel-selfplay";
        else if (a == "--cpu") cpu_only = true;
        else if (a == "--full") full_probe = true;
        else if (a == "--no-solver") {
            solver_empties = 0; wdl_empties = 0; mpc_empties = 0;
            solver_empties_set = wdl_empties_set = mpc_empties_set = true;
        }
        else if (a == "--board") get_string("--board", board_str);
        else if (a == "--turn") get_string("--turn", turn_str);
        else if (a == "--human") get_string("--human", human_str);
        else if (a == "--gumbel-sims") get_int("--gumbel-sims", gumbel_sims, 1, 1000000);
        else if (a == "--gumbel-top") get_int("--gumbel-top", gumbel_top, 1, 36);
        else if (a == "--gumbel-cvisit") get_float("--gumbel-cvisit", gumbel_cvisit);
        else if (a == "--gumbel-cscale") get_float("--gumbel-cscale", gumbel_cscale);
        else if (a == "--td-lambda") get_float("--td-lambda", td_lambda);
        else if (a == "--precliff-ms") get_double("--precliff-ms", precliff_ms);
        else if (a == "--reuse-tree") reuse_tree = true;
        else if (a == "--smart-time") smart_time = true;
        else if (a == "--lcb") use_lcb = true;
        else if (a == "--ab") use_ab = true;
        else if (a == "--no-keep-gpu-warm") keep_gpu_warm = false;
        else if (a == "--equal-eg20") { open_ms = 12.0; mid_ms = 55.0; end_ms = 12.0; }
        else if (a == "--ckpt" || a == "-c") get_string("--ckpt", ckpt);
        else if (a == "--probe" || a == "--val") get_string("--probe", val_path);
        else if (a == "--out") get_string("--out", sp_out);
        else if (a == "--games") get_int("--games", sp_games, 1, 1000000);
        else if (a == "--full-sims") get_int("--full-sims", sp_full_sims, 16, 1000000);
        else if (a == "--fast-sims") get_int("--fast-sims", sp_fast_sims, 1, 1000000);
        else if (a == "--full-prob") get_float("--full-prob", sp_full_prob);
        else if (a == "--exact-emp") get_int("--exact-emp", sp_exact_emp, 0, 16);
        else if (a == "--dir-alpha") get_float("--dir-alpha", sp_dir_alpha);
        else if (a == "--dir-eps") get_float("--dir-eps", sp_dir_eps);
        else if (a == "--rand-open") get_int("--rand-open", sp_rand_open, 0, 60);
        else if (a == "--vscale") get_float("--vscale", sp_vscale);
        else if (a == "--seed") {
            std::string v;
            if (next_val("--seed", v)) {
                long long x = 0;
                if (!ParseStrictLongLong(v, x)) cli_fail("invalid value for --seed: " + v);
                else if (x < 0 || x > 4294967295LL) cli_fail("--seed must be in [0, 4294967295]");
                else sp_seed = uint32_t(x);
            }
        }
        else if (a == "--batch") get_int("--batch", batch_size, 1, kMaxBatch);
        else if (a == "--trees") get_int("--trees", num_trees, 1, kMaxTrees);
        else if (a == "--sel-sms") get_int("--sel-sms", sel_sms, 1, 128);
        else if (a == "--sel-wpb") get_int("--sel-wpb", sel_wpb, 0, 16);
        else if (a == "--gsteps") get_int("--gsteps", graph_steps, 1, 1024);
        else if (a == "--sims" || a == "--max-sims") get_int("--sims", max_sims, 0, 2000000000LL);
        else if (a == "--movetime" || a == "--time-ms") get_double("--movetime", time_ms);
        else if (a == "--open-ms") get_double("--open-ms", open_ms);
        else if (a == "--mid-ms") get_double("--mid-ms", mid_ms);
        else if (a == "--late-mid-ms") get_double("--late-mid-ms", late_mid_ms);
        else if (a == "--end-ms") get_double("--end-ms", end_ms);
        else if (a == "--cpuct") get_float("--cpuct", c_puct);
        else if (a == "--vl-weight") get_float("--vl-weight", vl_weight);
        else if (a == "--fpu-red") get_float("--fpu-red", fpu_red);
        else if (a == "--pol-temp") get_float("--pol-temp", pol_temp);
        else if (a == "--mar-blend") get_float("--mar-blend", mar_blend);
        else if (a == "--mar-scale") get_float("--mar-scale", mar_scale);
        else if (a == "--solver-empties") {
            get_int("--solver-empties", solver_empties, 0, 60);
            if (cli_ok) solver_empties_set = true;
        }
        else if (a == "--wdl-empties") {
            get_int("--wdl-empties", wdl_empties, 0, 60);
            if (cli_ok) wdl_empties_set = true;
        }
        else if (a == "--wdl-cap-frac") get_double("--wdl-cap-frac", wdl_cap_frac);
        else if (a == "--mpc-empties") {
            get_int("--mpc-empties", mpc_empties, 0, 60);
            if (cli_ok) mpc_empties_set = true;
        }
        else if (a == "--mpc-z") get_float("--mpc-z", mpc_z);
        else if (a == "--solver-threads") get_int("--solver-threads", solver_threads, 1, 256);
        else if (!a.empty() && a[0] == '-') cli_fail("unknown option: " + a);
        else cli_fail("unexpected argument: " + a);
        if (!cli_ok) break;
    }
    auto is_ms_or_sentinel = [](double v) {
        return std::isfinite(v) && (v == -1.0 || (v > 0.0 && v <= 1e7));
    };
    if (cli_ok) {
        if (batch_size < num_trees) cli_fail("--batch must be >= --trees");
        else if (!(std::isfinite(time_ms) && time_ms > 0.0 && time_ms <= 1e7)) cli_fail("--movetime must be finite and > 0");
        else if (!is_ms_or_sentinel(open_ms) || !is_ms_or_sentinel(mid_ms) ||
                 !is_ms_or_sentinel(late_mid_ms) || !is_ms_or_sentinel(precliff_ms) ||
                 !is_ms_or_sentinel(end_ms)) cli_fail("stage clock ms must be > 0 and finite, or -1 (disabled)");
        else if (!(std::isfinite(wdl_cap_frac) && (wdl_cap_frac == -1.0 || (wdl_cap_frac > 0.0 && wdl_cap_frac <= 10.0))))
            cli_fail("--wdl-cap-frac must be > 0 and <= 10 (or -1 for default)");
        else if (!(std::isfinite(c_puct) && c_puct >= 0.0f)) cli_fail("--cpuct must be finite and >= 0");
        else if (!(std::isfinite(vl_weight) && vl_weight >= 0.0f)) cli_fail("--vl-weight must be finite and >= 0");
        else if (!std::isfinite(fpu_red)) cli_fail("--fpu-red must be finite");
        else if (!(std::isfinite(pol_temp) && pol_temp > 0.0f)) cli_fail("--pol-temp must be finite and > 0");
        else if (!(std::isfinite(mar_scale) && mar_scale > 0.0f)) cli_fail("--mar-scale must be finite and > 0");
        else if (!(std::isfinite(mar_blend) && mar_blend >= 0.0f && mar_blend <= 1.0f)) cli_fail("--mar-blend must be in [0,1]");
        else if (!(std::isfinite(mpc_z) && mpc_z >= 0.0f)) cli_fail("--mpc-z must be finite and >= 0");
        else if (!(std::isfinite(gumbel_cvisit) && gumbel_cvisit > 0.0f)) cli_fail("--gumbel-cvisit must be > 0");
        else if (!(std::isfinite(gumbel_cscale) && gumbel_cscale > 0.0f)) cli_fail("--gumbel-cscale must be > 0");
        else if (!(std::isfinite(td_lambda) && td_lambda >= 0.0f && td_lambda <= 1.0f)) cli_fail("--td-lambda must be in [0,1]");
        else if (!(std::isfinite(sp_full_prob) && sp_full_prob > 0.0f && sp_full_prob <= 1.0f)) cli_fail("--full-prob must be in (0,1]");
        else if (!(std::isfinite(sp_dir_alpha) && sp_dir_alpha > 0.0f)) cli_fail("--dir-alpha must be > 0");
        else if (!(std::isfinite(sp_dir_eps) && sp_dir_eps >= 0.0f && sp_dir_eps <= 1.0f)) cli_fail("--dir-eps must be in [0,1]");
        else if (!(std::isfinite(sp_vscale) && sp_vscale > 0.0f)) cli_fail("--vscale must be > 0");
        else {
            std::string tl = turn_str;
            for (char& c : tl) c = char(std::tolower((unsigned char)c));
            if (!(tl == "b" || tl == "black" || tl == "w" || tl == "white" || tl == "o"))
                cli_fail("--turn must be B or W");
            std::string hl = human_str;
            for (char& c : hl) c = char(std::tolower((unsigned char)c));
            if (cli_ok && !(hl == "b" || hl == "black" || hl == "w" || hl == "white"))
                cli_fail("--human must be black or white");
        }
        if (cli_ok) {
            static const char* const kModes[] = {
                "play", "bench", "eval", "selfplay", "test", "verify-solver",
                "gumbel-selfplay", "gtp"
            };
            bool mode_ok = false;
            for (const char* m : kModes) if (mode == m) { mode_ok = true; break; }
            if (!mode_ok) cli_fail("unknown mode: " + mode);
        }
        if (cli_ok && cpu_only) {
            const bool cpu_mode = (mode == "test" || mode == "eval" || mode == "play" ||
                                   mode == "selfplay" || mode == "verify-solver");
            if (!cpu_mode) cli_fail("--cpu is not supported for mode '" + mode + "'");
        }
        if (cli_ok && use_ab && mode != "gtp") cli_fail("--ab is only supported with gtp mode");
        if (cli_ok && mode == "gumbel-selfplay" && sp_out.empty())
            cli_fail("--gumbel-selfplay requires --out <path.azb>");
    }
    if (!cli_ok) {
        std::fprintf(stderr, "Error: %s\n", cli_err.c_str());
        return 1;
    }
    if (mode.empty()) { PrintMainUsage(); return 0; }
    if (mode == "gtp") {
        // GTP defaults disable all solver thresholds unless explicitly requested.
        if (!solver_empties_set) solver_empties = 0;
        if (!wdl_empties_set)    wdl_empties = 0;
        if (!mpc_empties_set)    mpc_empties = 0;
    }
    {
        // Canonicalize validated turn/human tokens so all mode paths agree.
        std::string tl = turn_str;
        for (char& c : tl) c = char(std::tolower((unsigned char)c));
        turn_str = (tl == "w" || tl == "white" || tl == "o") ? "W" : "B";
        std::string hl = human_str;
        for (char& c : hl) c = char(std::tolower((unsigned char)c));
        human_str = (hl == "w" || hl == "white") ? "white" : "black";
    }

    try {
    // =========================================================================
    // STRICT ZERO-CUDA CPU PATHS (NEVER call InitMarsGeoTables / cudaMalloc!)
    // =========================================================================
    if (mode == "verify-solver") {
        ExactEndgameSolver::InitRays();
        std::printf("=====================================================================================================\n");
        std::printf("AVX2+STABILITY+2WAY-TT+TASK-YBWC EXACT ENDGAME SOLVER VERIFICATION & BENCHMARK (t=%d)\n", solver_threads);
        std::mt19937 rng(20261221u);
        auto gen_board = [&](int target_emp) {
            for (int tries = 0; tries < 200; ++tries) {
                Othello8State s = Othello8State::Initial();
                while (!s.IsTerminal()) {
                    if (s.EmptyCount() == target_emp && s.LegalMask()) return s;
                    uint64_t lg = s.LegalMask();
                    if (!lg) { s = s.Apply(-1); continue; }
                    s = s.Apply(PickRandomMove(s, rng));
                }
            }
            return Othello8State::Initial();
        };
        int bb_err = 0;
        for (int k = 0; k < 5000; ++k) {
            Othello8State s = gen_board(4 + int(rng() % 52));
            if (LegalMovesBitboard(s.my, s.opp) != ExactEndgameSolver::LegalMovesAvx2(s.my, s.opp)) ++bb_err;
            for (int sq = 0; sq < 64; ++sq) {
                if ((s.my | s.opp) & (1ULL << sq)) continue;
                if (FlipsBitboard(s.my, s.opp, sq) != ExactEndgameSolver::FlipsAvx2(s.my, s.opp, sq)) ++bb_err;
            }
        }
        std::printf("  [AVX2 Bitboard Parity      ] 5,000 random boards (Legal+Flips): bit_err=%d [%s]\n",
                    bb_err, (bb_err == 0) ? "PASS" : "FAIL");
        ExactEndgameSolver sol_par(solver_threads);
        int wrong_sc = 0, wrong_mv = 0, wrong_wdl = 0, total_chk = 0;
        for (int emp : {8, 10, 12, 14}) {
            const int n = (emp <= 12) ? 100 : 30;
            for (int k = 0; k < n; ++k) {
                Othello8State s = gen_board(emp);
                if (!s.LegalMask()) continue;
                int sc_p = 0, wdl_p = 0;
                sol_par.ClearTT();
                int mv_p = sol_par.SolveBestMove(s, sc_p);
                int sc_ref = ExactEndgameSolver::RefMinimax(s.my, s.opp, -65, 65, false);
                sol_par.ClearTT();
                int wmv_p = sol_par.SolveWdlBestMove(s, wdl_p);
                ++total_chk;
                if (sc_p != sc_ref) ++wrong_sc;
                const uint64_t test_leg = s.LegalMask();
                if (mv_p >= 0 && mv_p < 64 && (test_leg & (1ULL << mv_p))) {
                    Othello8State after = s.Apply(mv_p);
                    if (-ExactEndgameSolver::RefMinimax(after.my, after.opp, -65, 65, false) != sc_ref) ++wrong_mv;
                } else {
                    ++wrong_mv;
                }
                const int ref_wdl = (sc_ref > 0) ? 1 : ((sc_ref < 0) ? -1 : 0);
                if (wmv_p >= 0 && wmv_p < 64 && (test_leg & (1ULL << wmv_p))) {
                    Othello8State wafter = s.Apply(wmv_p);
                    int wsc = -ExactEndgameSolver::RefMinimax(wafter.my, wafter.opp, -65, 65, false);
                    int wwdl = (wsc > 0) ? 1 : ((wsc < 0) ? -1 : 0);
                    if (wdl_p != ref_wdl || wwdl != ref_wdl) ++wrong_wdl;
                } else {
                    ++wrong_wdl;
                }
            }
        }
        std::printf("  [Soundness vs Exact Minimax] Checked %d boards (8-14 emp): wrong_score=%d wrong_move=%d wrong_wdl=%d [%s]\n",
                    total_chk, wrong_sc, wrong_mv, wrong_wdl, (wrong_sc == 0 && wrong_mv == 0 && wrong_wdl == 0) ? "PASS" : "FAIL");
        return (bb_err == 0 && wrong_sc == 0 && wrong_mv == 0 && wrong_wdl == 0) ? 0 : 1;
    }

    if (mode == "test" && cpu_only) {
        const bool ok = RunDeterministicCpuTests(ckpt, val_path, full_probe, solver_threads);
        std::printf("=====================================================================================================\n");
        std::printf("TEST RESULT (CPU-ONLY): %s\n", ok ? "ALL PASS" : "FAILED");
        return ok ? 0 : 1;
    }

    if (mode == "eval" && cpu_only) {
        marsv4::cpu::InitHostGeoTables();
        marsv4::cpu::CpuV4Model cm;
        cm.Load(ckpt);
        const bool blk = !(turn_str == "W" || turn_str == "w" || turn_str == "white" || turn_str == "O");
        Othello8State s = board_str.empty() ? Othello8State::Initial() : ParseBoard64(board_str, blk);
        if (board_str.empty() && !blk) { std::swap(s.my, s.opp); s.black_to_move = false; }
        float mar = 0.0f, logits[65]{};
        marsv4::cpu::CpuV4Model::DumpTap tap{nullptr, nullptr, nullptr, nullptr, nullptr, &mar, logits};
        const auto t0 = std::chrono::steady_clock::now();
        const PolicyValue pv = cm.Eval(s, 1.0f, &tap);
        const double ms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        uint64_t leg = s.LegalMask();
        std::vector<std::pair<float, int>> cands;
        while (leg) { int sq = __builtin_ctzll(leg); leg &= leg - 1; cands.emplace_back(pv.probs[size_t(sq)], sq); }
        std::sort(cands.begin(), cands.end(), [](auto a, auto b) { return a.first > b.first; });
        const int best_sq = cands.empty() ? -1 : cands[0].second;
        std::printf("%s", FormatOthello8BoardAscii(s).c_str());
        std::printf("Engine: Mars v4 CPU Reference (AVX2 FP32, 0 GPU) | %.3f ms\n", ms);
        std::printf("Best move: %s | Value: %+.4f (winrate %.1f%%) | Est. Margin: %+.1f discs\n",
                    SquareToCoord(best_sq).c_str(), pv.value, 50.0 * (1.0 + pv.value), 64.0f * mar);
        std::printf("Top moves:");
        for (size_t k = 0; k < std::min<size_t>(5, cands.size()); ++k) {
            std::printf(" %s(%.1f%%)", SquareToCoord(cands[k].second).c_str(), 100.0f * cands[k].first);
        }
        std::printf("\n");
        return 0;
    }

    if ((mode == "play" || mode == "selfplay") && cpu_only) {
        marsv4::cpu::InitHostGeoTables();
        ExactEndgameSolver::InitRays();
        marsv4::cpu::CpuV4Model cm;
        cm.Load(ckpt);
        std::unique_ptr<ExactEndgameSolver> solver;
        if (solver_empties > 0) solver = std::make_unique<ExactEndgameSolver>(std::min(8, solver_threads));
        auto pick_cpu = [&](const Othello8State& s, float& out_v, float& out_mar, std::string& note) -> int {
            uint64_t leg = s.LegalMask();
            if (!leg) return -1;
            if (__builtin_popcountll(leg) == 1) { note = "forced"; return __builtin_ctzll(leg); }
            bool exact_timed_out = false;
            int known_mv = -1;
            if (solver && s.EmptyCount() <= solver_empties) {
                int sc = 0;
                bool timed_out = false;
                const double budget_ms = (std::isfinite(time_ms) && time_ms > 0.0) ? time_ms : 50.0;
                int mv = solver->SolveBestMove(s, sc, nullptr, nullptr, budget_ms, &timed_out);
                if (mv >= 0 && mv < 64 && (leg & (1ULL << mv))) known_mv = mv;
                if (!timed_out && known_mv >= 0) {
                    out_v = std::tanh(float(sc) / 8.5f);
                    out_mar = float(sc);
                    note = "exact(" + std::to_string(sc) + "d)";
                    return known_mv;
                }
                exact_timed_out = timed_out;
            }
            // Timed-out exact solve (or non-exact position): fall back to the
            // CPU neural policy/value, keeping the solver's best known legal
            // move as a last-resort legal fallback.
            float mar = 0.0f;
            marsv4::cpu::CpuV4Model::DumpTap tap{nullptr, nullptr, nullptr, nullptr, nullptr, &mar, nullptr};
            auto pv = cm.Eval(s, 1.0f, &tap);
            out_v = pv.value; out_mar = 64.0f * mar;
            note = exact_timed_out ? "cpu-nn(exact-timeout)" : "cpu-nn";
            int bsq = -1; float bp = -1.0f;
            while (leg) { int sq = __builtin_ctzll(leg); leg &= leg - 1; if (pv.probs[size_t(sq)] > bp) { bp = pv.probs[size_t(sq)]; bsq = sq; } }
            if (bsq < 0) {
                const uint64_t fresh_leg = s.LegalMask();
                bsq = (known_mv >= 0 && known_mv < 64 && (fresh_leg & (1ULL << known_mv)))
                    ? known_mv : __builtin_ctzll(fresh_leg);
            }
            return bsq;
        };
        if (mode == "selfplay") {
            std::mt19937 rng(sp_seed);
            for (int g = 0; g < sp_games; ++g) {
                Othello8State s = Othello8State::Initial();
                for (int r = 0; r < 2 && !s.IsTerminal(); ++r) s = s.Apply(PickRandomMove(s, rng));
                int plies = 0;
                auto t0 = std::chrono::steady_clock::now();
                while (!s.IsTerminal()) {
                    const uint64_t leg = s.LegalMask();
                    if (!leg) { s = s.Apply(-1); ++plies; continue; }
                    float v = 0, m = 0; std::string note;
                    int mv = pick_cpu(s, v, m, note);
                    if (mv < 0 || mv >= 64 || !(leg & (1ULL << mv)))
                        mv = __builtin_ctzll(leg);
                    s = s.Apply(mv); ++plies;
                }
                double ms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::printf("Game %d/%d (CPU): Black(X) %2d - %2d White(O) | %2d plies in %.1f ms\n",
                            g + 1, sp_games, s.BlackCount(), s.WhiteCount(), plies, ms);
            }
            return 0;
        }
        const bool human_black = !(human_str == "white" || human_str == "W" || human_str == "w");
        Othello8State s = Othello8State::Initial();
        int last_sq = -1;
        std::printf("Mars v4 Interactive Othello (CPU Mode) | You play %s\n", human_black ? "Black (X)" : "White (O)");
        while (!s.IsTerminal()) {
            std::printf("\n%s", FormatOthello8BoardAscii(s, last_sq).c_str());
            uint64_t leg = s.LegalMask();
            if (!leg) { std::printf("%s passes.\n", s.black_to_move ? "Black(X)" : "White(O)"); s = s.Apply(-1); last_sq = -1; continue; }
            if (s.black_to_move == human_black) {
                std::printf("Legal moves:");
                uint64_t m = leg;
                while (m) { int sq = __builtin_ctzll(m); m &= m - 1; std::printf(" %s", SquareToCoord(sq).c_str()); }
                std::printf("\nYour move (e.g. d3, or 'quit'): "); std::fflush(stdout);
                std::string tok;
                if (!(std::cin >> tok) || tok == "quit" || tok == "q") break;
                int sq = CoordToSquare(tok);
                if (sq < 0 || sq >= 64 || !(leg & (1ULL << sq))) { std::printf("Illegal move '%s'.\n", tok.c_str()); continue; }
                s = s.Apply(sq); last_sq = sq;
            } else {
                float v = 0, mar = 0; std::string note;
                auto t0 = std::chrono::steady_clock::now();
                int mv = pick_cpu(s, v, mar, note);
                double ms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (mv < 0 || mv >= 64 || !(leg & (1ULL << mv)))
                    mv = __builtin_ctzll(leg);
                std::printf("Mars v4 plays %s [%s] | val=%+.3f (margin %+.1fd) | %.2f ms\n",
                            SquareToCoord(mv).c_str(), note.c_str(), v, mar, ms);
                s = s.Apply(mv); last_sq = mv;
            }
        }
        std::printf("\n%sFinal Score: Black(X) %d - %d White(O)\n",
                    FormatOthello8BoardAscii(s, last_sq).c_str(), s.BlackCount(), s.WhiteCount());
        return 0;
    }

    // =========================================================================
    // GPU PATHS (Initialize GPU geometry tables & 128-SM PTX engine!)
    // =========================================================================
    InitMarsGeoTables();
    ExactEndgameSolver::InitRays();
    MarsGpuMctsEngine eng(ckpt, batch_size, graph_steps, c_puct, vl_weight, fpu_red, pol_temp, mar_blend, mar_scale, num_trees, sel_sms, sel_wpb);

    if (mode == "test") {
        bool ok = RunDeterministicCpuTests(ckpt, val_path, full_probe, solver_threads);
        marsv4::cpu::CpuV4Model cm;
        cm.Load(ckpt);
        try {
            auto val = LoadTier1(val_path);  // fail closed: validates magic/version/size/EOF/finite
            if (val.empty()) throw std::runtime_error("empty Tier1 probe");
            const ProbeParityStats ps = CheckGpuCpuParity(val, eng, cm);
            const bool g_ok = ps.pass;
            std::printf("  [GPU-vs-CPU PTX Parity      ] n=%d legal=%d Top1=%d/%d | mean|dV|=%.2e max|dV|=%.2e mean|dLogit|=%.2e max|dLogit|=%.2e -> [%s]\n",
                        ps.n, ps.legal_boards, ps.top1_match, ps.legal_boards,
                        ps.mean_dv, ps.max_dv, ps.mean_dl, ps.max_dl,
                        g_ok ? "PASS" : "FAIL");
            ok = ok && g_ok;
        } catch (const std::exception& e) {
            std::printf("  [GPU-vs-CPU PTX Parity      ] n=0 FAILED (probe error: %s)\n", e.what());
            ok = false;
        }
        std::printf("=====================================================================================================\n");
        std::printf("TEST RESULT (CPU + GPU): %s\n", ok ? "ALL PASS" : "FAILED");
        return ok ? 0 : 1;
    }

    if (mode == "eval") {
        const bool blk = !(turn_str == "W" || turn_str == "w" || turn_str == "white" || turn_str == "O");
        Othello8State s = board_str.empty() ? Othello8State::Initial() : ParseBoard64(board_str, blk);
        if (board_str.empty() && !blk) { std::swap(s.my, s.opp); s.black_to_move = false; }
        // Warmup CUDA Graph once so reported timing reflects live search speed
        (void)eng.Search(s, 32, 0.0, false);
        eng.ClearCache();
        auto r = eng.Search(s, max_sims, max_sims > 0 ? 0.0 : time_ms, false, use_lcb, smart_time);
        std::printf("%s", FormatOthello8BoardAscii(s).c_str());
        std::printf("Engine: Mars v4 128-SM PTX GPU-MCTS (B=%d) | %d sims in %.2f ms (%.1f K sims/s)\n",
                    batch_size, r.sims, r.ms, r.sims / std::max(1e-6, r.ms));
        std::printf("Best move: %s | Value: %+.4f (winrate %.1f%%) | Est. Margin: %+.1f discs\n",
                    SquareToCoord(r.best_move).c_str(), r.root_q, 50.0 * (1.0 + r.root_q),
                    EstDiscMarginFromQ(r.root_q));
        std::printf("PV: %s | Nodes: %d | Cache hits: %d\n",
                    FormatPv(r.pv_moves, r.pv_len).c_str(), r.nodes, r.cache_hits);
        return 0;
    }

    if (mode == "play") {
        const bool human_black = !(human_str == "white" || human_str == "W" || human_str == "w");
        std::unique_ptr<ExactEndgameSolver> solver;
        if (solver_empties > 0 || wdl_empties > 0) solver = std::make_unique<ExactEndgameSolver>(solver_threads);
        Othello8State s = Othello8State::Initial();
        // Pre-warm CUDA graph
        (void)eng.Search(s, 32, 0.0, false);
        eng.ClearCache();
        int last_sq = -1;
        std::printf("Mars v4 Interactive Othello (128-SM GPU-MCTS, movetime=%.0f ms, Ex%d+WDL%d) | You play %s\n",
                    time_ms, solver_empties, wdl_empties, human_black ? "Black (X)" : "White (O)");
        while (!s.IsTerminal()) {
            std::printf("\n%s", FormatOthello8BoardAscii(s, last_sq).c_str());
            uint64_t leg = s.LegalMask();
            if (!leg) {
                std::printf("%s has no legal moves -> pass.\n", s.black_to_move ? "Black(X)" : "White(O)");
                s = s.Apply(-1); last_sq = -1;
                continue;
            }
            if (s.black_to_move == human_black) {
                std::printf("Legal moves:");
                uint64_t m = leg;
                while (m) { int sq = __builtin_ctzll(m); m &= m - 1; std::printf(" %s", SquareToCoord(sq).c_str()); }
                std::printf("\nYour move (e.g. d3, or 'quit'): ");
                std::fflush(stdout);
                std::string tok;
                if (!(std::cin >> tok) || tok == "quit" || tok == "q") break;
                int sq = CoordToSquare(tok);
                if (sq < 0 || sq >= 64 || !(leg & (1ULL << sq))) {
                    std::printf("Illegal move '%s'. Try again.\n", tok.c_str());
                    continue;
                }
                s = s.Apply(sq); last_sq = sq;
            } else if (__builtin_popcountll(leg) == 1) {
                int mv = __builtin_ctzll(leg);
                std::printf("Mars v4 plays %s (forced)\n", SquareToCoord(mv).c_str());
                s = s.Apply(mv); last_sq = mv;
            } else {
                const int emp = s.EmptyCount();
                const double move_budget_ms = time_ms;
                int mv = -1, known_mv = -1;
                bool solved = false;
                double spent_ms = 0.0;
                if (solver && emp <= solver_empties) {
                    auto t0 = std::chrono::steady_clock::now();
                    bool timed_out = false;
                    int sc = 0;
                    int smv = solver->SolveBestMove(s, sc, nullptr, nullptr, move_budget_ms, &timed_out);
                    const double ms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    spent_ms += ms;
                    if (smv >= 0 && smv < 64 && (leg & (1ULL << smv))) known_mv = smv;
                    if (!timed_out && known_mv >= 0) {
                        mv = known_mv;
                        std::printf("Mars v4 plays %s [EXACT SOLVER] | score=%+d discs | %.2f ms\n",
                                    SquareToCoord(mv).c_str(), sc, ms);
                        solved = true;
                    }
                }
                if (!solved && solver && emp <= wdl_empties) {
                    const double rem_budget = std::max(0.0, move_budget_ms - spent_ms);
                    if (rem_budget > 0.0) {
                        auto t0 = std::chrono::steady_clock::now();
                        int wdl = 0;
                        int wmv = solver->SolveWdlBestMove(s, wdl, nullptr, rem_budget);
                        const double ms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        spent_ms += ms;
                        if (wdl >= 0 && wmv >= 0 && wmv < 64 && (leg & (1ULL << wmv))) {
                            mv = wmv;
                            std::printf("Mars v4 plays %s [EXACT WDL=%s] | %.2f ms\n",
                                        SquareToCoord(mv).c_str(), wdl > 0 ? "PROVEN WIN" : "PROVEN DRAW", ms);
                            solved = true;
                        }
                    }
                }
                if (!solved) {
                    const double rem_ms = std::max(0.0, move_budget_ms - spent_ms);
                    const bool sim_limited = (max_sims > 0);
                    if (!sim_limited && rem_ms <= 0.0) {
                        mv = (known_mv >= 0 && known_mv < 64 && (leg & (1ULL << known_mv)))
                            ? known_mv : __builtin_ctzll(leg);
                        std::printf("Mars v4 plays %s (clock exhausted; best known legal)\n", SquareToCoord(mv).c_str());
                    } else {
                        const double search_budget_ms = sim_limited ? 0.0 : rem_ms;
                        const double min_mv = sim_limited ? 0.0
                            : std::max(0.5, std::min(rem_ms, std::max(7.0, 0.34 * rem_ms)));
                        const double max_mv = sim_limited ? 0.0
                            : ((emp >= 46) ? (1.40 * rem_ms) : (2.10 * rem_ms));
                        auto r = eng.Search(s, max_sims, search_budget_ms, reuse_tree, use_lcb, smart_time,
                                            min_mv, max_mv, nullptr);
                        mv = r.best_move;
                        if (mv < 0 || mv >= 64 || !(leg & (1ULL << mv)))
                            mv = (known_mv >= 0 && known_mv < 64 && (leg & (1ULL << known_mv)))
                                ? known_mv : __builtin_ctzll(leg);
                        std::printf("Mars v4 plays %s | val=%+.3f (win %.1f%%, margin %+.1fd) | %d sims in %.1f ms (%.1f K/s) | PV: %s\n",
                                    SquareToCoord(mv).c_str(), r.root_q, 50.0 * (1.0 + r.root_q),
                                    EstDiscMarginFromQ(r.root_q), r.sims, r.ms, r.sims / std::max(1e-6, r.ms),
                                    FormatPv(r.pv_moves, r.pv_len).c_str());
                    }
                }
                if (mv < 0 || mv >= 64 || !(leg & (1ULL << mv)))
                    mv = (known_mv >= 0 && known_mv < 64 && (leg & (1ULL << known_mv)))
                        ? known_mv : __builtin_ctzll(leg);
                s = s.Apply(mv); last_sq = mv;
            }
        }
        std::printf("\n%sFinal Score: Black(X) %d - %d White(O)\n",
                    FormatOthello8BoardAscii(s, last_sq).c_str(), s.BlackCount(), s.WhiteCount());
        return 0;
    }

    if (mode == "selfplay") {
        if (!sp_out.empty()) {
            RunGpuSelfPlay(eng, sp_out, sp_games, sp_full_sims, sp_fast_sims, sp_full_prob,
                           sp_exact_emp, sp_dir_alpha, sp_dir_eps, sp_rand_open, sp_seed, sp_vscale);
            return 0;
        }
        std::mt19937 rng(sp_seed);
        (void)eng.Search(Othello8State::Initial(), 32, 0.0, false);
        for (int g = 0; g < sp_games; ++g) {
            eng.ClearCache();
            Othello8State s = Othello8State::Initial();
            std::string opening;
            for (int r = 0; r < 2 && !s.IsTerminal(); ++r) {
                int mv = PickRandomMove(s, rng);
                opening += SquareToCoord(mv);
                if (r == 0) opening += ' ';
                s = s.Apply(mv);
            }
            int plies = 0;
            uint64_t tot_sims = 0;
            double tot_ms = 0.0;
            while (!s.IsTerminal()) {
                uint64_t leg = s.LegalMask();
                if (!leg) { s = s.Apply(-1); continue; }
                if (__builtin_popcountll(leg) == 1) { s = s.Apply(__builtin_ctzll(leg)); ++plies; continue; }
                auto r = eng.Search(s, max_sims, max_sims > 0 ? 0.0 : time_ms, false, use_lcb, smart_time);
                tot_sims += uint64_t(r.sims);
                tot_ms += r.ms;
                int mv = r.best_move;
                if (mv < 0 || mv >= 64 || !(leg & (1ULL << mv)))
                    mv = __builtin_ctzll(leg);
                s = s.Apply(mv);
                ++plies;
            }
            std::printf("Self-Play Game %d/%d [open: %s]: Black(X) %2d - %2d White(O) | %2d moves | %.1f K sims/s (%.1f ms/mv)\n",
                        g + 1, sp_games, opening.c_str(), s.BlackCount(), s.WhiteCount(), plies,
                        tot_sims / std::max(1e-6, tot_ms), tot_ms / std::max(1, plies));
        }
        return 0;
    }

    if (mode == "gumbel-selfplay") {
        if (sp_out.empty()) throw std::runtime_error("--gumbel-selfplay requires --out <path.azb>");
        RunGpuGumbelSelfPlay(eng, sp_out, sp_games, gumbel_sims, gumbel_top, gumbel_cvisit, gumbel_cscale,
                             sp_exact_emp, sp_rand_open, td_lambda, sp_vscale, sp_seed);
        return 0;
    }

    if (mode == "bench") {
        marsv4::cpu::InitHostGeoTables();
        marsv4::cpu::CpuV4Model cm;
        cm.Load(ckpt);

        auto val = LoadTier1(val_path);
        if (val.empty()) throw std::runtime_error("Empty Tier1 probe");
        const int N = int(val.size());
        std::vector<uint64_t> hm(N), ho(N);
        for (int i = 0; i < N; ++i) { hm[i] = val[i].my; ho[i] = val[i].opp; }
        std::vector<float> lgs(size_t(N) * 65), vs(N);

        eng.EvalBatchRaw(hm.data(), ho.data(), N, lgs.data(), vs.data());
        int leg_ok = 0, t1 = 0, nr = 0, vs_ok = 0, vn = 0;
        double mae = 0;
        ProbeParityStats ps;
        ps.n = N;
        double sum_pdv = 0.0, sum_pdl = 0.0;
        int pdl_cnt = 0;
        bool pfinite = true;
        for (int i = 0; i < N; ++i) {
            const auto& sm = val[i];
            const float* lg = &lgs[size_t(i) * 65];
            if (!std::isfinite(vs[i])) pfinite = false;
            for (int q = 0; q < 65; ++q) if (!std::isfinite(lg[q])) pfinite = false;
            const uint64_t leg = LegalMovesBitboard(sm.my, sm.opp);
            int rtop = int(std::max_element(lg, lg + 65) - lg);
            if (leg ? (rtop < 64 && (leg & (1ULL << rtop))) : (rtop == 64)) ++leg_ok;
            int bsq = -1; float bv = -1e30f;
            for (int sq = 0; sq < 64; ++sq) if ((leg & (1ULL << sq)) && lg[sq] > bv) { bv = lg[sq]; bsq = sq; }
            if (bsq == sm.best_sq) ++t1;
            if (bsq >= 0 && (sm.near_mask & (1ULL << bsq))) ++nr;
            mae += std::fabs(double(vs[i]) - sm.value);
            if (std::fabs(sm.value) >= 0.15) { ++vn; if ((vs[i] > 0) == (sm.value > 0)) ++vs_ok; }

            // Strict all-board GPU-vs-CPU parity, reusing already-computed GPU outputs.
            Othello8State st; st.my = sm.my; st.opp = sm.opp; st.black_to_move = true; st.passed_last = false;
            float clgs[65]{};
            marsv4::cpu::CpuV4Model::DumpTap tap{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, clgs};
            auto cpv = cm.Eval(st, 1.0f, &tap);
            if (!std::isfinite(cpv.value)) pfinite = false;
            for (int q = 0; q < 65; ++q) if (!std::isfinite(clgs[q])) pfinite = false;
            const double dv = std::fabs(double(vs[i]) - double(cpv.value));
            ps.max_dv = std::max(ps.max_dv, dv);
            sum_pdv += dv;
            for (int q = 0; q < 65; ++q) {
                const double dl = std::fabs(double(lg[q]) - double(clgs[q]));
                ps.max_dl = std::max(ps.max_dl, dl);
                sum_pdl += dl;
                ++pdl_cnt;
            }
            if (leg != 0ULL) {
                ++ps.legal_boards;
                int cg = bsq, cc = -1;
                float bc = -1e30f;
                for (int sq = 0; sq < 64; ++sq) if ((leg & (1ULL << sq)) && clgs[sq] > bc) { bc = clgs[sq]; cc = sq; }
                if (cg == cc && cg >= 0) ++ps.top1_match;
            }
        }
        ps.mean_dv = (N > 0) ? (sum_pdv / double(N)) : 0.0;
        ps.mean_dl = (pdl_cnt > 0) ? (sum_pdl / double(pdl_cnt)) : 0.0;
        ps.finite = pfinite;
        ps.pass = pfinite && (ps.legal_boards > 0) &&
                  (ps.top1_match * 100 >= 99 * ps.legal_boards) &&
                  ps.max_dv <= 0.02 && ps.mean_dv <= 0.01 &&
                  ps.max_dl <= 0.5 && ps.mean_dl <= 0.1;
        if (N <= 0) ps.pass = false;

        std::printf("=====================================================================================================\n");
        std::printf("MARS v4 [%s | Spec %d | %d params = %.2f KB Q1.15 / %.2f KB INT8] (B=%d, K=%d+%d+Km%d)\n",
                    eng.W.spec_name.c_str(), eng.W.spec_id, cm.sp.total_params,
                    cm.sp.total_params * 2.0 / 1024.0, cm.sp.total_params / 1024.0,
                    batch_size, eng.W.K1, eng.W.K2, eng.W.Km);
        std::printf("  [FP16-PTX Probe %3d] Leg=%5.1f%% Top1=%5.1f%% Near=%5.1f%% | ValS=%5.1f%% MAE=%.4f\n",
                    N, 100.0 * leg_ok / N, 100.0 * t1 / N, 100.0 * nr / N, 100.0 * vs_ok / std::max(1, vn), mae / N);
        std::printf("  [GPU-vs-CPU Parity ] n=%d legal=%d Top1=%d/%d | mean|dV|=%.2e max|dV|=%.2e mean|dLogit|=%.2e max|dLogit|=%.2e -> [%s]\n",
                    ps.n, ps.legal_boards, ps.top1_match, ps.legal_boards,
                    ps.mean_dv, ps.max_dv, ps.mean_dl, ps.max_dl, ps.pass ? "PASS" : "FAIL");
        if (!ps.pass) return 1;

        cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        const int bench_B = std::min(eng.max_B, N);
        if (bench_B <= 0) throw std::runtime_error("Empty benchmark batch");
        CUDA_CHECK(cudaMemcpy(eng.T.batch_my,  hm.data(), size_t(bench_B) * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eng.T.batch_opp, ho.data(), size_t(bench_B) * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eng.T.batch_n,   &bench_B, 4, cudaMemcpyHostToDevice));
        eng.EnqueueMarsForward(eng.stream);
        CUDA_CHECK(cudaStreamSynchronize(eng.stream));
        cudaEventRecord(ev0, eng.stream);
        for (int it = 0; it < 200; ++it) eng.EnqueueMarsForward(eng.stream);
        cudaEventRecord(ev1, eng.stream);
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float fwd_ms = 0; cudaEventElapsedTime(&fwd_ms, ev0, ev1);
        fwd_ms /= 200.0f;

        auto time_k = [&](auto fn) {
            fn(); CUDA_CHECK(cudaStreamSynchronize(eng.stream));
            cudaEventRecord(ev0, eng.stream);
            for (int it = 0; it < 200; ++it) fn();
            cudaEventRecord(ev1, eng.stream);
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0; cudaEventElapsedTime(&ms, ev0, ev1);
            return ms / 200.0f;
        };
        const int attn_grid = MARS_ATTN_TC ? (batch_size * kH) : (((batch_size + kAttnBpg - 1) / kAttnBpg) * kH);
        const int attn_tpb  = MARS_ATTN_TC ? 128 : 64;
        const int vc_grid   = ((batch_size + kVcBpg - 1) / kVcBpg) * kH;
        const float t_l0   = time_k([&]{ k_mars_l0_embed_ptx<<<batch_size, 128, 0, eng.stream>>>(eng.T.batch_my, eng.T.batch_opp, eng.T.batch_n, eng.W.d_tile_orb, eng.W.d_hopf, eng.d_ded_feat, eng.d_phi, eng.d_gcode, eng.d_leg_my, eng.d_leg_opp, eng.d_S0, eng.d_Scur); });
        const float t_axs0 = time_k([&]{
            if (batch_size >= 256) k_mars_axs0_both_ptx<2><<<(batch_size + 1) / 2, 128, 0, eng.stream>>>(eng.d_S0, eng.T.batch_n, eng.W.d_pin_s0_h[0], eng.W.d_pin_s0_h[1], eng.d_ax_s0[0], eng.d_ax_s0[1]);
            else                   k_mars_axs0_both_ptx<1><<<batch_size, 128, 0, eng.stream>>>(eng.d_S0, eng.T.batch_n, eng.W.d_pin_s0_h[0], eng.W.d_pin_s0_h[1], eng.d_ax_s0[0], eng.d_ax_s0[1]);
        });
        const float t_attn = time_k([&]{ k_mars_attn_ptx<<<attn_grid, attn_tpb, 0, eng.stream>>>(eng.d_Scur, eng.T.batch_n, eng.W.d_mqk_log2[0], eng.W.d_vmat[0], eng.W.d_efull_log2[0], eng.d_gcode, eng.W.d_wg_log2[0], eng.W.d_com_a[0], eng.W.d_gam_a[0], eng.d_Smid); });
        const float t_reac = time_k([&]{ eng.LaunchReact(eng.stream, 0, eng.d_Smid, eng.d_Sout); });
        const float t_vc   = time_k([&]{ k_mars_vcycle_fused_ptx<<<vc_grid, 64, 0, eng.stream>>>(eng.d_Scur, eng.d_leg_my, eng.T.batch_n, eng.W.d_rmat_vc, eng.W.d_rmat, eng.W.d_wvc, eng.W.d_com_vc, eng.W.d_gam_vc, eng.d_Sout); });
        const float t_ro   = time_k([&]{ eng.LaunchMacroReadout(eng.stream, eng.d_Scur); });
        const int Kt = eng.W.K1 + eng.W.K2;
        std::printf("  [FP16-PTX Fwd] B=%3d: %.3f ms/batch (%.1f K bd/s!) | L0=%.3f AxS0=%.3f %d*Attn=%.3f %d*React=%.3f VC=%.3f RO=%.3f ms\n",
                    bench_B, fwd_ms, double(bench_B) / fwd_ms, t_l0, t_axs0, Kt, Kt * t_attn, Kt, Kt * t_reac, t_vc, t_ro);

        Othello8State mid = Othello8State::Initial();
        std::mt19937 rng(777u);
        for (int k = 0; k < 16 && !mid.IsTerminal(); ++k) {
            uint64_t lg = mid.LegalMask();
            if (!lg) { mid = mid.Apply(-1); continue; }
            mid = mid.Apply(PickRandomMove(mid, rng));
        }
        (void)eng.Search(mid, 1000, 0.0, false);
        eng.ClearCache(); auto r1k  = eng.Search(mid, 1000, 0.0, false);
        eng.ClearCache(); auto r10k = eng.Search(mid, 10000, 0.0, false);
        eng.ClearCache(); auto rmt  = eng.Search(mid, 0, time_ms, false);
        std::printf("  [COLD MCTS  1,000s ] %6d sims in %6.2f ms (%6.1f K/s) | fill=%4.1f/%d nodes=%6d | mv=%s Q=%+.3f PV=%s\n",
                    r1k.sims, r1k.ms, r1k.sims / r1k.ms, r1k.fill, batch_size, r1k.nodes,
                    SquareToCoord(r1k.best_move).c_str(), r1k.root_q, FormatPv(r1k.pv_moves, r1k.pv_len).c_str());
        std::printf("  [COLD MCTS 10,000s ] %6d sims in %6.2f ms (%6.1f K/s) | fill=%4.1f/%d nodes=%6d | mv=%s Q=%+.3f PV=%s\n",
                    r10k.sims, r10k.ms, r10k.sims / r10k.ms, r10k.fill, batch_size, r10k.nodes,
                    SquareToCoord(r10k.best_move).c_str(), r10k.root_q, FormatPv(r10k.pv_moves, r10k.pv_len).c_str());
        std::printf("  [COLD MCTS %4.0f ms ] %6d sims in %6.2f ms (%6.1f K/s) | fill=%4.1f/%d nodes=%6d | mv=%s Q=%+.3f PV=%s\n",
                    time_ms, rmt.sims, rmt.ms, rmt.sims / rmt.ms, rmt.fill, batch_size, rmt.nodes,
                    SquareToCoord(rmt.best_move).c_str(), rmt.root_q, FormatPv(rmt.pv_moves, rmt.pv_len).c_str());
        std::printf("=====================================================================================================\n");
        return 0;
    }

    if (mode == "gtp") {
        Othello8State s = Othello8State::Initial();
        std::unique_ptr<ExactEndgameSolver> solver;
        if (solver_empties > 0 || wdl_empties > 0 || mpc_empties > 0) solver = std::make_unique<ExactEndgameSolver>(solver_threads);
        std::unique_ptr<ExactEndgameSolver> ab_leaf_sol;
        std::unique_ptr<MarsGpuAlphaBeta> ab_engine;
        if (use_ab) {
            ab_leaf_sol = std::make_unique<ExactEndgameSolver>(1);
            ab_engine   = std::make_unique<MarsGpuAlphaBeta>(eng, ab_leaf_sol.get());
        }
        auto last_gpu_t = std::chrono::steady_clock::now();
        (void)eng.Search(s, 32, 0.0, false);
        eng.ClearCache();
        *eng.h_fb_my = s.my; *eng.h_fb_opp = s.opp;
        eng.EvalBatchFast(1);
        last_gpu_t = std::chrono::steady_clock::now();

        auto budget_for_emp = [&](int emp) -> double {
            if (mid_ms <= 0.0) return time_ms;
            const double o_ms = (open_ms > 0.0) ? open_ms : (0.20 * mid_ms);
            const double e_ms = (end_ms  > 0.0) ? end_ms  : (0.25 * mid_ms);
            if (emp >= 50) return o_ms;
            if (emp >= 45) return 0.65 * mid_ms;
            if (emp <= 16) return e_ms;
            if (precliff_ms > 0.0 && emp >= 17 && emp <= 28) return precliff_ms;
            if (late_mid_ms > 0.0 && emp >= 24 && emp <= 35) return late_mid_ms;
            return mid_ms;
        };

        auto gtp_ok = [](const std::string& body) {
            if (body.empty()) std::printf("= \n\n");
            else std::printf("= %s\n\n", body.c_str());
            std::fflush(stdout);
        };
        auto gtp_err = [](const std::string& msg) {
            std::printf("? %s\n\n", msg.c_str());
            std::fflush(stdout);
        };

        double time_bank_ms = 0.0;
        std::string line;
        bool quit = false;
        while (!quit && std::getline(std::cin, line)) {
            try {
                const size_t hash_pos = line.find('#');
                if (hash_pos != std::string::npos) line.erase(hash_pos);
                std::istringstream iss(line);
                std::string cmd;
                if (!(iss >> cmd)) continue;
                if (cmd == "protocol_version") {
                    gtp_ok("2");
                } else if (cmd == "name") {
                    gtp_ok("MarsMV4");
                } else if (cmd == "version") {
                    gtp_ok("4.0");
                } else if (cmd == "list_commands") {
                    gtp_ok(GtpCommandListText());
                } else if (cmd == "known_command") {
                    std::string c;
                    if (!(iss >> c)) gtp_err("syntax error: known_command <command>");
                    else gtp_ok(IsKnownGtpCommand(c) ? "true" : "false");
                } else if (cmd == "boardsize") {
                    std::string tok;
                    long long n = 0;
                    if (!(iss >> tok) || !ParseStrictLongLong(tok, n)) {
                        gtp_err("syntax error: boardsize <n>");
                    } else if (n != 8) {
                        gtp_err("unacceptable boardsize");
                    } else {
                        s = Othello8State::Initial();
                        time_bank_ms = 0.0;
                        gtp_ok("");
                    }
                } else if (cmd == "clear_board") {
                    s = Othello8State::Initial();
                    time_bank_ms = 0.0;
                    gtp_ok("");
                } else if (cmd == "showboard") {
                    std::string bd = FormatOthello8BoardAscii(s);
                    while (!bd.empty() && bd.back() == '\n') bd.pop_back();
                    gtp_ok(bd);
                } else if (cmd == "time_settings") {
                    std::string a1, a2, a3, extra;
                    double v1 = 0.0, v2 = 0.0, v3 = 0.0;
                    const bool ok_parse = (iss >> a1 >> a2 >> a3) && !(iss >> extra) &&
                        ParseStrictDouble(a1, v1) && ParseStrictDouble(a2, v2) && ParseStrictDouble(a3, v3) &&
                        v1 >= 0.0 && v2 >= 0.0 && v3 >= 0.0;
                    if (!ok_parse) gtp_err("syntax error: time_settings <main> <byo> <stones>");
                    else gtp_ok("");
                } else if (cmd == "set_bb") {
                    std::string hs_my, hs_opp, col_tok, extra;
                    uint64_t my = 0, opp = 0;
                    bool blk = true;
                    bool ok_parse = (iss >> hs_my >> hs_opp) &&
                                    ParseStrictHexU64(hs_my, my) &&
                                    ParseStrictHexU64(hs_opp, opp);
                    if (ok_parse) {
                        if (iss >> col_tok) {
                            if (!ParseGtpColor(col_tok, blk)) ok_parse = false;
                            if (iss >> extra) ok_parse = false;
                        }
                    }
                    if (!ok_parse) {
                        gtp_err("syntax error: set_bb <my_hex> <opp_hex> [B|W]");
                    } else if ((my & opp) != 0ULL) {
                        gtp_err("illegal board: overlapping masks");
                    } else if ((my | opp) == 0ULL) {
                        gtp_err("illegal board: empty position");
                    } else {
                        s.my = my; s.opp = opp; s.black_to_move = blk; s.passed_last = false;
                        time_bank_ms = 0.0;
                        gtp_ok("");
                    }
                } else if (cmd == "play") {
                    std::string col, mvs;
                    bool blk = true;
                    if (!(iss >> col >> mvs)) {
                        gtp_err("syntax error: play <color> <move>");
                    } else if (!ParseGtpColor(col, blk)) {
                        gtp_err("illegal move");
                    } else if (blk != s.black_to_move) {
                        gtp_err("illegal move");
                    } else {
                        const int sq = CoordToSquare(mvs);
                        const uint64_t leg = s.LegalMask();
                        if (sq == -1) {
                            if (s.IsTerminal() || leg != 0ULL) {
                                gtp_err("illegal move");
                            } else {
                                s = s.Apply(-1);
                                gtp_ok("");
                            }
                        } else if (sq < 0 || sq >= 64) {
                            gtp_err("illegal move");
                        } else if (!(leg & (1ULL << sq))) {
                            gtp_err("illegal move");
                        } else {
                            s = s.Apply(sq);
                            gtp_ok("");
                        }
                    }
                } else if (cmd == "genmove") {
                    std::string col;
                    bool blk = true;
                    if (!(iss >> col)) {
                        gtp_err("syntax error: genmove <color>");
                    } else if (!ParseGtpColor(col, blk)) {
                        gtp_err("illegal move");
                    } else if (blk != s.black_to_move) {
                        gtp_err("illegal move");
                    } else {
                        const uint64_t leg = s.LegalMask();
                        if (!leg) {
                            if (!s.IsTerminal()) s = s.Apply(-1);
                            time_bank_ms = 0.0;
                            gtp_ok("pass");
                        } else if (__builtin_popcountll(leg) == 1) {
                            const int mv = __builtin_ctzll(leg);
                            s = s.Apply(mv);
                            gtp_ok(SquareToCoord(mv));
                        } else {
                            const int emp = s.EmptyCount();
                            const double move_budget_ms = std::max(0.01, budget_for_emp(emp));
                            int mv = -1, known_mv = -1;
                            bool solved = false;
                            double solver_spent_ms = 0.0;
                            auto elapsed_from = [](std::chrono::steady_clock::time_point t0) {
                                return 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                            };

                            if (solver && emp <= solver_empties) {
                                const auto t_solver = std::chrono::steady_clock::now();
                                const float* prio = nullptr;
                                const float* cvals = nullptr;
                                std::vector<float> seed_lgs, seed_vals;
                                if (emp >= 15) {
                                    int nc = 0;
                                    uint64_t sm[kMaxMoves + 1], so[kMaxMoves + 1];
                                    sm[0] = s.my; so[0] = s.opp;
                                    uint64_t r = leg;
                                    while (r && nc < kMaxMoves) {
                                        const int sq = __builtin_ctzll(r); r &= r - 1;
                                        const uint64_t fl = ExactEndgameSolver::FlipsAvx2(s.my, s.opp, sq);
                                        sm[1 + nc] = s.opp & ~fl;
                                        so[1 + nc] = s.my | (1ULL << sq) | fl;
                                        ++nc;
                                    }
                                    const int total = 1 + nc;
                                    seed_lgs.assign(size_t(total) * 65, 0.0f);
                                    seed_vals.assign(size_t(total), 0.0f);
                                    eng.EvalBatchRaw(sm, so, total, seed_lgs.data(), seed_vals.data());
                                    prio = seed_lgs.data();
                                    cvals = seed_vals.data() + 1;
                                    last_gpu_t = std::chrono::steady_clock::now();
                                }
                                const double pre_ms = elapsed_from(t_solver);
                                const double solver_timeout = std::max(0.0, move_budget_ms - pre_ms);
                                bool timed_out = false;
                                int sc = 0;
                                int smv = -1;
                                if (solver_timeout > 0.0) {
                                    smv = solver->SolveBestMove(s, sc, prio, cvals, solver_timeout, &timed_out);
                                } else {
                                    timed_out = true;
                                }
                                solver_spent_ms = elapsed_from(t_solver);
                                if (smv >= 0 && smv < 64 && (leg & (1ULL << smv))) known_mv = smv;
                                if (!timed_out && known_mv >= 0) { mv = known_mv; solved = true; }
                            }
                            const double budget_before_wdl = move_budget_ms - solver_spent_ms;
                            if (!solved && solver && (emp <= wdl_empties || emp <= mpc_empties) &&
                                budget_before_wdl > 0.0) {
                                const auto t_solver = std::chrono::steady_clock::now();
                                const float use_z = (emp <= wdl_empties) ? 0.0f : mpc_z;
                                int nc = 0;
                                int c_sq[36];
                                uint64_t c_my[36], c_opp[36];
                                uint64_t sm[kMaxMoves + 1], so[kMaxMoves + 1];
                                sm[0] = s.my; so[0] = s.opp;
                                uint64_t r = leg;
                                while (r && nc < kMaxMoves) {
                                    const int sq = __builtin_ctzll(r); r &= r - 1;
                                    const uint64_t fl = ExactEndgameSolver::FlipsAvx2(s.my, s.opp, sq);
                                    c_sq[nc] = sq;
                                    c_my[nc] = s.opp & ~fl;
                                    c_opp[nc] = s.my | (1ULL << sq) | fl;
                                    sm[1 + nc] = c_my[nc]; so[1 + nc] = c_opp[nc];
                                    ++nc;
                                }
                                const int total = 1 + nc;
                                std::vector<float> lgs(size_t(total) * 65, 0.0f), vals(size_t(total), 0.0f);
                                eng.EvalBatchRaw(sm, so, total, lgs.data(), vals.data());
                                last_gpu_t = std::chrono::steady_clock::now();
                                float root_lgs[65];
                                std::memcpy(root_lgs, lgs.data(), sizeof(root_lgs));
                                if (known_mv < 0) {
                                    int prior_mv = -1; float prior_best = -1e30f;
                                    for (int sq = 0; sq < 64; ++sq) {
                                        if ((leg & (1ULL << sq)) && root_lgs[sq] > prior_best) {
                                            prior_best = root_lgs[sq]; prior_mv = sq;
                                        }
                                    }
                                    known_mv = prior_mv;
                                }
                                float root_cvals[36];
                                for (int k = 0; k < nc; ++k) root_cvals[k] = vals[1 + k];
                                float ply1_vals[64][64];
                                const float (*p1_ptr)[64] = nullptr;
                                if (emp >= 20) {
                                    for (int i = 0; i < 64; ++i) for (int j = 0; j < 64; ++j) ply1_vals[i][j] = -2.0f;
                                    int ord[36]; std::iota(ord, ord + nc, 0);
                                    std::sort(ord, ord + nc, [&](int a, int b) { return root_cvals[a] < root_cvals[b]; });
                                    int ng = 0; int g_psq[128], g_rsq[128];
                                    const int max_g = std::min(eng.max_B, 128);
                                    for (int oi = 0; oi < nc && ng < max_g; ++oi) {
                                        const int k = ord[oi];
                                        uint64_t rleg = ExactEndgameSolver::LegalMovesAvx2(c_my[k], c_opp[k]);
                                        while (rleg && ng < max_g) {
                                            const int rsq = __builtin_ctzll(rleg); rleg &= rleg - 1;
                                            const uint64_t rfl = ExactEndgameSolver::FlipsAvx2(c_my[k], c_opp[k], rsq);
                                            eng.h_fb_my[ng] = c_opp[k] & ~rfl;
                                            eng.h_fb_opp[ng] = c_my[k] | (1ULL << rsq) | rfl;
                                            g_psq[ng] = c_sq[k]; g_rsq[ng] = rsq; ++ng;
                                        }
                                    }
                                    if (ng > 0) {
                                        eng.EvalBatchFast(ng);
                                        for (int g = 0; g < ng; ++g) ply1_vals[g_psq[g]][g_rsq[g]] = eng.h_fb_val[g];
                                        p1_ptr = ply1_vals;
                                    }
                                }
                                last_gpu_t = std::chrono::steady_clock::now();
                                const double pre_ms = elapsed_from(t_solver);
                                const double remaining = budget_before_wdl - pre_ms;
                                if (remaining > 0.0) {
                                    double wdl_cap_ms = (wdl_cap_frac > 0.0)
                                        ? ((mid_ms > 0.0) ? (wdl_cap_frac * mid_ms) : (wdl_cap_frac * time_ms))
                                        : ((mid_ms > 0.0)
                                            ? ((emp >= 24) ? std::min(65.0, 0.70 * mid_ms)
                                              : (emp == 23) ? std::min(75.0, 0.85 * mid_ms)
                                                            : std::min(90.0, 1.15 * mid_ms))
                                            : time_ms);
                                    if (!(std::isfinite(wdl_cap_ms) && wdl_cap_ms > 0.0)) wdl_cap_ms = remaining;
                                    wdl_cap_ms = std::min(wdl_cap_ms, remaining);
                                    int wdl = 0;
                                    int wmv = solver->SolveWdlBestMove(s, wdl, root_lgs, wdl_cap_ms, root_cvals, p1_ptr, use_z);
                                    if (wdl >= 0 && wmv >= 0 && wmv < 64 && (leg & (1ULL << wmv))) {
                                        mv = wmv; known_mv = wmv; solved = true;
                                    }
                                }
                                solver_spent_ms += elapsed_from(t_solver);
                            }
                            if (!solved) {
                                // Solver time always reduces the remaining MCTS budget;
                                // no hidden wdl_cap_frac condition and no 10ms floor that
                                // can exceed the move clock. --sims N takes precedence over
                                // movetime for MCTS exactly as in eval/selfplay.
                                const double mv_ms = std::max(0.0, move_budget_ms - solver_spent_ms);
                                const bool sim_limited = (max_sims > 0);
                                if (!sim_limited && mv_ms <= 0.0) {
                                    mv = (known_mv >= 0 && known_mv < 64 && (leg & (1ULL << known_mv)))
                                        ? known_mv : __builtin_ctzll(leg);
                                } else if (ab_engine) {
                                    if (mv_ms <= 0.0) {
                                        mv = (known_mv >= 0 && known_mv < 64 && (leg & (1ULL << known_mv)))
                                            ? known_mv : __builtin_ctzll(leg);
                                    } else {
                                        mv = ab_engine->Search(s, mv_ms).best_move;
                                        last_gpu_t = std::chrono::steady_clock::now();
                                    }
                                } else {
                                    const double search_budget_ms = sim_limited ? 0.0 : mv_ms;
                                    const double min_mv = sim_limited ? 0.0
                                        : std::max(0.5, std::min(mv_ms, std::max(7.0, 0.34 * mv_ms)));
                                    const double max_mv = sim_limited ? 0.0
                                        : ((emp >= 46) ? (1.40 * mv_ms) : (2.10 * mv_ms));
                                    mv = eng.Search(s, max_sims, search_budget_ms, reuse_tree, use_lcb,
                                                    smart_time, min_mv, max_mv, &time_bank_ms).best_move;
                                    last_gpu_t = std::chrono::steady_clock::now();
                                }
                            } else if (keep_gpu_warm) {
                                auto now = std::chrono::steady_clock::now();
                                if (std::chrono::duration<double, std::milli>(now - last_gpu_t).count() > 80.0) {
                                    static const int kOne = 1;
                                    static uint64_t s_wm = 0, s_wo = 0;
                                    s_wm = s.my; s_wo = s.opp;
                                    CUDA_CHECK(cudaMemcpyAsync(eng.T.batch_my, &s_wm, 8, cudaMemcpyHostToDevice, eng.stream));
                                    CUDA_CHECK(cudaMemcpyAsync(eng.T.batch_opp, &s_wo, 8, cudaMemcpyHostToDevice, eng.stream));
                                    CUDA_CHECK(cudaMemcpyAsync(eng.T.batch_n, &kOne, 4, cudaMemcpyHostToDevice, eng.stream));
                                    eng.EnqueueMarsForward(eng.stream);
                                    last_gpu_t = now;
                                }
                            }
                            if (mv < 0 || mv >= 64 || !(leg & (1ULL << mv)))
                                mv = (known_mv >= 0 && known_mv < 64 && (leg & (1ULL << known_mv)))
                                    ? known_mv : __builtin_ctzll(leg);
                            s = s.Apply(mv);
                            gtp_ok(SquareToCoord(mv));
                        }
                    }
                } else if (cmd == "quit") {
                    gtp_ok("");
                    quit = true;
                } else {
                    gtp_err("unknown command: " + cmd);
                }
            } catch (const std::exception& e) {
                gtp_err(std::string("error: ") + e.what());
            } catch (...) {
                gtp_err("error: unknown exception");
            }
        }
        return 0;
    }

    PrintMainUsage();
    return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    } catch (...) {
        std::fprintf(stderr, "Error: unknown exception\n");
        return 1;
    }
}
