// =============================================================================
// L2_Mars ("Mars"): Crystallised Peel + Untied V-Cycle Corner Subring
//   + H4 Synthesis total: 32,666 params (derived 63.80 KiB Q1.15 / 31.90 KiB INT8; on-disk FP32 is 127.6 KiB)
//   - 11 Exact Unprojected 64x64 Zero-Magic-Number UV/IR Operators (only exact powers of 2!)
//   - +3 Pairwise-Disjoint 0-Param SWAR Matter-Screened Dynamical Gauge Links (d >= 2)
//   - +2-Level Kadanoff Multigrid V-Cycle (64 -> 18 -> 64) with Untied Corner Subring V_rot_vc_cor[0..5]
//   - +Verified STACK-1 Peel:
//       * Deg-2 Quadratic Phase FiLM [1, u, u^2] (kPhaseDim: 14 -> 11)
//       * Policy FiLM Bias: rank-1 x deg-2 quadratic (u_pfb x v_pfb[3])
//       * Policy FiLM Gain: rank-3 factored (U_pfg @ V_pfg)
//       * Policy W_p_self (rank-8) & W_p_Qout (rank-10) factored
//       * Policy W_p_skip swaps dead reg_own/reg_shr -> df[8](reg_sz) & df[11](gives_corner) (ZERO df[0]!)
//   - +Option-A Saturating Pure-Spinor Legality Branch (w_leg, c_leg, a_leg, ZERO df[0], ZERO mask!)
// =============================================================================
#include "othello8.h"
#include "mp2s_optimizer.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <immintrin.h>
#include <sys/resource.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <dirent.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace marsv4_trainer {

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

#define CUBLAS_CHECK(call)                                                                \
    do {                                                                                  \
        cublasStatus_t st__ = (call);                                                     \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                              \
            std::fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, int(st__)); \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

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
constexpr int   kMaxPolHid    = 20;  // Supports pol_hid up to 20 (H3)
constexpr int   kMaxRv        = 8;
constexpr int   kMaxValFeat   = 672; // Supports up to 9*72 + 16 = 664 (H4 mean+std+mnorm)
constexpr int   kVcNodes      = 17;  // 15 Kadanoff regions + M_leg(15) + M_glb(16) (STACK-2 drops M_opp_leg!)
constexpr int   kVcChans      = 7;   // Q_in, Q_out, adj_Q_in, opp_Q_in, own_E, M_leg, M_glb (STACK-2 drops DC & M_opp_leg!)
constexpr int   kVcCorSlots = 6;     // Untied corner subring slots 0..5 (Q_in 0..2 + Q_out 3..5) for V-Cycle restrict
constexpr int   kNumSlots   = 17;    // 6 corner (3 inner + 3 outer!) + 4 edge + 4 diag + 3 center canonical slots
constexpr int   kMaxH      = 32;
constexpr int   kMaxD      = 96;
constexpr int   kMaxK      = 16;     // Must match CudaV4Engine::max_K (GPU buffers sized for max_K+1)
constexpr size_t kMaxDistillRecords = 50000000ull;
constexpr size_t kMaxAzBinRecords   = 20000000ull;
constexpr size_t kMaxTier1Records   = 1000000ull;

static bool IsKnownSpecId(int id) {
    return id == 0 || id == 1 || id == 2 || id == 3 || id == 4 || (id >= 12 && id <= 14);
}
static bool IsTrainingSpecId(int id) { return id >= 1 && id <= 4; }

static bool FileExists(const std::string& path) {
    if (path.empty()) return false;
    std::ifstream f(path, std::ios::binary);
    return f.good();
}

// Validates a comma-separated path list (matching the loaders' multi-file syntax).
static bool CsvPathsExist(const std::string& paths, std::string* missing = nullptr) {
    std::stringstream ss(paths);
    std::string p;
    bool any = false;
    while (std::getline(ss, p, ',')) {
        if (p.empty()) {
            if (missing) *missing = "(empty path)";
            return false;
        }
        any = true;
        if (!FileExists(p)) {
            if (missing) *missing = p;
            return false;
        }
    }
    if (!any) {
        if (missing) *missing = "(no paths)";
        return false;
    }
    return true;
}

static uint64_t CheckedFileSize(std::ifstream& f, const std::string& path) {
    f.seekg(0, std::ios::end);
    if (!f) throw std::runtime_error("Cannot determine size of " + path);
    const std::streamoff sz = f.tellg();
    if (sz < 0) throw std::runtime_error("Cannot determine size of " + path);
    f.seekg(0, std::ios::beg);
    if (!f) throw std::runtime_error("Cannot seek " + path);
    return uint64_t(sz);
}

static void CheckFiniteVec(const std::vector<float>& v, const char* what) {
    for (size_t i = 0; i < v.size(); ++i) {
        if (!std::isfinite(v[i])) {
            throw std::runtime_error(std::string(what) + " contains non-finite value at index " +
                                     std::to_string(i));
        }
    }
}

static bool AllFiniteF(const float* p, size_t n) {
    for (size_t i = 0; i < n; ++i) if (!std::isfinite(p[i])) return false;
    return true;
}
static bool AllFiniteD(const double* p, size_t n) {
    for (size_t i = 0; i < n; ++i) if (!std::isfinite(p[i])) return false;
    return true;
}
static bool AllFiniteFVec(const std::vector<float>& v) { return AllFiniteF(v.data(), v.size()); }

static inline void AccMaxAbs(double& m, double v) {
    if (!std::isfinite(v)) { m = std::numeric_limits<double>::infinity(); return; }
    const double a = std::fabs(v);
    if (a > m) m = a;
}

static long long ParseIntStrict(const char* s, const char* flag, long long lo, long long hi) {
    if (!s || !*s) throw std::runtime_error(std::string("Missing integer value for ") + flag);
    if (std::isspace(static_cast<unsigned char>(s[0])))
        throw std::runtime_error(std::string("Leading whitespace not allowed for ") + flag);
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s, &end, 10);
    if (end == s || *end != '\0' || errno == ERANGE)
        throw std::runtime_error(std::string("Invalid integer for ") + flag + ": " + s);
    if (v < lo || v > hi)
        throw std::runtime_error(std::string("Out-of-range value for ") + flag + ": " + s +
                                 " (allowed " + std::to_string(lo) + ".." + std::to_string(hi) + ")");
    return v;
}

static uint32_t ParseU32Strict(const char* s, const char* flag) {
    if (!s || !*s) throw std::runtime_error(std::string("Missing integer value for ") + flag);
    if (std::isspace(static_cast<unsigned char>(s[0])))
        throw std::runtime_error(std::string("Leading whitespace not allowed for ") + flag);
    if (s[0] == '-') throw std::runtime_error(std::string("Negative value for ") + flag + ": " + s);
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (end == s || *end != '\0' || errno == ERANGE || v > 0xFFFFFFFFull)
        throw std::runtime_error(std::string("Invalid unsigned integer for ") + flag + ": " + s);
    return uint32_t(v);
}

static float ParseFloatStrict(const char* s, const char* flag, double lo, double hi,
                              bool lo_inclusive = true, bool hi_inclusive = true) {
    if (!s || !*s) throw std::runtime_error(std::string("Missing numeric value for ") + flag);
    if (std::isspace(static_cast<unsigned char>(s[0])))
        throw std::runtime_error(std::string("Leading whitespace not allowed for ") + flag);
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (end == s || *end != '\0' || errno == ERANGE || !std::isfinite(v))
        throw std::runtime_error(std::string("Invalid finite number for ") + flag + ": " + s);
    const bool lo_ok = lo_inclusive ? (v >= lo) : (v > lo);
    const bool hi_ok = hi_inclusive ? (v <= hi) : (v < hi);
    if (!lo_ok || !hi_ok)
        throw std::runtime_error(std::string("Out-of-range value for ") + flag + ": " + s);
    return float(v);
}

// Portable deterministic splitmix64-based RNG + unbiased Fisher-Yates shuffle.
// Avoids implementation-defined std::shuffle/uniform_int_distribution behavior across standard libraries.
struct DetRng {
    uint64_t state;
    explicit DetRng(uint64_t seed) : state(seed) {}
    uint64_t next() {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) {
        if (n <= 1u) return 0u;
        const uint64_t range = 0x100000000ULL;
        const uint64_t limit = range - (range % uint64_t(n));
        uint64_t r;
        do { r = next() & 0xFFFFFFFFULL; } while (r >= limit);
        return uint32_t(r % uint64_t(n));
    }
};

static void DeterministicShuffle(std::vector<int>& v, DetRng& rng) {
    for (size_t i = v.size(); i > 1; --i) {
        const size_t j = size_t(rng.below(uint32_t(i)));
        std::swap(v[i - 1], v[j]);
    }
}

// Device & Host Geometry + Unprojected 64x64 Analytical PDE Basis + Kadanoff Region Tables
// (__device__ L1-cached -> ZERO 32-way constant-cache serialization across V-Cycle/Kadanoff/Policy!)
__device__ uint8_t  d_sq_orbit[64];
__device__ uint8_t  d_rel_bin[225];
__device__ uint16_t d_bin_off[kRayBins + 1];
__device__ uint16_t d_bin_pairs[4096];
__device__ uint16_t d_orb_off[101];
__device__ uint16_t d_orb_pairs[4096];
__device__ uint8_t  d_reg_len[kNumRegs];
__device__ uint8_t  d_reg_sq[kNumRegs][16];
__device__ uint8_t  d_reg_slot[kNumRegs][16];
__device__ uint8_t  d_reg_type[kNumRegs];
__device__ uint8_t  d_macro_orb[kNumRegs][kNumRegs];
__device__ int8_t   d_sq_q_idx[64];
__device__ uint8_t  d_sq_e_cnt[64];
__device__ uint8_t  d_sq_e_idx[64][2];
__device__ uint8_t  d_sq_dc_cnt[64];
__device__ uint8_t  d_sq_dc_idx[64][2];
__device__ uint8_t  d_vc_idx[64][kVcChans][2];
__device__ float    d_vc_wt[64][kVcChans][2];
__device__ uint16_t d_vc_rev_off[kNumRegs + 1];
__device__ uint8_t  d_vc_rev_sq[768];
__device__ uint8_t  d_vc_rev_ch[768];
__device__ float    d_vc_rev_wt[768];
__device__ uint8_t  d_sq_rev_cnt[64];
__device__ uint8_t  d_sq_rev_reg[64][4];
__device__ uint8_t  d_sq_rev_sl[64][4];
__device__ uint16_t d_sl_rev_off[kNumSlots + 1];
__device__ uint8_t  d_sl_rev_sq[128];
__device__ uint8_t  d_sl_rev_reg[128];

static float*   d_ana64 = nullptr;             // [kAnaOps * 4096] in GPU global memory (176 KB, L2-resident!)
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

static void InitV4GeoTables() {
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

    CUDA_CHECK(cudaMemcpyToSymbol(d_sq_orbit,  h_sq_orbit,  sizeof(h_sq_orbit)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_rel_bin,   h_rel_bin,   sizeof(h_rel_bin)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_bin_off,   h_bin_off,   sizeof(h_bin_off)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_bin_pairs, h_bin_pairs, sizeof(h_bin_pairs)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_orb_off,   h_orb_off,   sizeof(h_orb_off)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_orb_pairs, h_orb_pairs, sizeof(h_orb_pairs)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_reg_len,   h_reg_len,   sizeof(h_reg_len)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_reg_sq,    h_reg_sq,    sizeof(h_reg_sq)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_reg_slot,  h_reg_slot,  sizeof(h_reg_slot)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_sq_q_idx,  h_sq_q_idx,  sizeof(h_sq_q_idx)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_sq_e_cnt,  h_sq_e_cnt,  sizeof(h_sq_e_cnt)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_sq_e_idx,  h_sq_e_idx,  sizeof(h_sq_e_idx)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_sq_dc_cnt, h_sq_dc_cnt, sizeof(h_sq_dc_cnt)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_sq_dc_idx, h_sq_dc_idx, sizeof(h_sq_dc_idx)));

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
    CUDA_CHECK(cudaMemcpyToSymbol(d_reg_type,  h_reg_type,  sizeof(h_reg_type)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_macro_orb, h_macro_orb, sizeof(h_macro_orb)));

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
    CUDA_CHECK(cudaMemcpyToSymbol(d_vc_idx, h_vc_idx, sizeof(h_vc_idx)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_vc_wt,  h_vc_wt,  sizeof(h_vc_wt)));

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

    CUDA_CHECK(cudaMemcpyToSymbol(d_vc_rev_off, h_vc_rev_off, sizeof(h_vc_rev_off)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_vc_rev_sq,  h_vc_rev_sq,  sizeof(h_vc_rev_sq)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_vc_rev_ch,  h_vc_rev_ch,  sizeof(h_vc_rev_ch)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_vc_rev_wt,  h_vc_rev_wt,  sizeof(h_vc_rev_wt)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_sq_rev_cnt, h_sq_rev_cnt, sizeof(h_sq_rev_cnt)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_sq_rev_reg, h_sq_rev_reg, sizeof(h_sq_rev_reg)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_sq_rev_sl,  h_sq_rev_sl,  sizeof(h_sq_rev_sl)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_sl_rev_off, h_sl_rev_off, sizeof(h_sl_rev_off)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_sl_rev_sq,  h_sl_rev_sq,  sizeof(h_sl_rev_sq)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_sl_rev_reg, h_sl_rev_reg, sizeof(h_sl_rev_reg)));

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
    if (!d_ana64) CUDA_CHECK(cudaMalloc(&d_ana64, sizeof(h_ana64)));
    CUDA_CHECK(cudaMemcpy(d_ana64, h_ana64, sizeof(h_ana64), cudaMemcpyHostToDevice));
    for (int b = 0; b < 256; ++b)
        for (int k = 0; k < 8; ++k)
            h_byte_mask_ps[b][k] = ((b >> k) & 1) ? 1.0f : 0.0f;
}

// =============================================================================
// V4Spec (v4.1): Native S^2 Parameter Layout (Spec 1 <= 64 KB, Spec 2 <= 19 KB INT8!)
// =============================================================================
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
        if (!IsKnownSpecId(id))
            throw std::runtime_error("Unknown V4 spec id " + std::to_string(id));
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
        } else {
            // Blueprint H1: 100% ZERO-MLP decoupled V_val(4)+V_mar(4) on M_fin+||M_raw|| + pure M_raw Policy!
            s.name = "L2_MarsV4_H1_PureLin";
            s.H = 24; s.R_e = kAnaOps; s.R_o = 2; s.R_ax = 16; s.d_hid = 56;
            s.Km = 3; s.R_ax_m = 12; s.d_hid_m = 28; s.emacro_rank = 0;
            s.pol_ctx_mode = 0; s.val_mode = 0; s.R_v = 4; s.R_m = 4; s.pol_hid = 16;
            s.R_pb = 24; s.R_pfg = 2; s.K1 = 3; s.K2 = 6;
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

static void ValidateV4SpecForUse(const V4Spec& sp, const std::string& where) {
    if (!IsKnownSpecId(sp.id)) throw std::runtime_error("Unknown spec id in " + where);
    if (sp.K1 < 1 || sp.K1 > kMaxK)
        throw std::runtime_error("Invalid K1=" + std::to_string(sp.K1) + " in " + where +
                                 " (expected 1.." + std::to_string(kMaxK) + ")");
    if (sp.K2 < 1 || sp.K2 > kMaxK)
        throw std::runtime_error("Invalid K2=" + std::to_string(sp.K2) + " in " + where +
                                 " (expected 1.." + std::to_string(kMaxK) + ")");
    if (sp.K1 + sp.K2 > kMaxK)
        throw std::runtime_error("Invalid K1+K2=" + std::to_string(sp.K1 + sp.K2) + " in " + where +
                                 " (must be <= " + std::to_string(kMaxK) + ")");
    if (sp.Km < 1 || sp.Km > kMaxKm)
        throw std::runtime_error("Invalid Km=" + std::to_string(sp.Km) + " in " + where +
                                 " (expected 1.." + std::to_string(kMaxKm) + ")");
    if (sp.total_params <= 0) throw std::runtime_error("Invalid total_params in " + where);
}

static void SaveV4Ckpt(const std::string& path, const V4Spec& sp, const std::vector<float>& P) {
    if (path.empty()) throw std::runtime_error("Empty checkpoint path");
    if (!IsTrainingSpecId(sp.id))
        throw std::runtime_error("Refusing to save non-training spec id " + std::to_string(sp.id) + " to " + path);
    ValidateV4SpecForUse(sp, path);
    if (int(P.size()) != sp.total_params)
        throw std::runtime_error("Parameter count mismatch while saving " + path + ": got " +
                                 std::to_string(P.size()) + ", expected " + std::to_string(sp.total_params));
    CheckFiniteVec(P, "Checkpoint parameters");

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("Cannot save " + path);
    const uint32_t meta = 11u | (uint32_t(sp.K1) << 8) | (uint32_t(sp.K2) << 16) | (uint32_t(sp.Km) << 24);
    uint32_t hdr[4] = {0x474D4F4Cu, uint32_t(sp.id), uint32_t(sp.total_params), meta};  // "LOMG" v11 (Mars v4 H1/H2/H3/H4!)
    f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    if (!f) throw std::runtime_error("Write failed (header) for " + path);
    f.write(reinterpret_cast<const char*>(P.data()), std::streamsize(P.size() * 4));
    if (!f) throw std::runtime_error("Write failed (params) for " + path);
    f.flush();
    if (!f) throw std::runtime_error("Flush failed for " + path);
    f.close();
    if (f.fail()) throw std::runtime_error("Close failed for " + path);
}

static V4Spec LoadV4Ckpt(const std::string& path, std::vector<float>& P, bool allow_tiny = false) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot load " + path);
    const uint64_t fsz = CheckedFileSize(f, path);
    if (fsz < 16) throw std::runtime_error("Truncated LOMG header: " + path);
    uint32_t hdr[4]{};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (f.gcount() != std::streamsize(sizeof(hdr)) || f.fail())
        throw std::runtime_error("Short read of LOMG header: " + path);
    if (hdr[0] != 0x474D4F4Cu || (hdr[3] & 0xFFu) != 11u)
        throw std::runtime_error("Bad LOMG v11 (Mars v4) magic/ver: " + path);
    const int id = int(hdr[1]);
    if (!IsKnownSpecId(id) || (!allow_tiny && !IsTrainingSpecId(id)))
        throw std::runtime_error("Unsupported spec id " + std::to_string(id) + " in " + path);
    V4Spec sp = V4Spec::Build(id);
    // Header K fields are authoritative (no silent fallback to spec defaults on zero).
    sp.K1 = int((hdr[3] >> 8) & 0xFFu);
    sp.K2 = int((hdr[3] >> 16) & 0xFFu);
    sp.Km = int((hdr[3] >> 24) & 0xFFu);
    ValidateV4SpecForUse(sp, path);
    if (hdr[2] != uint32_t(sp.total_params))
        throw std::runtime_error("Param count mismatch in " + path + ": header=" + std::to_string(hdr[2]) +
                                 ", spec=" + std::to_string(sp.total_params));
    const uint64_t expect = 16ull + uint64_t(sp.total_params) * 4ull;
    if (fsz != expect)
        throw std::runtime_error("Checkpoint size mismatch in " + path + ": got " + std::to_string(fsz) +
                                 " bytes, expected " + std::to_string(expect));
    P.resize(size_t(sp.total_params));
    f.read(reinterpret_cast<char*>(P.data()), std::streamsize(P.size() * 4));
    if (f.gcount() != std::streamsize(P.size() * 4) || f.fail())
        throw std::runtime_error("Short read of checkpoint parameters: " + path);
    CheckFiniteVec(P, "Checkpoint parameters");
    return sp;
}

// =============================================================================
// Native S^2 Hopf-Quotient LLG (Cayley SO(3) + Pade Lorentz Boost) Primitives
// =============================================================================
constexpr float kLog2E = 1.44269504088896341f;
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
__device__ __forceinline__ uint32_t ptx_pack_f16x2(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}
__device__ __forceinline__ uint32_t ptx_pack_bf16x2(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}
__device__ __forceinline__ uint16_t ptx_f2f16_u16(float x) {
    uint16_t out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}
__device__ __forceinline__ uint16_t ptx_f2bf16_u16(float x) {
    uint16_t out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}
__device__ __forceinline__ uint32_t pack_u16x2(uint16_t lo, uint16_t hi) {
    return uint32_t(lo) | (uint32_t(hi) << 16);
}
__device__ __forceinline__ void ptx_mma_f16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
__device__ __forceinline__ void ptx_mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
__device__ __forceinline__ float ptx_silu(float x) {
    return x * ptx_rcp(1.0f + ptx_ex2(-x * kLog2E));
}
__device__ __forceinline__ __half2 ptx_hadd2(__half2 a, __half2 b) {
    uint32_t r;
    asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(*reinterpret_cast<const uint32_t*>(&a)), "r"(*reinterpret_cast<const uint32_t*>(&b)));
    return *reinterpret_cast<const __half2*>(&r);
}
__device__ __forceinline__ __half2 ptx_hfma2(__half2 a, __half2 b, __half2 c) {
    uint32_t r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(*reinterpret_cast<const uint32_t*>(&a)), "r"(*reinterpret_cast<const uint32_t*>(&b)), "r"(*reinterpret_cast<const uint32_t*>(&c)));
    return *reinterpret_cast<const __half2*>(&r);
}
__device__ __forceinline__ float d_sig(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float d_sp(float x)  { return (x > 20.0f) ? x : log1pf(expf(x)); }

__device__ __forceinline__ void d_cross3(const float a[3], const float b[3], float c[3]) {
    c[0] = a[1]*b[2] - a[2]*b[1];
    c[1] = a[2]*b[0] - a[0]*b[2];
    c[2] = a[0]*b[1] - a[1]*b[0];
}
// Exact Cayley SO(3) Rotation: R(v) s = s + 2/(1+|v|^2) * (v x s + v x (v x s))
__device__ __forceinline__ void d_rot3_fwd(const float v[3], const float s[3], float y[3]) {
    const float d = 1.0f / (1.0f + v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    float a[3], b[3];
    d_cross3(v, s, a);
    d_cross3(v, a, b);
    const float td = 2.0f * d;
    y[0] = s[0] + td * (a[0] + b[0]);
    y[1] = s[1] + td * (a[1] + b[1]);
    y[2] = s[2] + td * (a[2] + b[2]);
}
__device__ __forceinline__ void d_rot3_bwd_add(const float v[3], const float s[3], const float gy[3],
                                               float gv_add[3], float gs_add[3]) {
    const float d = 1.0f / (1.0f + v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    float a[3], b[3];
    d_cross3(v, s, a);
    d_cross3(v, a, b);
    const float c[3] = {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
    const float gd = 2.0f * (gy[0]*c[0] + gy[1]*c[1] + gy[2]*c[2]);
    const float td = 2.0f * d;
    const float gc[3] = {td * gy[0], td * gy[1], td * gy[2]};
    const float dvd = -2.0f * d * d * gd;
    float axgc[3], gcxv[3], sxga[3], gaxv[3];
    d_cross3(a, gc, axgc);
    d_cross3(gc, v, gcxv);
    const float ga[3] = {gc[0] + gcxv[0], gc[1] + gcxv[1], gc[2] + gcxv[2]};
    d_cross3(s, ga, sxga);
    d_cross3(ga, v, gaxv);
    gv_add[0] += dvd * v[0] + axgc[0] + sxga[0];
    gv_add[1] += dvd * v[1] + axgc[1] + sxga[1];
    gv_add[2] += dvd * v[2] + axgc[2] + sxga[2];
    gs_add[0] += gy[0] + gaxv[0];
    gs_add[1] += gy[1] + gaxv[1];
    gs_add[2] += gy[2] + gaxv[2];
}

// Native 3-Float S^2 LLG Step: Exact Cayley SO(3) Precession + Exact Pade Lorentz Boost
// Preserves |s_out| == |s_in| == 1 algebraically with ZERO sqrt on state!
__device__ __forceinline__ void d_s2_llg_fwd(const float s_in[3], const float B[3], float c_om, float gam, float s_out[3]) {
    constexpr float kInvU2 = 1.0f / (kUMaxS2 * kUMaxS2);
    const float b2 = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
    const float t = rsqrtf(1.0f + c_om * c_om * b2 * kInvU2);
    const float alpha = c_om * t;
    const float r[3] = {alpha * B[0], alpha * B[1], alpha * B[2]};
    float sr[3];
    d_rot3_fwd(r, s_in, sr);

    const float beta = rsqrtf(1.0f + b2);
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

__device__ __forceinline__ void d_s2_llg_bwd(const float s_in[3], const float B[3], float c_om, float gam,
                                             const float gy[3], float gs_in[3], float gB_add[3],
                                             float& g_com_add, float& g_gam_add) {
    constexpr float kInvU2 = 1.0f / (kUMaxS2 * kUMaxS2);
    const float b2 = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
    const float t = rsqrtf(1.0f + c_om * c_om * b2 * kInvU2);
    const float alpha = c_om * t;
    const float r[3] = {alpha * B[0], alpha * B[1], alpha * B[2]};
    float sr[3];
    d_rot3_fwd(r, s_in, sr);

    const float beta = rsqrtf(1.0f + b2);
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
    d_rot3_bwd_add(r, s_in, gsr, gr, gs_in);
    const float g_alpha = gr[0]*B[0] + gr[1]*B[1] + gr[2]*B[2];
    g_com_add += g_alpha * (t * t * t);
    const float cb_r = g_alpha * alpha * alpha * alpha * kInvU2;
    gB_add[0] += alpha * gr[0] - cb_r * B[0];
    gB_add[1] += alpha * gr[1] - cb_r * B[1];
    gB_add[2] += alpha * gr[2] - cb_r * B[2];
}

// Device & Host SWAR helpers (Layer-0 exact L2_CF + frontier/potmob + Omega private-moves/wedge/cor-chain)
__device__ __host__ __forceinline__ uint64_t sh_neighbors8(uint64_t x) {
    constexpr uint64_t kNA = 0xFEFEFEFEFEFEFEFEULL, kNH = 0x7F7F7F7F7F7F7F7FULL;
    const uint64_t lr = ((x & kNH) << 1) | ((x & kNA) >> 1);
    const uint64_t xlr = x | lr;
    return lr | (xlr << 8) | (xlr >> 8);
}
__device__ __host__ __forceinline__ uint64_t sh_edge_wedge(uint64_t leg, uint64_t other) {
    constexpr uint64_t kHE = 0x7E0000000000007EULL;
    constexpr uint64_t kVE = 0x0081818181818100ULL;
    return leg & ((((other << 1) & (other >> 1)) & kHE) | (((other << 8) & (other >> 8)) & kVE));
}
__device__ __host__ __forceinline__ int sh_cor_edge_chain(uint64_t bb) {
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
    for (int d = 0; d < 8; ++d) {
        uint64_t mo = opp & dm[d], f = mo & d_sh_bb(my, d);
        for (int s = 0; s < 5; ++s) f |= mo & d_sh_bb(f, d);
        lg |= em & d_sh_bb(f, d);
    }
    return lg;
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

// Exact 0-Param Pairwise-Disjoint Matter-Screened Dynamical Gauge Links (strictly d >= 2, exact D4 & i<->j symmetric!)
//   m_opp: bit j = 1 iff d >= 2 on 8-way ray and strictly-between squares are 100% opp_bb (0 empties, 0 my)
//   m_my : bit j = 1 iff d >= 2 on 8-way ray and strictly-between squares are 100% my_bb  (0 empties, 0 opp)
//   m_bi : bit j = 1 iff d >= 3 on 8-way ray and strictly-between squares are solid mixed my+opp (0 empties)
__host__ __device__ static inline void sh_compute_gauge_links(
    uint64_t my_bb, uint64_t opp_bb, int sq,
    uint64_t& m_opp, uint64_t& m_my, uint64_t& m_bi) {
    static constexpr int8_t kDR[8] = {-1, -1, -1,  0, 0,  1, 1, 1};
    static constexpr int8_t kDC[8] = {-1,  0,  1, -1, 1, -1, 0, 1};
    const int r0 = sq >> 3, c0 = sq & 7;
    uint64_t lo = 0ULL, lm = 0ULL, lb = 0ULL;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        const int dr = kDR[d], dc = kDC[d];
        int r = r0 + dr, c = c0 + dc;
        if ((r | c) & ~7) continue;
        const uint64_t b1 = 1ULL << ((r << 3) | c);
        bool sm = (my_bb  & b1) != 0ULL;
        bool so = (opp_bb & b1) != 0ULL;
        if (!(sm | so)) continue;  // k=1 is empty -> ray screened immediately (zero vacuum leakage!)
        for (;;) {
            r += dr; c += dc;
            if ((r | c) & ~7) break;
            const uint64_t bj = 1ULL << ((r << 3) | c);
            if (sm && so) lb |= bj;
            else if (so)  lo |= bj;
            else          lm |= bj;
            const bool jm = (my_bb  & bj) != 0ULL;
            const bool jo = (opp_bb & bj) != 0ULL;
            if (!(jm | jo)) break;  // square j is empty -> cannot bridge past j
            sm |= jm; so |= jo;
        }
    }
    m_opp = lo; m_my = lm; m_bi = lb;
}

// Fast Bit-Exact 64-bit SWAR Layer 0 (20 exact features + 14-dim Phase/Parity FiLM + 3 Gauge Links, 0 learned params!)
__global__ void k_layer0_v4_swar(const uint8_t* boards, uint8_t* ded_tile, float* ded_feat, float* phase_phi,
                                 uint64_t* gauge_links, int B, uint32_t* gcode_out = nullptr,
                                 uint64_t* leg_my_out = nullptr, uint64_t* leg_opp_out = nullptr) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int i = threadIdx.x;
    const uint8_t raw = boards[b * 64 + i];

    __shared__ uint32_t s_my[2], s_opp[2];
    __shared__ uint64_t s_leg_m, s_leg_o, s_st_m, s_st_o, s_wdg_m, s_wdg_o;
    __shared__ uint8_t  s_csz[64];
    __shared__ int      s_cur_st, s_cur_fr_m, s_cur_pm_diff;

    const unsigned m_my  = __ballot_sync(0xffffffffu, raw == 1u);
    const unsigned m_opp = __ballot_sync(0xffffffffu, raw == 2u);
    if ((i & 31) == 0) { s_my[i >> 5] = m_my; s_opp[i >> 5] = m_opp; }
    s_csz[i] = 0;
    __syncthreads();

    const uint64_t my_bb  = uint64_t(s_my[0])  | (uint64_t(s_my[1])  << 32);
    const uint64_t opp_bb = uint64_t(s_opp[0]) | (uint64_t(s_opp[1]) << 32);
    const uint64_t em_bb  = ~(my_bb | opp_bb);

    if (i == 0) {
        s_leg_m = d_legal_bb(my_bb, opp_bb);
        if (leg_my_out) leg_my_out[b] = s_leg_m;
        const int emp = __popcll(em_bb);
        const float u = fminf(1.0f, fmaxf(0.0f, float(emp) / 60.0f));
        float* ph = phase_phi + b * kPhaseDim;
        ph[0] = 1.0f;
        ph[1] = u;
        ph[2] = u * u;
        ph[3] = (emp & 1) ? 1.0f : -1.0f;  // Exact Nyquist global parity!
    } else if (i == 1) {
        s_leg_o = d_legal_bb(opp_bb, my_bb);
        if (leg_opp_out) leg_opp_out[b] = s_leg_o;
    } else if (i == 2) {
        uint64_t stm = d_stab2d_bb(my_bb);
        s_st_m = stm;
        s_cur_st = __popcll(stm);
    } else if (i == 3) {
        s_st_o = d_stab2d_bb(opp_bb);
    } else if (i == 5) {
        s_cur_fr_m    = __popcll(my_bb & sh_neighbors8(em_bb));
        s_cur_pm_diff = __popcll(em_bb & sh_neighbors8(opp_bb)) - __popcll(em_bb & sh_neighbors8(my_bb));
    } else if (i == 6) {
        const int ch_diff = sh_cor_edge_chain(my_bb) - sh_cor_edge_chain(opp_bb);
        phase_phi[b * kPhaseDim + 6] = fmaxf(-1.0f, fminf(1.0f, float(ch_diff) * (1.0f / 16.0f)));
    }
    __syncthreads();
    if (i == 0) {
        const int priv_diff = __popcll(s_leg_m & ~s_leg_o) - __popcll(s_leg_o & ~s_leg_m);
        float* ph = phase_phi + b * kPhaseDim;
        ph[5]  = fmaxf(-1.0f, fminf(1.0f, float(priv_diff) * (1.0f / 12.0f)));
        ph[11] = ((s_leg_m & 0x8100000000000081ULL) != 0ULL) ? 1.0f : 0.0f;
        ph[12] = ((s_leg_o & 0x8100000000000081ULL) != 0ULL) ? 1.0f : 0.0f;
        s_wdg_m = sh_edge_wedge(s_leg_m, opp_bb);
        s_wdg_o = sh_edge_wedge(s_leg_o, my_bb);
    } else if (i == 4) {
        // Exact 0-param Empty-Region Access Ownership (my_only / opp_only / shared odd & even parity!)
        constexpr uint64_t kNA = 0xFEFEFEFEFEFEFEFEULL, kNH = 0x7F7F7F7F7F7F7F7FULL;
        int odd_regs = 0, even_regs = 0, my_only = 0, opp_only = 0, shared_r = 0, my_odd = 0, opp_odd = 0;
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
            const bool hm = (comp & s_leg_m) != 0ULL;
            const bool ho = (comp & s_leg_o) != 0ULL;
            if (is_odd) ++odd_regs; else ++even_regs;
            if (hm && !ho) { ++my_only; if (is_odd) ++my_odd; }
            else if (ho && !hm) { ++opp_only; if (is_odd) ++opp_odd; }
            else if (hm && ho) { ++shared_r; }
            rem ^= comp;
            uint64_t c = comp;
            while (c) {
                const int sq = __ffsll(c) - 1; c &= c - 1;
                s_csz[sq] = sz;
            }
        }
        float* ph = phase_phi + b * kPhaseDim;
        ph[4]  = fminf(float(odd_regs),  8.0f) * 0.125f;
        ph[7]  = fminf(float(even_regs), 8.0f) * 0.125f;
        ph[8]  = fmaxf(-1.0f, fminf(1.0f, float(my_only - opp_only) * (1.0f / 6.0f)));
        ph[9]  = fminf(float(shared_r),  6.0f) * (1.0f / 6.0f);
        ph[10] = fmaxf(-1.0f, fminf(1.0f, float(my_odd - opp_odd) * 0.25f));
    }
    __syncthreads();

    const uint64_t bit = 1ULL << i;
    const int leg_my  = (s_leg_m & bit) ? 1 : 0;
    const int leg_opp = (s_leg_o & bit) ? 1 : 0;
    int rays_my = 0, flips_my = 0, rays_opp = 0, flips_opp = 0;
    float cf0 = 0.0f, cf1 = 0.0f, cf2 = 0.0f, cf3 = 0.0f, cf4 = 0.0f, cf5 = 0.0f, cf6 = 0.0f;

    if (leg_my) {
        const uint64_t fl = d_flips_and_rays(my_bb, opp_bb, i, rays_my);
        flips_my = __popcll(fl);
        const uint64_t n_my  = my_bb | bit | fl;
        const uint64_t n_opp = opp_bb & ~fl;
        const uint64_t n_emp = ~(n_my | n_opp);
        const uint64_t oleg  = d_legal_bb(n_opp, n_my);
        const int om = __popcll(oleg);
        cf0 = fminf(float(om), 16.0f) * (1.0f / 16.0f);
        cf1 = (om == 0) ? 1.0f : 0.0f;
        cf2 = ((oleg & 0x8100000000000081ULL) != 0ULL) ? 1.0f : 0.0f;
        int max_ofl = 0;
        uint64_t m = oleg;
        while (m) {
            const int osq = __ffsll(m) - 1; m &= m - 1;
            int dummy;
            const int ofl = __popcll(d_flips_and_rays(n_opp, n_my, osq, dummy));
            if (ofl > max_ofl) max_ofl = ofl;
        }
        cf3 = fminf(float(max_ofl), 18.0f) * (1.0f / 18.0f);
        const int new_st = __popcll(d_stab2d_bb(n_my));
        cf4 = fminf(float(max(0, new_st - s_cur_st)), 8.0f) * 0.125f;
        const int n_fr_m    = __popcll(n_my & sh_neighbors8(n_emp));
        const int n_pm_diff = __popcll(n_emp & sh_neighbors8(n_opp)) - __popcll(n_emp & sh_neighbors8(n_my));
        cf5 = fmaxf(-1.0f, fminf(1.0f, float(n_fr_m - s_cur_fr_m) * 0.125f));
        cf6 = fmaxf(-1.0f, fminf(1.0f, float(n_pm_diff - s_cur_pm_diff) * (1.0f / 12.0f)));
    }
    if (leg_opp) {
        const uint64_t fl = d_flips_and_rays(opp_bb, my_bb, i, rays_opp);
        flips_opp = __popcll(fl);
    }

    const int bi = b * 64 + i;
    ded_tile[bi] = raw;
    float* df = ded_feat + size_t(bi) * kHopfFeats;
    df[0]  = float(leg_my);
    df[1]  = float(leg_opp);
    df[2]  = fminf(float(flips_my),  18.0f) * (1.0f / 18.0f);
    df[3]  = fminf(float(flips_opp), 18.0f) * (1.0f / 18.0f);
    df[4]  = fminf(float(rays_my),   4.0f)  * 0.25f;
    df[5]  = fminf(float(rays_opp),  4.0f)  * 0.25f;
    df[6]  = (raw == 1u) ? float((s_st_m & bit) != 0ULL) : ((raw == 2u) ? float((s_st_o & bit) != 0ULL) : 0.0f);
    df[7]  = (raw == 0u && (s_csz[i] & 1u)) ? 1.0f : 0.0f;
    df[8]  = (raw == 0u) ? (log1pf(float(s_csz[i])) * (1.0f / 4.2f)) : 0.0f;
    df[9]  = cf0; df[10] = cf1; df[11] = cf2; df[12] = cf3; df[13] = cf4;
    df[14] = cf5; df[15] = cf6;
    df[16] = float(leg_my && !leg_opp) - float(leg_opp && !leg_my);
    df[17] = float((s_wdg_m & bit) != 0ULL) - float((s_wdg_o & bit) != 0ULL);

    uint64_t lo = 0ULL, lm = 0ULL, lb = 0ULL;
    sh_compute_gauge_links(my_bb, opp_bb, i, lo, lm, lb);
    uint64_t* gl = gauge_links + size_t(bi) * kGaugeLinks;
    gl[0] = lo; gl[1] = lm; gl[2] = lb;
    if (gcode_out) {
        uint32_t* gc_dst = gcode_out + size_t(bi) * 4;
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
            gc_dst[ln] = gc;
        }
    }
}

// =============================================================================
// Native S^2 Embedding + Folded M_qk Orbit-Gated LLG Kernels (H <= 32, D <= 96)
// =============================================================================
__global__ void k_v4_embed_fwd(const uint8_t* ded_tile, const float* ded_feat,
                               const float* tile_e, const float* hopf_w, const float* orb_e,
                               float* S0, int B, int H) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * 64 * H) return;
    const int h = idx % H, bi = idx / H, sq = bi & 63;
    const int t = ded_tile[bi], o = d_sq_orbit[sq];
    const float* df = ded_feat + size_t(bi) * kHopfFeats;
    const int D = 3 * H;
    float e[3], n2 = 0.0f;
    for (int q = 0; q < 3; ++q) {
        const int d = h * 3 + q;
        float v = tile_e[t * D + d] + orb_e[o * D + d];
        for (int f = 0; f < kHopfFeats; ++f) v += hopf_w[f * D + d] * df[f];
        e[q] = v; n2 += v * v;
    }
    const float inv = rsqrtf(n2 + 1e-8f);
    S0[bi * D + h * 3 + 0] = e[0] * inv;
    S0[bi * D + h * 3 + 1] = e[1] * inv;
    S0[bi * D + h * 3 + 2] = e[2] * inv;
}

__global__ void k_v4_embed_bwd(const uint8_t* ded_tile, const float* ded_feat,
                               const float* tile_e, const float* hopf_w, const float* orb_e,
                               const float* S0, const float* g_S_trunk, const float* g_S0,
                               float* g_tile, float* g_hopf, float* g_orb, int B, int H) {
    __shared__ float s_gt[kDedTiles][kMaxD];
    __shared__ float s_gh[kHopfFeats][kMaxD];
    __shared__ float s_go[kOrbits][kMaxD];
    const int D = 3 * H;
    for (int i = threadIdx.x; i < kDedTiles  * D; i += blockDim.x) s_gt[i / D][i % D] = 0.0f;
    for (int i = threadIdx.x; i < kHopfFeats * D; i += blockDim.x) s_gh[i / D][i % D] = 0.0f;
    for (int i = threadIdx.x; i < kOrbits    * D; i += blockDim.x) s_go[i / D][i % D] = 0.0f;
    __syncthreads();

    const int total = B * 64 * H;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
        const int h = idx % H, bi = idx / H, sq = bi & 63;
        const int t = ded_tile[bi], o = d_sq_orbit[sq];
        const float* df = ded_feat + size_t(bi) * kHopfFeats;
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
        const float inv = rsqrtf(n2 + 1e-8f);
        const float dot = s[0]*gs[0] + s[1]*gs[1] + s[2]*gs[2];
        for (int q = 0; q < 3; ++q) {
            const float ge = (gs[q] - dot * s[q]) * inv;
            const int d = h * 3 + q;
            atomicAdd(&s_gt[t][d], ge);
            atomicAdd(&s_go[o][d], ge);
            for (int f = 0; f < kHopfFeats; ++f) {
                const float fv = df[f];
                if (fv != 0.0f) atomicAdd(&s_gh[f][d], ge * fv);
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < kDedTiles * D; i += blockDim.x) {
        const float v = s_gt[i / D][i % D]; if (v != 0.0f) atomicAdd(&g_tile[i], v);
    }
    for (int i = threadIdx.x; i < kHopfFeats * D; i += blockDim.x) {
        const float v = s_gh[i / D][i % D]; if (v != 0.0f) atomicAdd(&g_hopf[i], v);
    }
    for (int i = threadIdx.x; i < kOrbits * D; i += blockDim.x) {
        const float v = s_go[i / D][i % D]; if (v != 0.0f) atomicAdd(&g_orb[i], v);
    }
}

__global__ void k_reconstruct_eorb(const float* U_oq, const float* U_ok, float* E_orb, int H, int R_o) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H * 100) return;
    const int h = idx / 100, rem = idx % 100, oi = rem / 10, oj = rem % 10;
    float s = 0.0f;
    for (int r = 0; r < R_o; ++r) s += U_oq[(h * R_o + r) * 10 + oi] * U_ok[(h * R_o + r) * 10 + oj];
    E_orb[idx] = s;
}
__global__ void k_eorb_factor_bwd(const float* gE_orb, const float* U_oq, const float* U_ok,
                                  float* gU_oq, float* gU_ok, int H, int R_o) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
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

// Generic Small-Matrix Low-Rank Factor Reconstruction & Backward: W[M,N] = U[M,R] @ V[R,N]
__global__ void k_mat_factor_fwd(const float* U, const float* V, float* W, int M, int R, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    const int i = idx / N, j = idx % N;
    float s = 0.0f;
    for (int r = 0; r < R; ++r) s += U[i * R + r] * V[r * N + j];
    W[idx] = s;
}
__global__ void k_mat_factor_bwd_u(const float* gW, const float* V, float* gU, int M, int R, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * R) return;
    const int i = idx / R, r = idx % R;
    float s = 0.0f;
    for (int j = 0; j < N; ++j) s += gW[i * N + j] * V[r * N + j];
    gU[idx] += s;
}
__global__ void k_mat_factor_bwd_v(const float* gW, const float* U, float* gV, int M, int R, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= R * N) return;
    const int r = idx / N, j = idx % N;
    float s = 0.0f;
    for (int i = 0; i < M; ++i) s += U[i * R + r] * gW[i * N + j];
    gV[idx] += s;
}

// STACK-2 Uniaxial + Dzyaloshinskii-Moriya Exchange: M_qk = a*I + b*n*n^T + [w]_x (7p/head!)
__global__ void k_reconstruct_mqk7(const float* abw, const float* ang, float* M_out, int H) {
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H) return;
    const float a  = abw[h * 5 + 0], b  = abw[h * 5 + 1];
    const float wx = abw[h * 5 + 2], wy = abw[h * 5 + 3], wz = abw[h * 5 + 4];
    const float th = ang[h * 2 + 0], ph = ang[h * 2 + 1];
    const float st = sinf(th), ct = cosf(th), sp = sinf(ph), cp = cosf(ph);
    const float nx = st * cp, ny = st * sp, nz = ct;
    float* m = M_out + h * 9;
    m[0] = a + b * nx * nx; m[1] = b * nx * ny - wz; m[2] = b * nx * nz + wy;
    m[3] = b * ny * nx + wz; m[4] = a + b * ny * ny; m[5] = b * ny * nz - wx;
    m[6] = b * nz * nx - wy; m[7] = b * nz * ny + wx; m[8] = a + b * nz * nz;
}
__global__ void k_mqk7_bwd(const float* gM, const float* abw, const float* ang, float* g_abw, float* g_ang, int H) {
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H) return;
    const float b  = abw[h * 5 + 1];
    const float th = ang[h * 2 + 0], ph = ang[h * 2 + 1];
    const float st = sinf(th), ct = cosf(th), sp = sinf(ph), cp = cosf(ph);
    const float nx = st * cp, ny = st * sp, nz = ct;
    const float* gm = gM + h * 9;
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

// STACK-2 Policy FiLM Scale: rank-2 + drop parity phi[3] (10 active phase cols mapped into 11 with col 3 = 0!)
__global__ void k_pfg10_fwd(const float* U, const float* V10, float* W11, int M, int R) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * kPhaseDim) return;
    const int i = idx / kPhaseDim, p = idx % kPhaseDim;
    if (p == 3) { W11[idx] = 0.0f; return; }
    const int p10 = (p < 3) ? p : (p - 1);
    float s = 0.0f;
    for (int r = 0; r < R; ++r) s += U[i * R + r] * V10[r * kPolPhaseDim + p10];
    W11[idx] = s;
}
__global__ void k_pfg10_bwd_u(const float* gW11, const float* V10, float* gU, int M, int R) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * R) return;
    const int i = idx / R, r = idx % R;
    float s = 0.0f;
    for (int p10 = 0; p10 < kPolPhaseDim; ++p10) {
        const int p11 = (p10 < 3) ? p10 : (p10 + 1);
        s += gW11[i * kPhaseDim + p11] * V10[r * kPolPhaseDim + p10];
    }
    gU[idx] += s;
}
__global__ void k_pfg10_bwd_v(const float* gW11, const float* U, float* gV10, int M, int R) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= R * kPolPhaseDim) return;
    const int r = idx / kPolPhaseDim, p10 = idx % kPolPhaseDim;
    const int p11 = (p10 < 3) ? p10 : (p10 + 1);
    float s = 0.0f;
    for (int i = 0; i < M; ++i) s += U[i * R + r] * gW11[i * kPhaseDim + p11];
    gV10[idx] += s;
}

__global__ void k_expand_efull(const float* U_e, const float* ana64, const float* E_orb,
                               float* E_full, int H, int R_e, __half* E_full_h_log2 = nullptr) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H * 4096) return;
    const int h = idx >> 12, ij = idx & 4095, i = ij >> 6, j = ij & 63;
    float s = E_orb[h * 100 + d_sq_orbit[i] * 10 + d_sq_orbit[j]];
    const float* u = U_e + h * R_e;
    for (int r = 0; r < R_e; ++r) s += u[r] * ana64[r * 4096 + ij];
    E_full[idx] = s;
    if (E_full_h_log2) E_full_h_log2[idx] = __float2half(s * kLog2E);
}

// Collapse accumulated g_Efull[H, 64, 64] -> gU_e[H, R_e] ONCE per stage (ZERO atomics, exact FP32!)
__global__ void k_ue_bwd(const float* g_Efull, const float* ana64, float* gU_e, int H, int R_e) {
    const int hr = blockIdx.x;
    if (hr >= H * R_e) return;
    const int h = hr / R_e, r = hr % R_e, tid = threadIdx.x;
    const float* ge = g_Efull + h * 4096;
    const float* ba = ana64 + r * 4096;
    float acc = 0.0f;
    for (int p = tid; p < 4096; p += 256) acc += ge[p] * ba[p];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ float ws[8];
    if ((tid & 31) == 0) ws[tid >> 5] = acc;
    __syncthreads();
    if (tid < 8) {
        float v = ws[tid];
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFu, v, off);
        if (tid == 0) gU_e[hr] += v;
    }
}

// Collapse accumulated g_Efull[H, 64, 64] -> g_Eorb[H, 100] ONCE per stage (ZERO atomics!)
__global__ void k_reduce_georb(const float* g_Efull, float* g_Eorb, int H) {
    const int h = blockIdx.x, tid = threadIdx.x;
    if (h >= H) return;
    const float* ge = g_Efull + h * 4096;
    for (int k = tid; k < 100; k += 64) {
        float acc = 0.0f;
        const int p0 = d_orb_off[k], p1 = d_orb_off[k + 1];
        for (int p = p0; p < p1; ++p) acc += ge[d_orb_pairs[p]];
        g_Eorb[h * 100 + k] = acc;
    }
}

// Coalesced Row-Major [B, 64, D] <-> Head-Major float4 [B, H, 64] Layout Converters (<<<B, 128>>>)
// Eliminates 10.7x GDDR6X strided cache-line amplification in AttnFwd & AttnBwd with ZERO numerical change!
__global__ void k_rm_to_hm_f4(const float* src, float4* dst, int B, int H) {
    const int b = blockIdx.x, tid = threadIdx.x, D = 3 * H;
    __shared__ float s_buf[64 * kMaxD];
    const float* sb = src + size_t(b) * 64 * D;
    for (int idx = tid; idx < 64 * D; idx += 128) s_buf[idx] = sb[idx];
    __syncthreads();
    float4* db = dst + size_t(b) * H * 64;
    for (int idx = tid; idx < H * 64; idx += 128) {
        const int h = idx >> 6, sq = idx & 63;
        const float* p = s_buf + sq * D + h * 3;
        db[idx] = make_float4(p[0], p[1], p[2], 0.0f);
    }
}
__global__ void k_hm_to_rm_f4(const float4* src, float* dst, int B, int H) {
    const int b = blockIdx.x, tid = threadIdx.x, D = 3 * H;
    __shared__ float s_buf[64 * kMaxD];
    const float4* sb = src + size_t(b) * H * 64;
    for (int idx = tid; idx < H * 64; idx += 128) {
        const float4 u = sb[idx];
        const int h = idx >> 6, sq = idx & 63;
        float* p = s_buf + sq * D + h * 3;
        p[0] = u.x; p[1] = u.y; p[2] = u.z;
    }
    __syncthreads();
    float* db = dst + size_t(b) * 64 * D;
    for (int idx = tid; idx < 64 * D; idx += 128) db[idx] = s_buf[idx];
}

// 256-Thread Zero-Spill Coalesced Head-Major PTX Attention Forward (float4 [B, H, 64] + float4 E_full + packed gcode!)
__global__ __launch_bounds__(256, 3)
void k_v4_attn_fwd(const float4* S_in_hm, const float* M_qk, const float* V_scale, const float* r_V,
                   const float* E_full, const uint32_t* gcode, const float* w_gauge,
                   const float* beta_raw, const float* omega_raw, const float* gamma_raw,
                   float4* S_mid_hm, float4* B_attn_hm, int B, int H) {
    const int bh = blockIdx.x, b = bh / H, h = bh % H;
    const int tid = threadIdx.x, i = tid >> 2, lane = tid & 3, j0 = lane * 16;
    __shared__ float s_S[64][3], s_Q[64][3], s_mq[9], s_vm[9], s_wg[4];

    if (tid < 9) s_mq[tid] = M_qk[h * 9 + tid];
    if (tid < 4) s_wg[tid] = (tid == 0) ? 0.0f : w_gauge[h * kGaugeLinks + (tid - 1)];
    if (tid == 0) {
        const float vx = r_V[h * 3], vy = r_V[h * 3 + 1], vz = r_V[h * 3 + 2];
        const float vs = V_scale[h];
        const float td = 2.0f / (1.0f + vx*vx + vy*vy + vz*vz);
        s_vm[0] = vs * (1.0f - td*(vy*vy + vz*vz)); s_vm[1] = vs * td*(vx*vy - vz);             s_vm[2] = vs * td*(vx*vz + vy);
        s_vm[3] = vs * td*(vx*vy + vz);             s_vm[4] = vs * (1.0f - td*(vx*vx + vz*vz)); s_vm[5] = vs * td*(vy*vz - vx);
        s_vm[6] = vs * td*(vx*vz - vy);             s_vm[7] = vs * td*(vy*vz + vx);             s_vm[8] = vs * (1.0f - td*(vx*vx + vy*vy));
    }
    __syncthreads();

    if (tid < 64) {
        const float4 u = S_in_hm[size_t(bh) * 64 + tid];
        s_S[tid][0] = u.x; s_S[tid][1] = u.y; s_S[tid][2] = u.z;
        s_Q[tid][0] = s_mq[0]*u.x + s_mq[1]*u.y + s_mq[2]*u.z;
        s_Q[tid][1] = s_mq[3]*u.x + s_mq[4]*u.y + s_mq[5]*u.z;
        s_Q[tid][2] = s_mq[6]*u.x + s_mq[7]*u.y + s_mq[8]*u.z;
    }
    __syncthreads();

    const float beta = 0.1f + 9.9f * d_sig(beta_raw[h]);
    const float bq0 = beta * s_Q[i][0], bq1 = beta * s_Q[i][1], bq2 = beta * s_Q[i][2];
    const float4* ef4 = reinterpret_cast<const float4*>(E_full + (h * 64 + i) * 64 + j0);
    const uint32_t gc = gcode[(b * 64 + i) * 4 + lane];

    float z[16], mx = -1e30f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float4 ev = ef4[q];
        const float ea[4] = {ev.x, ev.y, ev.z, ev.w};
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int t = q * 4 + r, j = j0 + t;
            const float v = bq0*s_S[j][0] + bq1*s_S[j][1] + bq2*s_S[j][2] + ea[r] + s_wg[(gc >> (2 * t)) & 3u];
            z[t] = v;
            mx = fmaxf(mx, v);
        }
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));

    float sm = 0.0f, u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        const int j = j0 + t;
        const float e = ptx_ex2((z[t] - mx) * kLog2E);
        sm += e;
        u0 += e * s_S[j][0]; u1 += e * s_S[j][1]; u2 += e * s_S[j][2];
    }
    sm += __shfl_xor_sync(0xffffffffu, sm, 1); sm += __shfl_xor_sync(0xffffffffu, sm, 2);
    u0 += __shfl_xor_sync(0xffffffffu, u0, 1); u0 += __shfl_xor_sync(0xffffffffu, u0, 2);
    u1 += __shfl_xor_sync(0xffffffffu, u1, 1); u1 += __shfl_xor_sync(0xffffffffu, u1, 2);
    u2 += __shfl_xor_sync(0xffffffffu, u2, 1); u2 += __shfl_xor_sync(0xffffffffu, u2, 2);

    if (lane == 0) {
        const float inv_sm = ptx_rcp(sm);
        const float ux = u0 * inv_sm, uy = u1 * inv_sm, uz = u2 * inv_sm;
        const float Bi[3] = {
            s_vm[0]*ux + s_vm[1]*uy + s_vm[2]*uz,
            s_vm[3]*ux + s_vm[4]*uy + s_vm[5]*uz,
            s_vm[6]*ux + s_vm[7]*uy + s_vm[8]*uz
        };
        const size_t hm_off = size_t(bh) * 64 + i;
        if (B_attn_hm) B_attn_hm[hm_off] = make_float4(Bi[0], Bi[1], Bi[2], 0.0f);
        const float c_om  = 0.5f * d_sp(omega_raw[h]);
        const float gamma = 0.8f * d_sig(gamma_raw[h]);
        const float s_i[3] = {s_S[i][0], s_S[i][1], s_S[i][2]};
        float smid[3];
        d_s2_llg_fwd(s_i, Bi, c_om, gamma, smid);
        S_mid_hm[hm_off] = make_float4(smid[0], smid[1], smid[2], 0.0f);
    }
}

// 256-Thread Zero-Spill Coalesced Head-Major PTX Attention Backward (3 blocks/SM, ZERO spills, 100% coalesced float4!)
constexpr int kAttnBwdChunk = 32;
__global__ __launch_bounds__(256, 3)
void k_v4_attn_bwd(const float4* S_in_hm, const float4* B_attn_hm,
                   const float* M_qk, const float* V_scale, const float* r_V,
                   const float* E_full, const uint32_t* gcode, const float* w_gauge,
                   const float* beta_raw, const float* omega_raw, const float* gamma_raw,
                   const float4* g_S_mid_hm, float4* g_S_in_hm,
                   float* g_Mqk, float* g_Vscale, float* g_rV, float* g_Efull, float* g_w_gauge,
                   float* g_beta, float* g_omega, float* g_gamma, int B, int H) {
    const int nchunks = (B + kAttnBwdChunk - 1) / kAttnBwdChunk;
    const int cid = blockIdx.x / H, h = blockIdx.x % H;
    const int b0 = cid * kAttnBwdChunk;
    const int b1 = min(B, b0 + kAttnBwdChunk);
    if (b0 >= B || cid >= nchunks) return;

    const int tid = threadIdx.x, i = tid >> 2, lane = tid & 3, j0 = lane * 16;
    const int lane0_src = tid & ~3;
    __shared__ float s_T[64][65];
    __shared__ float s_S[64][3], s_Q[64][3], s_gU[64][3], s_gsllg[64][3], s_gB[64][3];
    __shared__ float s_acc64[64][16];  // 0..8:mqk, 9..11:rv, 12:vs, 13:beta, 14:om, 15:gam
    __shared__ float s_mq[9], s_rv[3], s_wg[4], s_wred[8][3];

    if (tid < 9) s_mq[tid] = M_qk[h * 9 + tid];
    if (tid < 3) s_rv[tid] = r_V[h * 3 + tid];
    if (tid < 4) s_wg[tid] = (tid == 0) ? 0.0f : w_gauge[h * kGaugeLinks + (tid - 1)];
    for (int idx = tid; idx < 64 * 16; idx += 256) s_acc64[idx >> 4][idx & 15] = 0.0f;
    __syncthreads();

    const float sig_b = d_sig(beta_raw[h]), beta = 0.1f + 9.9f * sig_b, db_dr = 9.9f * sig_b * (1.0f - sig_b);
    const float c_om  = 0.5f * d_sp(omega_raw[h]), dcom_dr = 0.5f * d_sig(omega_raw[h]);
    const float sig_g = d_sig(gamma_raw[h]), gamma = 0.8f * sig_g, dg_dr = 0.8f * sig_g * (1.0f - sig_g);
    const float vs    = V_scale[h];
    const float4* ef4 = reinterpret_cast<const float4*>(E_full + (h * 64 + i) * 64 + j0);

    float acc_ge[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) acc_ge[t] = 0.0f;
    float acc_wg0 = 0.0f, acc_wg1 = 0.0f, acc_wg2 = 0.0f;

    for (int b = b0; b < b1; ++b) {
        const size_t bh_base = size_t(b * H + h) * 64;
        if (tid < 64) {
            const size_t hm_off = bh_base + tid;
            const float4 su = S_in_hm[hm_off], bu = B_attn_hm[hm_off], gu = g_S_mid_hm[hm_off];
            const float s_i[3] = {su.x, su.y, su.z};
            const float Bi[3]  = {bu.x, bu.y, bu.z};
            const float gsm[3] = {gu.x, gu.y, gu.z};
            s_S[tid][0] = s_i[0]; s_S[tid][1] = s_i[1]; s_S[tid][2] = s_i[2];
            s_Q[tid][0] = s_mq[0]*s_i[0] + s_mq[1]*s_i[1] + s_mq[2]*s_i[2];
            s_Q[tid][1] = s_mq[3]*s_i[0] + s_mq[4]*s_i[1] + s_mq[5]*s_i[2];
            s_Q[tid][2] = s_mq[6]*s_i[0] + s_mq[7]*s_i[1] + s_mq[8]*s_i[2];
            float gs_llg[3], gB_i[3] = {0.0f, 0.0f, 0.0f}, g_com_i = 0.0f, g_gam_i = 0.0f;
            d_s2_llg_bwd(s_i, Bi, c_om, gamma, gsm, gs_llg, gB_i, g_com_i, g_gam_i);
            s_gsllg[tid][0] = gs_llg[0]; s_gsllg[tid][1] = gs_llg[1]; s_gsllg[tid][2] = gs_llg[2];
            s_gB[tid][0]    = gB_i[0];   s_gB[tid][1]    = gB_i[1];   s_gB[tid][2]    = gB_i[2];
            s_acc64[tid][14] += g_com_i * dcom_dr;
            s_acc64[tid][15] += g_gam_i * dg_dr;
        }
        __syncthreads();

        const uint32_t gc = gcode[(b * 64 + i) * 4 + lane];
        const float qi0 = s_Q[i][0], qi1 = s_Q[i][1], qi2 = s_Q[i][2];
        const float bq0 = beta * qi0, bq1 = beta * qi1, bq2 = beta * qi2;
        float z[16], mx = -1e30f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 ev = ef4[q];
            const float ea[4] = {ev.x, ev.y, ev.z, ev.w};
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int t = q * 4 + r, j = j0 + t;
                const float v = bq0*s_S[j][0] + bq1*s_S[j][1] + bq2*s_S[j][2] + ea[r] + s_wg[(gc >> (2 * t)) & 3u];
                z[t] = v;
                mx = fmaxf(mx, v);
            }
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));

        float sm = 0.0f, u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            const int j = j0 + t;
            const float e = ptx_ex2((z[t] - mx) * kLog2E);
            z[t] = e;
            sm += e;
            u0 += e * s_S[j][0]; u1 += e * s_S[j][1]; u2 += e * s_S[j][2];
        }
        sm += __shfl_xor_sync(0xffffffffu, sm, 1); sm += __shfl_xor_sync(0xffffffffu, sm, 2);
        u0 += __shfl_xor_sync(0xffffffffu, u0, 1); u0 += __shfl_xor_sync(0xffffffffu, u0, 2);
        u1 += __shfl_xor_sync(0xffffffffu, u1, 1); u1 += __shfl_xor_sync(0xffffffffu, u1, 2);
        u2 += __shfl_xor_sync(0xffffffffu, u2, 1); u2 += __shfl_xor_sync(0xffffffffu, u2, 2);

        const float inv_sm = ptx_rcp(sm);
        float gu0 = 0.0f, gu1 = 0.0f, gu2 = 0.0f, dot_ag = 0.0f;
        if (lane == 0) {
            const float ui[3] = {u0 * inv_sm, u1 * inv_sm, u2 * inv_sm};
            float yi[3];
            d_rot3_fwd(s_rv, ui, yi);
            const float gBi[3] = {s_gB[i][0], s_gB[i][1], s_gB[i][2]};
            s_acc64[i][12] += gBi[0]*yi[0] + gBi[1]*yi[1] + gBi[2]*yi[2];
            const float gy_i[3] = {vs * gBi[0], vs * gBi[1], vs * gBi[2]};
            float gu_i[3] = {0.0f, 0.0f, 0.0f}, arv[3] = {0.0f, 0.0f, 0.0f};
            d_rot3_bwd_add(s_rv, ui, gy_i, arv, gu_i);
            s_acc64[i][9]  += arv[0]; s_acc64[i][10] += arv[1]; s_acc64[i][11] += arv[2];
            gu0 = gu_i[0]; gu1 = gu_i[1]; gu2 = gu_i[2];
            s_gU[i][0] = gu0; s_gU[i][1] = gu1; s_gU[i][2] = gu2;
            dot_ag = ui[0]*gu0 + ui[1]*gu1 + ui[2]*gu2;
        }
        gu0    = __shfl_sync(0xffffffffu, gu0,    lane0_src);
        gu1    = __shfl_sync(0xffffffffu, gu1,    lane0_src);
        gu2    = __shfl_sync(0xffffffffu, gu2,    lane0_src);
        dot_ag = __shfl_sync(0xffffffffu, dot_ag, lane0_src);

        // Pass 1 on s_T: store A[i][j], compute gz[t] into registers, transpose-read gv!
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            const int j = j0 + t;
            const float a = z[t] * inv_sm;
            s_T[i][j] = a;
            z[t] = a * (gu0*s_S[j][0] + gu1*s_S[j][1] + gu2*s_S[j][2] - dot_ag);
        }
        __syncthreads();

        float gv0 = 0.0f, gv1 = 0.0f, gv2 = 0.0f;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            const int m = j0 + t;
            const float am = s_T[m][i];
            gv0 += am * s_gU[m][0]; gv1 += am * s_gU[m][1]; gv2 += am * s_gU[m][2];
        }
        gv0 += __shfl_xor_sync(0xffffffffu, gv0, 1); gv0 += __shfl_xor_sync(0xffffffffu, gv0, 2);
        gv1 += __shfl_xor_sync(0xffffffffu, gv1, 1); gv1 += __shfl_xor_sync(0xffffffffu, gv1, 2);
        gv2 += __shfl_xor_sync(0xffffffffu, gv2, 1); gv2 += __shfl_xor_sync(0xffffffffu, gv2, 2);
        __syncthreads();

        // Pass 2 on s_T: reuse s_T for gz[i][j], accumulate param grads, transpose-read gsk!
        float gq0 = 0.0f, gq1 = 0.0f, gq2 = 0.0f, gb_l = 0.0f;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            const int j = j0 + t;
            const float gz = z[t];
            s_T[i][j] = gz;
            acc_ge[t] += gz;
            const uint32_t c = (gc >> (2 * t)) & 3u;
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
        gq0  += __shfl_xor_sync(0xffffffffu, gq0,  1); gq0  += __shfl_xor_sync(0xffffffffu, gq0,  2);
        gq1  += __shfl_xor_sync(0xffffffffu, gq1,  1); gq1  += __shfl_xor_sync(0xffffffffu, gq1,  2);
        gq2  += __shfl_xor_sync(0xffffffffu, gq2,  1); gq2  += __shfl_xor_sync(0xffffffffu, gq2,  2);
        gb_l += __shfl_xor_sync(0xffffffffu, gb_l, 1); gb_l += __shfl_xor_sync(0xffffffffu, gb_l, 2);
        if (lane == 0) {
            s_acc64[i][13] += gb_l;
            const float si0 = s_S[i][0], si1 = s_S[i][1], si2 = s_S[i][2];
            s_acc64[i][0] += gq0 * si0; s_acc64[i][1] += gq0 * si1; s_acc64[i][2] += gq0 * si2;
            s_acc64[i][3] += gq1 * si0; s_acc64[i][4] += gq1 * si1; s_acc64[i][5] += gq1 * si2;
            s_acc64[i][6] += gq2 * si0; s_acc64[i][7] += gq2 * si1; s_acc64[i][8] += gq2 * si2;
        }
        __syncthreads();

        float gsk0 = 0.0f, gsk1 = 0.0f, gsk2 = 0.0f;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            const int m = j0 + t;
            const float ksc = s_T[m][i] * beta;
            gsk0 += ksc * s_Q[m][0]; gsk1 += ksc * s_Q[m][1]; gsk2 += ksc * s_Q[m][2];
        }
        gsk0 += __shfl_xor_sync(0xffffffffu, gsk0, 1); gsk0 += __shfl_xor_sync(0xffffffffu, gsk0, 2);
        gsk1 += __shfl_xor_sync(0xffffffffu, gsk1, 1); gsk1 += __shfl_xor_sync(0xffffffffu, gsk1, 2);
        gsk2 += __shfl_xor_sync(0xffffffffu, gsk2, 1); gsk2 += __shfl_xor_sync(0xffffffffu, gsk2, 2);
        if (lane == 0) {
            g_S_in_hm[bh_base + i] = make_float4(
                s_gsllg[i][0] + gsk0 + gv0 + s_mq[0]*gq0 + s_mq[3]*gq1 + s_mq[6]*gq2,
                s_gsllg[i][1] + gsk1 + gv1 + s_mq[1]*gq0 + s_mq[4]*gq1 + s_mq[7]*gq2,
                s_gsllg[i][2] + gsk2 + gv2 + s_mq[2]*gq0 + s_mq[5]*gq1 + s_mq[8]*gq2, 0.0f);
        }
        __syncthreads();
    }

    // Flush register-accumulated g_Efull ONCE per chunk of 16 boards!
    float* gef_i = g_Efull + (h * 64 + i) * 64 + j0;
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        if (acc_ge[t] != 0.0f) atomicAdd(&gef_i[t], acc_ge[t]);
    }

    auto wred = [](float val) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffffu, val, off);
        return val;
    };
    const int wid = tid >> 5, wlane = tid & 31;
    const float w0 = wred(acc_wg0), w1 = wred(acc_wg1), w2 = wred(acc_wg2);
    if (wlane == 0) { s_wred[wid][0] = w0; s_wred[wid][1] = w1; s_wred[wid][2] = w2; }
    __syncthreads();

    if (tid < 16) {
        float tot = 0.0f;
        for (int sq = 0; sq < 64; ++sq) tot += s_acc64[sq][tid];
        if (tot != 0.0f) {
            if (tid < 9)        atomicAdd(&g_Mqk[h*9 + tid],        tot);
            else if (tid < 12)  atomicAdd(&g_rV[h*3 + (tid - 9)],   tot);
            else if (tid == 12) atomicAdd(&g_Vscale[h],             tot);
            else if (tid == 13) atomicAdd(&g_beta[h],               tot);
            else if (tid == 14) atomicAdd(&g_omega[h],              tot);
            else                atomicAdd(&g_gamma[h],              tot);
        }
    } else if (tid < 19) {
        const int g = tid - 16;
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_wred[w][g];
        if (tot != 0.0f) atomicAdd(&g_w_gauge[h * kGaugeLinks + g], tot);
    }
}

// Mixed-Precision PTX FP16x2-SIMD Attention Forward (used when use_tf32=true; 2.5x faster on sm_89!)
__global__ __launch_bounds__(256, 4)
void k_v4_attn_fwd_mp(const float4* S_in_hm, const float* M_qk, const float* V_scale, const float* r_V,
                      const __half* E_full_h_log2, const uint32_t* gcode, const float* w_gauge,
                      const float* beta_raw, const float* omega_raw, const float* gamma_raw,
                      float4* S_mid_hm, float4* B_attn_hm, int B, int H) {
    const int bh = blockIdx.x, b = bh / H, h = bh % H;
    const int tid = threadIdx.x, i = tid >> 2, lane = tid & 3, p0 = lane * 8, j0 = lane * 16;
    __shared__ float   s_S[64][3], s_Q[64][3], s_mq[9], s_vm[9];
    __shared__ __half2 s_Sx[32], s_Sy[32], s_Sz[32], s_wg2[16];

    if (tid < 9) s_mq[tid] = M_qk[h * 9 + tid];
    if (tid < 16) {
        const float w[4] = {0.0f, kLog2E * w_gauge[h * 3 + 0], kLog2E * w_gauge[h * 3 + 1], kLog2E * w_gauge[h * 3 + 2]};
        s_wg2[tid] = __floats2half2_rn(w[tid & 3], w[(tid >> 2) & 3]);
    }
    if (tid == 0) {
        const float vx = r_V[h * 3], vy = r_V[h * 3 + 1], vz = r_V[h * 3 + 2];
        const float vs = V_scale[h];
        const float td = 2.0f / (1.0f + vx*vx + vy*vy + vz*vz);
        s_vm[0] = vs * (1.0f - td*(vy*vy + vz*vz)); s_vm[1] = vs * td*(vx*vy - vz);             s_vm[2] = vs * td*(vx*vz + vy);
        s_vm[3] = vs * td*(vx*vy + vz);             s_vm[4] = vs * (1.0f - td*(vx*vx + vz*vz)); s_vm[5] = vs * td*(vy*vz - vx);
        s_vm[6] = vs * td*(vx*vz - vy);             s_vm[7] = vs * td*(vy*vz + vx);             s_vm[8] = vs * (1.0f - td*(vx*vx + vy*vy));
    }
    __syncthreads();

    if (tid < 64) {
        const float4 u = S_in_hm[size_t(bh) * 64 + tid];
        s_S[tid][0] = u.x; s_S[tid][1] = u.y; s_S[tid][2] = u.z;
        s_Q[tid][0] = s_mq[0]*u.x + s_mq[1]*u.y + s_mq[2]*u.z;
        s_Q[tid][1] = s_mq[3]*u.x + s_mq[4]*u.y + s_mq[5]*u.z;
        s_Q[tid][2] = s_mq[6]*u.x + s_mq[7]*u.y + s_mq[8]*u.z;
    }
    __syncthreads();
    if (tid < 32) {
        s_Sx[tid] = __floats2half2_rn(s_S[2 * tid][0], s_S[2 * tid + 1][0]);
        s_Sy[tid] = __floats2half2_rn(s_S[2 * tid][1], s_S[2 * tid + 1][1]);
        s_Sz[tid] = __floats2half2_rn(s_S[2 * tid][2], s_S[2 * tid + 1][2]);
    }
    __syncthreads();

    const __half2* ef_h2 = reinterpret_cast<const __half2*>(E_full_h_log2 + (h * 64 + i) * 64 + j0);
    alignas(16) __half2 h2[8];
    *reinterpret_cast<float4*>(h2)     = *reinterpret_cast<const float4*>(ef_h2);
    *reinterpret_cast<float4*>(h2 + 4) = *reinterpret_cast<const float4*>(ef_h2 + 4);
    const uint32_t gc = gcode[(b * 64 + i) * 4 + lane];

    const float b_l2 = (0.1f + 9.9f * d_sig(beta_raw[h])) * kLog2E;
    const __half2 hq0 = __float2half2_rn(b_l2 * s_Q[i][0]);
    const __half2 hq1 = __float2half2_rn(b_l2 * s_Q[i][1]);
    const __half2 hq2 = __float2half2_rn(b_l2 * s_Q[i][2]);

    float z[16], mx = -1e30f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        __half2 z2 = ptx_hadd2(h2[p], s_wg2[(gc >> (p * 4)) & 15u]);
        z2 = ptx_hfma2(hq0, s_Sx[p0 + p], z2);
        z2 = ptx_hfma2(hq1, s_Sy[p0 + p], z2);
        z2 = ptx_hfma2(hq2, s_Sz[p0 + p], z2);
        const float2 zf = __half22float2(z2);
        z[p * 2] = zf.x; z[p * 2 + 1] = zf.y;
        mx = fmaxf(mx, fmaxf(zf.x, zf.y));
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));

    float sm = 0.0f;
    __half2 hu0 = __float2half2_rn(0.0f), hu1 = __float2half2_rn(0.0f), hu2 = __float2half2_rn(0.0f);
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const float e0 = ptx_ex2(z[p * 2] - mx), e1 = ptx_ex2(z[p * 2 + 1] - mx);
        sm += e0 + e1;
        const uint32_t epk = ptx_pack_f16x2(e0, e1);
        const __half2 e2 = *reinterpret_cast<const __half2*>(&epk);
        hu0 = ptx_hfma2(e2, s_Sx[p0 + p], hu0);
        hu1 = ptx_hfma2(e2, s_Sy[p0 + p], hu1);
        hu2 = ptx_hfma2(e2, s_Sz[p0 + p], hu2);
    }
    const float2 fu0 = __half22float2(hu0), fu1 = __half22float2(hu1), fu2 = __half22float2(hu2);
    float u0 = fu0.x + fu0.y, u1 = fu1.x + fu1.y, u2 = fu2.x + fu2.y;
    sm += __shfl_xor_sync(0xffffffffu, sm, 1); sm += __shfl_xor_sync(0xffffffffu, sm, 2);
    u0 += __shfl_xor_sync(0xffffffffu, u0, 1); u0 += __shfl_xor_sync(0xffffffffu, u0, 2);
    u1 += __shfl_xor_sync(0xffffffffu, u1, 1); u1 += __shfl_xor_sync(0xffffffffu, u1, 2);
    u2 += __shfl_xor_sync(0xffffffffu, u2, 1); u2 += __shfl_xor_sync(0xffffffffu, u2, 2);

    if (lane == 0) {
        const float inv_sm = ptx_rcp(sm);
        const float ux = u0 * inv_sm, uy = u1 * inv_sm, uz = u2 * inv_sm;
        const float Bi[3] = {
            s_vm[0]*ux + s_vm[1]*uy + s_vm[2]*uz,
            s_vm[3]*ux + s_vm[4]*uy + s_vm[5]*uz,
            s_vm[6]*ux + s_vm[7]*uy + s_vm[8]*uz
        };
        const size_t hm_off = size_t(bh) * 64 + i;
        if (B_attn_hm) B_attn_hm[hm_off] = make_float4(Bi[0], Bi[1], Bi[2], 0.0f);
        const float c_om  = 0.5f * d_sp(omega_raw[h]);
        const float gamma = 0.8f * d_sig(gamma_raw[h]);
        const float s_i[3] = {s_S[i][0], s_S[i][1], s_S[i][2]};
        float smid[3];
        d_s2_llg_fwd(s_i, Bi, c_om, gamma, smid);
        S_mid_hm[hm_off] = make_float4(smid[0], smid[1], smid[2], 0.0f);
    }
}

// FlashAttention-Style Zero-Spill BF16 Tensor-Core PTX Attention Backward:
//   - Bounded forward recompute (z, u) & Phase-2 normalized dot products (gu_hat.s, qi_hat.s) in FP16x2 SIMD
//   - Exact FP32 param grads (acc_ge, acc_wg, gb_l, g_Mqk, g_rV, g_Vscale, g_beta, g_omega, g_gamma)
//   - Zero-bank-conflict stride-70 BF16 s_Ah & s_gz + BF16 mma.sync for ALL THREE GEMMs (gv, gsk, gq)!
//   - 23.5 KB SMEM (4 blocks/SM capable!), 3 barriers/board, ZERO local-memory spills!
__global__ __launch_bounds__(256, 3)
void k_v4_attn_bwd_mp(const float4* __restrict__ S_in_hm, const float4* __restrict__ B_attn_hm,
                      const float* __restrict__ M_qk, const float* __restrict__ V_scale, const float* __restrict__ r_V,
                      const __half* __restrict__ E_full_h_log2, const uint32_t* __restrict__ gcode, const float* __restrict__ w_gauge,
                      const float* __restrict__ beta_raw, const float* __restrict__ omega_raw, const float* __restrict__ gamma_raw,
                      const float4* __restrict__ g_S_mid_hm, float4* __restrict__ g_S_in_hm,
                      float* __restrict__ g_Mqk, float* __restrict__ g_Vscale, float* __restrict__ g_rV,
                      float* __restrict__ g_Efull, float* __restrict__ g_w_gauge,
                      float* __restrict__ g_beta, float* __restrict__ g_omega, float* __restrict__ g_gamma,
                      int B, int H, int chunk = kAttnBwdChunk) {
    const int nchunks = (B + chunk - 1) / chunk;
    const int cid = blockIdx.x / H, h = blockIdx.x % H;
    const int b0 = cid * chunk;
    const int b1 = min(B, b0 + chunk);
    if (b0 >= B || cid >= nchunks) return;

    const int tid = threadIdx.x, i = tid >> 2, lane = tid & 3, p0 = lane * 8, j0 = lane * 16;
    const int wid = tid >> 5, wlane = tid & 31, gid = wlane >> 2, tg = wlane & 3;
    const int lane0_src = tid & ~3;

    alignas(16) __shared__ uint16_t s_Ah[64 * 70];       // 8,960 B (0-way conflicts BOTH row & col!)
    alignas(16) __shared__ uint16_t s_gz[64 * 70];       // 8,960 B
    alignas(16) __shared__ uint16_t s_Q_bf[3][64];       //   384 B
    alignas(16) __shared__ uint16_t s_gU_bf[3][64];      //   384 B
    alignas(16) __shared__ uint16_t s_S_bf[3][64];       //   384 B
    __shared__ float   s_S[64][3], s_Q[64][3], s_gsllg[64][3], s_gB[64][3], s_gq[64][3];
    __shared__ __half2 s_Sx[32], s_Sy[32], s_Sz[32], s_wg2[16];
    __shared__ float   s_acc8[8][16];                    //   512 B (ZERO SMEM atomics!)
    __shared__ float   s_mq[9], s_rv[3], s_wred[8][3];

    if (tid < 9) s_mq[tid] = M_qk[h * 9 + tid];
    if (tid < 3) s_rv[tid] = r_V[h * 3 + tid];
    if (tid < 16) {
        const float w[4] = {0.0f, kLog2E * w_gauge[h * 3 + 0], kLog2E * w_gauge[h * 3 + 1], kLog2E * w_gauge[h * 3 + 2]};
        s_wg2[tid] = __floats2half2_rn(w[tid & 3], w[(tid >> 2) & 3]);
    }
    if (tid < 128) s_acc8[tid >> 4][tid & 15] = 0.0f;
    __syncthreads();

    const float sig_b = d_sig(beta_raw[h]), beta = 0.1f + 9.9f * sig_b, db_dr = 9.9f * sig_b * (1.0f - sig_b);
    const float b_l2  = beta * kLog2E;
    const float c_om  = 0.5f * d_sp(omega_raw[h]), dcom_dr = 0.5f * d_sig(omega_raw[h]);
    const float sig_g = d_sig(gamma_raw[h]), gamma = 0.8f * sig_g, dg_dr = 0.8f * sig_g * (1.0f - sig_g);
    const float vs    = V_scale[h];
    const __half2* ef_h2 = reinterpret_cast<const __half2*>(E_full_h_log2 + (h * 64 + i) * 64 + j0);

    float acc_ge[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) acc_ge[t] = 0.0f;
    float acc_wg0 = 0.0f, acc_wg1 = 0.0f, acc_wg2 = 0.0f;

    auto wred8 = [](float v) {
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        return v;
    };

    for (int b = b0; b < b1; ++b) {
        const size_t bh_base = size_t(b * H + h) * 64;
        // Phase 0: Load S, B, g_S_mid + LLG bwd + warp-shuffle pack s_Sx/Sy/Sz, s_S_bf, s_Q_bf
        if (tid < 64) {
            const size_t hm_off = bh_base + tid;
            const float4 su = S_in_hm[hm_off], bu = B_attn_hm[hm_off], gu = g_S_mid_hm[hm_off];
            const float s_i[3] = {su.x, su.y, su.z};
            const float Bi[3]  = {bu.x, bu.y, bu.z};
            const float gsm[3] = {gu.x, gu.y, gu.z};
            s_S[tid][0] = s_i[0]; s_S[tid][1] = s_i[1]; s_S[tid][2] = s_i[2];
            s_S_bf[0][tid] = ptx_f2bf16_u16(s_i[0]);
            s_S_bf[1][tid] = ptx_f2bf16_u16(s_i[1]);
            s_S_bf[2][tid] = ptx_f2bf16_u16(s_i[2]);
            const float q0 = s_mq[0]*s_i[0] + s_mq[1]*s_i[1] + s_mq[2]*s_i[2];
            const float q1 = s_mq[3]*s_i[0] + s_mq[4]*s_i[1] + s_mq[5]*s_i[2];
            const float q2 = s_mq[6]*s_i[0] + s_mq[7]*s_i[1] + s_mq[8]*s_i[2];
            s_Q[tid][0] = q0; s_Q[tid][1] = q1; s_Q[tid][2] = q2;
            s_Q_bf[0][tid] = ptx_f2bf16_u16(q0);
            s_Q_bf[1][tid] = ptx_f2bf16_u16(q1);
            s_Q_bf[2][tid] = ptx_f2bf16_u16(q2);

            const float sx_hi = __shfl_down_sync(0xffffffffu, s_i[0], 1);
            const float sy_hi = __shfl_down_sync(0xffffffffu, s_i[1], 1);
            const float sz_hi = __shfl_down_sync(0xffffffffu, s_i[2], 1);
            if ((tid & 1) == 0) {
                s_Sx[tid >> 1] = __floats2half2_rn(s_i[0], sx_hi);
                s_Sy[tid >> 1] = __floats2half2_rn(s_i[1], sy_hi);
                s_Sz[tid >> 1] = __floats2half2_rn(s_i[2], sz_hi);
            }

            float gs_llg[3], gB_i[3] = {0.0f, 0.0f, 0.0f}, g_com_i = 0.0f, g_gam_i = 0.0f;
            d_s2_llg_bwd(s_i, Bi, c_om, gamma, gsm, gs_llg, gB_i, g_com_i, g_gam_i);
            s_gsllg[tid][0] = gs_llg[0]; s_gsllg[tid][1] = gs_llg[1]; s_gsllg[tid][2] = gs_llg[2];
            s_gB[tid][0]    = gB_i[0];   s_gB[tid][1]    = gB_i[1];   s_gB[tid][2]    = gB_i[2];

            float gom_w = g_com_i * dcom_dr, ggm_w = g_gam_i * dg_dr;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                gom_w += __shfl_xor_sync(0xffffffffu, gom_w, off);
                ggm_w += __shfl_xor_sync(0xffffffffu, ggm_w, off);
            }
            if (wlane == 0) { s_acc8[wid][14] += gom_w; s_acc8[wid][15] += ggm_w; }
        }
        __syncthreads();

        // Phase 1: FP16x2 SIMD Forward Recompute
        alignas(16) __half2 ef_r[8];
        *reinterpret_cast<float4*>(ef_r)     = __ldg(reinterpret_cast<const float4*>(ef_h2));
        *reinterpret_cast<float4*>(ef_r + 4) = __ldg(reinterpret_cast<const float4*>(ef_h2 + 4));
        const uint32_t gc = __ldg(&gcode[(b * 64 + i) * 4 + lane]);
        const float qi0 = s_Q[i][0], qi1 = s_Q[i][1], qi2 = s_Q[i][2];
        const __half2 hq0 = __float2half2_rn(b_l2 * qi0);
        const __half2 hq1 = __float2half2_rn(b_l2 * qi1);
        const __half2 hq2 = __float2half2_rn(b_l2 * qi2);

        float z[16], mx = -1e30f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            __half2 z2 = ptx_hadd2(ef_r[p], s_wg2[(gc >> (p * 4)) & 15u]);
            z2 = ptx_hfma2(hq0, s_Sx[p0 + p], z2);
            z2 = ptx_hfma2(hq1, s_Sy[p0 + p], z2);
            z2 = ptx_hfma2(hq2, s_Sz[p0 + p], z2);
            const float2 zf = __half22float2(z2);
            z[p * 2] = zf.x; z[p * 2 + 1] = zf.y;
            mx = fmaxf(mx, fmaxf(zf.x, zf.y));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));

        float sm = 0.0f;
        __half2 hu0 = __float2half2_rn(0.0f), hu1 = __float2half2_rn(0.0f), hu2 = __float2half2_rn(0.0f);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float e0 = ptx_ex2(z[p * 2] - mx), e1 = ptx_ex2(z[p * 2 + 1] - mx);
            z[p * 2] = e0; z[p * 2 + 1] = e1;
            sm += e0 + e1;
            const uint32_t epk = ptx_pack_f16x2(e0, e1);
            const __half2 e2 = *reinterpret_cast<const __half2*>(&epk);
            hu0 = ptx_hfma2(e2, s_Sx[p0 + p], hu0);
            hu1 = ptx_hfma2(e2, s_Sy[p0 + p], hu1);
            hu2 = ptx_hfma2(e2, s_Sz[p0 + p], hu2);
        }
        const float2 fu0 = __half22float2(hu0), fu1 = __half22float2(hu1), fu2 = __half22float2(hu2);
        float u0 = fu0.x + fu0.y, u1 = fu1.x + fu1.y, u2 = fu2.x + fu2.y;
        sm += __shfl_xor_sync(0xffffffffu, sm, 1); sm += __shfl_xor_sync(0xffffffffu, sm, 2);
        u0 += __shfl_xor_sync(0xffffffffu, u0, 1); u0 += __shfl_xor_sync(0xffffffffu, u0, 2);
        u1 += __shfl_xor_sync(0xffffffffu, u1, 1); u1 += __shfl_xor_sync(0xffffffffu, u1, 2);
        u2 += __shfl_xor_sync(0xffffffffu, u2, 1); u2 += __shfl_xor_sync(0xffffffffu, u2, 2);

        const float inv_sm = ptx_rcp(sm);
        float gu0 = 0.0f, gu1 = 0.0f, gu2 = 0.0f, dot_ag = 0.0f;
        float r_vs = 0.0f, r_rv0 = 0.0f, r_rv1 = 0.0f, r_rv2 = 0.0f;
        if (lane == 0) {
            const float ui[3] = {u0 * inv_sm, u1 * inv_sm, u2 * inv_sm};
            float yi[3];
            d_rot3_fwd(s_rv, ui, yi);
            const float gBi[3] = {s_gB[i][0], s_gB[i][1], s_gB[i][2]};
            r_vs = gBi[0]*yi[0] + gBi[1]*yi[1] + gBi[2]*yi[2];
            const float gy_i[3] = {vs * gBi[0], vs * gBi[1], vs * gBi[2]};
            float gu_i[3] = {0.0f, 0.0f, 0.0f}, arv[3] = {0.0f, 0.0f, 0.0f};
            d_rot3_bwd_add(s_rv, ui, gy_i, arv, gu_i);
            r_rv0 = arv[0]; r_rv1 = arv[1]; r_rv2 = arv[2];
            gu0 = gu_i[0]; gu1 = gu_i[1]; gu2 = gu_i[2];
            s_gU_bf[0][i] = ptx_f2bf16_u16(gu0);
            s_gU_bf[1][i] = ptx_f2bf16_u16(gu1);
            s_gU_bf[2][i] = ptx_f2bf16_u16(gu2);
            dot_ag = ui[0]*gu0 + ui[1]*gu1 + ui[2]*gu2;
        }
        r_vs  = wred8(r_vs);  r_rv0 = wred8(r_rv0);
        r_rv1 = wred8(r_rv1); r_rv2 = wred8(r_rv2);
        if (wlane == 0) {
            s_acc8[wid][9]  += r_rv0; s_acc8[wid][10] += r_rv1;
            s_acc8[wid][11] += r_rv2; s_acc8[wid][12] += r_vs;
        }
        gu0    = __shfl_sync(0xffffffffu, gu0,    lane0_src);
        gu1    = __shfl_sync(0xffffffffu, gu1,    lane0_src);
        gu2    = __shfl_sync(0xffffffffu, gu2,    lane0_src);
        dot_ag = __shfl_sync(0xffffffffu, dot_ag, lane0_src);

        // Phase 2: Normalized FP16x2 dot products (ZERO underflow!) + exact FP32 acc_ge/acc_wg/gb_l!
        const float norm_gu = sqrtf(gu0*gu0 + gu1*gu1 + gu2*gu2 + 1e-30f);
        const float inv_ngu = ptx_rcp(norm_gu);
        const __half2 hgu0 = __float2half2_rn(gu0 * inv_ngu);
        const __half2 hgu1 = __float2half2_rn(gu1 * inv_ngu);
        const __half2 hgu2 = __float2half2_rn(gu2 * inv_ngu);
        const __half2 hnd  = __float2half2_rn(-dot_ag * inv_ngu);
        const float scale_gz = inv_sm * norm_gu;

        const float norm_qi = sqrtf(qi0*qi0 + qi1*qi1 + qi2*qi2 + 1e-30f);
        const float inv_nqi = ptx_rcp(norm_qi);
        const __half2 hqi0 = __float2half2_rn(qi0 * inv_nqi);
        const __half2 hqi1 = __float2half2_rn(qi1 * inv_nqi);
        const __half2 hqi2 = __float2half2_rn(qi2 * inv_nqi);

        float gb_l = 0.0f;
        uint32_t* ah32 = reinterpret_cast<uint32_t*>(&s_Ah[i * 70 + j0]);
        uint32_t* gz32 = reinterpret_cast<uint32_t*>(&s_gz[i * 70 + j0]);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int t0 = p * 2, t1 = t0 + 1;
            const __half2 sx = s_Sx[p0 + p], sy = s_Sy[p0 + p], sz = s_Sz[p0 + p];
            __half2 dp2 = ptx_hfma2(hgu0, sx, hnd);
            dp2 = ptx_hfma2(hgu1, sy, dp2);
            dp2 = ptx_hfma2(hgu2, sz, dp2);
            const float2 dpf = __half22float2(dp2);

            __half2 qs2 = __hmul2(hqi0, sx);
            qs2 = ptx_hfma2(hqi1, sy, qs2);
            qs2 = ptx_hfma2(hqi2, sz, qs2);
            const float2 qsf = __half22float2(qs2);

            const float e0 = z[t0], e1 = z[t1];
            const float gz0 = (e0 * scale_gz) * dpf.x;
            const float gz1 = (e1 * scale_gz) * dpf.y;
            ah32[p] = ptx_pack_bf16x2(e0 * inv_sm, e1 * inv_sm);
            gz32[p] = ptx_pack_bf16x2(gz0, gz1);
            acc_ge[t0] += gz0;
            acc_ge[t1] += gz1;
            gb_l += gz0 * qsf.x + gz1 * qsf.y;

            const uint32_t g4 = (gc >> (p * 4)) & 15u;
            if (g4) {
                const uint32_t c0 = g4 & 3u, c1 = g4 >> 2;
                acc_wg0 += ((c0 == 1u) ? gz0 : 0.0f) + ((c1 == 1u) ? gz1 : 0.0f);
                acc_wg1 += ((c0 == 2u) ? gz0 : 0.0f) + ((c1 == 2u) ? gz1 : 0.0f);
                acc_wg2 += ((c0 == 3u) ? gz0 : 0.0f) + ((c1 == 3u) ? gz1 : 0.0f);
            }
        }
        gb_l += __shfl_xor_sync(0xffffffffu, gb_l, 1);
        gb_l += __shfl_xor_sync(0xffffffffu, gb_l, 2);
        float gb_w = (lane == 0) ? (gb_l * norm_qi * db_dr) : 0.0f;
        gb_w = wred8(gb_w);
        if (wlane == 0) s_acc8[wid][13] += gb_w;
        __syncthreads();

        // Phase 3: Parallel BF16 Tensor-Core GEMMs for ALL THREE: gv (A^T @ gU), gsk (gz^T @ Q), gq (gz @ S)!
        {
            const bool is_gsk = (wid >= 4);
            const int m0 = (wid & 3) * 16;
            const uint16_t* srcM = is_gsk ? s_gz : s_Ah;
            const uint16_t (*srcB)[64] = is_gsk ? s_Q_bf : s_gU_bf;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                const uint32_t a0 = pack_u16x2(srcM[(k0 + tg * 2 + 0) * 70 + (m0 + gid)],
                                               srcM[(k0 + tg * 2 + 1) * 70 + (m0 + gid)]);
                const uint32_t a1 = pack_u16x2(srcM[(k0 + tg * 2 + 0) * 70 + (m0 + gid + 8)],
                                               srcM[(k0 + tg * 2 + 1) * 70 + (m0 + gid + 8)]);
                const uint32_t a2 = pack_u16x2(srcM[(k0 + tg * 2 + 8) * 70 + (m0 + gid)],
                                               srcM[(k0 + tg * 2 + 9) * 70 + (m0 + gid)]);
                const uint32_t a3 = pack_u16x2(srcM[(k0 + tg * 2 + 8) * 70 + (m0 + gid + 8)],
                                               srcM[(k0 + tg * 2 + 9) * 70 + (m0 + gid + 8)]);
                const uint32_t b0 = (gid < 3) ? *reinterpret_cast<const uint32_t*>(&srcB[gid][k0 + tg * 2])     : 0u;
                const uint32_t b1 = (gid < 3) ? *reinterpret_cast<const uint32_t*>(&srcB[gid][k0 + tg * 2 + 8]) : 0u;
                ptx_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
            }
            if (is_gsk) {
                c0 *= beta; c1 *= beta; c2 *= beta; c3 *= beta;
                if (tg == 0) {
                    s_Q[m0 + gid][0] = c0; s_Q[m0 + gid][1] = c1;
                    s_Q[m0 + gid + 8][0] = c2; s_Q[m0 + gid + 8][1] = c3;
                } else if (tg == 1) {
                    s_Q[m0 + gid][2] = c0; s_Q[m0 + gid + 8][2] = c2;
                }
            } else {
                if (tg == 0) {
                    s_gB[m0 + gid][0] = c0; s_gB[m0 + gid][1] = c1;
                    s_gB[m0 + gid + 8][0] = c2; s_gB[m0 + gid + 8][1] = c3;
                } else if (tg == 1) {
                    s_gB[m0 + gid][2] = c0; s_gB[m0 + gid + 8][2] = c2;
                }
                // Warps 0..3 also compute gq = beta * (s_gz @ s_S) in 4 row-major BF16 MMAs!
                float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
                #pragma unroll
                for (int k0 = 0; k0 < 64; k0 += 16) {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_gz[(m0 + gid)     * 70 + k0 + tg * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_gz[(m0 + gid + 8) * 70 + k0 + tg * 2]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_gz[(m0 + gid)     * 70 + k0 + tg * 2 + 8]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_gz[(m0 + gid + 8) * 70 + k0 + tg * 2 + 8]);
                    const uint32_t b0 = (gid < 3) ? *reinterpret_cast<const uint32_t*>(&s_S_bf[gid][k0 + tg * 2])     : 0u;
                    const uint32_t b1 = (gid < 3) ? *reinterpret_cast<const uint32_t*>(&s_S_bf[gid][k0 + tg * 2 + 8]) : 0u;
                    ptx_mma_bf16_m16n8k16(q0, q1, q2, q3, a0, a1, a2, a3, b0, b1, q0, q1, q2, q3);
                }
                q0 *= beta; q1 *= beta; q2 *= beta; q3 *= beta;
                if (tg == 0) {
                    s_gq[m0 + gid][0] = q0; s_gq[m0 + gid][1] = q1;
                    s_gq[m0 + gid + 8][0] = q2; s_gq[m0 + gid + 8][1] = q3;
                } else if (tg == 1) {
                    s_gq[m0 + gid][2] = q0; s_gq[m0 + gid + 8][2] = q2;
                }
            }
        }
        __syncthreads();

        // Phase 4: Coalesced final combine + g_Mqk warp-reduction on tid < 64 (zero trailing barrier!)
        if (tid < 64) {
            const float g0 = s_gq[tid][0], g1 = s_gq[tid][1], g2 = s_gq[tid][2];
            const float si0 = s_S[tid][0], si1 = s_S[tid][1], si2 = s_S[tid][2];
            g_S_in_hm[bh_base + tid] = make_float4(
                s_gsllg[tid][0] + s_Q[tid][0] + s_gB[tid][0] + s_mq[0]*g0 + s_mq[3]*g1 + s_mq[6]*g2,
                s_gsllg[tid][1] + s_Q[tid][1] + s_gB[tid][1] + s_mq[1]*g0 + s_mq[4]*g1 + s_mq[7]*g2,
                s_gsllg[tid][2] + s_Q[tid][2] + s_gB[tid][2] + s_mq[2]*g0 + s_mq[5]*g1 + s_mq[8]*g2, 0.0f);
            float m00 = g0*si0, m01 = g0*si1, m02 = g0*si2;
            float m10 = g1*si0, m11 = g1*si1, m12 = g1*si2;
            float m20 = g2*si0, m21 = g2*si1, m22 = g2*si2;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                m00 += __shfl_xor_sync(0xffffffffu, m00, off); m01 += __shfl_xor_sync(0xffffffffu, m01, off); m02 += __shfl_xor_sync(0xffffffffu, m02, off);
                m10 += __shfl_xor_sync(0xffffffffu, m10, off); m11 += __shfl_xor_sync(0xffffffffu, m11, off); m12 += __shfl_xor_sync(0xffffffffu, m12, off);
                m20 += __shfl_xor_sync(0xffffffffu, m20, off); m21 += __shfl_xor_sync(0xffffffffu, m21, off); m22 += __shfl_xor_sync(0xffffffffu, m22, off);
            }
            if (wlane == 0) {
                s_acc8[wid][0] += m00; s_acc8[wid][1] += m01; s_acc8[wid][2] += m02;
                s_acc8[wid][3] += m10; s_acc8[wid][4] += m11; s_acc8[wid][5] += m12;
                s_acc8[wid][6] += m20; s_acc8[wid][7] += m21; s_acc8[wid][8] += m22;
            }
        }
    }

    float* gef_i = g_Efull + (h * 64 + i) * 64 + j0;
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        if (acc_ge[t] != 0.0f) atomicAdd(&gef_i[t], acc_ge[t]);
    }
    auto wred32 = [](float val) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffffu, val, off);
        return val;
    };
    const float w0 = wred32(acc_wg0), w1 = wred32(acc_wg1), w2 = wred32(acc_wg2);
    if (wlane == 0) { s_wred[wid][0] = w0; s_wred[wid][1] = w1; s_wred[wid][2] = w2; }
    __syncthreads();
    if (tid < 16) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_acc8[w][tid];
        if (tot != 0.0f) {
            if (tid < 9)        atomicAdd(&g_Mqk[h*9 + tid],        tot);
            else if (tid < 12)  atomicAdd(&g_rV[h*3 + (tid - 9)],   tot);
            else if (tid == 12) atomicAdd(&g_Vscale[h],             tot);
            else if (tid == 13) atomicAdd(&g_beta[h],               tot);
            else if (tid == 14) atomicAdd(&g_omega[h],              tot);
            else                atomicAdd(&g_gamma[h],              tot);
        }
    } else if (tid < 19) {
        const int g = tid - 16;
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wred[w][g];
        if (tot != 0.0f) atomicAdd(&g_w_gauge[h * kGaugeLinks + g], tot);
    }
}

// Fused 21.3-KB-SMEM Reaction MLP + S^2 Mix-LLG Forward Kernel (ZERO global intermediates, ZERO cuBLAS!)
// Launch <<<B, 64>>> (1 block per board, 1 thread per square). Requires R_ax<=16, d_hid<=56, D<=72.
__global__ void k_v4_react_llg_fwd(const float* S_mid, const float* S0,
                                   const float* P_in, const float* W_up, const float* b_up,
                                   const float* W_dn, const float* b_dn, const float* Q_out, const float* b_out,
                                   const float* om_mix_raw, const float* gam_mix_raw,
                                   float* S_out, int B, int H, int R_ax, int d_hid) {
    const int b = blockIdx.x, i = threadIdx.x;
    if (b >= B) return;
    const int D = 3 * H, D2 = 2 * D;

    __shared__ float s_pin[16 * 144];
    __shared__ float s_wup[56 * 16];
    __shared__ float s_bup[56];
    __shared__ float s_wdn[16 * 56];
    __shared__ float s_bdn[16];
    __shared__ float s_qout[72 * 16];
    __shared__ float s_bout[72];
    __shared__ float s_cm[kMaxH], s_gm[kMaxH];

    for (int idx = i; idx < R_ax * D2;    idx += 64) s_pin[idx]  = P_in[idx];
    for (int idx = i; idx < d_hid * R_ax; idx += 64) s_wup[idx]  = W_up[idx];
    for (int idx = i; idx < R_ax * d_hid; idx += 64) s_wdn[idx]  = W_dn[idx];
    for (int idx = i; idx < D * R_ax;     idx += 64) s_qout[idx] = Q_out[idx];
    if (i < d_hid) s_bup[i]  = b_up[i];
    if (i < R_ax)  s_bdn[i]  = b_dn[i];
    for (int idx = i; idx < D; idx += 64) s_bout[idx] = b_out[idx];
    if (i < H) { s_cm[i] = 0.5f * d_sp(om_mix_raw[i]); s_gm[i] = 0.8f * d_sig(gam_mix_raw[i]); }
    __syncthreads();

    const float* smi = S_mid + (size_t(b) * 64 + i) * D;
    const float* s0i = S0    + (size_t(b) * 64 + i) * D;
    float* soi       = S_out + (size_t(b) * 64 + i) * D;

    float ax[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) ax[r] = 0.0f;
    for (int d = 0; d < D; ++d) {
        const float sm_d = smi[d], s0_d = s0i[d];
        for (int r = 0; r < R_ax; ++r) {
            ax[r] += s_pin[r * D2 + d] * sm_d + s_pin[r * D2 + D + d] * s0_d;
        }
    }

    float dn[16];
    for (int r = 0; r < R_ax; ++r) dn[r] = ax[r] + s_bdn[r];
    for (int j = 0; j < d_hid; ++j) {
        const float* wu = s_wup + j * R_ax;
        float z = s_bup[j];
        for (int r = 0; r < R_ax; ++r) z += wu[r] * ax[r];
        const float hj = z * (1.0f / (1.0f + __expf(-z)));
        for (int r = 0; r < R_ax; ++r) dn[r] += s_wdn[r * d_hid + j] * hj;
    }

    for (int h = 0; h < H; ++h) {
        float bm[3];
        #pragma unroll
        for (int q = 0; q < 3; ++q) {
            const int d = h * 3 + q;
            const float* qo = s_qout + d * R_ax;
            float a = s_bout[d];
            for (int r = 0; r < R_ax; ++r) a += qo[r] * dn[r];
            bm[q] = a;
        }
        float so[3];
        d_s2_llg_fwd(smi + h * 3, bm, s_cm[h], s_gm[h], so);
        soi[h * 3 + 0] = so[0]; soi[h * 3 + 1] = so[1]; soi[h * 3 + 2] = so[2];
    }
}

__global__ void k_add_res_bias_fwd(float* y, const float* res, const float* bias, int M, int C) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * C) return;
    y[idx] += res[idx] + bias[idx % C];
}
__global__ void k_add_inplace(float* dst, const float* src, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
}

__global__ void k_v4_mix_llg_fwd(const float* S_mid, const float* B_mix,
                                 const float* om_mix_raw, const float* gam_mix_raw,
                                 float* S_out, int B, int H) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * 64 * H) return;
    const int h = idx % H, bi = idx / H, D = 3 * H;
    const float c_mix = 0.5f * d_sp(om_mix_raw[h]);
    const float g_mix = 0.8f * d_sig(gam_mix_raw[h]);
    const int off = bi * D + h * 3;
    float so[3];
    d_s2_llg_fwd(S_mid + off, B_mix + off, c_mix, g_mix, so);
    S_out[off + 0] = so[0]; S_out[off + 1] = so[1]; S_out[off + 2] = so[2];
}

__global__ void k_v4_mix_llg_bwd(const float* S_mid, const float* B_mix,
                                 const float* om_mix_raw, const float* gam_mix_raw,
                                 const float* g_S_out,
                                 float* g_S_mid, float* g_B_mix,
                                 float* g_om_mix, float* g_gam_mix, int B, int H) {
    __shared__ float s_om[kMaxH], s_gm[kMaxH];
    if (threadIdx.x < kMaxH) { s_om[threadIdx.x] = 0.0f; s_gm[threadIdx.x] = 0.0f; }
    __syncthreads();
    const int D = 3 * H, total = B * 64 * H;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
        const int h = idx % H, bi = idx / H;
        const float c_mix = 0.5f * d_sp(om_mix_raw[h]), dcm = 0.5f * d_sig(om_mix_raw[h]);
        const float sg = d_sig(gam_mix_raw[h]), g_mix = 0.8f * sg, dgm = 0.8f * sg * (1.0f - sg);
        const int off = bi * D + h * 3;
        float gsm[3], gbm[3] = {0.0f, 0.0f, 0.0f}, gcom = 0.0f, ggm = 0.0f;
        d_s2_llg_bwd(S_mid + off, B_mix + off, c_mix, g_mix, g_S_out + off, gsm, gbm, gcom, ggm);
        g_S_mid[off + 0] = gsm[0]; g_S_mid[off + 1] = gsm[1]; g_S_mid[off + 2] = gsm[2];
        g_B_mix[off + 0] = gbm[0]; g_B_mix[off + 1] = gbm[1]; g_B_mix[off + 2] = gbm[2];
        atomicAdd(&s_om[h], gcom * dcm);
        atomicAdd(&s_gm[h], ggm * dgm);
    }
    __syncthreads();
    if (threadIdx.x < H) {
        if (s_om[threadIdx.x] != 0.0f) atomicAdd(&g_om_mix[threadIdx.x],  s_om[threadIdx.x]);
        if (s_gm[threadIdx.x] != 0.0f) atomicAdd(&g_gam_mix[threadIdx.x], s_gm[threadIdx.x]);
    }
}

// =============================================================================
// Fused Head-Major Ada (sm_89) Tensor-Core Reaction MLP + Mix-LLG (H=24, R_ax=16, d_hid=56)
//   - Forward:  FP16 mma.sync (10-bit mantissa) + exact FP32 Mix-LLG
//   - Backward: FP16 fwd-recompute + BF16 mma.sync data/weight grads (full FP32 exponent range!)
//               <= 46.2 KB static SMEM -> 2 blocks/SM on RTX 4090, ZERO global intermediate R/W!
// =============================================================================
struct ReactTcWeights {
    alignas(16) uint16_t pin_f16[16 * 80];     // [16, 72] padded to [16, 80]
    alignas(16) uint16_t wup_f16[56 * 16];     // [56, 16]
    alignas(16) uint16_t wdn_f16[16 * 64];     // [16, 56] padded to [16, 64]
    alignas(16) uint16_t qout_f16[72 * 16];    // [72, 16]
    alignas(16) uint16_t qout_T_bf16[16 * 80]; // Q_out^T [16, 72] padded to [16, 80]
    alignas(16) uint16_t wdn_T_bf16[56 * 16];  // W_dn^T  [56, 16]
    alignas(16) uint16_t wup_T_bf16[16 * 64];  // W_up^T  [16, 56] padded to [16, 64]
    alignas(16) uint16_t pin_T_bf16[72 * 16];  // P_in_mid^T [72, 16]
};

__global__ void k_pack_react_weights(
    const float* pin0, const float* wup0, const float* wdn0, const float* qout0,
    const float* pin1, const float* wup1, const float* wdn1, const float* qout1,
    ReactTcWeights* rtc, int d_hid) {
    const int st = blockIdx.x, tid = threadIdx.x;
    const float* pin  = (st == 0) ? pin0  : pin1;
    const float* wup  = (st == 0) ? wup0  : wup1;
    const float* wdn  = (st == 0) ? wdn0  : wdn1;
    const float* qout = (st == 0) ? qout0 : qout1;
    ReactTcWeights* dst = rtc + st;

    for (int i = tid; i < 16 * 80; i += blockDim.x) {
        const int r = i / 80, c = i % 80;
        dst->pin_f16[i]     = (c < 72) ? ptx_f2f16_u16(pin[r * 144 + c]) : uint16_t(0);
        dst->qout_T_bf16[i] = (c < 72) ? ptx_f2bf16_u16(qout[c * 16 + r]) : uint16_t(0);
    }
    for (int i = tid; i < 56 * 16; i += blockDim.x) {
        const int j = i / 16, r = i % 16;
        dst->wup_f16[i]    = (j < d_hid) ? ptx_f2f16_u16(wup[j * 16 + r]) : uint16_t(0);
        dst->wdn_T_bf16[i] = (j < d_hid) ? ptx_f2bf16_u16(wdn[r * d_hid + j]) : uint16_t(0);
    }
    for (int i = tid; i < 16 * 64; i += blockDim.x) {
        const int r = i / 64, j = i % 64;
        dst->wdn_f16[i]    = (j < d_hid) ? ptx_f2f16_u16(wdn[r * d_hid + j]) : uint16_t(0);
        dst->wup_T_bf16[i] = (j < d_hid) ? ptx_f2bf16_u16(wup[j * 16 + r]) : uint16_t(0);
    }
    for (int i = tid; i < 72 * 16; i += blockDim.x) {
        const int d = i / 16, r = i % 16;
        dst->qout_f16[i]   = ptx_f2f16_u16(qout[d * 16 + r]);
        dst->pin_T_bf16[i] = ptx_f2bf16_u16(pin[r * 144 + d]);
    }
}

__global__ __launch_bounds__(128, 4)
void k_v4_react_llg_fwd_tc(
    const float4* __restrict__ S_mid_hm, const float* __restrict__ ax_s0,
    const ReactTcWeights* __restrict__ rtc,
    const float* __restrict__ b_up, const float* __restrict__ b_dn, const float* __restrict__ b_out,
    const float* __restrict__ om_mix_raw, const float* __restrict__ gam_mix_raw,
    float4* __restrict__ S_out_hm, int B, int d_hid) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tg = lane & 3;

    alignas(16) __shared__ uint16_t s_pin[16 * 80];
    alignas(16) __shared__ uint16_t s_wup[56 * 16];
    alignas(16) __shared__ uint16_t s_wdn[16 * 64];
    alignas(16) __shared__ uint16_t s_qout[72 * 16];
    alignas(16) __shared__ uint16_t s_Sm[64 * 88];
    __shared__ float s_bup[56], s_bdn[16], s_bout[72], s_cm[24], s_gm[24];
    __shared__ float s_bm[4][16][24];

    for (int i = tid; i < (16 * 80) / 8; i += 128) reinterpret_cast<uint4*>(s_pin)[i]  = reinterpret_cast<const uint4*>(rtc->pin_f16)[i];
    for (int i = tid; i < (56 * 16) / 8; i += 128) reinterpret_cast<uint4*>(s_wup)[i]  = reinterpret_cast<const uint4*>(rtc->wup_f16)[i];
    for (int i = tid; i < (16 * 64) / 8; i += 128) reinterpret_cast<uint4*>(s_wdn)[i]  = reinterpret_cast<const uint4*>(rtc->wdn_f16)[i];
    for (int i = tid; i < (72 * 16) / 8; i += 128) reinterpret_cast<uint4*>(s_qout)[i] = reinterpret_cast<const uint4*>(rtc->qout_f16)[i];
    if (tid < 56) s_bup[tid]  = (tid < d_hid) ? b_up[tid] : 0.0f;
    if (tid < 16) s_bdn[tid]  = b_dn[tid];
    if (tid < 72) s_bout[tid] = b_out[tid];
    if (tid < 24) {
        s_cm[tid] = 0.5f * d_sp(om_mix_raw[tid]);
        s_gm[tid] = 0.8f * d_sig(gam_mix_raw[tid]);
    }
    // 100%-coalesced head-major load of S_mid_hm -> FP16 s_Sm[64 * 88] (0-way bank conflicts!)
    const int sq_ld = tid & 63, h_ld0 = (tid >> 6) * 12;
    const float4* sm_b = S_mid_hm + size_t(b) * 24 * 64;
    #pragma unroll
    for (int kh = 0; kh < 12; ++kh) {
        const int h = h_ld0 + kh;
        const float4 v = sm_b[h * 64 + sq_ld];
        uint16_t* dst = s_Sm + sq_ld * 88 + h * 3;
        dst[0] = ptx_f2f16_u16(v.x);
        dst[1] = ptx_f2f16_u16(v.y);
        dst[2] = ptx_f2f16_u16(v.z);
    }
    if (tid < 64) *reinterpret_cast<uint4*>(s_Sm + tid * 88 + 72) = make_uint4(0, 0, 0, 0);
    __syncthreads();

    const int sq0 = wid * 16;
    const float* ax0_p = ax_s0 + size_t(b) * 64 * 16;
    float ax00 = ax0_p[(sq0 + gid)     * 16 + tg * 2 + 0];
    float ax01 = ax0_p[(sq0 + gid)     * 16 + tg * 2 + 1];
    float ax02 = ax0_p[(sq0 + gid + 8) * 16 + tg * 2 + 0];
    float ax03 = ax0_p[(sq0 + gid + 8) * 16 + tg * 2 + 1];
    float ax10 = ax0_p[(sq0 + gid)     * 16 + 8 + tg * 2 + 0];
    float ax11 = ax0_p[(sq0 + gid)     * 16 + 8 + tg * 2 + 1];
    float ax12 = ax0_p[(sq0 + gid + 8) * 16 + 8 + tg * 2 + 0];
    float ax13 = ax0_p[(sq0 + gid + 8) * 16 + 8 + tg * 2 + 1];

    #pragma unroll
    for (int k0 = 0; k0 < 80; k0 += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Sm[(sq0 + gid)     * 88 + k0 + tg * 2]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Sm[(sq0 + gid + 8) * 88 + k0 + tg * 2]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Sm[(sq0 + gid)     * 88 + k0 + tg * 2 + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Sm[(sq0 + gid + 8) * 88 + k0 + tg * 2 + 8]);
        const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&s_pin[(0 + gid) * 80 + k0 + tg * 2]);
        const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&s_pin[(0 + gid) * 80 + k0 + tg * 2 + 8]);
        ptx_mma_f16_m16n8k16(ax00, ax01, ax02, ax03, a0, a1, a2, a3, b0_0, b1_0, ax00, ax01, ax02, ax03);
        const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&s_pin[(8 + gid) * 80 + k0 + tg * 2]);
        const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&s_pin[(8 + gid) * 80 + k0 + tg * 2 + 8]);
        ptx_mma_f16_m16n8k16(ax10, ax11, ax12, ax13, a0, a1, a2, a3, b0_1, b1_1, ax10, ax11, ax12, ax13);
    }

    const uint32_t ax_a0 = ptx_pack_f16x2(ax00, ax01);
    const uint32_t ax_a1 = ptx_pack_f16x2(ax02, ax03);
    const uint32_t ax_a2 = ptx_pack_f16x2(ax10, ax11);
    const uint32_t ax_a3 = ptx_pack_f16x2(ax12, ax13);

    float dn00 = ax00 + s_bdn[tg * 2 + 0],     dn01 = ax01 + s_bdn[tg * 2 + 1];
    float dn02 = ax02 + s_bdn[tg * 2 + 0],     dn03 = ax03 + s_bdn[tg * 2 + 1];
    float dn10 = ax10 + s_bdn[8 + tg * 2 + 0], dn11 = ax11 + s_bdn[8 + tg * 2 + 1];
    float dn12 = ax12 + s_bdn[8 + tg * 2 + 0], dn13 = ax13 + s_bdn[8 + tg * 2 + 1];

    #pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
        const int n_lo = kc * 16, n_hi = kc * 16 + 8;
        if (n_lo >= d_hid) break;
        float h00 = s_bup[n_lo + tg * 2 + 0], h01 = s_bup[n_lo + tg * 2 + 1];
        float h02 = h00, h03 = h01;
        const uint32_t bu0 = *reinterpret_cast<const uint32_t*>(&s_wup[(n_lo + gid) * 16 + tg * 2]);
        const uint32_t bu1 = *reinterpret_cast<const uint32_t*>(&s_wup[(n_lo + gid) * 16 + tg * 2 + 8]);
        ptx_mma_f16_m16n8k16(h00, h01, h02, h03, ax_a0, ax_a1, ax_a2, ax_a3, bu0, bu1, h00, h01, h02, h03);
        const uint32_t ha0 = ptx_pack_f16x2(ptx_silu(h00), ptx_silu(h01));
        const uint32_t ha1 = ptx_pack_f16x2(ptx_silu(h02), ptx_silu(h03));

        uint32_t ha2 = 0u, ha3 = 0u;
        if (n_hi < d_hid) {
            float h10 = s_bup[n_hi + tg * 2 + 0], h11 = s_bup[n_hi + tg * 2 + 1];
            float h12 = h10, h13 = h11;
            const uint32_t bu2 = *reinterpret_cast<const uint32_t*>(&s_wup[(n_hi + gid) * 16 + tg * 2]);
            const uint32_t bu3 = *reinterpret_cast<const uint32_t*>(&s_wup[(n_hi + gid) * 16 + tg * 2 + 8]);
            ptx_mma_f16_m16n8k16(h10, h11, h12, h13, ax_a0, ax_a1, ax_a2, ax_a3, bu2, bu3, h10, h11, h12, h13);
            ha2 = ptx_pack_f16x2(ptx_silu(h10), ptx_silu(h11));
            ha3 = ptx_pack_f16x2(ptx_silu(h12), ptx_silu(h13));
        }
        const uint32_t bd0_0 = *reinterpret_cast<const uint32_t*>(&s_wdn[(0 + gid) * 64 + n_lo + tg * 2]);
        const uint32_t bd1_0 = *reinterpret_cast<const uint32_t*>(&s_wdn[(0 + gid) * 64 + n_lo + tg * 2 + 8]);
        ptx_mma_f16_m16n8k16(dn00, dn01, dn02, dn03, ha0, ha1, ha2, ha3, bd0_0, bd1_0, dn00, dn01, dn02, dn03);
        const uint32_t bd0_1 = *reinterpret_cast<const uint32_t*>(&s_wdn[(8 + gid) * 64 + n_lo + tg * 2]);
        const uint32_t bd1_1 = *reinterpret_cast<const uint32_t*>(&s_wdn[(8 + gid) * 64 + n_lo + tg * 2 + 8]);
        ptx_mma_f16_m16n8k16(dn10, dn11, dn12, dn13, ha0, ha1, ha2, ha3, bd0_1, bd1_1, dn10, dn11, dn12, dn13);
    }

    const uint32_t dn_a0 = ptx_pack_f16x2(dn00, dn01);
    const uint32_t dn_a1 = ptx_pack_f16x2(dn02, dn03);
    const uint32_t dn_a2 = ptx_pack_f16x2(dn10, dn11);
    const uint32_t dn_a3 = ptx_pack_f16x2(dn12, dn13);

    float4* so_b = S_out_hm + size_t(b) * 24 * 64;
    #pragma unroll
    for (int grp = 0; grp < 3; ++grp) {
        const int d_base = grp * 24;
        #pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
            const int d0 = d_base + nt * 8;
            float bm0 = s_bout[d0 + tg * 2 + 0], bm1 = s_bout[d0 + tg * 2 + 1];
            float bm2 = bm0, bm3 = bm1;
            const uint32_t bq0 = *reinterpret_cast<const uint32_t*>(&s_qout[(d0 + gid) * 16 + tg * 2]);
            const uint32_t bq1 = *reinterpret_cast<const uint32_t*>(&s_qout[(d0 + gid) * 16 + tg * 2 + 8]);
            ptx_mma_f16_m16n8k16(bm0, bm1, bm2, bm3, dn_a0, dn_a1, dn_a2, dn_a3, bq0, bq1, bm0, bm1, bm2, bm3);
            s_bm[wid][gid][nt * 8 + tg * 2 + 0]     = bm0;
            s_bm[wid][gid][nt * 8 + tg * 2 + 1]     = bm1;
            s_bm[wid][gid + 8][nt * 8 + tg * 2 + 0] = bm2;
            s_bm[wid][gid + 8][nt * 8 + tg * 2 + 1] = bm3;
        }
        __syncwarp();
        const int sq_l = lane & 15, sq = sq0 + sq_l;
        const int h_sub0 = (lane >> 4) * 4, h_base = grp * 8 + h_sub0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int h = h_base + k, ld = (h_sub0 + k) * 3;
            const float4 smv = sm_b[h * 64 + sq];
            const float sm_a[3] = {smv.x, smv.y, smv.z};
            const float bm_a[3] = {s_bm[wid][sq_l][ld + 0], s_bm[wid][sq_l][ld + 1], s_bm[wid][sq_l][ld + 2]};
            float so_a[3];
            d_s2_llg_fwd(sm_a, bm_a, s_cm[h], s_gm[h], so_a);
            so_b[h * 64 + sq] = make_float4(so_a[0], so_a[1], so_a[2], 0.0f);
        }
        __syncwarp();
    }
}

static constexpr int kReactBwdChunk = 4;

struct ReactBwdSmem {
    // Persistent FP32 weight-gradient accumulators (17,152 B, ZERO atomics inside chunk!)
    float g_qout[72 * 16];
    float g_wdn[16 * 56];
    float g_wup[56 * 16];
    float g_pin[16 * 72];
    float g_bout[72], g_bdn[16], g_bup[56], g_om[24], g_gam[24];
    // Persistent forward FP16 weights + biases + exact LLG coeffs (9,664 B)
    alignas(16) uint16_t pin[16 * 80];
    alignas(16) uint16_t wup[56 * 16];
    alignas(16) uint16_t wdn[16 * 64];
    alignas(16) uint16_t qout[72 * 16];
    float bup[56], bdn[16], bout[72], cm[24], dcm[24], gm[24], dgm[24];
    // Per-board transposed [16, 64] scratch (2,048 B)
    alignas(16) uint16_t small_T[16 * 64];
    // Overlapped per-board scratch (18,432 B) -> Total = 47,296 B (46.19 KB <= 48 KB -> 2 blocks/SM!)
    union {
        struct {
            alignas(16) uint16_t X[64 * 88];      // 11,264 B (0-way bank conflict stride 88!)
            alignas(16) float    bm[4][16][24];   //  6,144 B
        } stg1;
        struct {
            alignas(16) uint16_t up_act[64 * 72]; //  9,216 B (0-way bank conflict stride 72!)
            alignas(16) uint16_t g_up[64 * 72];   //  9,216 B (0-way bank conflict stride 72!)
        } stg3;
    } u;
};
static_assert(sizeof(ReactBwdSmem) <= 49152, "ReactBwdSmem must fit in 48 KB static SMEM for 2 blocks/SM");

__global__ __launch_bounds__(128, 2)
void k_v4_react_llg_bwd_tc(
    const float4* __restrict__ S_mid_hm, const float* __restrict__ ax_s0,
    const ReactTcWeights* __restrict__ rtc,
    const float* __restrict__ b_up, const float* __restrict__ b_dn, const float* __restrict__ b_out,
    const float* __restrict__ om_mix_raw, const float* __restrict__ gam_mix_raw,
    const float4* __restrict__ g_S_out_hm,
    float4* __restrict__ g_S_mid_hm, float* __restrict__ g_ax_s0,
    float* __restrict__ g_Pin, float* __restrict__ g_Wup, float* __restrict__ g_bup,
    float* __restrict__ g_Wdn, float* __restrict__ g_bdn,
    float* __restrict__ g_Qout, float* __restrict__ g_bout,
    float* __restrict__ g_om_mix, float* __restrict__ g_gam_mix, int B, int d_hid, bool init_gax0 = false) {
    const int b0 = blockIdx.x * kReactBwdChunk;
    if (b0 >= B) return;
    const int b1 = min(b0 + kReactBwdChunk, B);
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tg = lane & 3;
    const int sq0 = wid * 16;
    const int n_tiles = d_hid >> 3;

    __shared__ ReactBwdSmem sm;

    // Prologue: zero weight-grad accumulators + load FP16 fwd weights & exact FP32 biases/LLG
    for (int i = tid; i < 72 * 16; i += 128) { sm.g_qout[i] = 0.0f; sm.g_pin[i] = 0.0f; }
    for (int i = tid; i < 56 * 16; i += 128) { sm.g_wdn[i]  = 0.0f; sm.g_wup[i] = 0.0f; }
    if (tid < 72) { sm.g_bout[tid] = 0.0f; sm.bout[tid] = b_out[tid]; }
    if (tid < 56) { sm.g_bup[tid]  = 0.0f; sm.bup[tid]  = (tid < d_hid) ? b_up[tid] : 0.0f; }
    if (tid < 16) { sm.g_bdn[tid]  = 0.0f; sm.bdn[tid]  = b_dn[tid]; }
    if (tid < 24) {
        sm.g_om[tid] = 0.0f; sm.g_gam[tid] = 0.0f;
        const float omr = om_mix_raw[tid], gmr = gam_mix_raw[tid];
        sm.cm[tid]  = 0.5f * d_sp(omr);  sm.dcm[tid] = 0.5f * d_sig(omr);
        const float sg = d_sig(gmr);
        sm.gm[tid]  = 0.8f * sg;         sm.dgm[tid] = 0.8f * sg * (1.0f - sg);
    }
    for (int i = tid; i < (16 * 80) / 8; i += 128) reinterpret_cast<uint4*>(sm.pin)[i]  = reinterpret_cast<const uint4*>(rtc->pin_f16)[i];
    for (int i = tid; i < (56 * 16) / 8; i += 128) reinterpret_cast<uint4*>(sm.wup)[i]  = reinterpret_cast<const uint4*>(rtc->wup_f16)[i];
    for (int i = tid; i < (16 * 64) / 8; i += 128) reinterpret_cast<uint4*>(sm.wdn)[i]  = reinterpret_cast<const uint4*>(rtc->wdn_f16)[i];
    for (int i = tid; i < (72 * 16) / 8; i += 128) reinterpret_cast<uint4*>(sm.qout)[i] = reinterpret_cast<const uint4*>(rtc->qout_f16)[i];
    __syncthreads();

    const int sq_ld = tid & 63, h_ld0 = (tid >> 6) * 12;

    for (int bi = b0; bi < b1; ++bi) {
        const float4* sm_b  = S_mid_hm   + size_t(bi) * 24 * 64;
        const float4* gso_b = g_S_out_hm + size_t(bi) * 24 * 64;
        float4*       gsm_b = g_S_mid_hm + size_t(bi) * 24 * 64;

        // 1a) Coalesced load S_mid_hm -> FP16 u.stg1.X[64 * 88]
        #pragma unroll
        for (int kh = 0; kh < 12; ++kh) {
            const int h = h_ld0 + kh;
            const float4 v = sm_b[h * 64 + sq_ld];
            uint16_t* dst = sm.u.stg1.X + sq_ld * 88 + h * 3;
            dst[0] = ptx_f2f16_u16(v.x); dst[1] = ptx_f2f16_u16(v.y); dst[2] = ptx_f2f16_u16(v.z);
        }
        if (tid < 64) *reinterpret_cast<uint4*>(sm.u.stg1.X + tid * 88 + 72) = make_uint4(0, 0, 0, 0);
        __syncthreads();

        // 1b) Forward recompute: ax = ax_s0 + S_mid @ P_in_mid^T (FP16 mma.sync)
        const float* ax0_p = ax_s0 + size_t(bi) * 64 * 16;
        float ax00 = ax0_p[(sq0 + gid)     * 16 + tg * 2 + 0];
        float ax01 = ax0_p[(sq0 + gid)     * 16 + tg * 2 + 1];
        float ax02 = ax0_p[(sq0 + gid + 8) * 16 + tg * 2 + 0];
        float ax03 = ax0_p[(sq0 + gid + 8) * 16 + tg * 2 + 1];
        float ax10 = ax0_p[(sq0 + gid)     * 16 + 8 + tg * 2 + 0];
        float ax11 = ax0_p[(sq0 + gid)     * 16 + 8 + tg * 2 + 1];
        float ax12 = ax0_p[(sq0 + gid + 8) * 16 + 8 + tg * 2 + 0];
        float ax13 = ax0_p[(sq0 + gid + 8) * 16 + 8 + tg * 2 + 1];

        #pragma unroll
        for (int k0 = 0; k0 < 80; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.u.stg1.X[(sq0 + gid)     * 88 + k0 + tg * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.u.stg1.X[(sq0 + gid + 8) * 88 + k0 + tg * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.u.stg1.X[(sq0 + gid)     * 88 + k0 + tg * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.u.stg1.X[(sq0 + gid + 8) * 88 + k0 + tg * 2 + 8]);
            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&sm.pin[(0 + gid) * 80 + k0 + tg * 2]);
            const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sm.pin[(0 + gid) * 80 + k0 + tg * 2 + 8]);
            ptx_mma_f16_m16n8k16(ax00, ax01, ax02, ax03, a0, a1, a2, a3, b0_0, b1_0, ax00, ax01, ax02, ax03);
            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&sm.pin[(8 + gid) * 80 + k0 + tg * 2]);
            const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sm.pin[(8 + gid) * 80 + k0 + tg * 2 + 8]);
            ptx_mma_f16_m16n8k16(ax10, ax11, ax12, ax13, a0, a1, a2, a3, b0_1, b1_1, ax10, ax11, ax12, ax13);
        }

        const uint32_t ax_a0 = ptx_pack_f16x2(ax00, ax01);
        const uint32_t ax_a1 = ptx_pack_f16x2(ax02, ax03);
        const uint32_t ax_a2 = ptx_pack_f16x2(ax10, ax11);
        const uint32_t ax_a3 = ptx_pack_f16x2(ax12, ax13);

        // 1c) Forward recompute: up -> silu -> dn (in registers!) + save dn^T (BF16) -> small_T[16 * 64]
        float dn00 = ax00 + sm.bdn[tg * 2 + 0],     dn01 = ax01 + sm.bdn[tg * 2 + 1];
        float dn02 = ax02 + sm.bdn[tg * 2 + 0],     dn03 = ax03 + sm.bdn[tg * 2 + 1];
        float dn10 = ax10 + sm.bdn[8 + tg * 2 + 0], dn11 = ax11 + sm.bdn[8 + tg * 2 + 1];
        float dn12 = ax12 + sm.bdn[8 + tg * 2 + 0], dn13 = ax13 + sm.bdn[8 + tg * 2 + 1];

        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            const int n_lo = kc * 16, n_hi = kc * 16 + 8;
            if (n_lo >= d_hid) break;
            float h00 = sm.bup[n_lo + tg * 2 + 0], h01 = sm.bup[n_lo + tg * 2 + 1];
            float h02 = h00, h03 = h01;
            const uint32_t bu0 = *reinterpret_cast<const uint32_t*>(&sm.wup[(n_lo + gid) * 16 + tg * 2]);
            const uint32_t bu1 = *reinterpret_cast<const uint32_t*>(&sm.wup[(n_lo + gid) * 16 + tg * 2 + 8]);
            ptx_mma_f16_m16n8k16(h00, h01, h02, h03, ax_a0, ax_a1, ax_a2, ax_a3, bu0, bu1, h00, h01, h02, h03);
            const uint32_t ha0 = ptx_pack_f16x2(ptx_silu(h00), ptx_silu(h01));
            const uint32_t ha1 = ptx_pack_f16x2(ptx_silu(h02), ptx_silu(h03));

            uint32_t ha2 = 0u, ha3 = 0u;
            if (n_hi < d_hid) {
                float h10 = sm.bup[n_hi + tg * 2 + 0], h11 = sm.bup[n_hi + tg * 2 + 1];
                float h12 = h10, h13 = h11;
                const uint32_t bu2 = *reinterpret_cast<const uint32_t*>(&sm.wup[(n_hi + gid) * 16 + tg * 2]);
                const uint32_t bu3 = *reinterpret_cast<const uint32_t*>(&sm.wup[(n_hi + gid) * 16 + tg * 2 + 8]);
                ptx_mma_f16_m16n8k16(h10, h11, h12, h13, ax_a0, ax_a1, ax_a2, ax_a3, bu2, bu3, h10, h11, h12, h13);
                ha2 = ptx_pack_f16x2(ptx_silu(h10), ptx_silu(h11));
                ha3 = ptx_pack_f16x2(ptx_silu(h12), ptx_silu(h13));
            }
            const uint32_t bd0_0 = *reinterpret_cast<const uint32_t*>(&sm.wdn[(0 + gid) * 64 + n_lo + tg * 2]);
            const uint32_t bd1_0 = *reinterpret_cast<const uint32_t*>(&sm.wdn[(0 + gid) * 64 + n_lo + tg * 2 + 8]);
            ptx_mma_f16_m16n8k16(dn00, dn01, dn02, dn03, ha0, ha1, ha2, ha3, bd0_0, bd1_0, dn00, dn01, dn02, dn03);
            const uint32_t bd0_1 = *reinterpret_cast<const uint32_t*>(&sm.wdn[(8 + gid) * 64 + n_lo + tg * 2]);
            const uint32_t bd1_1 = *reinterpret_cast<const uint32_t*>(&sm.wdn[(8 + gid) * 64 + n_lo + tg * 2 + 8]);
            ptx_mma_f16_m16n8k16(dn10, dn11, dn12, dn13, ha0, ha1, ha2, ha3, bd0_1, bd1_1, dn10, dn11, dn12, dn13);
        }

        const uint32_t dn_a0 = ptx_pack_f16x2(dn00, dn01);
        const uint32_t dn_a1 = ptx_pack_f16x2(dn02, dn03);
        const uint32_t dn_a2 = ptx_pack_f16x2(dn10, dn11);
        const uint32_t dn_a3 = ptx_pack_f16x2(dn12, dn13);

        sm.small_T[(tg * 2 + 0)     * 64 + (sq0 + gid)]     = ptx_f2bf16_u16(dn00);
        sm.small_T[(tg * 2 + 1)     * 64 + (sq0 + gid)]     = ptx_f2bf16_u16(dn01);
        sm.small_T[(tg * 2 + 0)     * 64 + (sq0 + gid + 8)] = ptx_f2bf16_u16(dn02);
        sm.small_T[(tg * 2 + 1)     * 64 + (sq0 + gid + 8)] = ptx_f2bf16_u16(dn03);
        sm.small_T[(8 + tg * 2 + 0) * 64 + (sq0 + gid)]     = ptx_f2bf16_u16(dn10);
        sm.small_T[(8 + tg * 2 + 1) * 64 + (sq0 + gid)]     = ptx_f2bf16_u16(dn11);
        sm.small_T[(8 + tg * 2 + 0) * 64 + (sq0 + gid + 8)] = ptx_f2bf16_u16(dn12);
        sm.small_T[(8 + tg * 2 + 1) * 64 + (sq0 + gid + 8)] = ptx_f2bf16_u16(dn13);
        __syncthreads();

        // 1d) B_mix = dn @ Q_out^T + b_out + Exact FP32 Mix-LLG Backward -> g_B_mix (BF16) in u.stg1.X!
        #pragma unroll
        for (int grp = 0; grp < 3; ++grp) {
            const int d_base = grp * 24;
            #pragma unroll
            for (int nt = 0; nt < 3; ++nt) {
                const int d0 = d_base + nt * 8;
                float bm0 = sm.bout[d0 + tg * 2 + 0], bm1 = sm.bout[d0 + tg * 2 + 1];
                float bm2 = bm0, bm3 = bm1;
                const uint32_t bq0 = *reinterpret_cast<const uint32_t*>(&sm.qout[(d0 + gid) * 16 + tg * 2]);
                const uint32_t bq1 = *reinterpret_cast<const uint32_t*>(&sm.qout[(d0 + gid) * 16 + tg * 2 + 8]);
                ptx_mma_f16_m16n8k16(bm0, bm1, bm2, bm3, dn_a0, dn_a1, dn_a2, dn_a3, bq0, bq1, bm0, bm1, bm2, bm3);
                sm.u.stg1.bm[wid][gid][nt * 8 + tg * 2 + 0]     = bm0;
                sm.u.stg1.bm[wid][gid][nt * 8 + tg * 2 + 1]     = bm1;
                sm.u.stg1.bm[wid][gid + 8][nt * 8 + tg * 2 + 0] = bm2;
                sm.u.stg1.bm[wid][gid + 8][nt * 8 + tg * 2 + 1] = bm3;
            }
            __syncwarp();
            const int sq_l = lane & 15, sq = sq0 + sq_l;
            const int h_sub0 = (lane >> 4) * 4, h_base = grp * 8 + h_sub0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int h = h_base + k, ld = (h_sub0 + k) * 3;
                const float4 smv = sm_b[h * 64 + sq];
                const float4 gsv = gso_b[h * 64 + sq];
                const float sm_a[3]  = {smv.x, smv.y, smv.z};
                const float gso_a[3] = {gsv.x, gsv.y, gsv.z};
                const float bm_a[3]  = {sm.u.stg1.bm[wid][sq_l][ld + 0], sm.u.stg1.bm[wid][sq_l][ld + 1], sm.u.stg1.bm[wid][sq_l][ld + 2]};
                float gsm_a[3], gbm_a[3] = {0.0f, 0.0f, 0.0f}, gcom = 0.0f, ggm = 0.0f;
                d_s2_llg_bwd(sm_a, bm_a, sm.cm[h], sm.gm[h], gso_a, gsm_a, gbm_a, gcom, ggm);
                gsm_b[h * 64 + sq] = make_float4(gsm_a[0], gsm_a[1], gsm_a[2], 0.0f);
                uint16_t* gbm_dst = sm.u.stg1.X + sq * 88 + h * 3;
                gbm_dst[0] = ptx_f2bf16_u16(gbm_a[0]);
                gbm_dst[1] = ptx_f2bf16_u16(gbm_a[1]);
                gbm_dst[2] = ptx_f2bf16_u16(gbm_a[2]);

                // Warp-reduce g_bout[h*3+0..2], g_om[h], g_gam[h] across the 16 lanes of half-warp!
                float gb0 = gbm_a[0], gb1 = gbm_a[1], gb2 = gbm_a[2];
                float gom_v = gcom * sm.dcm[h], ggm_v = ggm * sm.dgm[h];
                #pragma unroll
                for (int off = 8; off >= 1; off >>= 1) {
                    gb0   += __shfl_xor_sync(0xffffffffu, gb0,   off);
                    gb1   += __shfl_xor_sync(0xffffffffu, gb1,   off);
                    gb2   += __shfl_xor_sync(0xffffffffu, gb2,   off);
                    gom_v += __shfl_xor_sync(0xffffffffu, gom_v, off);
                    ggm_v += __shfl_xor_sync(0xffffffffu, ggm_v, off);
                }
                if (sq_l == 0) {
                    atomicAdd(&sm.g_bout[h * 3 + 0], gb0);
                    atomicAdd(&sm.g_bout[h * 3 + 1], gb1);
                    atomicAdd(&sm.g_bout[h * 3 + 2], gb2);
                    atomicAdd(&sm.g_om[h],  gom_v);
                    atomicAdd(&sm.g_gam[h], ggm_v);
                }
            }
            __syncwarp();
        }
        if (tid < 64) *reinterpret_cast<uint4*>(sm.u.stg1.X + tid * 88 + 72) = make_uint4(0, 0, 0, 0);
        __syncthreads();

        // 2a) Weight grad g_Qout[72, 16] += g_B_mix^T[72, 64] @ dn[64, 16] (BF16 mma.sync, ZERO atomics!)
        for (int nt = wid; nt < 9; nt += 4) {
            const int d0 = nt * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.small_T[(gid)     * 64 + k0 + tg * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.small_T[(gid + 8) * 64 + k0 + tg * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.small_T[(gid)     * 64 + k0 + tg * 2 + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.small_T[(gid + 8) * 64 + k0 + tg * 2 + 8]);
                const uint32_t b0 = pack_u16x2(sm.u.stg1.X[(k0 + tg * 2 + 0) * 88 + d0 + gid],
                                               sm.u.stg1.X[(k0 + tg * 2 + 1) * 88 + d0 + gid]);
                const uint32_t b1 = pack_u16x2(sm.u.stg1.X[(k0 + tg * 2 + 8) * 88 + d0 + gid],
                                               sm.u.stg1.X[(k0 + tg * 2 + 9) * 88 + d0 + gid]);
                ptx_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
            }
            sm.g_qout[(d0 + tg * 2 + 0) * 16 + gid]     += c0;
            sm.g_qout[(d0 + tg * 2 + 1) * 16 + gid]     += c1;
            sm.g_qout[(d0 + tg * 2 + 0) * 16 + gid + 8] += c2;
            sm.g_qout[(d0 + tg * 2 + 1) * 16 + gid + 8] += c3;
        }

        // 2b) Data grad g_dn[64, 16] = g_B_mix[64, 72] @ Q_out[72, 16] (BF16 mma.sync, stays in regs!)
        float gdn00 = 0, gdn01 = 0, gdn02 = 0, gdn03 = 0;
        float gdn10 = 0, gdn11 = 0, gdn12 = 0, gdn13 = 0;
        #pragma unroll
        for (int k0 = 0; k0 < 80; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.u.stg1.X[(sq0 + gid)     * 88 + k0 + tg * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.u.stg1.X[(sq0 + gid + 8) * 88 + k0 + tg * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.u.stg1.X[(sq0 + gid)     * 88 + k0 + tg * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.u.stg1.X[(sq0 + gid + 8) * 88 + k0 + tg * 2 + 8]);
            const uint32_t b0_0 = __ldg(reinterpret_cast<const uint32_t*>(&rtc->qout_T_bf16[(0 + gid) * 80 + k0 + tg * 2]));
            const uint32_t b1_0 = __ldg(reinterpret_cast<const uint32_t*>(&rtc->qout_T_bf16[(0 + gid) * 80 + k0 + tg * 2 + 8]));
            ptx_mma_bf16_m16n8k16(gdn00, gdn01, gdn02, gdn03, a0, a1, a2, a3, b0_0, b1_0, gdn00, gdn01, gdn02, gdn03);
            const uint32_t b0_1 = __ldg(reinterpret_cast<const uint32_t*>(&rtc->qout_T_bf16[(8 + gid) * 80 + k0 + tg * 2]));
            const uint32_t b1_1 = __ldg(reinterpret_cast<const uint32_t*>(&rtc->qout_T_bf16[(8 + gid) * 80 + k0 + tg * 2 + 8]));
            ptx_mma_bf16_m16n8k16(gdn10, gdn11, gdn12, gdn13, a0, a1, a2, a3, b0_1, b1_1, gdn10, gdn11, gdn12, gdn13);
        }
        // Warp-reduce g_bdn[0..15] across gid=0..7 (stride 4 in warp)
        {
            float s0 = gdn00 + gdn02, s1 = gdn01 + gdn03, s2 = gdn10 + gdn12, s3 = gdn11 + gdn13;
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                s0 += __shfl_xor_sync(0xffffffffu, s0, off);
                s1 += __shfl_xor_sync(0xffffffffu, s1, off);
                s2 += __shfl_xor_sync(0xffffffffu, s2, off);
                s3 += __shfl_xor_sync(0xffffffffu, s3, off);
            }
            if (gid == 0) {
                atomicAdd(&sm.g_bdn[tg * 2 + 0],     s0);
                atomicAdd(&sm.g_bdn[tg * 2 + 1],     s1);
                atomicAdd(&sm.g_bdn[8 + tg * 2 + 0], s2);
                atomicAdd(&sm.g_bdn[8 + tg * 2 + 1], s3);
            }
        }
        __syncthreads();

        // 3a) Save g_dn^T -> small_T[16 * 64] & compute up_act + g_up_pre -> u.stg3 (simultaneous!)
        const uint32_t gdn_bf0 = ptx_pack_bf16x2(gdn00, gdn01);
        const uint32_t gdn_bf1 = ptx_pack_bf16x2(gdn02, gdn03);
        const uint32_t gdn_bf2 = ptx_pack_bf16x2(gdn10, gdn11);
        const uint32_t gdn_bf3 = ptx_pack_bf16x2(gdn12, gdn13);

        sm.small_T[(tg * 2 + 0)     * 64 + (sq0 + gid)]     = ptx_f2bf16_u16(gdn00);
        sm.small_T[(tg * 2 + 1)     * 64 + (sq0 + gid)]     = ptx_f2bf16_u16(gdn01);
        sm.small_T[(tg * 2 + 0)     * 64 + (sq0 + gid + 8)] = ptx_f2bf16_u16(gdn02);
        sm.small_T[(tg * 2 + 1)     * 64 + (sq0 + gid + 8)] = ptx_f2bf16_u16(gdn03);
        sm.small_T[(8 + tg * 2 + 0) * 64 + (sq0 + gid)]     = ptx_f2bf16_u16(gdn10);
        sm.small_T[(8 + tg * 2 + 1) * 64 + (sq0 + gid)]     = ptx_f2bf16_u16(gdn11);
        sm.small_T[(8 + tg * 2 + 0) * 64 + (sq0 + gid + 8)] = ptx_f2bf16_u16(gdn12);
        sm.small_T[(8 + tg * 2 + 1) * 64 + (sq0 + gid + 8)] = ptx_f2bf16_u16(gdn13);

        for (int nt = 0; nt < n_tiles; ++nt) {
            const int j0 = nt * 8;
            float z0 = sm.bup[j0 + tg * 2 + 0], z1 = sm.bup[j0 + tg * 2 + 1];
            float z2 = z0, z3 = z1;
            const uint32_t bu0 = *reinterpret_cast<const uint32_t*>(&sm.wup[(j0 + gid) * 16 + tg * 2]);
            const uint32_t bu1 = *reinterpret_cast<const uint32_t*>(&sm.wup[(j0 + gid) * 16 + tg * 2 + 8]);
            ptx_mma_f16_m16n8k16(z0, z1, z2, z3, ax_a0, ax_a1, ax_a2, ax_a3, bu0, bu1, z0, z1, z2, z3);

            float ga0 = 0.0f, ga1 = 0.0f, ga2 = 0.0f, ga3 = 0.0f;
            const uint32_t bw0 = __ldg(reinterpret_cast<const uint32_t*>(&rtc->wdn_T_bf16[(j0 + gid) * 16 + tg * 2]));
            const uint32_t bw1 = __ldg(reinterpret_cast<const uint32_t*>(&rtc->wdn_T_bf16[(j0 + gid) * 16 + tg * 2 + 8]));
            ptx_mma_bf16_m16n8k16(ga0, ga1, ga2, ga3, gdn_bf0, gdn_bf1, gdn_bf2, gdn_bf3, bw0, bw1, ga0, ga1, ga2, ga3);

            const float s0 = d_sig(z0), s1 = d_sig(z1), s2 = d_sig(z2), s3 = d_sig(z3);
            const float gp0 = ga0 * (s0 * (1.0f + z0 * (1.0f - s0)));
            const float gp1 = ga1 * (s1 * (1.0f + z1 * (1.0f - s1)));
            const float gp2 = ga2 * (s2 * (1.0f + z2 * (1.0f - s2)));
            const float gp3 = ga3 * (s3 * (1.0f + z3 * (1.0f - s3)));

            *reinterpret_cast<uint32_t*>(&sm.u.stg3.up_act[(sq0 + gid)     * 72 + j0 + tg * 2]) = ptx_pack_bf16x2(z0 * s0, z1 * s1);
            *reinterpret_cast<uint32_t*>(&sm.u.stg3.up_act[(sq0 + gid + 8) * 72 + j0 + tg * 2]) = ptx_pack_bf16x2(z2 * s2, z3 * s3);
            *reinterpret_cast<uint32_t*>(&sm.u.stg3.g_up[(sq0 + gid)       * 72 + j0 + tg * 2]) = ptx_pack_bf16x2(gp0, gp1);
            *reinterpret_cast<uint32_t*>(&sm.u.stg3.g_up[(sq0 + gid + 8)   * 72 + j0 + tg * 2]) = ptx_pack_bf16x2(gp2, gp3);

            float sb0 = gp0 + gp2, sb1 = gp1 + gp3;
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                sb0 += __shfl_xor_sync(0xffffffffu, sb0, off);
                sb1 += __shfl_xor_sync(0xffffffffu, sb1, off);
            }
            if (gid == 0) {
                atomicAdd(&sm.g_bup[j0 + tg * 2 + 0], sb0);
                atomicAdd(&sm.g_bup[j0 + tg * 2 + 1], sb1);
            }
        }
        if (tid < 64) {
            if (d_hid <= 48) *reinterpret_cast<uint4*>(sm.u.stg3.g_up + tid * 72 + 48) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(sm.u.stg3.g_up + tid * 72 + 56) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        // 3b) Weight grad g_Wdn[16, d_hid] += g_dn^T[16, 64] @ up_act[64, d_hid] (BF16 mma.sync, ZERO atomics!)
        for (int nt = wid; nt < n_tiles; nt += 4) {
            const int j0 = nt * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.small_T[(gid)     * 64 + k0 + tg * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.small_T[(gid + 8) * 64 + k0 + tg * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.small_T[(gid)     * 64 + k0 + tg * 2 + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.small_T[(gid + 8) * 64 + k0 + tg * 2 + 8]);
                const uint32_t b0 = pack_u16x2(sm.u.stg3.up_act[(k0 + tg * 2 + 0) * 72 + j0 + gid],
                                               sm.u.stg3.up_act[(k0 + tg * 2 + 1) * 72 + j0 + gid]);
                const uint32_t b1 = pack_u16x2(sm.u.stg3.up_act[(k0 + tg * 2 + 8) * 72 + j0 + gid],
                                               sm.u.stg3.up_act[(k0 + tg * 2 + 9) * 72 + j0 + gid]);
                ptx_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
            }
            sm.g_wdn[(gid)     * 56 + j0 + tg * 2 + 0] += c0;
            sm.g_wdn[(gid)     * 56 + j0 + tg * 2 + 1] += c1;
            sm.g_wdn[(gid + 8) * 56 + j0 + tg * 2 + 0] += c2;
            sm.g_wdn[(gid + 8) * 56 + j0 + tg * 2 + 1] += c3;
        }

        // 3c) Data grad g_ax[64, 16] = g_dn + g_up_pre[64, d_hid] @ W_up[d_hid, 16] + accumulate into g_ax_s0!
        float gax00 = gdn00, gax01 = gdn01, gax02 = gdn02, gax03 = gdn03;
        float gax10 = gdn10, gax11 = gdn11, gax12 = gdn12, gax13 = gdn13;
        const int k_lim = (d_hid + 15) & ~15;
        for (int k0 = 0; k0 < k_lim; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.u.stg3.g_up[(sq0 + gid)     * 72 + k0 + tg * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.u.stg3.g_up[(sq0 + gid + 8) * 72 + k0 + tg * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.u.stg3.g_up[(sq0 + gid)     * 72 + k0 + tg * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.u.stg3.g_up[(sq0 + gid + 8) * 72 + k0 + tg * 2 + 8]);
            const uint32_t b0_0 = __ldg(reinterpret_cast<const uint32_t*>(&rtc->wup_T_bf16[(0 + gid) * 64 + k0 + tg * 2]));
            const uint32_t b1_0 = __ldg(reinterpret_cast<const uint32_t*>(&rtc->wup_T_bf16[(0 + gid) * 64 + k0 + tg * 2 + 8]));
            ptx_mma_bf16_m16n8k16(gax00, gax01, gax02, gax03, a0, a1, a2, a3, b0_0, b1_0, gax00, gax01, gax02, gax03);
            const uint32_t b0_1 = __ldg(reinterpret_cast<const uint32_t*>(&rtc->wup_T_bf16[(8 + gid) * 64 + k0 + tg * 2]));
            const uint32_t b1_1 = __ldg(reinterpret_cast<const uint32_t*>(&rtc->wup_T_bf16[(8 + gid) * 64 + k0 + tg * 2 + 8]));
            ptx_mma_bf16_m16n8k16(gax10, gax11, gax12, gax13, a0, a1, a2, a3, b0_1, b1_1, gax10, gax11, gax12, gax13);
        }
        float* gax0_p = g_ax_s0 + size_t(bi) * 64 * 16;
        if (init_gax0) {
            gax0_p[(sq0 + gid)     * 16 + tg * 2 + 0]     = gax00;
            gax0_p[(sq0 + gid)     * 16 + tg * 2 + 1]     = gax01;
            gax0_p[(sq0 + gid + 8) * 16 + tg * 2 + 0]     = gax02;
            gax0_p[(sq0 + gid + 8) * 16 + tg * 2 + 1]     = gax03;
            gax0_p[(sq0 + gid)     * 16 + 8 + tg * 2 + 0] = gax10;
            gax0_p[(sq0 + gid)     * 16 + 8 + tg * 2 + 1] = gax11;
            gax0_p[(sq0 + gid + 8) * 16 + 8 + tg * 2 + 0] = gax12;
            gax0_p[(sq0 + gid + 8) * 16 + 8 + tg * 2 + 1] = gax13;
        } else {
            gax0_p[(sq0 + gid)     * 16 + tg * 2 + 0]     += gax00;
            gax0_p[(sq0 + gid)     * 16 + tg * 2 + 1]     += gax01;
            gax0_p[(sq0 + gid + 8) * 16 + tg * 2 + 0]     += gax02;
            gax0_p[(sq0 + gid + 8) * 16 + tg * 2 + 1]     += gax03;
            gax0_p[(sq0 + gid)     * 16 + 8 + tg * 2 + 0] += gax10;
            gax0_p[(sq0 + gid)     * 16 + 8 + tg * 2 + 1] += gax11;
            gax0_p[(sq0 + gid + 8) * 16 + 8 + tg * 2 + 0] += gax12;
            gax0_p[(sq0 + gid + 8) * 16 + 8 + tg * 2 + 1] += gax13;
        }
        __syncthreads();

        // 3d) Write ax^T -> small_T[16 * 64] & compute g_Wup[56, 16] += g_up_pre^T[56, 64] @ ax[64, 16]!
        sm.small_T[(tg * 2 + 0)     * 64 + (sq0 + gid)]     = ptx_f2bf16_u16(ax00);
        sm.small_T[(tg * 2 + 1)     * 64 + (sq0 + gid)]     = ptx_f2bf16_u16(ax01);
        sm.small_T[(tg * 2 + 0)     * 64 + (sq0 + gid + 8)] = ptx_f2bf16_u16(ax02);
        sm.small_T[(tg * 2 + 1)     * 64 + (sq0 + gid + 8)] = ptx_f2bf16_u16(ax03);
        sm.small_T[(8 + tg * 2 + 0) * 64 + (sq0 + gid)]     = ptx_f2bf16_u16(ax10);
        sm.small_T[(8 + tg * 2 + 1) * 64 + (sq0 + gid)]     = ptx_f2bf16_u16(ax11);
        sm.small_T[(8 + tg * 2 + 0) * 64 + (sq0 + gid + 8)] = ptx_f2bf16_u16(ax12);
        sm.small_T[(8 + tg * 2 + 1) * 64 + (sq0 + gid + 8)] = ptx_f2bf16_u16(ax13);
        __syncthreads();

        for (int nt = wid; nt < n_tiles; nt += 4) {
            const int j0 = nt * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.small_T[(gid)     * 64 + k0 + tg * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.small_T[(gid + 8) * 64 + k0 + tg * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.small_T[(gid)     * 64 + k0 + tg * 2 + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.small_T[(gid + 8) * 64 + k0 + tg * 2 + 8]);
                const uint32_t b0 = pack_u16x2(sm.u.stg3.g_up[(k0 + tg * 2 + 0) * 72 + j0 + gid],
                                               sm.u.stg3.g_up[(k0 + tg * 2 + 1) * 72 + j0 + gid]);
                const uint32_t b1 = pack_u16x2(sm.u.stg3.g_up[(k0 + tg * 2 + 8) * 72 + j0 + gid],
                                               sm.u.stg3.g_up[(k0 + tg * 2 + 9) * 72 + j0 + gid]);
                ptx_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
            }
            sm.g_wup[(j0 + tg * 2 + 0) * 16 + gid]     += c0;
            sm.g_wup[(j0 + tg * 2 + 1) * 16 + gid]     += c1;
            sm.g_wup[(j0 + tg * 2 + 0) * 16 + gid + 8] += c2;
            sm.g_wup[(j0 + tg * 2 + 1) * 16 + gid + 8] += c3;
        }
        __syncthreads();

        // 4a) Write g_ax^T -> small_T[16 * 64] + reload L1-hot S_mid_hm -> u.stg1.X[64 * 88] (BF16)
        const uint32_t gax_bf0 = ptx_pack_bf16x2(gax00, gax01);
        const uint32_t gax_bf1 = ptx_pack_bf16x2(gax02, gax03);
        const uint32_t gax_bf2 = ptx_pack_bf16x2(gax10, gax11);
        const uint32_t gax_bf3 = ptx_pack_bf16x2(gax12, gax13);

        sm.small_T[(tg * 2 + 0)     * 64 + (sq0 + gid)]     = ptx_f2bf16_u16(gax00);
        sm.small_T[(tg * 2 + 1)     * 64 + (sq0 + gid)]     = ptx_f2bf16_u16(gax01);
        sm.small_T[(tg * 2 + 0)     * 64 + (sq0 + gid + 8)] = ptx_f2bf16_u16(gax02);
        sm.small_T[(tg * 2 + 1)     * 64 + (sq0 + gid + 8)] = ptx_f2bf16_u16(gax03);
        sm.small_T[(8 + tg * 2 + 0) * 64 + (sq0 + gid)]     = ptx_f2bf16_u16(gax10);
        sm.small_T[(8 + tg * 2 + 1) * 64 + (sq0 + gid)]     = ptx_f2bf16_u16(gax11);
        sm.small_T[(8 + tg * 2 + 0) * 64 + (sq0 + gid + 8)] = ptx_f2bf16_u16(gax12);
        sm.small_T[(8 + tg * 2 + 1) * 64 + (sq0 + gid + 8)] = ptx_f2bf16_u16(gax13);

        #pragma unroll
        for (int kh = 0; kh < 12; ++kh) {
            const int h = h_ld0 + kh;
            const float4 v = sm_b[h * 64 + sq_ld];
            uint16_t* dst = sm.u.stg1.X + sq_ld * 88 + h * 3;
            dst[0] = ptx_f2bf16_u16(v.x); dst[1] = ptx_f2bf16_u16(v.y); dst[2] = ptx_f2bf16_u16(v.z);
        }
        __syncthreads();

        // 4b) Weight grad g_Pin_mid[16, 72] += g_ax^T[16, 64] @ S_mid[64, 72] (BF16 mma.sync, ZERO atomics!)
        for (int nt = wid; nt < 9; nt += 4) {
            const int d0 = nt * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.small_T[(gid)     * 64 + k0 + tg * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.small_T[(gid + 8) * 64 + k0 + tg * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.small_T[(gid)     * 64 + k0 + tg * 2 + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.small_T[(gid + 8) * 64 + k0 + tg * 2 + 8]);
                const uint32_t b0 = pack_u16x2(sm.u.stg1.X[(k0 + tg * 2 + 0) * 88 + d0 + gid],
                                               sm.u.stg1.X[(k0 + tg * 2 + 1) * 88 + d0 + gid]);
                const uint32_t b1 = pack_u16x2(sm.u.stg1.X[(k0 + tg * 2 + 8) * 88 + d0 + gid],
                                               sm.u.stg1.X[(k0 + tg * 2 + 9) * 88 + d0 + gid]);
                ptx_mma_bf16_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
            }
            sm.g_pin[(gid)     * 72 + d0 + tg * 2 + 0] += c0;
            sm.g_pin[(gid)     * 72 + d0 + tg * 2 + 1] += c1;
            sm.g_pin[(gid + 8) * 72 + d0 + tg * 2 + 0] += c2;
            sm.g_pin[(gid + 8) * 72 + d0 + tg * 2 + 1] += c3;
        }

        // 4c) Data grad g_S_mid_hm += g_ax[64, 16] @ P_in_mid[16, 72] (uses non-overlapping u.stg1.bm!)
        #pragma unroll
        for (int grp = 0; grp < 3; ++grp) {
            const int d_base = grp * 24;
            #pragma unroll
            for (int nt = 0; nt < 3; ++nt) {
                const int d0 = d_base + nt * 8;
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                const uint32_t bp0 = __ldg(reinterpret_cast<const uint32_t*>(&rtc->pin_T_bf16[(d0 + gid) * 16 + tg * 2]));
                const uint32_t bp1 = __ldg(reinterpret_cast<const uint32_t*>(&rtc->pin_T_bf16[(d0 + gid) * 16 + tg * 2 + 8]));
                ptx_mma_bf16_m16n8k16(c0, c1, c2, c3, gax_bf0, gax_bf1, gax_bf2, gax_bf3, bp0, bp1, c0, c1, c2, c3);
                sm.u.stg1.bm[wid][gid][nt * 8 + tg * 2 + 0]     = c0;
                sm.u.stg1.bm[wid][gid][nt * 8 + tg * 2 + 1]     = c1;
                sm.u.stg1.bm[wid][gid + 8][nt * 8 + tg * 2 + 0] = c2;
                sm.u.stg1.bm[wid][gid + 8][nt * 8 + tg * 2 + 1] = c3;
            }
            __syncwarp();
            const int sq_l = lane & 15, sq = sq0 + sq_l;
            const int h_sub0 = (lane >> 4) * 4, h_base = grp * 8 + h_sub0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int h = h_base + k, ld = (h_sub0 + k) * 3;
                float4 v = gsm_b[h * 64 + sq];
                v.x += sm.u.stg1.bm[wid][sq_l][ld + 0];
                v.y += sm.u.stg1.bm[wid][sq_l][ld + 1];
                v.z += sm.u.stg1.bm[wid][sq_l][ld + 2];
                gsm_b[h * 64 + sq] = v;
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // Epilogue: flush SMEM accumulators ONCE per 4-board chunk (P_in has stride 144!)
    for (int i = tid; i < 72 * 16; i += 128) atomicAdd(&g_Qout[i], sm.g_qout[i]);
    for (int i = tid; i < 16 * d_hid; i += 128) atomicAdd(&g_Wdn[i], sm.g_wdn[(i / d_hid) * 56 + (i % d_hid)]);
    for (int i = tid; i < d_hid * 16; i += 128) atomicAdd(&g_Wup[i], sm.g_wup[i]);
    for (int i = tid; i < 16 * 72; i += 128) atomicAdd(&g_Pin[(i / 72) * 144 + (i % 72)], sm.g_pin[i]);
    if (tid < 72)    atomicAdd(&g_bout[tid], sm.g_bout[tid]);
    if (tid < d_hid) atomicAdd(&g_bup[tid],  sm.g_bup[tid]);
    if (tid < 16)    atomicAdd(&g_bdn[tid],  sm.g_bdn[tid]);
    if (tid < 24) {
        atomicAdd(&g_om_mix[tid],  sm.g_om[tid]);
        atomicAdd(&g_gam_mix[tid], sm.g_gam[tid]);
    }
}

// Unused concat/split removed (replaced by strided P_in + cached S0 GEMM!)
__global__ void k_bias_silu_fwd(float* pre, float* act, const float* bias, int M, int C) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * C) return;
    const float z = pre[idx] + bias[idx % C];
    pre[idx] = z; act[idx] = z * d_sig(z);
}
__global__ void k_bias_silu_bwd(const float* pre, const float* g_act, float* g_pre, int M, int C) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * C) return;
    const float z = pre[idx], s = d_sig(z);
    g_pre[idx] = g_act[idx] * (s * (1.0f + z * (1.0f - s)));
}
__global__ void k_add_bias_fwd(float* y, const float* bias, int M, int C) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * C) return;
    y[idx] += bias[idx % C];
}
__global__ void k_bias_bwd(const float* dy, float* g_bias, int M, int C) {
    __shared__ float s_sum[8][32];
    const int c = blockIdx.x * 32 + threadIdx.x;
    float acc = 0.0f;
    if (c < C) for (int m = blockIdx.y * 8 + threadIdx.y; m < M; m += gridDim.y * 8) acc += dy[m * C + c];
    s_sum[threadIdx.y][threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.y == 0 && c < C) {
        float tot = 0.0f;
        for (int r = 0; r < 8; ++r) tot += s_sum[r][threadIdx.x];
        atomicAdd(&g_bias[c], tot);
    }
}

// =============================================================================
// 2-Level Kadanoff Multigrid V-Cycle Kernels (64 -> 18 -> 64, Stage 0 -> Stage 1)
// =============================================================================
// V1 Restrict Forward: Launch <<<B, 32>>> (1 thread per head h < H; untied corner subring V_rot_vc_cor[0..5]!)
__global__ void k_v4_vcycle_restrict(const float* S, const float* V_rot_vc_cor, const float* V_rot, const float* ded_feat,
                                     float* M_vc, int B, int H) {
    const int b = blockIdx.x, h = threadIdx.x;
    if (b >= B || h >= H) return;
    const int D = 3 * H;
    const float* Sb = S + size_t(b) * 64 * D;
    const float* dfb = ded_feat + size_t(b) * 64 * kHopfFeats;

    // 0..14: 15 Kadanoff regions via exact Cayley SO(3) parallel transport (untied corner slots 0..5, shared E/D/C 6..16!)
    for (int reg = 0; reg < kNumRegs; ++reg) {
        const int len = d_reg_len[reg];
        const float inv = 1.0f / float(len);
        float acc[3] = {0.0f, 0.0f, 0.0f};
        for (int k = 0; k < len; ++k) {
            const int sq = d_reg_sq[reg][k];
            const int sl = d_reg_slot[reg][k];
            const float* s = Sb + sq * D + h * 3;
            const float* v = (sl < kVcCorSlots) ? (V_rot_vc_cor + (sl * H + h) * 3) : (V_rot + (sl * H + h) * 3);
            float y[3];
            d_rot3_fwd(v, s, y);
            acc[0] += y[0]; acc[1] += y[1]; acc[2] += y[2];
        }
        float* dst = M_vc + (size_t(b) * kVcNodes + reg) * D + h * 3;
        dst[0] = acc[0] * inv; dst[1] = acc[1] * inv; dst[2] = acc[2] * inv;
    }

    // 15: M_leg (mean spin over my legal moves), 16: M_glb (all 64 squares) [STACK-2 drops M_opp_leg!]
    float ml[3] = {0.0f, 0.0f, 0.0f}, mg[3] = {0.0f, 0.0f, 0.0f};
    int nl = 0;
    for (int sq = 0; sq < 64; ++sq) {
        const float* s = Sb + sq * D + h * 3;
        mg[0] += s[0]; mg[1] += s[1]; mg[2] += s[2];
        if (dfb[sq * kHopfFeats + 0] > 0.5f) { ml[0] += s[0]; ml[1] += s[1]; ml[2] += s[2]; ++nl; }
    }
    const float inv_l = (nl > 0) ? (1.0f / float(nl)) : 0.0f;
    float* d15 = M_vc + (size_t(b) * kVcNodes + 15) * D + h * 3;
    float* d16 = M_vc + (size_t(b) * kVcNodes + 16) * D + h * 3;
    d15[0] = ml[0] * inv_l; d15[1] = ml[1] * inv_l; d15[2] = ml[2] * inv_l;
    d16[0] = mg[0] * (1.0f / 64.0f); d16[1] = mg[1] * (1.0f / 64.0f); d16[2] = mg[2] * (1.0f / 64.0f);
}

// V2 Prolongate Forward: Launch <<<B * H, 64>>> (1 block per board-head, 1 thread per square i)
__global__ void k_v4_vcycle_prolong(const float* S_in, const float* M_vc,
                                    const float* w_vc, const float* om_vc_raw, const float* gam_vc_raw,
                                    float* S_out, float* B_vc_out, int B, int H) {
    const int bh = blockIdx.x, b = bh / H, h = bh % H, i = threadIdx.x;
    if (b >= B) return;
    const int D = 3 * H;
    __shared__ float s_M[kVcNodes][3], s_w[kVcChans];
    if (i < kVcNodes) {
        const float* src = M_vc + (size_t(b) * kVcNodes + i) * D + h * 3;
        s_M[i][0] = src[0]; s_M[i][1] = src[1]; s_M[i][2] = src[2];
    }
    if (i < kVcChans) s_w[i] = w_vc[h * kVcChans + i];
    __syncthreads();

    float Bi[3] = {0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int c = 0; c < kVcChans; ++c) {
        const float wc = s_w[c];
        const int n0 = d_vc_idx[i][c][0], n1 = d_vc_idx[i][c][1];
        const float w0 = d_vc_wt[i][c][0], w1 = d_vc_wt[i][c][1];
        Bi[0] += wc * (w0 * s_M[n0][0] + w1 * s_M[n1][0]);
        Bi[1] += wc * (w0 * s_M[n0][1] + w1 * s_M[n1][1]);
        Bi[2] += wc * (w0 * s_M[n0][2] + w1 * s_M[n1][2]);
    }
    const int off = (b * 64 + i) * D + h * 3;
    if (B_vc_out) { B_vc_out[off + 0] = Bi[0]; B_vc_out[off + 1] = Bi[1]; B_vc_out[off + 2] = Bi[2]; }
    const float c_om  = 0.5f * d_sp(om_vc_raw[h]);
    const float gamma = 0.8f * d_sig(gam_vc_raw[h]);
    float so[3];
    d_s2_llg_fwd(S_in + off, Bi, c_om, gamma, so);
    S_out[off + 0] = so[0]; S_out[off + 1] = so[1]; S_out[off + 2] = so[2];
}

// V2 Prolongate Backward: Launch <<<B * H, 64>>>
__global__ void k_v4_vcycle_prolong_bwd(const float* S_in, const float* B_vc, const float* M_vc,
                                        const float* w_vc, const float* om_vc_raw, const float* gam_vc_raw,
                                        const float* g_S_out, float* g_S_llg, float* g_M_vc,
                                        float* g_wvc, float* g_omvc, float* g_gamvc, int B, int H) {
    const int bh = blockIdx.x, b = bh / H, h = bh % H, i = threadIdx.x;
    if (b >= B) return;
    const int D = 3 * H;
    __shared__ float s_M[kVcNodes][3], s_gM[kVcNodes][3], s_w[kVcChans], s_red[2][kVcChans + 2];
    if (i < kVcNodes) {
        const float* src = M_vc + (size_t(b) * kVcNodes + i) * D + h * 3;
        s_M[i][0] = src[0]; s_M[i][1] = src[1]; s_M[i][2] = src[2];
        s_gM[i][0] = 0.0f; s_gM[i][1] = 0.0f; s_gM[i][2] = 0.0f;
    }
    if (i < kVcChans) s_w[i] = w_vc[h * kVcChans + i];
    __syncthreads();

    const float c_om  = 0.5f * d_sp(om_vc_raw[h]), dcom = 0.5f * d_sig(om_vc_raw[h]);
    const float sg    = d_sig(gam_vc_raw[h]), gamma = 0.8f * sg, dgam = 0.8f * sg * (1.0f - sg);
    const int off = (b * 64 + i) * D + h * 3;
    float gs_llg[3], gBi[3] = {0.0f, 0.0f, 0.0f}, gcom_i = 0.0f, ggam_i = 0.0f;
    d_s2_llg_bwd(S_in + off, B_vc + off, c_om, gamma, g_S_out + off, gs_llg, gBi, gcom_i, ggam_i);
    g_S_llg[off + 0] = gs_llg[0]; g_S_llg[off + 1] = gs_llg[1]; g_S_llg[off + 2] = gs_llg[2];

    float gw_loc[kVcChans];
    #pragma unroll
    for (int c = 0; c < kVcChans; ++c) {
        const int n0 = d_vc_idx[i][c][0], n1 = d_vc_idx[i][c][1];
        const float w0 = d_vc_wt[i][c][0], w1 = d_vc_wt[i][c][1];
        const float mc0 = w0 * s_M[n0][0] + w1 * s_M[n1][0];
        const float mc1 = w0 * s_M[n0][1] + w1 * s_M[n1][1];
        const float mc2 = w0 * s_M[n0][2] + w1 * s_M[n1][2];
        gw_loc[c] = gBi[0] * mc0 + gBi[1] * mc1 + gBi[2] * mc2;
        const float sc0 = s_w[c] * w0;
        if (sc0 != 0.0f) {
            atomicAdd(&s_gM[n0][0], sc0 * gBi[0]);
            atomicAdd(&s_gM[n0][1], sc0 * gBi[1]);
            atomicAdd(&s_gM[n0][2], sc0 * gBi[2]);
        }
        const float sc1 = s_w[c] * w1;
        if (sc1 != 0.0f) {
            atomicAdd(&s_gM[n1][0], sc1 * gBi[0]);
            atomicAdd(&s_gM[n1][1], sc1 * gBi[1]);
            atomicAdd(&s_gM[n1][2], sc1 * gBi[2]);
        }
    }

    auto wred = [](float val) {
        for (int s = 16; s > 0; s >>= 1) val += __shfl_down_sync(0xffffffffu, val, s);
        return val;
    };
    const int wid = i >> 5, wlane = i & 31;
    float rv[kVcChans + 2];
    #pragma unroll
    for (int c = 0; c < kVcChans; ++c) rv[c] = wred(gw_loc[c]);
    rv[kVcChans + 0] = wred(gcom_i * dcom);
    rv[kVcChans + 1] = wred(ggam_i * dgam);
    if (wlane == 0) {
        for (int t = 0; t < kVcChans + 2; ++t) s_red[wid][t] = rv[t];
    }
    __syncthreads();

    if (i < kVcChans + 2) {
        const float tot = s_red[0][i] + s_red[1][i];
        if (tot != 0.0f) {
            if (i < kVcChans)          atomicAdd(&g_wvc[h * kVcChans + i], tot);
            else if (i == kVcChans)    atomicAdd(&g_omvc[h],  tot);
            else                       atomicAdd(&g_gamvc[h], tot);
        }
    }
    if (i < kVcNodes) {
        float* dst = g_M_vc + (size_t(b) * kVcNodes + i) * D + h * 3;
        dst[0] = s_gM[i][0]; dst[1] = s_gM[i][1]; dst[2] = s_gM[i][2];
    }
}

// V1 Restrict Backward: Launch <<<B, 32>>> (untied corner slots 0..5 -> g_V_rot_vc_cor, shared E/D/C 6..16 -> g_V_rot!)
__global__ void k_v4_vcycle_restrict_bwd(const float* S, const float* V_rot_vc_cor, const float* V_rot, const float* ded_feat,
                                         const float* g_M_vc, const float* g_S_llg,
                                         float* g_S_out, float* g_V_rot_vc_cor, float* g_V_rot, int B, int H) {
    const int b = blockIdx.x, h = threadIdx.x;
    if (b >= B || h >= H) return;
    const int D = 3 * H;
    const float* Sb  = S + size_t(b) * 64 * D;
    const float* dfb = ded_feat + size_t(b) * 64 * kHopfFeats;
    const float* gSi = g_S_llg + size_t(b) * 64 * D;
    float* gSo       = g_S_out + size_t(b) * 64 * D;

    int nl = 0;
    for (int sq = 0; sq < 64; ++sq) if (dfb[sq * kHopfFeats + 0] > 0.5f) ++nl;
    const float inv_l = (nl > 0) ? (1.0f / float(nl)) : 0.0f;
    const float* gm15 = g_M_vc + (size_t(b) * kVcNodes + 15) * D + h * 3;
    const float* gm16 = g_M_vc + (size_t(b) * kVcNodes + 16) * D + h * 3;
    const float gl0 = gm15[0] * inv_l, gl1 = gm15[1] * inv_l, gl2 = gm15[2] * inv_l;
    const float gg0 = gm16[0] * (1.0f / 64.0f), gg1 = gm16[1] * (1.0f / 64.0f), gg2 = gm16[2] * (1.0f / 64.0f);

    for (int sq = 0; sq < 64; ++sq) {
        const int off = sq * D + h * 3;
        float s0 = gSi[off + 0] + gg0, s1 = gSi[off + 1] + gg1, s2 = gSi[off + 2] + gg2;
        if (dfb[sq * kHopfFeats + 0] > 0.5f) { s0 += gl0; s1 += gl1; s2 += gl2; }
        gSo[off + 0] = s0; gSo[off + 1] = s1; gSo[off + 2] = s2;
    }

    float gv_loc[kNumSlots][3]{};
    for (int reg = 0; reg < kNumRegs; ++reg) {
        const int len = d_reg_len[reg];
        const float inv = 1.0f / float(len);
        const float* gmr = g_M_vc + (size_t(b) * kVcNodes + reg) * D + h * 3;
        const float gy[3] = {gmr[0] * inv, gmr[1] * inv, gmr[2] * inv};
        for (int k = 0; k < len; ++k) {
            const int sq = d_reg_sq[reg][k];
            const int sl = d_reg_slot[reg][k];
            const float* s = Sb + sq * D + h * 3;
            const float* v = (sl < kVcCorSlots) ? (V_rot_vc_cor + (sl * H + h) * 3) : (V_rot + (sl * H + h) * 3);
            float gs_tmp[3] = {0.0f, 0.0f, 0.0f};
            d_rot3_bwd_add(v, s, gy, gv_loc[sl], gs_tmp);
            gSo[sq * D + h * 3 + 0] += gs_tmp[0];
            gSo[sq * D + h * 3 + 1] += gs_tmp[1];
            gSo[sq * D + h * 3 + 2] += gs_tmp[2];
        }
    }
    for (int sl = 0; sl < kNumSlots; ++sl) {
        float* gv = (sl < kVcCorSlots) ? (g_V_rot_vc_cor + (sl * H + h) * 3) : (g_V_rot + (sl * H + h) * 3);
        if (gv_loc[sl][0] != 0.0f) atomicAdd(&gv[0], gv_loc[sl][0]);
        if (gv_loc[sl][1] != 0.0f) atomicAdd(&gv[1], gv_loc[sl][1]);
        if (gv_loc[sl][2] != 0.0f) atomicAdd(&gv[2], gv_loc[sl][2]);
    }
}

// =============================================================================
// Coalesced Fused Head-Major Exact-FP32 2-Level Kadanoff V-Cycle (ZERO d_M_vc HBM & ZERO Transposes!)
// =============================================================================
__global__ void k_v4_vcycle_fused_fwd_hm(
    const float4* __restrict__ S_in_hm, const uint64_t* __restrict__ leg_my,
    const float* __restrict__ V_rot_vc_cor, const float* __restrict__ V_rot,
    const float* __restrict__ w_vc, const float* __restrict__ om_vc_raw, const float* __restrict__ gam_vc_raw,
    float4* __restrict__ S_out_hm, float4* __restrict__ B_vc_hm, int B, int H) {
    const int bh = blockIdx.x, b = bh / H, h = bh % H, i = threadIdx.x;
    if (b >= B) return;
    const int wid = i >> 5, wlane = i & 31;

    __shared__ float s_S[64][3], s_M[kVcNodes][3], s_V[kNumSlots][3], s_w[kVcChans], s_wred[2][6];

    const size_t hm_off = size_t(bh) * 64 + i;
    const float4 sv = S_in_hm[hm_off];
    s_S[i][0] = sv.x; s_S[i][1] = sv.y; s_S[i][2] = sv.z;
    if (i < kNumSlots) {
        const float* vsrc = (i < kVcCorSlots) ? (V_rot_vc_cor + (i * H + h) * 3) : (V_rot + (i * H + h) * 3);
        s_V[i][0] = vsrc[0]; s_V[i][1] = vsrc[1]; s_V[i][2] = vsrc[2];
    }
    if (i < kVcChans) s_w[i] = w_vc[h * kVcChans + i];

    const uint64_t lm = leg_my[b];
    const float fm = ((lm >> i) & 1ULL) ? 1.0f : 0.0f;
    float lx = fm * sv.x, ly = fm * sv.y, lz = fm * sv.z;
    float gx = sv.x,      gy = sv.y,      gz = sv.z;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        lx += __shfl_down_sync(0xffffffffu, lx, s); ly += __shfl_down_sync(0xffffffffu, ly, s); lz += __shfl_down_sync(0xffffffffu, lz, s);
        gx += __shfl_down_sync(0xffffffffu, gx, s); gy += __shfl_down_sync(0xffffffffu, gy, s); gz += __shfl_down_sync(0xffffffffu, gz, s);
    }
    if (wlane == 0) {
        s_wred[wid][0] = lx; s_wred[wid][1] = ly; s_wred[wid][2] = lz;
        s_wred[wid][3] = gx; s_wred[wid][4] = gy; s_wred[wid][5] = gz;
    }
    __syncthreads();

    if (i < kNumRegs) {
        const int len = d_reg_len[i];
        const float inv = 1.0f / float(len);
        float acc[3] = {0.0f, 0.0f, 0.0f};
        for (int k = 0; k < len; ++k) {
            const int sq = d_reg_sq[i][k], sl = d_reg_slot[i][k];
            float y[3];
            d_rot3_fwd(s_V[sl], s_S[sq], y);
            acc[0] += y[0]; acc[1] += y[1]; acc[2] += y[2];
        }
        s_M[i][0] = acc[0] * inv; s_M[i][1] = acc[1] * inv; s_M[i][2] = acc[2] * inv;
    } else if (i == 15) {
        const int nl = __popcll(lm);
        const float inv = (nl > 0) ? (1.0f / float(nl)) : 0.0f;
        s_M[15][0] = (s_wred[0][0] + s_wred[1][0]) * inv;
        s_M[15][1] = (s_wred[0][1] + s_wred[1][1]) * inv;
        s_M[15][2] = (s_wred[0][2] + s_wred[1][2]) * inv;
    } else if (i == 16) {
        s_M[16][0] = (s_wred[0][3] + s_wred[1][3]) * (1.0f / 64.0f);
        s_M[16][1] = (s_wred[0][4] + s_wred[1][4]) * (1.0f / 64.0f);
        s_M[16][2] = (s_wred[0][5] + s_wred[1][5]) * (1.0f / 64.0f);
    }
    __syncthreads();

    float Bi[3] = {0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int c = 0; c < kVcChans; ++c) {
        const float wc = s_w[c];
        const int n0 = d_vc_idx[i][c][0], n1 = d_vc_idx[i][c][1];
        const float w0 = d_vc_wt[i][c][0], w1 = d_vc_wt[i][c][1];
        Bi[0] += wc * (w0 * s_M[n0][0] + w1 * s_M[n1][0]);
        Bi[1] += wc * (w0 * s_M[n0][1] + w1 * s_M[n1][1]);
        Bi[2] += wc * (w0 * s_M[n0][2] + w1 * s_M[n1][2]);
    }
    if (B_vc_hm) B_vc_hm[hm_off] = make_float4(Bi[0], Bi[1], Bi[2], 0.0f);
    const float c_om  = 0.5f * d_sp(om_vc_raw[h]);
    const float gamma = 0.8f * d_sig(gam_vc_raw[h]);
    float so[3];
    d_s2_llg_fwd(s_S[i], Bi, c_om, gamma, so);
    S_out_hm[hm_off] = make_float4(so[0], so[1], so[2], 0.0f);
}

static constexpr int kVcBwdChunk = 8;

__global__ void k_v4_vcycle_fused_bwd_hm(
    const float4* __restrict__ S_in_hm, const float4* __restrict__ B_vc_hm,
    const uint64_t* __restrict__ leg_my,
    const float* __restrict__ V_rot_vc_cor, const float* __restrict__ V_rot,
    const float* __restrict__ w_vc, const float* __restrict__ om_vc_raw, const float* __restrict__ gam_vc_raw,
    float4* g_S_hm,
    float* __restrict__ g_V_rot_vc_cor, float* __restrict__ g_V_rot,
    float* __restrict__ g_wvc, float* __restrict__ g_omvc, float* __restrict__ g_gamvc,
    int B, int H) {
    const int cid = blockIdx.x / H, h = blockIdx.x % H, i = threadIdx.x;
    const int b0 = cid * kVcBwdChunk, b1 = min(B, b0 + kVcBwdChunk);
    if (b0 >= B) return;
    const int wid = i >> 5, wlane = i & 31;

    __shared__ float s_S[64][3], s_gB[64][3], s_M[kVcNodes][3], s_gM[kVcNodes][3];
    __shared__ float s_V[kNumSlots][3], s_w[kVcChans];
    __shared__ float s_red[2][5], s_red2[2][5], s_gw_acc[kVcChans + 2], s_wred[2][6];

    if (i < kNumSlots) {
        const float* vsrc = (i < kVcCorSlots) ? (V_rot_vc_cor + (i * H + h) * 3) : (V_rot + (i * H + h) * 3);
        s_V[i][0] = vsrc[0]; s_V[i][1] = vsrc[1]; s_V[i][2] = vsrc[2];
    }
    if (i < kVcChans)     s_w[i] = w_vc[h * kVcChans + i];
    if (i < kVcChans + 2) s_gw_acc[i] = 0.0f;
    __syncthreads();

    const float c_om  = 0.5f * d_sp(om_vc_raw[h]), dcom = 0.5f * d_sig(om_vc_raw[h]);
    const float sg    = d_sig(gam_vc_raw[h]), gamma = 0.8f * sg, dgam = 0.8f * sg * (1.0f - sg);
    float gv_acc[3] = {0.0f, 0.0f, 0.0f};

    auto wred = [](float val) {
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) val += __shfl_down_sync(0xffffffffu, val, s);
        return val;
    };

    for (int b = b0; b < b1; ++b) {
        const size_t hm_off = size_t(b * H + h) * 64 + i;
        const float4 sv = S_in_hm[hm_off], bv = B_vc_hm[hm_off], gso = g_S_hm[hm_off];
        s_S[i][0] = sv.x; s_S[i][1] = sv.y; s_S[i][2] = sv.z;

        const uint64_t lm = leg_my[b];
        const bool is_m = ((lm >> i) & 1ULL) != 0ULL;
        const float fm = is_m ? 1.0f : 0.0f;
        float lx = wred(fm * sv.x), ly = wred(fm * sv.y), lz = wred(fm * sv.z);
        float gx = wred(sv.x),      gy = wred(sv.y),      gz = wred(sv.z);
        if (wlane == 0) {
            s_wred[wid][0] = lx; s_wred[wid][1] = ly; s_wred[wid][2] = lz;
            s_wred[wid][3] = gx; s_wred[wid][4] = gy; s_wred[wid][5] = gz;
        }

        const float sv_a[3]  = {sv.x, sv.y, sv.z};
        const float bv_a[3]  = {bv.x, bv.y, bv.z};
        const float gso_a[3] = {gso.x, gso.y, gso.z};
        float gs_llg[3], gBi[3] = {0.0f, 0.0f, 0.0f}, gcom_i = 0.0f, ggam_i = 0.0f;
        d_s2_llg_bwd(sv_a, bv_a, c_om, gamma, gso_a, gs_llg, gBi, gcom_i, ggam_i);
        s_gB[i][0] = gBi[0]; s_gB[i][1] = gBi[1]; s_gB[i][2] = gBi[2];
        const float gb_sx = wred(gBi[0]), gb_sy = wred(gBi[1]), gb_sz = wred(gBi[2]);
        const float r_om  = wred(gcom_i * dcom), r_gm = wred(ggam_i * dgam);
        if (wlane == 0) {
            s_red2[wid][0] = gb_sx; s_red2[wid][1] = gb_sy; s_red2[wid][2] = gb_sz;
            s_red2[wid][3] = r_om;  s_red2[wid][4] = r_gm;
        }
        __syncthreads();

        const int nl = __popcll(lm);
        const float inv_l = (nl > 0) ? (1.0f / float(nl)) : 0.0f;
        const float sum_gb0 = s_red2[0][0] + s_red2[1][0];
        const float sum_gb1 = s_red2[0][1] + s_red2[1][1];
        const float sum_gb2 = s_red2[0][2] + s_red2[1][2];

        if (i < kNumRegs) {
            const int len = d_reg_len[i];
            const float inv = 1.0f / float(len);
            float acc[3] = {0.0f, 0.0f, 0.0f};
            for (int k = 0; k < len; ++k) {
                const int sq = d_reg_sq[i][k], sl = d_reg_slot[i][k];
                float y[3];
                d_rot3_fwd(s_V[sl], s_S[sq], y);
                acc[0] += y[0]; acc[1] += y[1]; acc[2] += y[2];
            }
            s_M[i][0] = acc[0] * inv; s_M[i][1] = acc[1] * inv; s_M[i][2] = acc[2] * inv;

            float gm0 = 0.0f, gm1 = 0.0f, gm2 = 0.0f;
            const int p0 = d_vc_rev_off[i], p1 = d_vc_rev_off[i + 1];
            for (int p = p0; p < p1; ++p) {
                const int sq = d_vc_rev_sq[p], ch = d_vc_rev_ch[p];
                const float sc = s_w[ch] * d_vc_rev_wt[p];
                gm0 += sc * s_gB[sq][0];
                gm1 += sc * s_gB[sq][1];
                gm2 += sc * s_gB[sq][2];
            }
            s_gM[i][0] = gm0 * inv; s_gM[i][1] = gm1 * inv; s_gM[i][2] = gm2 * inv;
        } else if (i == 15) {
            s_M[15][0] = (s_wred[0][0] + s_wred[1][0]) * inv_l;
            s_M[15][1] = (s_wred[0][1] + s_wred[1][1]) * inv_l;
            s_M[15][2] = (s_wred[0][2] + s_wred[1][2]) * inv_l;
            const float sc = s_w[5] * inv_l;
            s_gM[15][0] = sum_gb0 * sc; s_gM[15][1] = sum_gb1 * sc; s_gM[15][2] = sum_gb2 * sc;
        } else if (i == 16) {
            s_M[16][0] = (s_wred[0][3] + s_wred[1][3]) * (1.0f / 64.0f);
            s_M[16][1] = (s_wred[0][4] + s_wred[1][4]) * (1.0f / 64.0f);
            s_M[16][2] = (s_wred[0][5] + s_wred[1][5]) * (1.0f / 64.0f);
            const float sc = s_w[6] * (1.0f / 64.0f);
            s_gM[16][0] = sum_gb0 * sc; s_gM[16][1] = sum_gb1 * sc; s_gM[16][2] = sum_gb2 * sc;
        }
        if (i == 17) s_gw_acc[kVcChans + 0] += s_red2[0][3] + s_red2[1][3];
        if (i == 18) s_gw_acc[kVcChans + 1] += s_red2[0][4] + s_red2[1][4];
        __syncthreads();

        float gw_loc[5];
        #pragma unroll
        for (int c = 0; c < 5; ++c) {
            const int n0 = d_vc_idx[i][c][0], n1 = d_vc_idx[i][c][1];
            const float w0 = d_vc_wt[i][c][0], w1 = d_vc_wt[i][c][1];
            const float mc0 = w0 * s_M[n0][0] + w1 * s_M[n1][0];
            const float mc1 = w0 * s_M[n0][1] + w1 * s_M[n1][1];
            const float mc2 = w0 * s_M[n0][2] + w1 * s_M[n1][2];
            gw_loc[c] = wred(gBi[0] * mc0 + gBi[1] * mc1 + gBi[2] * mc2);
        }
        if (wlane == 0) {
            #pragma unroll
            for (int c = 0; c < 5; ++c) s_red[wid][c] = gw_loc[c];
        }

        float s0 = gs_llg[0] + s_gM[16][0];
        float s1 = gs_llg[1] + s_gM[16][1];
        float s2 = gs_llg[2] + s_gM[16][2];
        if (is_m) { s0 += s_gM[15][0]; s1 += s_gM[15][1]; s2 += s_gM[15][2]; }
        const int rcnt = d_sq_rev_cnt[i];
        for (int k = 0; k < rcnt; ++k) {
            const int reg = d_sq_rev_reg[i][k], sl = d_sq_rev_sl[i][k];
            float gv_ign[3] = {0.0f, 0.0f, 0.0f}, gs_tmp[3] = {0.0f, 0.0f, 0.0f};
            d_rot3_bwd_add(s_V[sl], sv_a, s_gM[reg], gv_ign, gs_tmp);
            s0 += gs_tmp[0]; s1 += gs_tmp[1]; s2 += gs_tmp[2];
        }
        g_S_hm[hm_off] = make_float4(s0, s1, s2, 0.0f);

        if (i < kNumSlots) {
            const int p0 = d_sl_rev_off[i], p1 = d_sl_rev_off[i + 1];
            for (int p = p0; p < p1; ++p) {
                const int sq = d_sl_rev_sq[p], reg = d_sl_rev_reg[p];
                float gs_ign[3] = {0.0f, 0.0f, 0.0f};
                d_rot3_bwd_add(s_V[i], s_S[sq], s_gM[reg], gv_acc, gs_ign);
            }
        }
        __syncthreads();
        if (i < 5)       s_gw_acc[i] += s_red[0][i] + s_red[1][i];
        else if (i < 7)  s_gw_acc[i] += sum_gb0 * s_M[10 + i][0] + sum_gb1 * s_M[10 + i][1] + sum_gb2 * s_M[10 + i][2];
    }

    if (i < kVcChans + 2) {
        const float tot = s_gw_acc[i];
        if (tot != 0.0f) {
            if (i < kVcChans)       atomicAdd(&g_wvc[h * kVcChans + i], tot);
            else if (i == kVcChans) atomicAdd(&g_omvc[h],  tot);
            else                    atomicAdd(&g_gamvc[h], tot);
        }
    }
    if (i < kNumSlots) {
        float* gv = (i < kVcCorSlots) ? (g_V_rot_vc_cor + (i * H + h) * 3) : (g_V_rot + (i * H + h) * 3);
        if (gv_acc[0] != 0.0f) atomicAdd(&gv[0], gv_acc[0]);
        if (gv_acc[1] != 0.0f) atomicAdd(&gv[1], gv_acc[1]);
        if (gv_acc[2] != 0.0f) atomicAdd(&gv[2], gv_acc[2]);
    }
}

// =============================================================================
// Kadanoff SO(3) Parallel-Transport Block-Spin Readout Kernels (R1, R2, R3)
// =============================================================================
// R1 Forward: Launch <<<B, 32>>> (1 thread per head h < H; drops dead C_spin!)
__global__ void k_v4_kadanoff_fwd(const float* S, const float* V_rot,
                                  float* M_reg, float* M_glb, int B, int H) {
    const int b = blockIdx.x, h = threadIdx.x;
    if (b >= B || h >= H) return;
    const int D = 3 * H;
    const float* Sb = S + size_t(b) * 64 * D;

    // 1. Global mean for head h
    float gm[3] = {0.0f, 0.0f, 0.0f};
    for (int sq = 0; sq < 64; ++sq) {
        const float* s = Sb + sq * D + h * 3;
        gm[0] += s[0]; gm[1] += s[1]; gm[2] += s[2];
    }
    M_glb[b * D + h * 3 + 0] = gm[0] * (1.0f / 64.0f);
    M_glb[b * D + h * 3 + 1] = gm[1] * (1.0f / 64.0f);
    M_glb[b * D + h * 3 + 2] = gm[2] * (1.0f / 64.0f);

    // 2. 15 De-Crowded Kadanoff regions (4 Q_in + 4 Q_out + 4 E + 2 D + 1 C0) via exact Cayley SO(3)
    for (int reg = 0; reg < kNumRegs; ++reg) {
        const int len = d_reg_len[reg];
        const float inv = 1.0f / float(len);
        float acc[3] = {0.0f, 0.0f, 0.0f};
        for (int k = 0; k < len; ++k) {
            const int sq = d_reg_sq[reg][k];
            const int sl = d_reg_slot[reg][k];
            const float* s = Sb + sq * D + h * 3;
            const float* v = V_rot + (sl * H + h) * 3;
            float y[3];
            d_rot3_fwd(v, s, y);
            acc[0] += y[0]; acc[1] += y[1]; acc[2] += y[2];
        }
        float* dst = M_reg + (size_t(b) * kNumRegs + reg) * D + h * 3;
        dst[0] = acc[0] * inv; dst[1] = acc[1] * inv; dst[2] = acc[2] * inv;
    }
}

// R1 Backward: Launch <<<B, 32>>> (1 thread per head h < H)
__global__ void k_v4_kadanoff_bwd(const float* S, const float* V_rot,
                                  const float* g_M_reg_in, const float* g_M_glb,
                                  float* g_S_add, float* g_V_rot, int B, int H) {
    const int b = blockIdx.x, h = threadIdx.x;
    if (b >= B || h >= H) return;
    const int D = 3 * H;
    const float* Sb = S + size_t(b) * 64 * D;
    float* gSb = g_S_add + size_t(b) * 64 * D;

    // Backprop from M_glb into g_S_add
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

    // Backprop from 15 Kadanoff regions through Cayley SO(3) rotors into g_S_add and g_V_rot
    float gv_loc[kNumSlots][3]{};
    for (int reg = 0; reg < kNumRegs; ++reg) {
        const int len = d_reg_len[reg];
        const float inv = 1.0f / float(len);
        const float* gsrc = g_M_reg_in + (size_t(b) * kNumRegs + reg) * D + h * 3;
        const float gy[3] = {gsrc[0] * inv, gsrc[1] * inv, gsrc[2] * inv};
        for (int k = 0; k < len; ++k) {
            const int sq = d_reg_sq[reg][k];
            const int sl = d_reg_slot[reg][k];
            const float* s = Sb + sq * D + h * 3;
            const float* v = V_rot + (sl * H + h) * 3;
            float gs_tmp[3] = {0.0f, 0.0f, 0.0f};
            d_rot3_bwd_add(v, s, gy, gv_loc[sl], gs_tmp);
            gSb[sq * D + h * 3 + 0] += gs_tmp[0];
            gSb[sq * D + h * 3 + 1] += gs_tmp[1];
            gSb[sq * D + h * 3 + 2] += gs_tmp[2];
        }
    }
    for (int sl = 0; sl < kNumSlots; ++sl) {
        for (int q = 0; q < 3; ++q) {
            if (gv_loc[sl][q] != 0.0f) atomicAdd(&g_V_rot[(sl * H + h) * 3 + q], gv_loc[sl][q]);
        }
    }
}

// Pre-macro ||M_raw|| spin-coherence norms (4 head-groups x {Q_in, Q_out, Edge, Diag} = 16d, exact D4 invariant!). Launch <<<B, 32>>>
__global__ void k_v4_mnorm_fwd(const float* M_raw, float* M_norm, int B, int H, int mnorm_grp) {
    const int b = blockIdx.x, h = threadIdx.x;
    if (b >= B) return;
    __shared__ float s_mn[4][kMaxH];
    if (h < H) {
        const int D = 3 * H;
        auto norm3 = [&](int reg) {
            const float* p = M_raw + (size_t(b) * kNumRegs + reg) * D + h * 3;
            return sqrtf(p[0]*p[0] + p[1]*p[1] + p[2]*p[2] + 1e-8f);
        };
        float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f;
        for (int c = 0; c < 4; ++c) {
            n0 += norm3(c);
            n1 += norm3(4 + c);
            n2 += norm3(8 + c);
        }
        const float n3 = norm3(12) + norm3(13);
        s_mn[0][h] = n0 * 0.25f;
        s_mn[1][h] = n1 * 0.25f;
        s_mn[2][h] = n2 * 0.25f;
        s_mn[3][h] = n3 * 0.50f;
    }
    __syncthreads();
    if (h < mnorm_grp) {
        const int gsize = H / mnorm_grp;
        const float inv_g = 1.0f / float(gsize);
        float* dst = M_norm + size_t(b) * (4 * mnorm_grp);
        for (int t = 0; t < 4; ++t) {
            float acc = 0.0f;
            for (int k = 0; k < gsize; ++k) acc += s_mn[t][h * gsize + k];
            dst[t * mnorm_grp + h] = acc * inv_g;
        }
    }
}

__global__ void k_v4_mnorm_bwd(const float* M_raw, const float* g_M_norm, float* g_M_raw_add, int B, int H, int mnorm_grp) {
    const int b = blockIdx.x, h = threadIdx.x;
    if (b >= B || h >= H) return;
    const int D = 3 * H, gsize = H / mnorm_grp, grp = h / gsize;
    const float inv_g = 1.0f / float(gsize);
    const float* gmn = g_M_norm + size_t(b) * (4 * mnorm_grp);
    const float g0 = gmn[0 * mnorm_grp + grp] * (0.25f * inv_g);
    const float g1 = gmn[1 * mnorm_grp + grp] * (0.25f * inv_g);
    const float g2 = gmn[2 * mnorm_grp + grp] * (0.25f * inv_g);
    const float g3 = gmn[3 * mnorm_grp + grp] * (0.50f * inv_g);
    auto add_grad = [&](int reg, float gsc) {
        const size_t off = (size_t(b) * kNumRegs + reg) * D + h * 3;
        const float* p = M_raw + off;
        const float inv = rsqrtf(p[0]*p[0] + p[1]*p[1] + p[2]*p[2] + 1e-8f) * gsc;
        float* dst = g_M_raw_add + off;
        dst[0] += p[0] * inv; dst[1] += p[1] * inv; dst[2] += p[2] * inv;
    };
    for (int c = 0; c < 4; ++c) {
        add_grad(c, g0);
        add_grad(4 + c, g1);
        add_grad(8 + c, g2);
    }
    add_grad(12, g3);
    add_grad(13, g3);
}

// Factorized Macro Orbit Bias: E_macro[h, o] = b[o] + sum_r U[h, r] * V[r, o] (for H3 emacro_rank=8!)
__global__ void k_v4_emacro_factor_fwd(const float* b, const float* U, const float* V, float* E_out, int H, int R) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H * kMacroOrbs) return;
    const int h = idx / kMacroOrbs, o = idx % kMacroOrbs;
    float s = b[o];
    for (int r = 0; r < R; ++r) s += U[h * R + r] * V[r * kMacroOrbs + o];
    E_out[idx] = s;
}
__global__ void k_v4_emacro_factor_bwd(const float* gE, const float* U, const float* V,
                                       float* gb, float* gU, float* gV, int H, int R) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < kMacroOrbs) {
        float s = 0.0f;
        for (int h = 0; h < H; ++h) s += gE[h * kMacroOrbs + idx];
        gb[idx] += s;
    }
    if (idx < H * R) {
        const int h = idx / R, r = idx % R;
        float s = 0.0f;
        for (int o = 0; o < kMacroOrbs; ++o) s += gE[h * kMacroOrbs + o] * V[r * kMacroOrbs + o];
        gU[idx] += s;
    }
    if (idx < R * kMacroOrbs) {
        const int r = idx / kMacroOrbs, o = idx % kMacroOrbs;
        float s = 0.0f;
        for (int h = 0; h < H; ++h) s += U[h * R + r] * gE[h * kMacroOrbs + o];
        gV[idx] += s;
    }
}

// =============================================================================
// Mars v4: Open 15-Region Macro-Spinor LLG PDE (Naked Right Before Thin Heads!)
// =============================================================================

// Init M_0[b, reg, h] = normalize(M_reg_raw[b, reg, h] + M_type_bias[type(reg), h]) on S^2. Launch <<<B, 32>>>
__global__ void k_v3_macro_init_fwd(const float* M_raw, const float* M_type, float* M0_out, int B, int H) {
    const int b = blockIdx.x, h = threadIdx.x;
    if (b >= B || h >= H) return;
    const int D = 3 * H;
    for (int r = 0; r < kNumRegs; ++r) {
        const int rt = d_reg_type[r];
        const float* src = M_raw + (size_t(b) * kNumRegs + r) * D + h * 3;
        const float* tb  = M_type + (rt * H + h) * 3;
        const float x = src[0] + tb[0], y = src[1] + tb[1], z = src[2] + tb[2];
        const float inv = rsqrtf(x*x + y*y + z*z + 1e-10f);
        float* dst = M0_out + (size_t(b) * kNumRegs + r) * D + h * 3;
        dst[0] = x * inv; dst[1] = y * inv; dst[2] = z * inv;
    }
}

__global__ void k_v3_macro_init_bwd(const float* M_raw, const float* M_type, const float* M0,
                                    const float* g_M0, float* g_M_raw_add, float* g_M_type, int B, int H) {
    const int b = blockIdx.x, h = threadIdx.x;
    if (b >= B || h >= H) return;
    const int D = 3 * H;
    float gtb[kRegTypes][3]{};
    for (int r = 0; r < kNumRegs; ++r) {
        const int rt = d_reg_type[r];
        const size_t off = (size_t(b) * kNumRegs + r) * D + h * 3;
        const float* src = M_raw + off;
        const float* tb  = M_type + (rt * H + h) * 3;
        const float x = src[0] + tb[0], y = src[1] + tb[1], z = src[2] + tb[2];
        const float inv = rsqrtf(x*x + y*y + z*z + 1e-10f);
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
        atomicAdd(&g_M_type[(rt * H + h) * 3 + 0], gtb[rt][0]);
        atomicAdd(&g_M_type[(rt * H + h) * 3 + 1], gtb[rt][1]);
        atomicAdd(&g_M_type[(rt * H + h) * 3 + 2], gtb[rt][2]);
    }
}

// 15-Node Macro-Spinor Attention + Native S^2 LLG Forward. Launch <<<B * H, 32>>> (1 thread per node i < 15!)
__global__ void k_v3_macro_attn_fwd(const float* M_in, const float* M_qk, const float* V_scale, const float* r_V,
                                    const float* E_macro, const float* beta_raw, const float* omega_raw, const float* gamma_raw,
                                    float* M_mid, float* B_attn, int B, int H) {
    const int bh = blockIdx.x, b = bh / H, h = bh % H, i = threadIdx.x;
    if (b >= B) return;
    const int D = 3 * H;
    __shared__ float s_M[kNumRegs][3], s_mq[9], s_vm[9];
    if (i < kNumRegs) {
        const float* src = M_in + (size_t(b) * kNumRegs + i) * D + h * 3;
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
    __syncthreads();
    if (i >= kNumRegs) return;

    const float beta  = 0.1f + 9.9f * d_sig(beta_raw[h]);
    const float c_om  = 0.5f * d_sp(omega_raw[h]);
    const float gamma = 0.8f * d_sig(gamma_raw[h]);
    const float mi0 = s_M[i][0], mi1 = s_M[i][1], mi2 = s_M[i][2];
    const float qi0 = s_mq[0]*mi0 + s_mq[1]*mi1 + s_mq[2]*mi2;
    const float qi1 = s_mq[3]*mi0 + s_mq[4]*mi1 + s_mq[5]*mi2;
    const float qi2 = s_mq[6]*mi0 + s_mq[7]*mi1 + s_mq[8]*mi2;
    const float* eh = E_macro + h * kMacroOrbs;

    float z[kNumRegs], mx = -1e30f;
    for (int j = 0; j < kNumRegs; ++j) {
        const float v = beta * (qi0*s_M[j][0] + qi1*s_M[j][1] + qi2*s_M[j][2]) + eh[d_macro_orb[i][j]];
        z[j] = v;
        if (v > mx) mx = v;
    }
    float sm = 0.0f, u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
    for (int j = 0; j < kNumRegs; ++j) {
        const float w = expf(z[j] - mx);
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
    const size_t off = (size_t(b) * kNumRegs + i) * D + h * 3;
    if (B_attn) { B_attn[off] = Bi[0]; B_attn[off + 1] = Bi[1]; B_attn[off + 2] = Bi[2]; }
    const float s_in[3] = {mi0, mi1, mi2};
    float so[3];
    d_s2_llg_fwd(s_in, Bi, c_om, gamma, so);
    M_mid[off] = so[0]; M_mid[off + 1] = so[1]; M_mid[off + 2] = so[2];
}

// 15-Node Macro-Spinor Attention Backward. Launch <<<B * H, 32>>> (1 thread per node i < 15!)
__global__ void k_v3_macro_attn_bwd(const float* M_in, const float* B_attn,
                                    const float* M_qk, const float* V_scale, const float* r_V,
                                    const float* E_macro, const float* beta_raw, const float* omega_raw, const float* gamma_raw,
                                    const float* g_M_mid, float* g_M_in,
                                    float* g_Mqk, float* g_Vscale, float* g_rV, float* g_Emacro,
                                    float* g_beta, float* g_omega, float* g_gamma, int B, int H) {
    const int bh = blockIdx.x, b = bh / H, h = bh % H, i = threadIdx.x;
    if (b >= B) return;
    const int D = 3 * H;
    __shared__ float s_M[kNumRegs][3], s_Q[kNumRegs][3], s_gU[kNumRegs][3], s_P[kNumRegs][kNumRegs], s_gS[kNumRegs][kNumRegs];
    __shared__ float s_mq[9], s_rv[3];

    if (i < 9) s_mq[i] = M_qk[h * 9 + i];
    if (i < 3) s_rv[i] = r_V[h * 3 + i];
    if (i < kNumRegs) {
        const float* src = M_in + (size_t(b) * kNumRegs + i) * D + h * 3;
        s_M[i][0] = src[0]; s_M[i][1] = src[1]; s_M[i][2] = src[2];
    }
    __syncthreads();

    const float sig_b = d_sig(beta_raw[h]), beta = 0.1f + 9.9f * sig_b, db_dr = 9.9f * sig_b * (1.0f - sig_b);
    const float c_om  = 0.5f * d_sp(omega_raw[h]), dcom_dr = 0.5f * d_sig(omega_raw[h]);
    const float sig_g = d_sig(gamma_raw[h]), gamma = 0.8f * sig_g, dg_dr = 0.8f * sig_g * (1.0f - sig_g);
    const float vs    = V_scale[h];
    const float* eh   = E_macro + h * kMacroOrbs;

    float gs_llg[3] = {0, 0, 0};
    float g_om_loc = 0.0f, g_gam_loc = 0.0f, g_vs_loc = 0.0f, g_rv_loc[3] = {0, 0, 0};
    float g_beta_loc = 0.0f, g_mq_loc[9]{};

    if (i < kNumRegs) {
        const size_t off = (size_t(b) * kNumRegs + i) * D + h * 3;
        const float mi[3] = {s_M[i][0], s_M[i][1], s_M[i][2]};
        const float Bi[3] = {B_attn[off], B_attn[off + 1], B_attn[off + 2]};
        const float gm[3] = {g_M_mid[off], g_M_mid[off + 1], g_M_mid[off + 2]};
        float gB[3] = {0, 0, 0}, gcom_i = 0.0f, ggam_i = 0.0f;
        d_s2_llg_bwd(mi, Bi, c_om, gamma, gm, gs_llg, gB, gcom_i, ggam_i);
        g_om_loc  = gcom_i * dcom_dr;
        g_gam_loc = ggam_i * dg_dr;

        const float qi0 = s_mq[0]*mi[0] + s_mq[1]*mi[1] + s_mq[2]*mi[2];
        const float qi1 = s_mq[3]*mi[0] + s_mq[4]*mi[1] + s_mq[5]*mi[2];
        const float qi2 = s_mq[6]*mi[0] + s_mq[7]*mi[1] + s_mq[8]*mi[2];
        s_Q[i][0] = qi0; s_Q[i][1] = qi1; s_Q[i][2] = qi2;

        float z[kNumRegs], mx = -1e30f;
        for (int j = 0; j < kNumRegs; ++j) {
            const float v = beta * (qi0*s_M[j][0] + qi1*s_M[j][1] + qi2*s_M[j][2]) + eh[d_macro_orb[i][j]];
            z[j] = v; if (v > mx) mx = v;
        }
        float sm = 0.0f, u[3] = {0, 0, 0};
        for (int j = 0; j < kNumRegs; ++j) {
            const float w = expf(z[j] - mx);
            s_P[i][j] = w; sm += w;
        }
        const float inv_sm = 1.0f / sm;
        for (int j = 0; j < kNumRegs; ++j) {
            s_P[i][j] *= inv_sm;
            u[0] += s_P[i][j] * s_M[j][0]; u[1] += s_P[i][j] * s_M[j][1]; u[2] += s_P[i][j] * s_M[j][2];
        }
        float ru[3];
        d_rot3_fwd(s_rv, u, ru);
        g_vs_loc = gB[0]*ru[0] + gB[1]*ru[1] + gB[2]*ru[2];
        const float gB_vs[3] = {gB[0] * vs, gB[1] * vs, gB[2] * vs};
        float gU[3] = {0, 0, 0};
        d_rot3_bwd_add(s_rv, u, gB_vs, g_rv_loc, gU);
        s_gU[i][0] = gU[0]; s_gU[i][1] = gU[1]; s_gU[i][2] = gU[2];

        float s_dp = 0.0f, dots[kNumRegs];
        for (int j = 0; j < kNumRegs; ++j) {
            dots[j] = gU[0]*s_M[j][0] + gU[1]*s_M[j][1] + gU[2]*s_M[j][2];
            s_dp += s_P[i][j] * dots[j];
        }
        for (int j = 0; j < kNumRegs; ++j) {
            const float gs = s_P[i][j] * (dots[j] - s_dp);
            s_gS[i][j] = gs;
            atomicAdd(&g_Emacro[h * kMacroOrbs + d_macro_orb[i][j]], gs);
            const float qdot = qi0*s_M[j][0] + qi1*s_M[j][1] + qi2*s_M[j][2];
            g_beta_loc += gs * qdot * db_dr;
            const float gsb = gs * beta;
            for (int a = 0; a < 3; ++a)
                for (int c = 0; c < 3; ++c)
                    g_mq_loc[a * 3 + c] += gsb * s_M[j][a] * mi[c];
        }
    }
    __syncthreads();

    if (i < kNumRegs) {
        float gmi0 = gs_llg[0], gmi1 = gs_llg[1], gmi2 = gs_llg[2];
        for (int j = 0; j < kNumRegs; ++j) {
            // From u_j = sum_k P[j][k] M[k]
            const float pji = s_P[j][i];
            gmi0 += pji * s_gU[j][0]; gmi1 += pji * s_gU[j][1]; gmi2 += pji * s_gU[j][2];
            // From Q_i = M_qk M_i in score[i][j]
            const float gsij_b = s_gS[i][j] * beta;
            const float mj0 = s_M[j][0], mj1 = s_M[j][1], mj2 = s_M[j][2];
            gmi0 += gsij_b * (s_mq[0]*mj0 + s_mq[3]*mj1 + s_mq[6]*mj2);
            gmi1 += gsij_b * (s_mq[1]*mj0 + s_mq[4]*mj1 + s_mq[7]*mj2);
            gmi2 += gsij_b * (s_mq[2]*mj0 + s_mq[5]*mj1 + s_mq[8]*mj2);
            // From K_i = M_i in score[j][i]
            const float gsji_b = s_gS[j][i] * beta;
            gmi0 += gsji_b * s_Q[j][0]; gmi1 += gsji_b * s_Q[j][1]; gmi2 += gsji_b * s_Q[j][2];
        }
        const size_t off = (size_t(b) * kNumRegs + i) * D + h * 3;
        g_M_in[off] = gmi0; g_M_in[off + 1] = gmi1; g_M_in[off + 2] = gmi2;
    }

    // Warp-reduce scalar/small-vector parameter grads across all 15 active lanes -> 1 atomicAdd per (b, h)!
    auto wred = [](float v) {
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        return v;
    };
    g_om_loc   = wred(g_om_loc);
    g_gam_loc  = wred(g_gam_loc);
    g_vs_loc   = wred(g_vs_loc);
    g_beta_loc = wred(g_beta_loc);
    for (int q = 0; q < 3; ++q) g_rv_loc[q] = wred(g_rv_loc[q]);
    for (int q = 0; q < 9; ++q) g_mq_loc[q] = wred(g_mq_loc[q]);
    if (i == 0) {
        atomicAdd(&g_omega[h],  g_om_loc);
        atomicAdd(&g_gamma[h],  g_gam_loc);
        atomicAdd(&g_Vscale[h], g_vs_loc);
        atomicAdd(&g_beta[h],   g_beta_loc);
        for (int q = 0; q < 3; ++q) atomicAdd(&g_rV[h * 3 + q], g_rv_loc[q]);
        for (int q = 0; q < 9; ++q) atomicAdd(&g_Mqk[h * 9 + q], g_mq_loc[q]);
    }
}

// Broadcast-add phase magnetic field (ax_phi[b, r]) into macro ax[b, reg, r]. Launch <<<(B*15*R_ax_m+255)/256, 256>>>
__global__ void k_v3_macro_add_phi_fwd(float* ax, const float* ax_phi, int B, int R_ax_m) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = B * kNumRegs * R_ax_m;
    if (idx >= tot) return;
    const int r = idx % R_ax_m;
    const int b = idx / (kNumRegs * R_ax_m);
    ax[idx] += ax_phi[b * R_ax_m + r];
}

__global__ void k_v3_macro_add_phi_bwd(const float* g_ax, float* g_ax_phi, int B, int R_ax_m) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * R_ax_m) return;
    const int b = idx / R_ax_m, r = idx % R_ax_m;
    float sm = 0.0f;
    for (int reg = 0; reg < kNumRegs; ++reg) sm += g_ax[(b * kNumRegs + reg) * R_ax_m + r];
    g_ax_phi[idx] += sm;
}

// Macro-Spinor Reaction Native S^2 LLG on B*15*H spinors.
__global__ void k_v3_macro_mix_llg_fwd(const float* M_mid, const float* B_mix,
                                       const float* omega_raw, const float* gamma_raw,
                                       float* M_out, int B, int H) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = B * kNumRegs * H;
    if (idx >= tot) return;
    const int h = idx % H;
    const float c_om  = 0.5f * d_sp(omega_raw[h]);
    const float gamma = 0.8f * d_sig(gamma_raw[h]);
    const size_t off = size_t(idx) * 3;
    float so[3];
    d_s2_llg_fwd(M_mid + off, B_mix + off, c_om, gamma, so);
    M_out[off] = so[0]; M_out[off + 1] = so[1]; M_out[off + 2] = so[2];
}

__global__ void k_v3_macro_mix_llg_bwd(const float* M_mid, const float* B_mix,
                                       const float* omega_raw, const float* gamma_raw,
                                       const float* g_M_out, float* g_M_mid, float* g_B_mix,
                                       float* g_omega, float* g_gamma, int B, int H) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = B * kNumRegs * H;
    if (idx >= tot) return;
    const int h = idx % H;
    const float c_om = 0.5f * d_sp(omega_raw[h]), dcom_dr = 0.5f * d_sig(omega_raw[h]);
    const float sig_g = d_sig(gamma_raw[h]), gamma = 0.8f * sig_g, dg_dr = 0.8f * sig_g * (1.0f - sig_g);
    const size_t off = size_t(idx) * 3;
    float gsm[3] = {0.0f, 0.0f, 0.0f}, gbm[3] = {0.0f, 0.0f, 0.0f}, gcom = 0.0f, ggam = 0.0f;
    d_s2_llg_bwd(M_mid + off, B_mix + off, c_om, gamma, g_M_out + off, gsm, gbm, gcom, ggam);
    g_M_mid[off] = gsm[0]; g_M_mid[off + 1] = gsm[1]; g_M_mid[off + 2] = gsm[2];
    g_B_mix[off] = gbm[0]; g_B_mix[off + 1] = gbm[1]; g_B_mix[off + 2] = gbm[2];
    atomicAdd(&g_omega[h], gcom * dcom_dr);
    atomicAdd(&g_gamma[h], ggam * dg_dr);
}

// Unified Mars v4 Value Readout on M_final (val_mode 0=decoup ZERO-MLP, 1=V_thin+FiLM-SiLU, 2=ZERO-MLP mean+std, 3=H4 mean+std+mnorm decoup+val-FiLM). Launch <<<B, 64>>>
__global__ void k_v4_val_head_fwd(const float* M_fin, const float* M_glb, const float* M_norm, const float* phase_phi,
                                  int H, int mnorm_dim, int R_v, int R_m, int val_mode,
                                  const float* V_thin, const float* V_mar, const float* W_vp, const float* W_mp,
                                  const float* W_vphi, const float* b_v2,
                                  const float* W_mphi, const float* b_m2,
                                  const float* W_vfg, const float* W_vfb, const float* W_v2r, const float* W_m2r,
                                  float* val_out, float* mar_out, float* u_val_out) {
    const int b = blockIdx.x, tid = threadIdx.x;
    const int D = 3 * H;
    const bool has_std   = (val_mode == 2 || val_mode == 3);
    const bool has_mnorm = (val_mode != 2);
    const bool has_vmar  = (val_mode == 0 || val_mode == 3);
    const bool has_vfilm = (val_mode == 1 || val_mode == 3);
    const bool has_mfilm = (val_mode == 1);
    const int mnorm_off  = has_std ? (9 * D) : (6 * D);
    const int val_feat   = mnorm_off + (has_mnorm ? mnorm_dim : 0);
    __shared__ float s_z[kMaxValFeat], s_uv[kMaxRv], s_um[kMaxRv], s_phi[kPhaseDim];
    if (tid < kPhaseDim) s_phi[tid] = phase_phi[b * kPhaseDim + tid];
    for (int d = tid; d < D; d += 64) {
        const float* mb = M_fin + size_t(b) * kNumRegs * D;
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
                const float d0 = mb[c*D + d] - mu0;       v0 += d0 * d0;
                const float d1 = mb[(4+c)*D + d] - mu1;   v1 += d1 * d1;
                const float d2 = mb[(8+c)*D + d] - mu2;   v2 += d2 * d2;
            }
            s_z[6 * D + d] = sqrtf(0.25f * v0 + 1e-6f);
            s_z[7 * D + d] = sqrtf(0.25f * v1 + 1e-6f);
            s_z[8 * D + d] = sqrtf(0.25f * v2 + 1e-6f);
        }
    }
    if (has_mnorm) {
        for (int k = tid; k < mnorm_dim; k += 64) s_z[mnorm_off + k] = M_norm[b * mnorm_dim + k];
    }
    __syncthreads();

    if (tid < R_v) {
        float av = 0.0f;
        const float* vr_row = V_thin + tid * val_feat;
        for (int f = 0; f < val_feat; ++f) av += vr_row[f] * s_z[f];
        s_uv[tid] = av;
        if (u_val_out) u_val_out[b * R_v + tid] = av;
        if (!has_vmar) s_um[tid] = av;
    }
    if (has_vmar && tid < R_m) {
        float am = 0.0f;
        const float* mr_row = V_mar + tid * val_feat;
        for (int f = 0; f < val_feat; ++f) am += mr_row[f] * s_z[f];
        s_um[tid] = am;
    }
    __syncthreads();

    if (tid == 0) {
        float vr = b_v2[0], mr = b_m2[0];
        for (int p = 0; p < kPhaseDim; ++p) { vr += W_vphi[p] * s_phi[p]; mr += W_mphi[p] * s_phi[p]; }
        for (int r = 0; r < R_v; ++r) {
            const float* vp = W_vp + r * (1 + kPhaseDim);
            float wv = vp[0];
            for (int p = 0; p < kPhaseDim; ++p) wv += vp[1 + p] * s_phi[p];
            vr += wv * s_uv[r];
            if (has_vfilm) {
                float fg = 0.0f, fb = 0.0f;
                const float* wfgr = W_vfg + r * kPhaseDim;
                const float* wfbr = W_vfb + r * kPhaseDim;
                for (int p = 0; p < kPhaseDim; ++p) { fg += wfgr[p] * s_phi[p]; fb += wfbr[p] * s_phi[p]; }
                const float zr = (1.0f + tanhf(fg)) * s_uv[r] + fb;
                const float hr = zr * d_sig(zr);
                vr += W_v2r[r] * hr;
                if (has_mfilm) mr += W_m2r[r] * hr;
            }
        }
        for (int r = 0; r < R_m; ++r) {
            const float* mp = W_mp + r * (1 + kPhaseDim);
            float wm = mp[0];
            for (int p = 0; p < kPhaseDim; ++p) wm += mp[1 + p] * s_phi[p];
            mr += wm * s_um[r];
        }
        val_out[b] = tanhf(vr);
        mar_out[b] = tanhf(mr);
    }
}

__global__ void k_v4_val_head_bwd(const float* M_fin, const float* M_glb, const float* M_norm, const float* phase_phi,
                                  int H, int mnorm_dim, int R_v, int R_m, int val_mode,
                                  const float* V_thin, const float* V_mar, const float* W_vp, const float* W_mp,
                                  const float* W_vphi, const float* b_v2,
                                  const float* W_mphi, const float* b_m2,
                                  const float* W_vfg, const float* W_vfb, const float* W_v2r, const float* W_m2r,
                                  const float* g_u_val_in,
                                  const float* target_v, const float* target_m, const float* val_w, const float* mar_w,
                                  float lam_val, float lam_mar, int B,
                                  float* g_M_fin_add, float* g_M_glb_add, float* g_M_norm_out,
                                  float* g_Vthin, float* g_Vmar, float* g_Wvp, float* g_Wmp,
                                  float* g_Wvphi, float* g_bv2, float* g_Wmphi, float* g_bm2,
                                  float* g_Wvfg, float* g_Wvfb, float* g_Wv2r, float* g_Wm2r,
                                  float* loss_accum) {
    const int b = blockIdx.x, tid = threadIdx.x;
    const int D = 3 * H;
    const bool has_std   = (val_mode == 2 || val_mode == 3);
    const bool has_mnorm = (val_mode != 2);
    const bool has_vmar  = (val_mode == 0 || val_mode == 3);
    const bool has_vfilm = (val_mode == 1 || val_mode == 3);
    const bool has_mfilm = (val_mode == 1);
    const int mnorm_off  = has_std ? (9 * D) : (6 * D);
    const int val_feat   = mnorm_off + (has_mnorm ? mnorm_dim : 0);
    __shared__ float s_z[kMaxValFeat], s_uv[kMaxRv], s_um[kMaxRv], s_guv[kMaxRv], s_gum[kMaxRv], s_phi[kPhaseDim], s_gz[kMaxValFeat];
    if (tid < kPhaseDim) s_phi[tid] = phase_phi[b * kPhaseDim + tid];
    for (int d = tid; d < D; d += 64) {
        const float* mb = M_fin + size_t(b) * kNumRegs * D;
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
                const float d0 = mb[c*D + d] - mu0;       v0 += d0 * d0;
                const float d1 = mb[(4+c)*D + d] - mu1;   v1 += d1 * d1;
                const float d2 = mb[(8+c)*D + d] - mu2;   v2 += d2 * d2;
            }
            s_z[6 * D + d] = sqrtf(0.25f * v0 + 1e-6f);
            s_z[7 * D + d] = sqrtf(0.25f * v1 + 1e-6f);
            s_z[8 * D + d] = sqrtf(0.25f * v2 + 1e-6f);
        }
    }
    if (has_mnorm) {
        for (int k = tid; k < mnorm_dim; k += 64) s_z[mnorm_off + k] = M_norm[b * mnorm_dim + k];
    }
    __syncthreads();

    if (tid < R_v) {
        float av = 0.0f;
        const float* vr_row = V_thin + tid * val_feat;
        for (int f = 0; f < val_feat; ++f) av += vr_row[f] * s_z[f];
        s_uv[tid] = av;
        if (!has_vmar) s_um[tid] = av;
    }
    if (has_vmar && tid < R_m) {
        float am = 0.0f;
        const float* mr_row = V_mar + tid * val_feat;
        for (int f = 0; f < val_feat; ++f) am += mr_row[f] * s_z[f];
        s_um[tid] = am;
    }
    __syncthreads();

    if (tid == 0) {
        float vr = b_v2[0], mr = b_m2[0];
        for (int p = 0; p < kPhaseDim; ++p) { vr += W_vphi[p] * s_phi[p]; mr += W_mphi[p] * s_phi[p]; }
        float wv_a[kMaxRv], wm_a[kMaxRv], fg_a[kMaxRv], zr_a[kMaxRv], hr_a[kMaxRv];
        for (int r = 0; r < R_v; ++r) {
            const float* vp = W_vp + r * (1 + kPhaseDim);
            float wv = vp[0];
            for (int p = 0; p < kPhaseDim; ++p) wv += vp[1 + p] * s_phi[p];
            wv_a[r] = wv;
            vr += wv * s_uv[r];
            if (has_vfilm) {
                float fg = 0.0f, fb = 0.0f;
                const float* wfgr = W_vfg + r * kPhaseDim;
                const float* wfbr = W_vfb + r * kPhaseDim;
                for (int p = 0; p < kPhaseDim; ++p) { fg += wfgr[p] * s_phi[p]; fb += wfbr[p] * s_phi[p]; }
                const float zr = (1.0f + tanhf(fg)) * s_uv[r] + fb;
                const float hr = zr * d_sig(zr);
                fg_a[r] = fg; zr_a[r] = zr; hr_a[r] = hr;
                vr += W_v2r[r] * hr;
                if (has_mfilm) mr += W_m2r[r] * hr;
            }
        }
        for (int r = 0; r < R_m; ++r) {
            const float* mp = W_mp + r * (1 + kPhaseDim);
            float wm = mp[0];
            for (int p = 0; p < kPhaseDim; ++p) wm += mp[1 + p] * s_phi[p];
            wm_a[r] = wm;
            mr += wm * s_um[r];
        }
        const float val = tanhf(vr), mar = tanhf(mr);
        const float dv = val - target_v[b], dm = mar - target_m[b];
        const float vw = val_w ? val_w[b] : 1.0f;
        const float mw = mar_w ? mar_w[b] : 1.0f;
        const float invB = 1.0f / float(B);
        atomicAdd(&loss_accum[0], invB * (lam_val * vw * dv * dv + lam_mar * mw * dm * dm));
        atomicAdd(&loss_accum[3], invB * vw * dv * dv);
        atomicAdd(&loss_accum[4], invB * mw * dm * dm);
        const float gvr = invB * (2.0f * lam_val * vw * dv) * (1.0f - val * val);
        const float gmr = invB * (2.0f * lam_mar * mw * dm) * (1.0f - mar * mar);
        atomicAdd(&g_bv2[0], gvr);
        atomicAdd(&g_bm2[0], gmr);
        for (int p = 0; p < kPhaseDim; ++p) {
            atomicAdd(&g_Wvphi[p], gvr * s_phi[p]);
            atomicAdd(&g_Wmphi[p], gmr * s_phi[p]);
        }
        for (int r = 0; r < R_v; ++r) {
            float* gvp = g_Wvp + r * (1 + kPhaseDim);
            atomicAdd(&gvp[0], gvr * s_uv[r]);
            for (int p = 0; p < kPhaseDim; ++p) atomicAdd(&gvp[1 + p], gvr * s_uv[r] * s_phi[p]);
        }
        for (int r = 0; r < R_m; ++r) {
            float* gmp = g_Wmp + r * (1 + kPhaseDim);
            atomicAdd(&gmp[0], gmr * s_um[r]);
            for (int p = 0; p < kPhaseDim; ++p) atomicAdd(&gmp[1 + p], gmr * s_um[r] * s_phi[p]);
        }
        if (has_vmar) {
            for (int r = 0; r < R_v; ++r) {
                float gu = gvr * wv_a[r] + (g_u_val_in ? g_u_val_in[b * R_v + r] : 0.0f);
                if (has_vfilm) {
                    const float gh = gvr * W_v2r[r];
                    atomicAdd(&g_Wv2r[r], gvr * hr_a[r]);
                    const float zr = zr_a[r], sg = d_sig(zr);
                    const float gzr = gh * (sg * (1.0f + zr * (1.0f - sg)));
                    const float th = tanhf(fg_a[r]);
                    gu += gzr * (1.0f + th);
                    const float gfg = gzr * s_uv[r] * (1.0f - th * th);
                    for (int p = 0; p < kPhaseDim; ++p) {
                        atomicAdd(&g_Wvfg[r * kPhaseDim + p], gfg * s_phi[p]);
                        atomicAdd(&g_Wvfb[r * kPhaseDim + p], gzr * s_phi[p]);
                    }
                }
                s_guv[r] = gu;
            }
            for (int r = 0; r < R_m; ++r) s_gum[r] = gmr * wm_a[r];
        } else {
            for (int r = 0; r < R_v; ++r) {
                float gu = gvr * wv_a[r] + gmr * wm_a[r] + (g_u_val_in ? g_u_val_in[b * R_v + r] : 0.0f);
                if (has_vfilm) {
                    const float gh = gvr * W_v2r[r] + (has_mfilm ? (gmr * W_m2r[r]) : 0.0f);
                    atomicAdd(&g_Wv2r[r], gvr * hr_a[r]);
                    if (has_mfilm) atomicAdd(&g_Wm2r[r], gmr * hr_a[r]);
                    const float zr = zr_a[r], sg = d_sig(zr);
                    const float gzr = gh * (sg * (1.0f + zr * (1.0f - sg)));
                    const float th = tanhf(fg_a[r]);
                    gu += gzr * (1.0f + th);
                    const float gfg = gzr * s_uv[r] * (1.0f - th * th);
                    for (int p = 0; p < kPhaseDim; ++p) {
                        atomicAdd(&g_Wvfg[r * kPhaseDim + p], gfg * s_phi[p]);
                        atomicAdd(&g_Wvfb[r * kPhaseDim + p], gzr * s_phi[p]);
                    }
                }
                s_guv[r] = gu;
                s_gum[r] = 0.0f;
            }
        }
    }
    __syncthreads();

    for (int f = tid; f < val_feat; f += 64) {
        float acc = 0.0f;
        for (int r = 0; r < R_v; ++r) {
            acc += s_guv[r] * V_thin[r * val_feat + f];
            atomicAdd(&g_Vthin[r * val_feat + f], s_guv[r] * s_z[f]);
        }
        if (has_vmar) {
            for (int r = 0; r < R_m; ++r) {
                acc += s_gum[r] * V_mar[r * val_feat + f];
                atomicAdd(&g_Vmar[r * val_feat + f], s_gum[r] * s_z[f]);
            }
        }
        s_gz[f] = acc;
    }
    __syncthreads();

    for (int d = tid; d < D; d += 64) {
        const float* mb = M_fin + size_t(b) * kNumRegs * D;
        float* gmb = g_M_fin_add + size_t(b) * kNumRegs * D;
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
        for (int k = tid; k < mnorm_dim; k += 64) g_M_norm_out[b * mnorm_dim + k] = s_gz[mnorm_off + k];
    }
}

// R3 Forward: Mars v4 Policy Head (mode 0=pure M_raw, 1=gated M_raw/M_fin+u_val, 2=per-type dual M_raw/M_fin!). Launch <<<B, 64>>>
__global__ void k_v4_pol_fwd(const float* S, const float* pself, const float* M_raw, const float* M_fin, const float* M_glb,
                             const float* ded_feat, const float* phase_phi, const float* u_val,
                             int D, int pol_hid, int R_v, int pol_ctx_mode,
                             const float* W_qin, const float* W_qout, const float* W_e, const float* W_dc,
                             const float* g_reg, const float* W_pmfin,
                             const float* W_pskip,
                             const float* b_p1, const float* W_pfg,
                             const float* W_p2, const float* b_p2, const float* w_pass, const float* b_pass,
                             const float* w_leg, const float* c_leg, const float* a_leg,
                             float* logits_out) {
    const int b = blockIdx.x, i = threadIdx.x;
    __shared__ float s_phi[kPhaseDim], s_sc[kMaxPolHid], s_alpha[4][kMaxPolHid], s_pmfin[kMaxPolHid];
    __shared__ float s_pq[4][kMaxPolHid], s_pe[4][kMaxPolHid], s_pdc[3][kMaxPolHid];
    if (i < kPhaseDim) s_phi[i] = phase_phi[b * kPhaseDim + i];
    __syncthreads();
    if (i < pol_hid) {
        float fg = 0.0f;
        for (int p = 0; p < kPhaseDim; ++p) fg += W_pfg[i * kPhaseDim + p] * s_phi[p];
        s_sc[i] = 1.0f + tanhf(fg);
        if (pol_ctx_mode == 0) {
            s_alpha[0][i] = s_alpha[1][i] = s_alpha[2][i] = s_alpha[3][i] = 0.0f;
            s_pmfin[i] = 0.0f;
        } else {
            if (pol_ctx_mode == 1) {
                const float a = d_sig(g_reg[i]);
                s_alpha[0][i] = s_alpha[1][i] = s_alpha[2][i] = s_alpha[3][i] = a;
            } else {
                for (int t = 0; t < 4; ++t) s_alpha[t][i] = d_sig(g_reg[t * pol_hid + i]);
            }
            if (pol_ctx_mode == 1 || pol_ctx_mode == 3) {
                float uv = 0.0f;
                for (int r = 0; r < R_v; ++r) uv += W_pmfin[i * R_v + r] * u_val[b * R_v + r];
                s_pmfin[i] = uv;
            } else {
                s_pmfin[i] = 0.0f;
            }
        }
    }
    __syncthreads();

    const float* mrb = M_raw + size_t(b) * kNumRegs * D;
    const float* mfb = M_fin + size_t(b) * kNumRegs * D;
    for (int idx = i; idx < 4 * pol_hid; idx += 64) {
        const int q = idx / pol_hid, j = idx % pol_hid;
        const float a0 = s_alpha[0][j], a1 = s_alpha[1][j], a2 = s_alpha[2][j], a3 = s_alpha[3][j];
        float aq = 0.0f, ae = 0.0f;
        const float *wqi = W_qin + j * D, *wqo = W_qout + j * D, *we = W_e + j * D;
        const float *mr0 = mrb + q * D, *mf0 = mfb + q * D;
        const float *mr1 = mrb + (4 + q) * D, *mf1 = mfb + (4 + q) * D;
        const float *mr2 = mrb + (8 + q) * D, *mf2 = mfb + (8 + q) * D;
        for (int d = 0; d < D; ++d) {
            const float m0 = (pol_ctx_mode == 0) ? __ldg(&mr0[d]) : ((1.0f - a0) * __ldg(&mr0[d]) + a0 * __ldg(&mf0[d]));
            const float m1 = (pol_ctx_mode == 0) ? __ldg(&mr1[d]) : ((1.0f - a1) * __ldg(&mr1[d]) + a1 * __ldg(&mf1[d]));
            const float m2 = (pol_ctx_mode == 0) ? __ldg(&mr2[d]) : ((1.0f - a2) * __ldg(&mr2[d]) + a2 * __ldg(&mf2[d]));
            aq += wqi[d] * m0 + wqo[d] * m1;
            ae += we[d]  * m2;
        }
        s_pq[q][j] = aq; s_pe[q][j] = ae;
        if (q < 3) {
            float adc = 0.0f;
            const float* wdc = W_dc + j * D;
            const float *mr3 = mrb + (12 + q) * D, *mf3 = mfb + (12 + q) * D;
            for (int d = 0; d < D; ++d) {
                const float m3 = (pol_ctx_mode == 0) ? __ldg(&mr3[d]) : ((1.0f - a3) * __ldg(&mr3[d]) + a3 * __ldg(&mf3[d]));
                adc += wdc[d] * m3;
            }
            s_pdc[q][j] = adc;
        }
    }
    __syncthreads();

    const float* Si = S + (size_t(b) * 64 + i) * D;
    const float* psi = pself + size_t(b * 64 + i) * pol_hid;
    const float* dfi = ded_feat + size_t(b * 64 + i) * kHopfFeats;
    const float sk0 = dfi[8], sk1 = dfi[11], sk2 = dfi[14], sk3 = dfi[15], sk4 = dfi[17];
    const int qi = d_sq_q_idx[i];
    const int ec = d_sq_e_cnt[i], e0 = d_sq_e_idx[i][0] - 8, e1 = d_sq_e_idx[i][1] - 8;
    const int dc = d_sq_dc_cnt[i], d0 = d_sq_dc_idx[i][0] - 12, d1 = d_sq_dc_idx[i][1] - 12;

    float lg = b_p2[0];
    for (int j = 0; j < pol_hid; ++j) {
        const float* wps = W_pskip + j * kPolSkip;
        float u = b_p1[j] + psi[j] + s_pmfin[j]
                + wps[0]*sk0 + wps[1]*sk1 + wps[2]*sk2 + wps[3]*sk3 + wps[4]*sk4;
        if (qi >= 0) u += s_pq[qi][j];
        if (ec == 1) u += s_pe[e0][j];
        else if (ec == 2) u += 0.5f * (s_pe[e0][j] + s_pe[e1][j]);
        if (dc == 1) u += s_pdc[d0][j];
        else if (dc == 2) u += 0.5f * (s_pdc[d0][j] + s_pdc[d1][j]);
        const float z = s_sc[j] * u;
        lg += W_p2[j] * (z * d_sig(z));
    }
    float z_leg = c_leg[0] * s_phi[0] + c_leg[1] * s_phi[1] + c_leg[2] * s_phi[2];
    for (int d = 0; d < D; ++d) z_leg += w_leg[d] * Si[d];
    logits_out[b * 65 + i] = lg - d_sp(a_leg[0]) * d_sp(-z_leg);

    if (i == 0) {
        float plg = b_pass[0];
        const float* mg = M_glb + b * D;
        for (int d = 0; d < D; ++d) plg += w_pass[d] * mg[d];
        logits_out[b * 65 + 64] = plg;
    }
}

// R3 Backward: Chunked + L1-cached M_raw/M_fin (<=41 KB SMEM) + CRITICAL H2 bce_z-only Legality Fix!
constexpr int kPolBwdChunk = 4;
__global__ void k_v4_pol_bwd(const float* S, const float* pself, const float* M_raw, const float* M_fin, const float* M_glb,
                             const float* ded_feat, const float* phase_phi, const float* u_val,
                             int D, int pol_hid, int R_v, int pol_ctx_mode,
                             const float* W_qin, const float* W_qout, const float* W_e, const float* W_dc,
                             const float* g_reg, const float* W_pmfin,
                             const float* W_pskip,
                             const float* b_p1, const float* W_pfg,
                             const float* W_p2, const float* b_p2, const float* w_pass, const float* b_pass,
                             const float* w_leg, const float* c_leg, const float* a_leg,
                             const float* target_pi, const float* legal_m, const float* policy_mask, const float* pol_w,
                             float lam_leg, int B,
                             float* d_pol_gu_out, float* g_S_add, float* g_M_raw_add, float* g_M_fin_add, float* g_M_glb_add,
                             float* g_u_val_out,
                             float* g_Wqin, float* g_Wqout, float* g_We, float* g_Wdc,
                             float* g_greg, float* g_Wpmfin,
                             float* g_Wpskip,
                             float* g_bp1, float* g_Wpfg,
                             float* g_Wp2, float* g_bp2, float* g_wpass, float* g_bpass,
                             float* g_wleg, float* g_cleg, float* g_aleg,
                             float* loss_accum) {
    const int b0 = blockIdx.x * kPolBwdChunk;
    const int b1 = min(B, b0 + kPolBwdChunk);
    if (b0 >= B) return;
    const int i = threadIdx.x;

    constexpr int kPolMaxD = 72;
    __shared__ float s_phi[kPhaseDim], s_fg[kMaxPolHid], s_sc[kMaxPolHid];
    __shared__ float s_alpha[4][kMaxPolHid], s_pmfin[kMaxPolHid], s_uval[kMaxRv], s_ab1_b[kMaxPolHid];
    __shared__ float s_pq[4][kMaxPolHid], s_pe[4][kMaxPolHid], s_pdc[3][kMaxPolHid];
    __shared__ float s_pqi_d[4][kMaxPolHid], s_pqo_d[4][kMaxPolHid], s_pe_d[4][kMaxPolHid], s_pdc_d[3][kMaxPolHid];
    __shared__ float s_gu_q[4][kMaxPolHid], s_gu_e[4][kMaxPolHid], s_gu_dc[3][kMaxPolHid];
    __shared__ float s_lg[65], s_glg[65], s_zleg[64], s_gzleg[64];
    __shared__ float s_gu[64][kMaxPolHid], s_pu[64][kMaxPolHid];
    __shared__ float s_awqi[kMaxPolHid * kPolMaxD], s_awqo[kMaxPolHid * kPolMaxD], s_awe[kMaxPolHid * kPolMaxD], s_awdc[kMaxPolHid * kPolMaxD];
    __shared__ float s_awleg[kPolMaxD], s_awpass[kPolMaxD];
    __shared__ float s_awp2[kMaxPolHid], s_abp1[kMaxPolHid], s_awskip[kMaxPolHid * kPolSkip], s_awpfg[kMaxPolHid * kPhaseDim];
    __shared__ float s_ag_dual[4][kMaxPolHid], s_awpmfin[kMaxPolHid * kMaxRv];
    __shared__ float s_loss[3], s_acleg[kQuadDim], s_aaleg, s_abpass, s_abp2;

    for (int idx = i; idx < pol_hid * D; idx += 64) { s_awqi[idx] = 0; s_awqo[idx] = 0; s_awe[idx] = 0; s_awdc[idx] = 0; }
    for (int d = i; d < D; d += 64) { s_awleg[d] = 0; s_awpass[d] = 0; }
    if (i < pol_hid) {
        s_awp2[i] = 0; s_abp1[i] = 0;
        for (int t = 0; t < 4; ++t) s_ag_dual[t][i] = 0;
        for (int r = 0; r < kMaxRv; ++r) s_awpmfin[i * kMaxRv + r] = 0;
        for (int k = 0; k < kPolSkip; ++k) s_awskip[i * kPolSkip + k] = 0;
        for (int p = 0; p < kPhaseDim; ++p) s_awpfg[i * kPhaseDim + p] = 0;
    }
    if (i == 0) {
        s_loss[0] = s_loss[1] = s_loss[2] = 0; s_aaleg = 0; s_abpass = 0; s_abp2 = 0;
        for (int p = 0; p < kQuadDim; ++p) s_acleg[p] = 0;
    }
    __syncthreads();

    const int qi = d_sq_q_idx[i];
    const int ec = d_sq_e_cnt[i], e0 = d_sq_e_idx[i][0] - 8, e1 = d_sq_e_idx[i][1] - 8;
    const int dc = d_sq_dc_cnt[i], d0 = d_sq_dc_idx[i][0] - 12, d1 = d_sq_dc_idx[i][1] - 12;

    for (int b = b0; b < b1; ++b) {
        const bool has_uval = (pol_ctx_mode == 1 || pol_ctx_mode == 3);
        if (i < kPhaseDim) s_phi[i] = phase_phi[b * kPhaseDim + i];
        if (has_uval && i < R_v) s_uval[i] = u_val[b * R_v + i];
        __syncthreads();
        if (i < pol_hid) {
            float fg = 0.0f;
            for (int p = 0; p < kPhaseDim; ++p) fg += W_pfg[i * kPhaseDim + p] * s_phi[p];
            s_fg[i] = fg; s_sc[i] = 1.0f + tanhf(fg);
            if (pol_ctx_mode == 0) {
                s_alpha[0][i] = s_alpha[1][i] = s_alpha[2][i] = s_alpha[3][i] = 0.0f;
                s_pmfin[i] = 0.0f;
            } else {
                if (pol_ctx_mode == 1) {
                    const float a = d_sig(g_reg[i]);
                    s_alpha[0][i] = s_alpha[1][i] = s_alpha[2][i] = s_alpha[3][i] = a;
                } else {
                    for (int t = 0; t < 4; ++t) s_alpha[t][i] = d_sig(g_reg[t * pol_hid + i]);
                }
                if (has_uval) {
                    float uv = 0.0f;
                    for (int r = 0; r < R_v; ++r) uv += W_pmfin[i * R_v + r] * s_uval[r];
                    s_pmfin[i] = uv;
                } else {
                    s_pmfin[i] = 0.0f;
                }
            }
        }
        __syncthreads();

        const float* mrb = M_raw + size_t(b) * kNumRegs * D;
        const float* mfb = M_fin + size_t(b) * kNumRegs * D;
        for (int idx = i; idx < 4 * pol_hid; idx += 64) {
            const int q = idx / pol_hid, j = idx % pol_hid;
            const float a0 = s_alpha[0][j], a1 = s_alpha[1][j], a2 = s_alpha[2][j], a3 = s_alpha[3][j];
            float aqi_r = 0.0f, aqi_f = 0.0f, aqo_r = 0.0f, aqo_f = 0.0f, ae_r = 0.0f, ae_f = 0.0f;
            const float *wqi = W_qin + j * D, *wqo = W_qout + j * D, *we = W_e + j * D;
            const float *mr0 = mrb + q * D, *mf0 = mfb + q * D;
            const float *mr1 = mrb + (4 + q) * D, *mf1 = mfb + (4 + q) * D;
            const float *mr2 = mrb + (8 + q) * D, *mf2 = mfb + (8 + q) * D;
            for (int d = 0; d < D; ++d) {
                const float r0 = __ldg(&mr0[d]), r1 = __ldg(&mr1[d]), r2 = __ldg(&mr2[d]);
                aqi_r += wqi[d] * r0; aqo_r += wqo[d] * r1; ae_r += we[d] * r2;
                if (pol_ctx_mode != 0) {
                    aqi_f += wqi[d] * __ldg(&mf0[d]);
                    aqo_f += wqo[d] * __ldg(&mf1[d]);
                    ae_f  += we[d]  * __ldg(&mf2[d]);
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
                const float* wdc = W_dc + j * D;
                const float *mr3 = mrb + (12 + q) * D, *mf3 = mfb + (12 + q) * D;
                for (int d = 0; d < D; ++d) {
                    adc_r += wdc[d] * __ldg(&mr3[d]);
                    if (pol_ctx_mode != 0) adc_f += wdc[d] * __ldg(&mf3[d]);
                }
                if (pol_ctx_mode == 0) {
                    s_pdc[q][j] = adc_r;
                } else {
                    s_pdc[q][j]   = (1.0f - a3) * adc_r + a3 * adc_f;
                    s_pdc_d[q][j] = adc_f - adc_r;
                }
            }
        }
        __syncthreads();

        const float* Si  = S + (size_t(b) * 64 + i) * D;
        const float* psi = pself + size_t(b * 64 + i) * pol_hid;
        const float* dfi = ded_feat + size_t(b * 64 + i) * kHopfFeats;
        const float sk0 = dfi[8], sk1 = dfi[11], sk2 = dfi[14], sk3 = dfi[15], sk4 = dfi[17];

        float lg = b_p2[0];
        for (int j = 0; j < pol_hid; ++j) {
            const float* wps = W_pskip + j * kPolSkip;
            float u = b_p1[j] + psi[j] + s_pmfin[j]
                    + wps[0]*sk0 + wps[1]*sk1 + wps[2]*sk2 + wps[3]*sk3 + wps[4]*sk4;
            if (qi >= 0) u += s_pq[qi][j];
            if (ec == 1) u += s_pe[e0][j];
            else if (ec == 2) u += 0.5f * (s_pe[e0][j] + s_pe[e1][j]);
            if (dc == 1) u += s_pdc[d0][j];
            else if (dc == 2) u += 0.5f * (s_pdc[d0][j] + s_pdc[d1][j]);
            const float z = s_sc[j] * u;
            const float a = z * d_sig(z);
            s_pu[i][j] = u;
            lg += W_p2[j] * a;
        }
        float z_leg = c_leg[0] * s_phi[0] + c_leg[1] * s_phi[1] + c_leg[2] * s_phi[2];
        for (int d = 0; d < D; ++d) z_leg += w_leg[d] * Si[d];
        s_zleg[i] = z_leg;
        s_lg[i]   = lg - d_sp(a_leg[0]) * d_sp(-z_leg);
        __syncthreads();

        if (i == 0) {
            float plg = b_pass[0];
            const float* mg = M_glb + b * D;
            for (int d = 0; d < D; ++d) plg += w_pass[d] * mg[d];
            s_lg[64] = plg;

            const float *tpi = target_pi + b * 65, *lm = legal_m + b * 65;
            const float* pm = policy_mask ? (policy_mask + b * 65) : nullptr;
            // Policy softmax partition excludes masked-unlabeled legal moves (and pass unless allowed).
            bool allow[65];
            int allowed_count = 0;
            for (int j = 0; j < 65; ++j) {
                allow[j] = (pm == nullptr) || (pm[j] >= 0.5f);
                if (allow[j]) ++allowed_count;
            }
            if (allowed_count == 0) {
                for (int j = 0; j < 65; ++j) allow[j] = true;
            }
            float mx = -1e30f;
            for (int j = 0; j < 65; ++j) if (allow[j] && s_lg[j] > mx) mx = s_lg[j];
            float sm = 0.0f, ex[65];
            for (int j = 0; j < 65; ++j) {
                ex[j] = allow[j] ? expf(s_lg[j] - mx) : 0.0f;
                sm += ex[j];
            }
            const float lse = mx + logf(sm), inv_sm = 1.0f / sm;
            const float pw = pol_w ? pol_w[b] : 1.0f;
            const float invB = 1.0f / float(B);
            // CRITICAL H2 Fix: Pure KL on combined logits + BCE ONLY on z_leg (NO bce_lg hijack of b_p2/W_p2!)
            // Masked logits have zero probability in the partition and zero gradient.
            float kl = 0.0f;
            for (int j = 0; j < 65; ++j) {
                if (!allow[j]) {
                    s_glg[j] = 0.0f;
                    continue;
                }
                const float prob = ex[j] * inv_sm, pi = tpi[j];
                if (pi > 1e-12f) kl += pi * (logf(pi) - (s_lg[j] - lse));
                s_glg[j] = invB * pw * (prob - pi);
            }
            const float alpha_leg = d_sp(a_leg[0]);
            const float dalpha_da = d_sig(a_leg[0]);
            float bce_z = 0.0f, ga_leg_b = 0.0f, sum_gz = 0.0f;
            for (int j = 0; j < 64; ++j) {
                const float z = s_zleg[j];
                const float spz = (z > 0.0f) ? (z + log1pf(expf(-z))) : log1pf(expf(z));
                bce_z += spz - lm[j] * z;
                const float gz_bce = invB * (lam_leg / 64.0f) * (d_sig(z) - lm[j]);
                const float gz = gz_bce + s_glg[j] * alpha_leg * d_sig(-z);
                s_gzleg[j] = gz;
                sum_gz += gz;
                ga_leg_b += -s_glg[j] * dalpha_da * d_sp(-z);
            }
            const float bce_tot = bce_z / 64.0f;
            s_loss[0] += invB * (pw * kl + lam_leg * bce_tot);
            s_loss[1] += invB * pw * kl;
            s_loss[2] += invB * bce_tot;
            s_aaleg   += ga_leg_b;
            for (int p = 0; p < kQuadDim; ++p) s_acleg[p] += sum_gz * s_phi[p];
            s_abpass  += s_glg[64];
            for (int d = 0; d < D; ++d) {
                s_awpass[d] += s_glg[64] * mg[d];
                g_M_glb_add[b * D + d] += s_glg[64] * w_pass[d];
            }
        }
        __syncthreads();

        const float glg_i = s_glg[i];
        float* gu_dst = d_pol_gu_out + size_t(b * 64 + i) * pol_hid;
        for (int j = 0; j < pol_hid; ++j) {
            const float z = s_sc[j] * s_pu[i][j];
            const float s = d_sig(z);
            const float gz = glg_i * W_p2[j] * (s * (1.0f + z * (1.0f - s)));
            const float gu = gz * s_sc[j];
            s_gu[i][j] = gu;
            gu_dst[j]  = gu;
        }
        float* gSi = g_S_add + (size_t(b) * 64 + i) * D;
        const float gzleg_i = s_gzleg[i];
        for (int d = 0; d < D; ++d) gSi[d] = gzleg_i * w_leg[d];
        __syncthreads();

        if (i < pol_hid) {
            float gq[4]{}, ge[4]{}, gdc[3]{};
            float aw2 = 0.0f, ab1 = 0.0f, agfg = 0.0f;
            float ask0 = 0.0f, ask1 = 0.0f, ask2 = 0.0f, ask3 = 0.0f, ask4 = 0.0f;
            const float th = tanhf(s_fg[i]), dth = 1.0f - th * th;
            for (int sq = 0; sq < 64; ++sq) {
                const float gu = s_gu[sq][i];
                const int qk = d_sq_q_idx[sq];
                if (qk >= 0) gq[qk] += gu;
                const int ek = d_sq_e_cnt[sq];
                if (ek == 1) ge[d_sq_e_idx[sq][0] - 8] += gu;
                else if (ek == 2) { ge[d_sq_e_idx[sq][0] - 8] += 0.5f * gu; ge[d_sq_e_idx[sq][1] - 8] += 0.5f * gu; }
                const int dk = d_sq_dc_cnt[sq];
                if (dk == 1) gdc[d_sq_dc_idx[sq][0] - 12] += gu;
                else if (dk == 2) { gdc[d_sq_dc_idx[sq][0] - 12] += 0.5f * gu; gdc[d_sq_dc_idx[sq][1] - 12] += 0.5f * gu; }

                const float* dfsq = ded_feat + size_t(b * 64 + sq) * kHopfFeats;
                const float pu_sq = s_pu[sq][i];
                const float z_sq  = s_sc[i] * pu_sq;
                const float s_sq  = d_sig(z_sq);
                const float gz_sq = s_glg[sq] * W_p2[i] * (s_sq * (1.0f + z_sq * (1.0f - s_sq)));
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
            for (int p = 0; p < kPhaseDim; ++p) s_awpfg[i * kPhaseDim + p] += agfg * s_phi[p];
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
        __syncthreads();

        if (has_uval && i < R_v) {
            float guv = 0.0f;
            for (int j = 0; j < pol_hid; ++j) guv += s_ab1_b[j] * W_pmfin[j * R_v + i];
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
            g_M_raw_add[size_t(b) * kNumRegs * D + idx] += acc_r;
            if (pol_ctx_mode != 0) g_M_fin_add[size_t(b) * kNumRegs * D + idx] += acc_f;
        }
        for (int idx = i; idx < pol_hid * D; idx += 64) {
            const int j = idx / D, d = idx % D;
            const float a0 = s_alpha[0][j], a1 = s_alpha[1][j], a2 = s_alpha[2][j], a3 = s_alpha[3][j];
            float aqi = 0.0f, aqo = 0.0f, ae = 0.0f, adc = 0.0f;
            for (int q = 0; q < 4; ++q) {
                const float m0 = (pol_ctx_mode == 0) ? __ldg(&mrb[q*D + d]) : ((1.0f - a0)*__ldg(&mrb[q*D + d]) + a0*__ldg(&mfb[q*D + d]));
                const float m1 = (pol_ctx_mode == 0) ? __ldg(&mrb[(4+q)*D + d]) : ((1.0f - a1)*__ldg(&mrb[(4+q)*D + d]) + a1*__ldg(&mfb[(4+q)*D + d]));
                aqi += s_gu_q[q][j] * m0;
                aqo += s_gu_q[q][j] * m1;
            }
            for (int e = 0; e < 4; ++e) {
                const float m2 = (pol_ctx_mode == 0) ? __ldg(&mrb[(8+e)*D + d]) : ((1.0f - a2)*__ldg(&mrb[(8+e)*D + d]) + a2*__ldg(&mfb[(8+e)*D + d]));
                ae += s_gu_e[e][j] * m2;
            }
            for (int c = 0; c < 3; ++c) {
                const float m3 = (pol_ctx_mode == 0) ? __ldg(&mrb[(12+c)*D + d]) : ((1.0f - a3)*__ldg(&mrb[(12+c)*D + d]) + a3*__ldg(&mfb[(12+c)*D + d]));
                adc += s_gu_dc[c][j] * m3;
            }
            s_awqi[idx] += aqi; s_awqo[idx] += aqo; s_awe[idx] += ae; s_awdc[idx] += adc;
        }
        for (int d = i; d < D; d += 64) {
            float awl = 0.0f;
            for (int sq = 0; sq < 64; ++sq) awl += s_gzleg[sq] * S[(size_t(b) * 64 + sq) * D + d];
            s_awleg[d] += awl;
        }
        if (i == 0) {
            float ab2 = 0.0f;
            for (int sq = 0; sq < 64; ++sq) ab2 += s_glg[sq];
            s_abp2 += ab2;
        }
        __syncthreads();
    }

    for (int idx = i; idx < pol_hid * D; idx += 64) {
        if (s_awqi[idx] != 0.0f) atomicAdd(&g_Wqin[idx],  s_awqi[idx]);
        if (s_awqo[idx] != 0.0f) atomicAdd(&g_Wqout[idx], s_awqo[idx]);
        if (s_awe[idx]  != 0.0f) atomicAdd(&g_We[idx],    s_awe[idx]);
        if (s_awdc[idx] != 0.0f) atomicAdd(&g_Wdc[idx],   s_awdc[idx]);
    }
    for (int d = i; d < D; d += 64) {
        if (s_awleg[d]  != 0.0f) atomicAdd(&g_wleg[d],  s_awleg[d]);
        if (s_awpass[d] != 0.0f) atomicAdd(&g_wpass[d], s_awpass[d]);
    }
    if (i < pol_hid) {
        atomicAdd(&g_Wp2[i],  s_awp2[i]);
        atomicAdd(&g_bp1[i],  s_abp1[i]);
        for (int k = 0; k < kPolSkip; ++k)  atomicAdd(&g_Wpskip[i * kPolSkip + k],  s_awskip[i * kPolSkip + k]);
        for (int p = 0; p < kPhaseDim; ++p) atomicAdd(&g_Wpfg[i * kPhaseDim + p],   s_awpfg[i * kPhaseDim + p]);
        if (pol_ctx_mode == 1) {
            atomicAdd(&g_greg[i], s_ag_dual[0][i]);
            for (int r = 0; r < R_v; ++r) atomicAdd(&g_Wpmfin[i * R_v + r], s_awpmfin[i * kMaxRv + r]);
        } else if (pol_ctx_mode == 2 || pol_ctx_mode == 3) {
            for (int t = 0; t < 4; ++t) atomicAdd(&g_greg[t * pol_hid + i], s_ag_dual[t][i]);
            if (pol_ctx_mode == 3) {
                for (int r = 0; r < R_v; ++r) atomicAdd(&g_Wpmfin[i * R_v + r], s_awpmfin[i * kMaxRv + r]);
            }
        }
    }
    if (i == 0) {
        atomicAdd(&loss_accum[0], s_loss[0]);
        atomicAdd(&loss_accum[1], s_loss[1]);
        atomicAdd(&loss_accum[2], s_loss[2]);
        atomicAdd(&g_aleg[0],     s_aaleg);
        atomicAdd(&g_bpass[0],    s_abpass);
        atomicAdd(&g_bp2[0],      s_abp2);
        for (int p = 0; p < kQuadDim; ++p) atomicAdd(&g_cleg[p], s_acleg[p]);
    }
}

__global__ void k_sq_norm(const float* g, float* out_sq, int n) {
    __shared__ float sm[256];
    const int tid = threadIdx.x;
    float s = 0.0f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) s += g[i] * g[i];
    sm[tid] = s; __syncthreads();
    for (int st = 128; st > 0; st >>= 1) { if (tid < st) sm[tid] += sm[tid + st]; __syncthreads(); }
    if (tid == 0) atomicAdd(out_sq, sm[0]);
}

__global__ void k_adamw_step(float* P, const float* G, float* M, float* V, const uint8_t* dm,
                             const float* lr_mult, const float* P_anchor, float tether,
                             const float* g_sq, float lr, float wd, float clip, float bc1, float bc2, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gn = sqrtf(*g_sq);
    const float sc = (gn > clip && gn > 0.0f) ? (clip / gn) : 1.0f;
    const float lrm = lr_mult ? lr_mult[i] : 1.0f;
    float g = G[i] * sc;
    if (P_anchor && tether > 0.0f && lrm < 0.99f) g += tether * (P[i] - P_anchor[i]);
    const float m = 0.9f * M[i] + 0.1f * g;
    const float v = 0.999f * V[i] + 0.001f * g * g;
    M[i] = m; V[i] = v;
    const float elr = lr * lrm;
    const float ewd = dm[i] ? wd : 0.0f;
    P[i] = P[i] * (1.0f - elr * ewd) - (elr * sqrtf(bc2) / bc1) * m / (sqrtf(v) + 1e-8f);
}

// =============================================================================
// CudaV4Engine (v4.1): Native S^2 Two-Stage Looped LLG + Kadanoff D4 Readout
// =============================================================================
class CudaV4Engine {
public:
    struct FbGraphKey {
        int B = -1, K1 = -1, K2 = -1;
        bool has_pw = false, has_mw = false, has_vw = false, has_pmask = false;
        float lam_leg = 0.0f, lam_val = 0.0f, lam_mar = 0.0f;
        bool operator==(const FbGraphKey& o) const {
            return B == o.B && K1 == o.K1 && K2 == o.K2 && has_pw == o.has_pw && has_mw == o.has_mw &&
                   has_vw == o.has_vw && has_pmask == o.has_pmask &&
                   lam_leg == o.lam_leg && lam_val == o.lam_val && lam_mar == o.lam_mar;
        }
    };

    V4Spec sp;
    int max_B = 512, max_K = 16;
    bool use_mp = true;
    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;
    cudaGraphExec_t fb_exec = nullptr;
    FbGraphKey fb_key{};
    bool fb_warmup_done = false, fb_graph_ready = false;

    // Pinned host staging buffers for zero-stall async H2D/D2H inside CUDA Graph!
    uint8_t *h_stg_boards = nullptr;
    float *h_stg_tpi = nullptr, *h_stg_lm = nullptr, *h_stg_tv = nullptr, *h_stg_tm = nullptr;
    float *h_stg_pw = nullptr, *h_stg_mw = nullptr, *h_stg_vw = nullptr, *h_stg_pmask = nullptr, *h_stg_loss = nullptr;

    float *d_P = nullptr, *d_G = nullptr, *d_M = nullptr, *d_V = nullptr;
    float *d_lr_mult = nullptr, *d_P_anchor = nullptr;
    float anchor_tether = 0.0f;
    bool use_lr_mult = false;
    uint8_t *d_decay = nullptr, *d_boards = nullptr, *d_ded_tile = nullptr;
    float *d_ded_feat = nullptr, *d_phi = nullptr;
    uint64_t *d_gauge = nullptr, *d_leg_my = nullptr, *d_leg_opp = nullptr;
    uint32_t *d_gcode = nullptr;
    float *d_pself = nullptr, *d_pol_gu = nullptr;
    float4 *d_Shm = nullptr, *d_Shm_mid = nullptr, *d_Shm_vc = nullptr, *d_Bhm_vc = nullptr, *d_Bhm_attn = nullptr, *d_gShm_mid = nullptr, *d_gShm_in = nullptr;
    ReactTcWeights *d_rtc = nullptr;
    bool use_tc_react = false;
    float *d_tpi = nullptr, *d_lm = nullptr, *d_pmask = nullptr, *d_tv = nullptr, *d_tm = nullptr, *d_pw = nullptr, *d_mw = nullptr, *d_vw = nullptr;
    float *d_loss = nullptr, *d_gsq = nullptr, *d_logits = nullptr, *d_val = nullptr, *d_mar = nullptr;
    float *d_mqk[kStages]{}, *d_gmqk[kStages]{};
    float *d_eorb[kStages]{}, *d_georb[kStages]{}, *d_efull[kStages]{}, *d_gefull[kStages]{};
    __half *d_efull_h[kStages]{};
    float *d_ax_s0[kStages]{}, *d_gax_s0[kStages]{};

    float *d_S = nullptr, *d_S_mid = nullptr;
    float *d_S_vc = nullptr, *d_B_vc = nullptr, *d_M_vc = nullptr, *d_gM_vc = nullptr;
    float *d_B_attn = nullptr, *d_B_mix = nullptr;
    float *d_ax = nullptr, *d_up_pre = nullptr, *d_up_act = nullptr, *d_dn = nullptr;
    float *d_M_reg = nullptr, *d_M_glb = nullptr, *d_M_norm = nullptr, *d_u_val = nullptr;
    float *d_gM_reg = nullptr, *d_gM_glb = nullptr, *d_gM_norm = nullptr, *d_gu_val = nullptr;
    // Open 15-Region Macro-Spinor LLG PDE buffers
    float *d_m_mqk = nullptr, *d_m_gmqk = nullptr;
    float *d_m_emacro = nullptr, *d_m_gemacro = nullptr;
    float *d_m_S = nullptr, *d_m_S_mid = nullptr, *d_m_B_attn = nullptr, *d_m_B_mix = nullptr;
    float *d_m_ax0 = nullptr, *d_m_gax0 = nullptr, *d_m_ax_phi = nullptr, *d_m_gax_phi = nullptr;
    float *d_m_ax = nullptr, *d_m_up_pre = nullptr, *d_m_up_act = nullptr, *d_m_dn = nullptr;
    float *d_m_gS_cur = nullptr, *d_m_gS_mid = nullptr, *d_m_gS0 = nullptr, *d_m_gB_mix = nullptr;
    float *d_m_gdn = nullptr, *d_m_gup_act = nullptr, *d_m_gup_pre = nullptr, *d_m_gax = nullptr;
    float *d_W_pself = nullptr, *d_gW_pself = nullptr;
    float *d_W_pqin  = nullptr, *d_gW_pqin  = nullptr;
    float *d_W_pqout = nullptr, *d_gW_pqout = nullptr;
    float *d_W_pe    = nullptr, *d_gW_pe    = nullptr;
    float *d_W_pdc   = nullptr, *d_gW_pdc   = nullptr;
    float *d_W_pfg   = nullptr, *d_gW_pfg   = nullptr;
    float *d_gS_cur = nullptr, *d_gS_mid = nullptr, *d_gS0 = nullptr;
    float *d_gB_mix = nullptr, *d_gdn = nullptr, *d_gup_act = nullptr, *d_gup_pre = nullptr, *d_gax = nullptr;
    int step = 0;

    CudaV4Engine(const V4Spec& s, int maxB, int maxK, bool use_tf32 = true) : sp(s), max_B(maxB), max_K(maxK), use_mp(use_tf32) {
        use_tc_react = (use_mp && sp.H == 24 && sp.R_ax == 16 && (sp.d_hid == 48 || sp.d_hid == 56));
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUBLAS_CHECK(cublasCreate(&cublas));
        CUBLAS_CHECK(cublasSetStream(cublas, stream));
        if (use_tf32) CUBLAS_CHECK(cublasSetMathMode(cublas, CUBLAS_TF32_TENSOR_OP_MATH));
        CUDA_CHECK(cudaMallocHost(&h_stg_boards, size_t(max_B) * 64));
        CUDA_CHECK(cudaMallocHost(&h_stg_tpi,    size_t(max_B) * 65 * 4));
        CUDA_CHECK(cudaMallocHost(&h_stg_lm,     size_t(max_B) * 65 * 4));
        CUDA_CHECK(cudaMallocHost(&h_stg_tv,     size_t(max_B) * 4));
        CUDA_CHECK(cudaMallocHost(&h_stg_tm,     size_t(max_B) * 4));
        CUDA_CHECK(cudaMallocHost(&h_stg_pw,     size_t(max_B) * 4));
        CUDA_CHECK(cudaMallocHost(&h_stg_mw,     size_t(max_B) * 4));
        CUDA_CHECK(cudaMallocHost(&h_stg_vw,     size_t(max_B) * 4));
        CUDA_CHECK(cudaMallocHost(&h_stg_pmask,  size_t(max_B) * 65 * 4));
        CUDA_CHECK(cudaMallocHost(&h_stg_loss,   20));
        // Unlock 100 KB SMEM carveout on RTX 4090 (sm_89) for 3 blocks/SM in attn_bwd_mp & 2 blocks/SM in react_llg_bwd_tc!
        cudaFuncSetAttribute(k_v4_attn_bwd,         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_v4_attn_bwd_mp,      cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_v4_react_llg_bwd_tc, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_v4_pol_bwd,          cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        const size_t Psz = size_t(sp.total_params);
        CUDA_CHECK(cudaMalloc(&d_P, Psz * 4)); CUDA_CHECK(cudaMalloc(&d_G, Psz * 4));
        CUDA_CHECK(cudaMalloc(&d_M, Psz * 4)); CUDA_CHECK(cudaMalloc(&d_V, Psz * 4));
        CUDA_CHECK(cudaMalloc(&d_lr_mult, Psz * 4)); CUDA_CHECK(cudaMalloc(&d_P_anchor, Psz * 4));
        CUDA_CHECK(cudaMalloc(&d_decay, Psz));
        auto dm = sp.DecayMask();
        CUDA_CHECK(cudaMemcpy(d_decay, dm.data(), Psz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_M, 0, Psz * 4)); CUDA_CHECK(cudaMemset(d_V, 0, Psz * 4));

        CUDA_CHECK(cudaMalloc(&d_boards,   size_t(max_B) * 64));
        CUDA_CHECK(cudaMalloc(&d_ded_tile, size_t(max_B) * 64));
        CUDA_CHECK(cudaMalloc(&d_ded_feat, size_t(max_B) * 64 * kHopfFeats * 4));
        CUDA_CHECK(cudaMalloc(&d_phi,      size_t(max_B) * kPhaseDim * 4));
        CUDA_CHECK(cudaMalloc(&d_gauge,    size_t(max_B) * 64 * kGaugeLinks * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_leg_my,   size_t(max_B) * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_leg_opp,  size_t(max_B) * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_gcode,    size_t(max_B) * 64 * 4 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_pself,    size_t(max_B) * 64 * sp.pol_hid * 4));
        CUDA_CHECK(cudaMalloc(&d_pol_gu,   size_t(max_B) * 64 * sp.pol_hid * 4));
        const size_t HM = size_t(max_B) * sp.H * 64;
        CUDA_CHECK(cudaMalloc(&d_Shm,      size_t(max_K + 1) * HM * sizeof(float4)));
        CUDA_CHECK(cudaMalloc(&d_Shm_mid,  size_t(max_K)     * HM * sizeof(float4)));
        CUDA_CHECK(cudaMalloc(&d_Shm_vc,   HM * sizeof(float4)));
        CUDA_CHECK(cudaMalloc(&d_Bhm_vc,   HM * sizeof(float4)));
        CUDA_CHECK(cudaMalloc(&d_Bhm_attn, size_t(max_K) * HM * sizeof(float4)));
        CUDA_CHECK(cudaMalloc(&d_gShm_mid, HM * sizeof(float4)));
        CUDA_CHECK(cudaMalloc(&d_gShm_in,  HM * sizeof(float4)));
        CUDA_CHECK(cudaMalloc(&d_rtc,      kStages * sizeof(ReactTcWeights)));
        CUDA_CHECK(cudaMalloc(&d_tpi,      size_t(max_B) * 65 * 4));
        CUDA_CHECK(cudaMalloc(&d_lm,       size_t(max_B) * 65 * 4));
        CUDA_CHECK(cudaMalloc(&d_pmask,    size_t(max_B) * 65 * 4));
        CUDA_CHECK(cudaMalloc(&d_tv,       size_t(max_B) * 4));
        CUDA_CHECK(cudaMalloc(&d_tm,       size_t(max_B) * 4));
        CUDA_CHECK(cudaMalloc(&d_pw,       size_t(max_B) * 4));
        CUDA_CHECK(cudaMalloc(&d_mw,       size_t(max_B) * 4));
        CUDA_CHECK(cudaMalloc(&d_vw,       size_t(max_B) * 4));
        CUDA_CHECK(cudaMalloc(&d_loss,     20));
        CUDA_CHECK(cudaMalloc(&d_gsq,      4));
        CUDA_CHECK(cudaMalloc(&d_logits,   size_t(max_B) * 65 * 4));
        CUDA_CHECK(cudaMalloc(&d_val,      size_t(max_B) * 4));
        CUDA_CHECK(cudaMalloc(&d_mar,      size_t(max_B) * 4));
        const size_t M = size_t(max_B) * 64;
        for (int st = 0; st < kStages; ++st) {
            CUDA_CHECK(cudaMalloc(&d_mqk[st],     size_t(sp.H) * 9 * 4));
            CUDA_CHECK(cudaMalloc(&d_gmqk[st],    size_t(sp.H) * 9 * 4));
            CUDA_CHECK(cudaMalloc(&d_eorb[st],    size_t(sp.H) * 100 * 4));
            CUDA_CHECK(cudaMalloc(&d_georb[st],   size_t(sp.H) * 100 * 4));
            CUDA_CHECK(cudaMalloc(&d_efull[st],   size_t(sp.H) * 4096 * 4));
            CUDA_CHECK(cudaMalloc(&d_efull_h[st], size_t(sp.H) * 4096 * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&d_gefull[st],  size_t(sp.H) * 4096 * 4));
            CUDA_CHECK(cudaMalloc(&d_ax_s0[st],   M * sp.R_ax * 4));
            CUDA_CHECK(cudaMalloc(&d_gax_s0[st],  M * sp.R_ax * 4));
        }

        CUDA_CHECK(cudaMalloc(&d_S,       size_t(max_K + 1) * M * sp.D    * 4));
        CUDA_CHECK(cudaMalloc(&d_S_mid,   size_t(max_K)     * M * sp.D    * 4));
        CUDA_CHECK(cudaMalloc(&d_S_vc,    M * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_B_vc,    M * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_M_vc,    size_t(max_B) * kVcNodes * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_gM_vc,   size_t(max_B) * kVcNodes * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_B_attn,  size_t(max_K)     * M * sp.D    * 4));
        CUDA_CHECK(cudaMalloc(&d_B_mix,   size_t(max_K)     * M * sp.D    * 4));
        CUDA_CHECK(cudaMalloc(&d_ax,      size_t(max_K)     * M * sp.R_ax  * 4));
        CUDA_CHECK(cudaMalloc(&d_up_pre,  size_t(max_K)     * M * sp.d_hid * 4));
        CUDA_CHECK(cudaMalloc(&d_up_act,  size_t(max_K)     * M * sp.d_hid * 4));
        CUDA_CHECK(cudaMalloc(&d_dn,      size_t(max_K)     * M * sp.R_ax  * 4));

        CUDA_CHECK(cudaMalloc(&d_M_reg,      size_t(max_B) * kNumRegs * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_M_glb,      size_t(max_B) * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_M_norm,     size_t(max_B) * std::max(1, sp.mnorm_dim) * 4));
        CUDA_CHECK(cudaMalloc(&d_u_val,      size_t(max_B) * sp.R_v * 4));
        CUDA_CHECK(cudaMalloc(&d_gM_reg,     size_t(max_B) * kNumRegs * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_gM_glb,     size_t(max_B) * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_gM_norm,    size_t(max_B) * std::max(1, sp.mnorm_dim) * 4));
        CUDA_CHECK(cudaMalloc(&d_gu_val,     size_t(max_B) * sp.R_v * 4));
        const size_t Mm = size_t(max_B) * kNumRegs;
        CUDA_CHECK(cudaMalloc(&d_m_mqk,      size_t(sp.H) * 9 * 4));
        CUDA_CHECK(cudaMalloc(&d_m_gmqk,     size_t(sp.H) * 9 * 4));
        CUDA_CHECK(cudaMalloc(&d_m_emacro,   size_t(sp.H) * kMacroOrbs * 4));
        CUDA_CHECK(cudaMalloc(&d_m_gemacro,  size_t(sp.H) * kMacroOrbs * 4));
        CUDA_CHECK(cudaMalloc(&d_m_S,        size_t(kMaxKm + 1) * Mm * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_m_S_mid,    size_t(kMaxKm) * Mm * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_m_B_attn,   size_t(kMaxKm) * Mm * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_m_B_mix,    size_t(kMaxKm) * Mm * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_m_ax0,      Mm * sp.R_ax_m * 4));
        CUDA_CHECK(cudaMalloc(&d_m_gax0,     Mm * sp.R_ax_m * 4));
        CUDA_CHECK(cudaMalloc(&d_m_ax_phi,   size_t(max_B) * sp.R_ax_m * 4));
        CUDA_CHECK(cudaMalloc(&d_m_gax_phi,  size_t(max_B) * sp.R_ax_m * 4));
        CUDA_CHECK(cudaMalloc(&d_m_ax,       size_t(kMaxKm) * Mm * sp.R_ax_m * 4));
        CUDA_CHECK(cudaMalloc(&d_m_up_pre,   size_t(kMaxKm) * Mm * sp.d_hid_m * 4));
        CUDA_CHECK(cudaMalloc(&d_m_up_act,   size_t(kMaxKm) * Mm * sp.d_hid_m * 4));
        CUDA_CHECK(cudaMalloc(&d_m_dn,       size_t(kMaxKm) * Mm * sp.R_ax_m * 4));
        CUDA_CHECK(cudaMalloc(&d_m_gS_cur,   Mm * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_m_gS_mid,   Mm * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_m_gS0,      Mm * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_m_gB_mix,   Mm * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_m_gdn,      Mm * sp.R_ax_m * 4));
        CUDA_CHECK(cudaMalloc(&d_m_gup_act,  Mm * sp.d_hid_m * 4));
        CUDA_CHECK(cudaMalloc(&d_m_gup_pre,  Mm * sp.d_hid_m * 4));
        CUDA_CHECK(cudaMalloc(&d_m_gax,      Mm * sp.R_ax_m * 4));
        CUDA_CHECK(cudaMalloc(&d_W_pself,  size_t(sp.pol_hid) * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_gW_pself, size_t(sp.pol_hid) * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_W_pqin,   size_t(sp.pol_hid) * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_gW_pqin,  size_t(sp.pol_hid) * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_W_pqout,  size_t(sp.pol_hid) * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_gW_pqout, size_t(sp.pol_hid) * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_W_pe,     size_t(sp.pol_hid) * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_gW_pe,    size_t(sp.pol_hid) * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_W_pdc,    size_t(sp.pol_hid) * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_gW_pdc,   size_t(sp.pol_hid) * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_W_pfg,    size_t(sp.pol_hid) * kPhaseDim * 4));
        CUDA_CHECK(cudaMalloc(&d_gW_pfg,   size_t(sp.pol_hid) * kPhaseDim * 4));

        CUDA_CHECK(cudaMalloc(&d_gS_cur,   M * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_gS_mid,   M * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_gS0,      M * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_gB_mix,   M * sp.D * 4));
        CUDA_CHECK(cudaMalloc(&d_gdn,      M * sp.R_ax * 4));
        CUDA_CHECK(cudaMalloc(&d_gup_act,  M * sp.d_hid * 4));
        CUDA_CHECK(cudaMalloc(&d_gup_pre,  M * sp.d_hid * 4));
        CUDA_CHECK(cudaMalloc(&d_gax,      M * sp.R_ax * 4));
    }

    ~CudaV4Engine() {
        if (fb_exec) cudaGraphExecDestroy(fb_exec);
        if (stream) { cudaStreamSynchronize(stream); cudaStreamDestroy(stream); }
        auto fh = [](void* p) { if (p) cudaFreeHost(p); };
        fh(h_stg_boards); fh(h_stg_tpi); fh(h_stg_lm); fh(h_stg_tv); fh(h_stg_tm); fh(h_stg_pw); fh(h_stg_mw); fh(h_stg_vw); fh(h_stg_pmask); fh(h_stg_loss);
        auto f = [](void* p) { if (p) cudaFree(p); };
        f(d_P); f(d_G); f(d_M); f(d_V); f(d_lr_mult); f(d_P_anchor); f(d_decay); f(d_boards); f(d_ded_tile); f(d_ded_feat); f(d_phi); f(d_gauge); f(d_leg_my); f(d_leg_opp); f(d_gcode); f(d_pself); f(d_pol_gu);
        f(d_Shm); f(d_Shm_mid); f(d_Shm_vc); f(d_Bhm_vc); f(d_Bhm_attn); f(d_gShm_mid); f(d_gShm_in); f(d_rtc);
        f(d_tpi); f(d_lm); f(d_pmask); f(d_tv); f(d_tm); f(d_pw); f(d_mw); f(d_vw); f(d_loss); f(d_gsq); f(d_logits); f(d_val); f(d_mar);
        for (int st = 0; st < kStages; ++st) {
            f(d_mqk[st]); f(d_gmqk[st]);
            f(d_eorb[st]); f(d_georb[st]);
            f(d_efull[st]); f(d_efull_h[st]); f(d_gefull[st]); f(d_ax_s0[st]); f(d_gax_s0[st]);
        }
        f(d_S); f(d_S_mid); f(d_S_vc); f(d_B_vc); f(d_M_vc); f(d_gM_vc); f(d_B_attn); f(d_B_mix);
        f(d_ax); f(d_up_pre); f(d_up_act); f(d_dn);
        f(d_M_reg); f(d_M_glb); f(d_M_norm); f(d_u_val); f(d_gM_reg); f(d_gM_glb); f(d_gM_norm); f(d_gu_val);
        f(d_m_mqk); f(d_m_gmqk); f(d_m_emacro); f(d_m_gemacro); f(d_m_S); f(d_m_S_mid); f(d_m_B_attn); f(d_m_B_mix);
        f(d_m_ax0); f(d_m_gax0); f(d_m_ax_phi); f(d_m_gax_phi);
        f(d_m_ax); f(d_m_up_pre); f(d_m_up_act); f(d_m_dn);
        f(d_m_gS_cur); f(d_m_gS_mid); f(d_m_gS0); f(d_m_gB_mix);
        f(d_m_gdn); f(d_m_gup_act); f(d_m_gup_pre); f(d_m_gax);
        f(d_W_pself); f(d_gW_pself); f(d_W_pqin); f(d_gW_pqin); f(d_W_pqout); f(d_gW_pqout);
        f(d_W_pe); f(d_gW_pe); f(d_W_pdc); f(d_gW_pdc); f(d_W_pfg); f(d_gW_pfg);
        f(d_gS_cur); f(d_gS_mid); f(d_gS0); f(d_gB_mix);
        f(d_gdn); f(d_gup_act); f(d_gup_pre); f(d_gax);
        if (cublas) cublasDestroy(cublas);
    }

    void UploadParams(const std::vector<float>& P, bool reset_opt = true) {
        CUDA_CHECK(cudaMemcpyAsync(d_P, P.data(), P.size() * 4, cudaMemcpyHostToDevice, stream));
        if (reset_opt) {
            CUDA_CHECK(cudaMemsetAsync(d_M, 0, P.size() * 4, stream));
            CUDA_CHECK(cudaMemsetAsync(d_V, 0, P.size() * 4, stream));
            step = 0;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    std::vector<float> DownloadParams() const {
        std::vector<float> P(size_t(sp.total_params));
        CUDA_CHECK(cudaMemcpyAsync(P.data(), d_P, P.size() * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return P;
    }
    std::vector<float> DownloadGrads() const {
        std::vector<float> G(size_t(sp.total_params));
        CUDA_CHECK(cudaMemcpyAsync(G.data(), d_G, G.size() * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return G;
    }

    void GemmNt(const float* A, const float* B, float* C, int M, int N, int K, float beta = 0.0f, int ldb = -1) {
        const float a = 1.0f;
        const int lb = (ldb > 0) ? ldb : K;
        CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &a, B, lb, A, K, &beta, C, N));
    }
    void GemmNn(const float* dC, const float* B, float* dA, int M, int N, int K, float beta = 0.0f, int ldb = -1) {
        const float a = 1.0f;
        const int lb = (ldb > 0) ? ldb : K;
        CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &a, B, lb, dC, N, &beta, dA, K));
    }
    void GemmTnAdd(const float* dC, const float* A, float* dB, int M, int N, int K, int ldc = -1) {
        const float a = 1.0f, b = 1.0f;
        const int lc = (ldc > 0) ? ldc : K;
        CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, &a, A, K, dC, N, &b, dB, lc));
    }

    void EnqueueForward(const uint8_t* pinned_boards, int B, int K1, int K2, bool save_all) {
        if (B <= 0 || B > max_B)
            throw std::runtime_error("CudaV4Engine::EnqueueForward invalid B=" + std::to_string(B) +
                                     " (max_B=" + std::to_string(max_B) + ")");
        if (K1 <= 0 || K2 <= 0 || K1 + K2 > max_K)
            throw std::runtime_error("CudaV4Engine::EnqueueForward invalid K1+K2=" +
                                     std::to_string(K1 + K2) + " (max_K=" + std::to_string(max_K) + ")");
        CUDA_CHECK(cudaMemcpyAsync(d_boards, pinned_boards, size_t(B) * 64, cudaMemcpyHostToDevice, stream));
        const int M = B * 64, Ktot = K1 + K2;
        const size_t s_s   = size_t(max_B) * 64 * sp.D;
        const size_t s_ax  = size_t(max_B) * 64 * sp.R_ax;
        const size_t s_hid = size_t(max_B) * 64 * sp.d_hid;

        k_layer0_v4_swar<<<B, 64, 0, stream>>>(d_boards, d_ded_tile, d_ded_feat, d_phi, d_gauge, B, d_gcode, d_leg_my, d_leg_opp);
        for (int st = 0; st < kStages; ++st) {
            k_reconstruct_mqk7<<<1, 32, 0, stream>>>(d_P + sp.blk[st].mqk_abw, d_P + sp.blk[st].mqk_ang, d_mqk[st], sp.H);
            k_reconstruct_eorb<<<(sp.H * 100 + 255) / 256, 256, 0, stream>>>(
                d_P + sp.blk[st].uoq, d_P + sp.blk[st].uok, d_eorb[st], sp.H, sp.R_o);
            k_expand_efull<<<(sp.H * 4096 + 255) / 256, 256, 0, stream>>>(
                d_P + sp.blk[st].ue, d_ana64, d_eorb[st], d_efull[st], sp.H, sp.R_e, use_mp ? d_efull_h[st] : nullptr);
        }
        k_v4_embed_fwd<<<(B * 64 * sp.H + 255) / 256, 256, 0, stream>>>(
            d_ded_tile, d_ded_feat, d_P + sp.off_tile, d_P + sp.off_hopf, d_P + sp.off_orbit, d_S, B, sp.H);

        // Precompute S0 @ P_in[:, D:2D]^T ONCE per stage (cuBLAS TF32 Tensor Cores beat scalar SMEM by 2.5x!)
        if (K1 > 0) GemmNt(d_S, d_P + sp.blk[0].pin + sp.D, d_ax_s0[0], M, sp.R_ax, sp.D, 0.0f, 2 * sp.D);
        if (K2 > 0) GemmNt(d_S, d_P + sp.blk[1].pin + sp.D, d_ax_s0[1], M, sp.R_ax, sp.D, 0.0f, 2 * sp.D);

        const size_t s_hm = size_t(max_B) * sp.H * 64;
        if (use_tc_react) {
            k_pack_react_weights<<<2, 256, 0, stream>>>(
                d_P + sp.blk[0].pin, d_P + sp.blk[0].wup, d_P + sp.blk[0].wdn, d_P + sp.blk[0].qout,
                d_P + sp.blk[1].pin, d_P + sp.blk[1].wup, d_P + sp.blk[1].wdn, d_P + sp.blk[1].qout, d_rtc, sp.d_hid);
            k_rm_to_hm_f4<<<B, 128, 0, stream>>>(d_S, d_Shm, B, sp.H);
        }

        for (int k = 0; k < Ktot; ++k) {
            const int st = (k < K1) ? 0 : 1;
            const auto& blk = sp.blk[st];
            const int i_in  = save_all ? k     : (k == 0 ? 0 : (1 + ((k - 1) & 1)));
            const int i_out = save_all ? k + 1 : (1 + (k & 1));
            const int i_tmp = save_all ? k     : 0;
            if (use_tc_react) {
                const float4* Shm_in_k = (k == K1 && K1 > 0 && K2 > 0) ? d_Shm_vc : (d_Shm + i_in * s_hm);
                k_v4_attn_fwd_mp<<<B * sp.H, 256, 0, stream>>>(
                    Shm_in_k, d_mqk[st], d_P + blk.vscale, d_P + blk.rv,
                    d_efull_h[st], d_gcode, d_P + blk.wg, d_P + blk.beta, d_P + blk.omega, d_P + blk.gamma,
                    d_Shm_mid + i_tmp * s_hm, save_all ? (d_Bhm_attn + i_tmp * s_hm) : nullptr, B, sp.H);
                k_v4_react_llg_fwd_tc<<<B, 128, 0, stream>>>(
                    d_Shm_mid + i_tmp * s_hm, d_ax_s0[st], d_rtc + st,
                    d_P + blk.bup, d_P + blk.bdn, d_P + blk.bout, d_P + blk.omega_mix, d_P + blk.gamma_mix,
                    d_Shm + i_out * s_hm, B, sp.d_hid);
                if (k == K1 - 1 && K1 > 0 && K2 > 0) {
                    k_v4_vcycle_fused_fwd_hm<<<B * sp.H, 64, 0, stream>>>(
                        d_Shm + i_out * s_hm, d_leg_my,
                        d_P + sp.off_vrot_vc, d_P + sp.off_vrot,
                        d_P + sp.off_wvc, d_P + sp.off_omvc, d_P + sp.off_gamvc,
                        d_Shm_vc, save_all ? d_Bhm_vc : nullptr, B, sp.H);
                }
            } else {
                const float* S_in_k = (k == K1 && K1 > 0 && K2 > 0) ? d_S_vc : (d_S + i_in * s_s);
                float4* Shm_k = d_Shm + i_tmp * s_hm;
                k_rm_to_hm_f4<<<B, 128, 0, stream>>>(S_in_k, Shm_k, B, sp.H);
                if (use_mp) {
                    k_v4_attn_fwd_mp<<<B * sp.H, 256, 0, stream>>>(
                        Shm_k, d_mqk[st], d_P + blk.vscale, d_P + blk.rv,
                        d_efull_h[st], d_gcode, d_P + blk.wg, d_P + blk.beta, d_P + blk.omega, d_P + blk.gamma,
                        d_Shm_mid, save_all ? (d_Bhm_attn + i_tmp * s_hm) : nullptr, B, sp.H);
                } else {
                    k_v4_attn_fwd<<<B * sp.H, 256, 0, stream>>>(
                        Shm_k, d_mqk[st], d_P + blk.vscale, d_P + blk.rv,
                        d_efull[st], d_gcode, d_P + blk.wg, d_P + blk.beta, d_P + blk.omega, d_P + blk.gamma,
                        d_Shm_mid, save_all ? (d_Bhm_attn + i_tmp * s_hm) : nullptr, B, sp.H);
                }
                k_hm_to_rm_f4<<<B, 128, 0, stream>>>(d_Shm_mid, d_S_mid + i_tmp * s_s, B, sp.H);

                GemmNt(d_S_mid + i_tmp * s_s, d_P + blk.pin, d_ax + i_tmp * s_ax, M, sp.R_ax, sp.D, 0.0f, 2 * sp.D);
                k_add_inplace<<<(M * sp.R_ax + 255) / 256, 256, 0, stream>>>(d_ax + i_tmp * s_ax, d_ax_s0[st], M * sp.R_ax);
                GemmNt(d_ax  + i_tmp * s_ax,  d_P + blk.wup, d_up_pre + i_tmp * s_hid, M, sp.d_hid, sp.R_ax);
                k_bias_silu_fwd<<<(M * sp.d_hid + 255) / 256, 256, 0, stream>>>(
                    d_up_pre + i_tmp * s_hid, d_up_act + i_tmp * s_hid, d_P + blk.bup, M, sp.d_hid);
                GemmNt(d_up_act + i_tmp * s_hid, d_P + blk.wdn, d_dn + i_tmp * s_ax, M, sp.R_ax, sp.d_hid, 0.0f);
                k_add_res_bias_fwd<<<(M * sp.R_ax + 255) / 256, 256, 0, stream>>>(
                    d_dn + i_tmp * s_ax, d_ax + i_tmp * s_ax, d_P + blk.bdn, M, sp.R_ax);
                GemmNt(d_dn + i_tmp * s_ax, d_P + blk.qout, d_B_mix + i_tmp * s_s, M, sp.D, sp.R_ax);
                k_add_bias_fwd<<<(M * sp.D + 255) / 256, 256, 0, stream>>>(d_B_mix + i_tmp * s_s, d_P + blk.bout, M, sp.D);

                k_v4_mix_llg_fwd<<<(B * 64 * sp.H + 255) / 256, 256, 0, stream>>>(
                    d_S_mid + i_tmp * s_s, d_B_mix + i_tmp * s_s,
                    d_P + blk.omega_mix, d_P + blk.gamma_mix,
                    d_S + i_out * s_s, B, sp.H);

                if (k == K1 - 1 && K1 > 0 && K2 > 0) {
                    const float* S_pre = d_S + i_out * s_s;
                    k_v4_vcycle_restrict<<<B, 32, 0, stream>>>(S_pre, d_P + sp.off_vrot_vc, d_P + sp.off_vrot, d_ded_feat, d_M_vc, B, sp.H);
                    k_v4_vcycle_prolong<<<B * sp.H, 64, 0, stream>>>(
                        S_pre, d_M_vc, d_P + sp.off_wvc, d_P + sp.off_omvc, d_P + sp.off_gamvc,
                        d_S_vc, save_all ? d_B_vc : nullptr, B, sp.H);
                }
            }
        }

        const int i_fin = save_all ? Ktot : (1 + ((Ktot - 1) & 1));
        if (use_tc_react) k_hm_to_rm_f4<<<B, 128, 0, stream>>>(d_Shm + i_fin * s_hm, d_S + i_fin * s_s, B, sp.H);
        const float* S_fin = d_S + i_fin * s_s;
        k_v4_kadanoff_fwd<<<B, 32, 0, stream>>>(S_fin, d_P + sp.off_vrot, d_M_reg, d_M_glb, B, sp.H);
        if (sp.val_mode != 2) {
            k_v4_mnorm_fwd<<<B, 32, 0, stream>>>(d_M_reg, d_M_norm, B, sp.H, sp.mnorm_grp);
        }

        // Open 15-Region Macro-Spinor LLG PDE (Km ticks, naked right before thin head!)
        const int Mm = B * kNumRegs, Km = sp.Km;
        const size_t sm_s   = size_t(max_B) * kNumRegs * sp.D;
        const size_t sm_ax  = size_t(max_B) * kNumRegs * sp.R_ax_m;
        const size_t sm_hid = size_t(max_B) * kNumRegs * sp.d_hid_m;
        k_reconstruct_mqk7<<<1, 32, 0, stream>>>(d_P + sp.off_m_mqk_abw, d_P + sp.off_m_mqk_ang, d_m_mqk, sp.H);
        const float* emacro_ptr = d_P + sp.off_m_emacro;
        if (sp.emacro_rank > 0) {
            k_v4_emacro_factor_fwd<<<(sp.H * kMacroOrbs + 255) / 256, 256, 0, stream>>>(
                d_P + sp.off_m_ebias, d_P + sp.off_m_eu, d_P + sp.off_m_ev, d_m_emacro, sp.H, sp.emacro_rank);
            emacro_ptr = d_m_emacro;
        }
        k_v3_macro_init_fwd<<<B, 32, 0, stream>>>(d_M_reg, d_P + sp.off_mtype, d_m_S, B, sp.H);
        if (Km > 0) {
            GemmNt(d_m_S, d_P + sp.off_m_pin + sp.D, d_m_ax0, Mm, sp.R_ax_m, sp.D, 0.0f, 2 * sp.D);
            GemmNt(d_phi, d_P + sp.off_m_pphi, d_m_ax_phi, B, sp.R_ax_m, kPhaseDim, 0.0f);
        }
        for (int km = 0; km < Km; ++km) {
            const int i_in  = save_all ? km     : (km == 0 ? 0 : (1 + ((km - 1) & 1)));
            const int i_out = save_all ? km + 1 : (1 + (km & 1));
            const int i_tmp = save_all ? km     : 0;
            k_v3_macro_attn_fwd<<<B * sp.H, 32, 0, stream>>>(
                d_m_S + i_in * sm_s, d_m_mqk, d_P + sp.off_m_vscale, d_P + sp.off_m_rv,
                emacro_ptr, d_P + sp.off_m_beta, d_P + sp.off_m_omega, d_P + sp.off_m_gamma,
                d_m_S_mid + i_tmp * sm_s, save_all ? (d_m_B_attn + i_tmp * sm_s) : nullptr, B, sp.H);
            GemmNt(d_m_S_mid + i_tmp * sm_s, d_P + sp.off_m_pin, d_m_ax + i_tmp * sm_ax, Mm, sp.R_ax_m, sp.D, 0.0f, 2 * sp.D);
            k_add_inplace<<<(Mm * sp.R_ax_m + 255) / 256, 256, 0, stream>>>(d_m_ax + i_tmp * sm_ax, d_m_ax0, Mm * sp.R_ax_m);
            k_v3_macro_add_phi_fwd<<<(Mm * sp.R_ax_m + 255) / 256, 256, 0, stream>>>(d_m_ax + i_tmp * sm_ax, d_m_ax_phi, B, sp.R_ax_m);
            GemmNt(d_m_ax + i_tmp * sm_ax, d_P + sp.off_m_wup, d_m_up_pre + i_tmp * sm_hid, Mm, sp.d_hid_m, sp.R_ax_m);
            k_bias_silu_fwd<<<(Mm * sp.d_hid_m + 255) / 256, 256, 0, stream>>>(
                d_m_up_pre + i_tmp * sm_hid, d_m_up_act + i_tmp * sm_hid, d_P + sp.off_m_bup, Mm, sp.d_hid_m);
            GemmNt(d_m_up_act + i_tmp * sm_hid, d_P + sp.off_m_wdn, d_m_dn + i_tmp * sm_ax, Mm, sp.R_ax_m, sp.d_hid_m, 0.0f);
            k_add_res_bias_fwd<<<(Mm * sp.R_ax_m + 255) / 256, 256, 0, stream>>>(
                d_m_dn + i_tmp * sm_ax, d_m_ax + i_tmp * sm_ax, d_P + sp.off_m_bdn, Mm, sp.R_ax_m);
            GemmNt(d_m_dn + i_tmp * sm_ax, d_P + sp.off_m_qout, d_m_B_mix + i_tmp * sm_s, Mm, sp.D, sp.R_ax_m);
            k_add_bias_fwd<<<(Mm * sp.D + 255) / 256, 256, 0, stream>>>(d_m_B_mix + i_tmp * sm_s, d_P + sp.off_m_bout, Mm, sp.D);
            k_v3_macro_mix_llg_fwd<<<(B * kNumRegs * sp.H + 255) / 256, 256, 0, stream>>>(
                d_m_S_mid + i_tmp * sm_s, d_m_B_mix + i_tmp * sm_s,
                d_P + sp.off_m_omega_mix, d_P + sp.off_m_gamma_mix,
                d_m_S + i_out * sm_s, B, sp.H);
        }
        const int im_fin = save_all ? Km : (Km == 0 ? 0 : (1 + ((Km - 1) & 1)));
        const float* M_fin = d_m_S + im_fin * sm_s;
        const bool has_vmar  = (sp.val_mode == 0 || sp.val_mode == 3);
        const bool has_vfilm = (sp.val_mode == 1 || sp.val_mode == 3);
        const bool has_mfilm = (sp.val_mode == 1);
        const bool has_uval  = (sp.pol_ctx_mode == 1 || sp.pol_ctx_mode == 3);
        k_v4_val_head_fwd<<<B, 64, 0, stream>>>(
            M_fin, d_M_glb, d_M_norm, d_phi, sp.H, sp.mnorm_dim, sp.R_v, sp.R_m, sp.val_mode,
            d_P + sp.off_vthin, has_vmar ? (d_P + sp.off_vmar) : nullptr,
            d_P + sp.off_wvp, d_P + sp.off_wmp,
            d_P + sp.off_wvphi, d_P + sp.off_bv2, d_P + sp.off_wmphi, d_P + sp.off_bm2,
            has_vfilm ? (d_P + sp.off_wvfg) : nullptr,
            has_vfilm ? (d_P + sp.off_wvfb) : nullptr,
            has_vfilm ? (d_P + sp.off_wv2r) : nullptr,
            has_mfilm ? (d_P + sp.off_wm2r) : nullptr,
            d_val, d_mar, has_uval ? d_u_val : nullptr);

        const int npd_g = (sp.pol_hid * sp.D + 255) / 256;
        k_mat_factor_fwd<<<npd_g, 256, 0, stream>>>(d_P + sp.off_cp_self, d_P + sp.off_bpol, d_W_pself, sp.pol_hid, sp.R_pb, sp.D);
        k_mat_factor_fwd<<<npd_g, 256, 0, stream>>>(d_P + sp.off_cp_qin,  d_P + sp.off_bpol, d_W_pqin,  sp.pol_hid, sp.R_pb, sp.D);
        k_mat_factor_fwd<<<npd_g, 256, 0, stream>>>(d_P + sp.off_cp_qout, d_P + sp.off_bpol, d_W_pqout, sp.pol_hid, sp.R_pb, sp.D);
        k_mat_factor_fwd<<<npd_g, 256, 0, stream>>>(d_P + sp.off_cp_e,    d_P + sp.off_bpol, d_W_pe,    sp.pol_hid, sp.R_pb, sp.D);
        k_mat_factor_fwd<<<npd_g, 256, 0, stream>>>(d_P + sp.off_cp_dc,   d_P + sp.off_bpol, d_W_pdc,   sp.pol_hid, sp.R_pb, sp.D);
        k_pfg10_fwd<<<(sp.pol_hid * kPhaseDim + 255) / 256, 256, 0, stream>>>(
            d_P + sp.off_upfg, d_P + sp.off_vpfg, d_W_pfg, sp.pol_hid, sp.R_pfg);
        GemmNt(S_fin, d_W_pself, d_pself, M, sp.pol_hid, sp.D);
        k_v4_pol_fwd<<<B, 64, 0, stream>>>(
            S_fin, d_pself, d_M_reg, M_fin, d_M_glb, d_ded_feat, d_phi,
            has_uval ? d_u_val : nullptr,
            sp.D, sp.pol_hid, sp.R_v, sp.pol_ctx_mode,
            d_W_pqin, d_W_pqout, d_W_pe, d_W_pdc,
            (sp.pol_ctx_mode != 0) ? (d_P + sp.off_greg) : nullptr,
            has_uval ? (d_P + sp.off_wpmfin) : nullptr,
            d_P + sp.off_wpskip,
            d_P + sp.off_bp1, d_W_pfg,
            d_P + sp.off_wp2, d_P + sp.off_bp2, d_P + sp.off_wpass, d_P + sp.off_bpass,
            d_P + sp.off_wleg, d_P + sp.off_cleg, d_P + sp.off_aleg,
            d_logits);
    }

    void Forward(const uint8_t* h_boards, int B, int K1, int K2, bool save_all) {
        if (B <= 0 || B > max_B)
            throw std::runtime_error("CudaV4Engine::Forward invalid B=" + std::to_string(B) +
                                     " (max_B=" + std::to_string(max_B) + ")");
        if (K1 <= 0 || K2 <= 0 || K1 + K2 > max_K)
            throw std::runtime_error("CudaV4Engine::Forward invalid K1+K2=" +
                                     std::to_string(K1 + K2) + " (max_K=" + std::to_string(max_K) + ")");
        std::memcpy(h_stg_boards, h_boards, size_t(B) * 64);
        EnqueueForward(h_stg_boards, B, K1, K2, save_all);
    }

    void EnqueueForwardBackward(const FbGraphKey& key) {
        const int B = key.B, K1 = key.K1, K2 = key.K2, Ktot = K1 + K2;
        EnqueueForward(h_stg_boards, B, K1, K2, /*save_all=*/true);
        CUDA_CHECK(cudaMemcpyAsync(d_tpi, h_stg_tpi, size_t(B) * 65 * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_lm,  h_stg_lm,  size_t(B) * 65 * 4, cudaMemcpyHostToDevice, stream));
        if (key.has_pmask) CUDA_CHECK(cudaMemcpyAsync(d_pmask, h_stg_pmask, size_t(B) * 65 * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tv,  h_stg_tv,  size_t(B) * 4,      cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tm,  h_stg_tm,  size_t(B) * 4,      cudaMemcpyHostToDevice, stream));
        if (key.has_pw) CUDA_CHECK(cudaMemcpyAsync(d_pw, h_stg_pw, size_t(B) * 4, cudaMemcpyHostToDevice, stream));
        if (key.has_mw) CUDA_CHECK(cudaMemcpyAsync(d_mw, h_stg_mw, size_t(B) * 4, cudaMemcpyHostToDevice, stream));
        if (key.has_vw) CUDA_CHECK(cudaMemcpyAsync(d_vw, h_stg_vw, size_t(B) * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(d_G, 0, size_t(sp.total_params) * 4, stream));
        CUDA_CHECK(cudaMemsetAsync(d_loss, 0, 20, stream));
        CUDA_CHECK(cudaMemsetAsync(d_m_gmqk,   0, size_t(sp.H) * 9 * 4, stream));
        if (sp.emacro_rank > 0) CUDA_CHECK(cudaMemsetAsync(d_m_gemacro, 0, size_t(sp.H) * kMacroOrbs * 4, stream));
        CUDA_CHECK(cudaMemsetAsync(d_gW_pself, 0, size_t(sp.pol_hid) * sp.D * 4, stream));
        CUDA_CHECK(cudaMemsetAsync(d_gW_pqin,  0, size_t(sp.pol_hid) * sp.D * 4, stream));
        CUDA_CHECK(cudaMemsetAsync(d_gW_pqout, 0, size_t(sp.pol_hid) * sp.D * 4, stream));
        CUDA_CHECK(cudaMemsetAsync(d_gW_pe,    0, size_t(sp.pol_hid) * sp.D * 4, stream));
        CUDA_CHECK(cudaMemsetAsync(d_gW_pdc,   0, size_t(sp.pol_hid) * sp.D * 4, stream));
        CUDA_CHECK(cudaMemsetAsync(d_gW_pfg,   0, size_t(sp.pol_hid) * kPhaseDim * 4, stream));
        for (int st = 0; st < kStages; ++st) {
            CUDA_CHECK(cudaMemsetAsync(d_gmqk[st],   0, size_t(sp.H) * 9 * 4, stream));
            CUDA_CHECK(cudaMemsetAsync(d_gefull[st], 0, size_t(sp.H) * 4096 * 4, stream));
        }

        const int M = B * 64;
        const size_t s_s   = size_t(max_B) * 64 * sp.D;
        const size_t s_ax  = size_t(max_B) * 64 * sp.R_ax;
        const size_t s_hid = size_t(max_B) * 64 * sp.d_hid;

        if (!use_tc_react) {
            CUDA_CHECK(cudaMemsetAsync(d_gax_s0[0], 0, size_t(M) * sp.R_ax * 4, stream));
            CUDA_CHECK(cudaMemsetAsync(d_gax_s0[1], 0, size_t(M) * sp.R_ax * 4, stream));
        }

        // Readout Backward: Zero shared accumulators -> Policy FIRST (feeds d_gu_val!) -> Value SECOND -> Macro PDE -> M_norm -> Kadanoff!
        const float* S_fin = d_S + Ktot * s_s;
        const int Mm = B * kNumRegs, Km = sp.Km;
        const size_t sm_s   = size_t(max_B) * kNumRegs * sp.D;
        const size_t sm_ax  = size_t(max_B) * kNumRegs * sp.R_ax_m;
        const size_t sm_hid = size_t(max_B) * kNumRegs * sp.d_hid_m;
        const float* M_fin = d_m_S + Km * sm_s;

        const bool has_vmar  = (sp.val_mode == 0 || sp.val_mode == 3);
        const bool has_vfilm = (sp.val_mode == 1 || sp.val_mode == 3);
        const bool has_mfilm = (sp.val_mode == 1);
        const bool has_uval  = (sp.pol_ctx_mode == 1 || sp.pol_ctx_mode == 3);
        CUDA_CHECK(cudaMemsetAsync(d_m_gS_cur, 0, size_t(Mm) * sp.D * 4, stream));
        CUDA_CHECK(cudaMemsetAsync(d_gM_reg,   0, size_t(Mm) * sp.D * 4, stream));
        CUDA_CHECK(cudaMemsetAsync(d_gM_glb,   0, size_t(B)  * sp.D * 4, stream));
        if (has_uval) CUDA_CHECK(cudaMemsetAsync(d_gu_val, 0, size_t(B) * sp.R_v * 4, stream));

        const int npol_chunks = (B + kPolBwdChunk - 1) / kPolBwdChunk;
        k_v4_pol_bwd<<<npol_chunks, 64, 0, stream>>>(
            S_fin, d_pself, d_M_reg, M_fin, d_M_glb, d_ded_feat, d_phi,
            has_uval ? d_u_val : nullptr,
            sp.D, sp.pol_hid, sp.R_v, sp.pol_ctx_mode,
            d_W_pqin, d_W_pqout, d_W_pe, d_W_pdc,
            (sp.pol_ctx_mode != 0) ? (d_P + sp.off_greg) : nullptr,
            has_uval ? (d_P + sp.off_wpmfin) : nullptr,
            d_P + sp.off_wpskip,
            d_P + sp.off_bp1, d_W_pfg,
            d_P + sp.off_wp2, d_P + sp.off_bp2, d_P + sp.off_wpass, d_P + sp.off_bpass,
            d_P + sp.off_wleg, d_P + sp.off_cleg, d_P + sp.off_aleg,
            d_tpi, d_lm, key.has_pmask ? d_pmask : nullptr, key.has_pw ? d_pw : nullptr, key.lam_leg, B,
            d_pol_gu, d_gS_cur, d_gM_reg, d_m_gS_cur, d_gM_glb,
            has_uval ? d_gu_val : nullptr,
            d_gW_pqin, d_gW_pqout, d_gW_pe, d_gW_pdc,
            (sp.pol_ctx_mode != 0) ? (d_G + sp.off_greg) : nullptr,
            has_uval ? (d_G + sp.off_wpmfin) : nullptr,
            d_G + sp.off_wpskip,
            d_G + sp.off_bp1, d_gW_pfg,
            d_G + sp.off_wp2, d_G + sp.off_bp2, d_G + sp.off_wpass, d_G + sp.off_bpass,
            d_G + sp.off_wleg, d_G + sp.off_cleg, d_G + sp.off_aleg,
            d_loss);
        GemmNn(d_pol_gu, d_W_pself, d_gS_cur, M, sp.pol_hid, sp.D, 1.0f);
        GemmTnAdd(d_pol_gu, S_fin, d_gW_pself, M, sp.pol_hid, sp.D);
        const int ncu_g = (sp.pol_hid * sp.R_pb + 255) / 256;
        const int nbv_g = (sp.R_pb * sp.D + 255) / 256;
        auto bwd_pol_share = [&](const float* gW, int off_c) {
            k_mat_factor_bwd_u<<<ncu_g, 256, 0, stream>>>(gW, d_P + sp.off_bpol, d_G + off_c,     sp.pol_hid, sp.R_pb, sp.D);
            k_mat_factor_bwd_v<<<nbv_g, 256, 0, stream>>>(gW, d_P + off_c,       d_G + sp.off_bpol, sp.pol_hid, sp.R_pb, sp.D);
        };
        bwd_pol_share(d_gW_pself, sp.off_cp_self);
        bwd_pol_share(d_gW_pqin,  sp.off_cp_qin);
        bwd_pol_share(d_gW_pqout, sp.off_cp_qout);
        bwd_pol_share(d_gW_pe,    sp.off_cp_e);
        bwd_pol_share(d_gW_pdc,   sp.off_cp_dc);
        k_pfg10_bwd_u<<<(sp.pol_hid * sp.R_pfg + 255) / 256, 256, 0, stream>>>(
            d_gW_pfg, d_P + sp.off_vpfg, d_G + sp.off_upfg, sp.pol_hid, sp.R_pfg);
        k_pfg10_bwd_v<<<(sp.R_pfg * kPolPhaseDim + 255) / 256, 256, 0, stream>>>(
            d_gW_pfg, d_P + sp.off_upfg, d_G + sp.off_vpfg, sp.pol_hid, sp.R_pfg);

        k_v4_val_head_bwd<<<B, 64, 0, stream>>>(
            M_fin, d_M_glb, d_M_norm, d_phi, sp.H, sp.mnorm_dim, sp.R_v, sp.R_m, sp.val_mode,
            d_P + sp.off_vthin, has_vmar ? (d_P + sp.off_vmar) : nullptr,
            d_P + sp.off_wvp, d_P + sp.off_wmp,
            d_P + sp.off_wvphi, d_P + sp.off_bv2, d_P + sp.off_wmphi, d_P + sp.off_bm2,
            has_vfilm ? (d_P + sp.off_wvfg) : nullptr,
            has_vfilm ? (d_P + sp.off_wvfb) : nullptr,
            has_vfilm ? (d_P + sp.off_wv2r) : nullptr,
            has_mfilm ? (d_P + sp.off_wm2r) : nullptr,
            has_uval ? d_gu_val : nullptr,
            d_tv, d_tm, key.has_vw ? d_vw : nullptr, key.has_mw ? d_mw : nullptr,
            key.lam_val, key.lam_mar, B,
            d_m_gS_cur, d_gM_glb, d_gM_norm,
            d_G + sp.off_vthin, has_vmar ? (d_G + sp.off_vmar) : nullptr,
            d_G + sp.off_wvp, d_G + sp.off_wmp,
            d_G + sp.off_wvphi, d_G + sp.off_bv2, d_G + sp.off_wmphi, d_G + sp.off_bm2,
            has_vfilm ? (d_G + sp.off_wvfg) : nullptr,
            has_vfilm ? (d_G + sp.off_wvfb) : nullptr,
            has_vfilm ? (d_G + sp.off_wv2r) : nullptr,
            has_mfilm ? (d_G + sp.off_wm2r) : nullptr,
            d_loss);

        // Open 15-Region Macro-Spinor LLG PDE Backward (km = Km..1)
        const float* emacro_ptr = (sp.emacro_rank > 0) ? d_m_emacro : (d_P + sp.off_m_emacro);
        float* gemacro_ptr      = (sp.emacro_rank > 0) ? d_m_gemacro : (d_G + sp.off_m_emacro);
        if (Km > 0) {
            CUDA_CHECK(cudaMemsetAsync(d_m_gax0,    0, size_t(Mm) * sp.R_ax_m * 4, stream));
            CUDA_CHECK(cudaMemsetAsync(d_m_gax_phi, 0, size_t(B)  * sp.R_ax_m * 4, stream));
            for (int km = Km; km >= 1; --km) {
                const int it = km - 1;
                k_v3_macro_mix_llg_bwd<<<(B * kNumRegs * sp.H + 255) / 256, 256, 0, stream>>>(
                    d_m_S_mid + it * sm_s, d_m_B_mix + it * sm_s,
                    d_P + sp.off_m_omega_mix, d_P + sp.off_m_gamma_mix,
                    d_m_gS_cur, d_m_gS_mid, d_m_gB_mix,
                    d_G + sp.off_m_omega_mix, d_G + sp.off_m_gamma_mix, B, sp.H);
                k_bias_bwd<<<dim3((sp.D + 31) / 32, 32), dim3(32, 8), 0, stream>>>(d_m_gB_mix, d_G + sp.off_m_bout, Mm, sp.D);
                GemmTnAdd(d_m_gB_mix, d_m_dn + it * sm_ax, d_G + sp.off_m_qout, Mm, sp.D, sp.R_ax_m);
                GemmNn(d_m_gB_mix, d_P + sp.off_m_qout, d_m_gdn, Mm, sp.D, sp.R_ax_m);
                k_bias_bwd<<<dim3((sp.R_ax_m + 31) / 32, 32), dim3(32, 8), 0, stream>>>(d_m_gdn, d_G + sp.off_m_bdn, Mm, sp.R_ax_m);
                GemmTnAdd(d_m_gdn, d_m_up_act + it * sm_hid, d_G + sp.off_m_wdn, Mm, sp.R_ax_m, sp.d_hid_m);
                GemmNn(d_m_gdn, d_P + sp.off_m_wdn, d_m_gup_act, Mm, sp.R_ax_m, sp.d_hid_m);
                k_bias_silu_bwd<<<(Mm * sp.d_hid_m + 255) / 256, 256, 0, stream>>>(
                    d_m_up_pre + it * sm_hid, d_m_gup_act, d_m_gup_pre, Mm, sp.d_hid_m);
                k_bias_bwd<<<dim3((sp.d_hid_m + 31) / 32, 32), dim3(32, 8), 0, stream>>>(d_m_gup_pre, d_G + sp.off_m_bup, Mm, sp.d_hid_m);
                GemmTnAdd(d_m_gup_pre, d_m_ax + it * sm_ax, d_G + sp.off_m_wup, Mm, sp.d_hid_m, sp.R_ax_m);
                GemmNn(d_m_gup_pre, d_P + sp.off_m_wup, d_m_gax, Mm, sp.d_hid_m, sp.R_ax_m, 0.0f);
                k_add_inplace<<<(Mm * sp.R_ax_m + 255) / 256, 256, 0, stream>>>(d_m_gax, d_m_gdn, Mm * sp.R_ax_m);
                k_v3_macro_add_phi_bwd<<<(B * sp.R_ax_m + 255) / 256, 256, 0, stream>>>(d_m_gax, d_m_gax_phi, B, sp.R_ax_m);
                GemmTnAdd(d_m_gax, d_m_S_mid + it * sm_s, d_G + sp.off_m_pin, Mm, sp.R_ax_m, sp.D, 2 * sp.D);
                GemmNn(d_m_gax, d_P + sp.off_m_pin, d_m_gS_mid, Mm, sp.R_ax_m, sp.D, 1.0f, 2 * sp.D);
                k_add_inplace<<<(Mm * sp.R_ax_m + 255) / 256, 256, 0, stream>>>(d_m_gax0, d_m_gax, Mm * sp.R_ax_m);
                k_v3_macro_attn_bwd<<<B * sp.H, 32, 0, stream>>>(
                    d_m_S + it * sm_s, d_m_B_attn + it * sm_s,
                    d_m_mqk, d_P + sp.off_m_vscale, d_P + sp.off_m_rv,
                    emacro_ptr, d_P + sp.off_m_beta, d_P + sp.off_m_omega, d_P + sp.off_m_gamma,
                    d_m_gS_mid, d_m_gS_cur,
                    d_m_gmqk, d_G + sp.off_m_vscale, d_G + sp.off_m_rv, gemacro_ptr,
                    d_G + sp.off_m_beta, d_G + sp.off_m_omega, d_G + sp.off_m_gamma, B, sp.H);
            }
            if (sp.emacro_rank > 0) {
                const int em_n = std::max({kMacroOrbs, sp.H * sp.emacro_rank, sp.emacro_rank * kMacroOrbs});
                k_v4_emacro_factor_bwd<<<(em_n + 255) / 256, 256, 0, stream>>>(
                    d_m_gemacro, d_P + sp.off_m_eu, d_P + sp.off_m_ev,
                    d_G + sp.off_m_ebias, d_G + sp.off_m_eu, d_G + sp.off_m_ev, sp.H, sp.emacro_rank);
            }
            k_mqk7_bwd<<<1, 32, 0, stream>>>(d_m_gmqk, d_P + sp.off_m_mqk_abw, d_P + sp.off_m_mqk_ang, d_G + sp.off_m_mqk_abw, d_G + sp.off_m_mqk_ang, sp.H);
            GemmTnAdd(d_m_gax_phi, d_phi, d_G + sp.off_m_pphi, B, sp.R_ax_m, kPhaseDim);
            GemmTnAdd(d_m_gax0, d_m_S, d_G + sp.off_m_pin + sp.D, Mm, sp.R_ax_m, sp.D, 2 * sp.D);
            GemmNn(d_m_gax0, d_P + sp.off_m_pin + sp.D, d_m_gS_cur, Mm, sp.R_ax_m, sp.D, 1.0f, 2 * sp.D);
        }
        k_v3_macro_init_bwd<<<B, 32, 0, stream>>>(
            d_M_reg, d_P + sp.off_mtype, d_m_S, d_m_gS_cur, d_gM_reg, d_G + sp.off_mtype, B, sp.H);
        if (sp.val_mode != 2) {
            k_v4_mnorm_bwd<<<B, 32, 0, stream>>>(d_M_reg, d_gM_norm, d_gM_reg, B, sp.H, sp.mnorm_grp);
        }
        k_v4_kadanoff_bwd<<<B, 32, 0, stream>>>(
            S_fin, d_P + sp.off_vrot, d_gM_reg, d_gM_glb,
            d_gS_cur, d_G + sp.off_vrot, B, sp.H);

        // Two-Stage Native S^2 Trunk Backward
        const size_t s_hm = size_t(max_B) * sp.H * 64;
        const int attn_chunk = (B >= 1024) ? 64 : ((B >= 512) ? 32 : 16);
        const int nchunks_mp = (B + attn_chunk - 1) / attn_chunk;
        if (use_tc_react) k_rm_to_hm_f4<<<B, 128, 0, stream>>>(d_gS_cur, d_gShm_in, B, sp.H);
        for (int k = Ktot; k >= 1; --k) {
            const int i_tmp = k - 1;
            const int st = (i_tmp < K1) ? 0 : 1;
            const auto& blk = sp.blk[st];

            if (use_tc_react) {
                const int nrc = (B + kReactBwdChunk - 1) / kReactBwdChunk;
                const bool init_gax0 = (st == 1) ? (k == Ktot) : (k == K1);
                k_v4_react_llg_bwd_tc<<<nrc, 128, 0, stream>>>(
                    d_Shm_mid + i_tmp * s_hm, d_ax_s0[st], d_rtc + st,
                    d_P + blk.bup, d_P + blk.bdn, d_P + blk.bout, d_P + blk.omega_mix, d_P + blk.gamma_mix,
                    d_gShm_in, d_gShm_mid, d_gax_s0[st],
                    d_G + blk.pin, d_G + blk.wup, d_G + blk.bup,
                    d_G + blk.wdn, d_G + blk.bdn, d_G + blk.qout, d_G + blk.bout,
                    d_G + blk.omega_mix, d_G + blk.gamma_mix, B, sp.d_hid, init_gax0);
                const float4* Shm_in_k = (i_tmp == K1 && K1 > 0 && K2 > 0) ? d_Shm_vc : (d_Shm + i_tmp * s_hm);
                k_v4_attn_bwd_mp<<<nchunks_mp * sp.H, 256, 0, stream>>>(
                    Shm_in_k, d_Bhm_attn + i_tmp * s_hm,
                    d_mqk[st], d_P + blk.vscale, d_P + blk.rv, d_efull_h[st], d_gcode, d_P + blk.wg,
                    d_P + blk.beta, d_P + blk.omega, d_P + blk.gamma,
                    d_gShm_mid, d_gShm_in,
                    d_gmqk[st], d_G + blk.vscale, d_G + blk.rv, d_gefull[st], d_G + blk.wg,
                    d_G + blk.beta, d_G + blk.omega, d_G + blk.gamma, B, sp.H, attn_chunk);
                if (i_tmp == K1 && K1 > 0 && K2 > 0) {
                    const int nvc = (B + kVcBwdChunk - 1) / kVcBwdChunk;
                    k_v4_vcycle_fused_bwd_hm<<<nvc * sp.H, 64, 0, stream>>>(
                        d_Shm + K1 * s_hm, d_Bhm_vc, d_leg_my,
                        d_P + sp.off_vrot_vc, d_P + sp.off_vrot,
                        d_P + sp.off_wvc, d_P + sp.off_omvc, d_P + sp.off_gamvc,
                        d_gShm_in,
                        d_G + sp.off_vrot_vc, d_G + sp.off_vrot,
                        d_G + sp.off_wvc, d_G + sp.off_omvc, d_G + sp.off_gamvc, B, sp.H);
                }
            } else {
                const int nchunks = (B + kAttnBwdChunk - 1) / kAttnBwdChunk;
                k_v4_mix_llg_bwd<<<std::min(256, (B * 64 * sp.H + 255) / 256), 256, 0, stream>>>(
                    d_S_mid + i_tmp * s_s, d_B_mix + i_tmp * s_s,
                    d_P + blk.omega_mix, d_P + blk.gamma_mix,
                    d_gS_cur, d_gS_mid, d_gB_mix,
                    d_G + blk.omega_mix, d_G + blk.gamma_mix, B, sp.H);

                k_bias_bwd<<<dim3((sp.D + 31) / 32, 32), dim3(32, 8), 0, stream>>>(d_gB_mix, d_G + blk.bout, M, sp.D);
                GemmTnAdd(d_gB_mix, d_dn + i_tmp * s_ax, d_G + blk.qout, M, sp.D, sp.R_ax);
                GemmNn(d_gB_mix, d_P + blk.qout, d_gdn, M, sp.D, sp.R_ax);

                k_bias_bwd<<<dim3((sp.R_ax + 31) / 32, 32), dim3(32, 8), 0, stream>>>(d_gdn, d_G + blk.bdn, M, sp.R_ax);
                GemmTnAdd(d_gdn, d_up_act + i_tmp * s_hid, d_G + blk.wdn, M, sp.R_ax, sp.d_hid);
                GemmNn(d_gdn, d_P + blk.wdn, d_gup_act, M, sp.R_ax, sp.d_hid);

                k_bias_silu_bwd<<<(M * sp.d_hid + 255) / 256, 256, 0, stream>>>(
                    d_up_pre + i_tmp * s_hid, d_gup_act, d_gup_pre, M, sp.d_hid);
                k_bias_bwd<<<dim3((sp.d_hid + 31) / 32, 32), dim3(32, 8), 0, stream>>>(d_gup_pre, d_G + blk.bup, M, sp.d_hid);
                GemmTnAdd(d_gup_pre, d_ax + i_tmp * s_ax, d_G + blk.wup, M, sp.d_hid, sp.R_ax);
                GemmNn(d_gup_pre, d_P + blk.wup, d_gax, M, sp.d_hid, sp.R_ax, 0.0f);
                k_add_inplace<<<(M * sp.R_ax + 255) / 256, 256, 0, stream>>>(d_gax, d_gdn, M * sp.R_ax);

                GemmTnAdd(d_gax, d_S_mid + i_tmp * s_s, d_G + blk.pin, M, sp.R_ax, sp.D, 2 * sp.D);
                GemmNn(d_gax, d_P + blk.pin, d_gS_mid, M, sp.R_ax, sp.D, 1.0f, 2 * sp.D);
                k_add_inplace<<<(M * sp.R_ax + 255) / 256, 256, 0, stream>>>(d_gax_s0[st], d_gax, M * sp.R_ax);

                k_rm_to_hm_f4<<<B, 128, 0, stream>>>(d_gS_mid, d_gShm_mid, B, sp.H);
                if (use_mp) {
                    k_v4_attn_bwd_mp<<<nchunks_mp * sp.H, 256, 0, stream>>>(
                        d_Shm + i_tmp * s_hm, d_Bhm_attn + i_tmp * s_hm,
                        d_mqk[st], d_P + blk.vscale, d_P + blk.rv, d_efull_h[st], d_gcode, d_P + blk.wg,
                        d_P + blk.beta, d_P + blk.omega, d_P + blk.gamma,
                        d_gShm_mid, d_gShm_in,
                        d_gmqk[st], d_G + blk.vscale, d_G + blk.rv, d_gefull[st], d_G + blk.wg,
                        d_G + blk.beta, d_G + blk.omega, d_G + blk.gamma, B, sp.H, attn_chunk);
                } else {
                    k_v4_attn_bwd<<<nchunks * sp.H, 256, 0, stream>>>(
                        d_Shm + i_tmp * s_hm, d_Bhm_attn + i_tmp * s_hm,
                        d_mqk[st], d_P + blk.vscale, d_P + blk.rv, d_efull[st], d_gcode, d_P + blk.wg,
                        d_P + blk.beta, d_P + blk.omega, d_P + blk.gamma,
                        d_gShm_mid, d_gShm_in,
                        d_gmqk[st], d_G + blk.vscale, d_G + blk.rv, d_gefull[st], d_G + blk.wg,
                        d_G + blk.beta, d_G + blk.omega, d_G + blk.gamma, B, sp.H);
                }
                k_hm_to_rm_f4<<<B, 128, 0, stream>>>(d_gShm_in, d_gS_cur, B, sp.H);

                if (i_tmp == K1 && K1 > 0 && K2 > 0) {
                    const float* S_pre = d_S + K1 * s_s;
                    k_v4_vcycle_prolong_bwd<<<B * sp.H, 64, 0, stream>>>(
                        S_pre, d_B_vc, d_M_vc, d_P + sp.off_wvc, d_P + sp.off_omvc, d_P + sp.off_gamvc,
                        d_gS_cur, d_gS_mid, d_gM_vc,
                        d_G + sp.off_wvc, d_G + sp.off_omvc, d_G + sp.off_gamvc, B, sp.H);
                    k_v4_vcycle_restrict_bwd<<<B, 32, 0, stream>>>(
                        S_pre, d_P + sp.off_vrot_vc, d_P + sp.off_vrot, d_ded_feat, d_gM_vc, d_gS_mid,
                        d_gS_cur, d_G + sp.off_vrot_vc, d_G + sp.off_vrot, B, sp.H);
                }
            }
        }
        if (use_tc_react) k_hm_to_rm_f4<<<B, 128, 0, stream>>>(d_gShm_in, d_gS_cur, B, sp.H);

        // Backprop cached S0 @ P_in[:, D:2D]^T ONCE per stage + fold d_gmqk -> mqk7 + collapse g_Efull -> gU_e & g_Eorb!
        bool wrote_gs0 = false;
        for (int st = 0; st < kStages; ++st) {
            if ((st == 0 ? K1 : K2) > 0) {
                const auto& blk = sp.blk[st];
                k_mqk7_bwd<<<1, 32, 0, stream>>>(d_gmqk[st], d_P + blk.mqk_abw, d_P + blk.mqk_ang, d_G + blk.mqk_abw, d_G + blk.mqk_ang, sp.H);
                GemmTnAdd(d_gax_s0[st], d_S, d_G + blk.pin + sp.D, M, sp.R_ax, sp.D, 2 * sp.D);
                GemmNn(d_gax_s0[st], d_P + blk.pin + sp.D, d_gS0, M, sp.R_ax, sp.D, wrote_gs0 ? 1.0f : 0.0f, 2 * sp.D);
                wrote_gs0 = true;
            }
            k_reduce_georb<<<sp.H, 64, 0, stream>>>(d_gefull[st], d_georb[st], sp.H);
        }
        if (!wrote_gs0) CUDA_CHECK(cudaMemsetAsync(d_gS0, 0, size_t(M) * sp.D * 4, stream));

        for (int st = 0; st < kStages; ++st) {
            k_ue_bwd<<<sp.H * sp.R_e, 256, 0, stream>>>(
                d_gefull[st], d_ana64, d_G + sp.blk[st].ue, sp.H, sp.R_e);
            k_eorb_factor_bwd<<<(sp.H * sp.R_o * 10 + 255) / 256, 256, 0, stream>>>(
                d_georb[st], d_P + sp.blk[st].uoq, d_P + sp.blk[st].uok,
                d_G + sp.blk[st].uoq, d_G + sp.blk[st].uok, sp.H, sp.R_o);
        }
        k_v4_embed_bwd<<<std::min(256, (B * 64 * sp.H + 255) / 256), 256, 0, stream>>>(
            d_ded_tile, d_ded_feat, d_P + sp.off_tile, d_P + sp.off_hopf, d_P + sp.off_orbit,
            d_S, d_gS_cur, d_gS0,
            d_G + sp.off_tile, d_G + sp.off_hopf, d_G + sp.off_orbit, B, sp.H);

        CUDA_CHECK(cudaMemcpyAsync(h_stg_loss, d_loss, 20, cudaMemcpyDeviceToHost, stream));
    }

    std::array<float, 5> ForwardBackward(const uint8_t* h_boards, const float* h_tpi, const float* h_lm,
                                         const float* h_tv, const float* h_tm, int B, int K1, int K2,
                                         float lam_leg = 0.10f, float lam_val = 1.5f, float lam_mar = 0.6f,
                                         const float* h_pw = nullptr, const float* h_mw = nullptr, const float* h_vw = nullptr,
                                         const float* h_policy_mask = nullptr) {
        if (B <= 0 || B > max_B)
            throw std::runtime_error("CudaV4Engine::ForwardBackward invalid B=" + std::to_string(B) +
                                     " (max_B=" + std::to_string(max_B) + ")");
        if (K1 <= 0 || K2 <= 0 || K1 + K2 > max_K)
            throw std::runtime_error("CudaV4Engine::ForwardBackward invalid K1+K2=" +
                                     std::to_string(K1 + K2) + " (max_K=" + std::to_string(max_K) + ")");
        std::memcpy(h_stg_boards, h_boards, size_t(B) * 64);
        std::memcpy(h_stg_tpi,    h_tpi,    size_t(B) * 65 * 4);
        std::memcpy(h_stg_lm,     h_lm,     size_t(B) * 65 * 4);
        std::memcpy(h_stg_tv,     h_tv,     size_t(B) * 4);
        std::memcpy(h_stg_tm,     h_tm,     size_t(B) * 4);
        if (h_pw) std::memcpy(h_stg_pw, h_pw, size_t(B) * 4);
        if (h_mw) std::memcpy(h_stg_mw, h_mw, size_t(B) * 4);
        if (h_vw) std::memcpy(h_stg_vw, h_vw, size_t(B) * 4);
        if (h_policy_mask) std::memcpy(h_stg_pmask, h_policy_mask, size_t(B) * 65 * 4);

        const FbGraphKey key{B, K1, K2, h_pw != nullptr, h_mw != nullptr, h_vw != nullptr,
                             h_policy_mask != nullptr, lam_leg, lam_val, lam_mar};
        if (use_mp && fb_graph_ready && key == fb_key) {
            CUDA_CHECK(cudaGraphLaunch(fb_exec, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        } else if (use_mp && fb_warmup_done && key == fb_key) {
            cudaGraph_t graph = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            EnqueueForwardBackward(key);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&fb_exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            fb_graph_ready = true;
            CUDA_CHECK(cudaGraphLaunch(fb_exec, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            if (fb_exec) { cudaGraphExecDestroy(fb_exec); fb_exec = nullptr; }
            fb_graph_ready = false;
            fb_warmup_done = false;
            EnqueueForwardBackward(key);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (use_mp) { fb_key = key; fb_warmup_done = true; }
        }
        return {h_stg_loss[0], h_stg_loss[1], h_stg_loss[2], h_stg_loss[3], h_stg_loss[4]};
    }

    void SetTwoSpeedAndAnchor(const std::vector<float>& P_anchor, float trunk_mult, float loop_mult, float tether) {
        auto lm = sp.BuildLrMult(trunk_mult, loop_mult);
        CUDA_CHECK(cudaMemcpyAsync(d_lr_mult, lm.data(), lm.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_P_anchor, P_anchor.data(), P_anchor.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        use_lr_mult = (std::fabs(trunk_mult - 1.0f) > 1e-5f || std::fabs(loop_mult - 1.0f) > 1e-5f);
        anchor_tether = tether;
    }

    void AdamWStep(float lr, float wd = 1e-2f, float clip = 1.0f) {
        ++step;
        CUDA_CHECK(cudaMemsetAsync(d_gsq, 0, 4, stream));
        k_sq_norm<<<32, 256, 0, stream>>>(d_G, d_gsq, sp.total_params);
        k_adamw_step<<<(sp.total_params + 255) / 256, 256, 0, stream>>>(
            d_P, d_G, d_M, d_V, d_decay,
            use_lr_mult ? d_lr_mult : nullptr,
            (anchor_tether > 0.0f) ? d_P_anchor : nullptr, anchor_tether,
            d_gsq, lr, wd, clip,
            1.0f - std::pow(0.9f, float(step)), 1.0f - std::pow(0.999f, float(step)), sp.total_params);
    }

    void EvalBatch(const uint8_t* h_boards, int B, int K1, int K2, float* h_logits, float* h_val, float* h_mar = nullptr) {
        if (B < 0)
            throw std::runtime_error("CudaV4Engine::EvalBatch invalid B=" + std::to_string(B));
        if (K1 <= 0 || K2 <= 0 || K1 + K2 > max_K)
            throw std::runtime_error("CudaV4Engine::EvalBatch invalid K1+K2=" +
                                     std::to_string(K1 + K2) + " (max_K=" + std::to_string(max_K) + ")");
        for (int off = 0; off < B; off += max_B) {
            const int ch = std::min(max_B, B - off);
            Forward(h_boards + off * 64, ch, K1, K2, false);
            CUDA_CHECK(cudaMemcpyAsync(h_logits + off * 65, d_logits, size_t(ch) * 65 * 4, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_val + off,         d_val,    size_t(ch) * 4,      cudaMemcpyDeviceToHost, stream));
            if (h_mar) CUDA_CHECK(cudaMemcpyAsync(h_mar + off, d_mar, size_t(ch) * 4, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
};

// =============================================================================
// Exact FP64 Reference + FP64 Q1.15 Simulator (Gradcheck, D4, Parity; simulated, not bit-accurate hardware)
// =============================================================================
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

static void RunLayer0V4Cpu(const uint8_t board[64], uint8_t ded_tile[64], double ded_feat[64 * kHopfFeats],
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

static double ForwardLossFp64V4(const V4Spec& sp, const std::vector<double>& P, const uint8_t board[64],
                                int K1, int K2,
                                const double* tpi, const double* lm, double tv, double tm,
                                double lam_leg, double lam_val, double lam_mar,
                                double* out_lg, double* out_v, double* out_m,
                                bool q15_mode = false, double* max_norm_err = nullptr,
                                double pw = 1.0, double mw = 1.0, double vw = 1.0,
                                bool quantize_weights = true) {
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
    // Skip weight quantization when the caller already supplied INT8-quantized weights
    // (states/features must still go through the q15_mode path below).
    if (q15_mode && quantize_weights) {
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
        // Exact 2-Level Kadanoff Multigrid V-Cycle (FP64 & FP64 Q1.15 simulated reference)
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
    // Mirrors the GPU training loss: pw scales policy KL only, vw scales value MSE,
    // mw scales disc-margin MSE; the legality BCE is controlled by lam_leg.
    return pw * kl + lam_leg * bce + lam_val * vw * (val - tv) * (val - tv) +
           lam_mar * mw * (mar - tm) * (mar - tm);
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

// Replaced by avx2_exp2_ps (1-ULP degree-6 minimax 2^x)!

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

static void RunLayer0V4SwarCpu(uint64_t my_bb, uint64_t opp_bb, uint8_t ded_tile[64],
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
    // 1-ULP exact degree-6 minimax 2^x on [-126, 126] (zero ln2_hi/lo range reduction!)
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

    void InitFromSpecParams(const V4Spec& spec_in, const std::vector<float>& params_in) {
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
    }

    void Load(const std::string& path) {
        std::vector<float> params;
        V4Spec spec = LoadV4Ckpt(path, params, true);  // CPU eval supports tiny specs too
        InitFromSpecParams(spec, params);
    }

    struct DumpTap {
        float* S0; float* S1; float* S2; float* Mreg; float* Csp; float* mar; float* logits;
    };

    PolicyValue Eval(const Othello8State& st, float temp = 1.0f, DumpTap* tap = nullptr) const {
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
        const uint64_t leg = st.LegalMask();
        const bool need_all_logits = (tap && tap->logits != nullptr);
        if (!leg && !need_all_logits) return out;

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
            if (!leg) return out;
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
        return out;
    }
};

// =============================================================================
// Egaroucid Multi-Move Distillation Record (exact 88 bytes/board!)
//   move_score[sq] = -128 means ILLEGAL OR UNLABELED; use the legal bitboard to
//   distinguish (for legal squares, -128..-121 are unlabeled; values > -120 are
//   labels in [-64..+64]). best_score is the max over labeled legal moves.
// =============================================================================
struct DistillSampleV4 {
    uint64_t my, opp;
    int8_t   move_score[64];  // -128 = illegal or unlabeled; else exact Egaroucid disc diff [-64..+64]
    int8_t   best_score;      // max over labeled legal moves [-64..+64]
    uint8_t  best_sq;
    uint8_t  empty_cnt;
    uint8_t  src_tag;
    uint8_t  pad[4];
};
static_assert(sizeof(DistillSampleV4) == 88, "DistillSampleV4 size mismatch");

static void ValidateDistillRecord(const DistillSampleV4& sm, const std::string& path, size_t idx) {
    const auto fail = [&](const std::string& why) {
        throw std::runtime_error("Malformed EGD4 record " + std::to_string(idx) + " in " + path + ": " + why);
    };
    if ((sm.my & sm.opp) != 0ULL) fail("overlapping my/opp bitboards");
    const int obst = __builtin_popcountll(sm.my | sm.opp);
    if (int(sm.empty_cnt) != 64 - obst)
        fail("empty_cnt=" + std::to_string(int(sm.empty_cnt)) + " expected " + std::to_string(64 - obst));
    if (sm.pad[0] || sm.pad[1] || sm.pad[2] || sm.pad[3]) fail("non-zero reserved pad");
    const uint64_t leg = LegalMovesBitboard(sm.my, sm.opp);
    if (leg) {
        if (sm.best_sq >= 64 || !(leg & (1ULL << sm.best_sq)))
            fail("best_sq is not a legal move");
        int labeled = 0, max_label = -129;
        for (int sq = 0; sq < 64; ++sq) {
            const int ms = int(sm.move_score[size_t(sq)]);
            const bool is_legal = ((leg >> sq) & 1ULL) != 0;
            if (!is_legal) {
                if (ms != -128) fail("non-illegal sentinel score on illegal square " + std::to_string(sq));
                continue;
            }
            // Legal scores are either the unlabeled sentinel (-128) or a real disc diff in [-64,64].
            if (ms != -128 && (ms < -64 || ms > 64))
                fail("move_score out of range on square " + std::to_string(sq));
            if (ms > -120) { ++labeled; max_label = std::max(max_label, ms); }
        }
        if (labeled == 0) fail("no labeled legal move");
        if (int(sm.best_score) != max_label)
            fail("best_score=" + std::to_string(int(sm.best_score)) + " does not match labeled max " +
                 std::to_string(max_label));
        if (int(sm.move_score[size_t(sm.best_sq)]) != int(sm.best_score))
            fail("best_sq score does not equal best_score");
    } else {
        // Terminal records have no meaningful move_score/best_score value target here; reject clearly.
        fail("terminal records (no legal moves) are not supported");
    }
}

static std::vector<DistillSampleV4> LoadDistillV4(const std::string& paths) {
    std::vector<DistillSampleV4> out;
    std::stringstream ss(paths);
    std::string path;
    while (std::getline(ss, path, ',')) {
        if (path.empty()) continue;
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open distill file " + path);
        const uint64_t fsz = CheckedFileSize(f, path);
        if (fsz < 16) throw std::runtime_error("Truncated EGD4 header: " + path);
        uint32_t hdr[4]{};
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (f.gcount() != std::streamsize(sizeof(hdr)) || f.fail())
            throw std::runtime_error("Short read of EGD4 header: " + path);
        if (hdr[0] != 0x34444745u)
            throw std::runtime_error("Bad EGD4 magic: " + path);
        // hdr[1] is the EGD4 version/teacher tag (observed 1 and 22); reject zero/unknown huge tags.
        if (hdr[1] < 1u || hdr[1] > 255u)
            throw std::runtime_error("Unsupported EGD4 version/tag " + std::to_string(hdr[1]) + ": " + path);
        if (hdr[3] != uint32_t(sizeof(DistillSampleV4)))
            throw std::runtime_error("Bad EGD4 record size " + std::to_string(hdr[3]) + ": " + path);
        const size_t count = hdr[2];
        if (count == 0 || count > kMaxDistillRecords)
            throw std::runtime_error("EGD4 record count out of bounds: " + path);
        if (out.size() > kMaxDistillRecords || count > kMaxDistillRecords - out.size())
            throw std::runtime_error("Combined EGD4 record count exceeds limit: " + path);
        const uint64_t expect = 16ull + uint64_t(count) * uint64_t(sizeof(DistillSampleV4));
        if (fsz != expect)
            throw std::runtime_error("EGD4 file size mismatch in " + path + ": got " + std::to_string(fsz) +
                                     " bytes, expected " + std::to_string(expect));
        const size_t old_sz = out.size();
        out.resize(old_sz + count);
        const size_t nbytes = count * sizeof(DistillSampleV4);
        f.read(reinterpret_cast<char*>(out.data() + old_sz), std::streamsize(nbytes));
        if (f.gcount() != std::streamsize(nbytes) || f.fail())
            throw std::runtime_error("Short read of EGD4 records: " + path);
        for (size_t i = 0; i < count; ++i)
            ValidateDistillRecord(out[old_sz + i], path, i);
    }
    return out;
}

struct LabelCoverage {
    size_t records = 0, legal_cells = 0, labeled_cells = 0, full_labeled = 0, partially_labeled = 0;
};

static LabelCoverage ComputeLabelCoverage(const std::vector<DistillSampleV4>& v) {
    LabelCoverage c;
    c.records = v.size();
    for (const auto& sm : v) {
        const uint64_t leg = LegalMovesBitboard(sm.my, sm.opp);
        if (!leg) continue;
        int n_legal = 0, n_labeled = 0;
        for (int sq = 0; sq < 64; ++sq) {
            if (!(leg & (1ULL << sq))) continue;
            ++n_legal;
            if (sm.move_score[size_t(sq)] > -120) ++n_labeled;
        }
        c.legal_cells += size_t(n_legal);
        c.labeled_cells += size_t(n_labeled);
        if (n_labeled == n_legal) ++c.full_labeled;
        else if (n_labeled > 0) ++c.partially_labeled;
    }
    return c;
}

static void PrintLabelCoverage(const char* name, const std::vector<DistillSampleV4>& v) {
    const LabelCoverage c = ComputeLabelCoverage(v);
    const double pct = c.legal_cells ? (100.0 * double(c.labeled_cells) / double(c.legal_cells)) : 0.0;
    std::printf("  [LABELS %-8s] records=%zu legal_cells=%zu labeled=%zu (%.1f%%) full=%zu partial=%zu\n",
                name, c.records, c.legal_cells, c.labeled_cells, pct, c.full_labeled, c.partially_labeled);
}

struct BoardKeyHash {
    size_t operator()(const std::pair<uint64_t, uint64_t>& k) const noexcept {
        uint64_t h = k.first * 0x9e3779b97f4a7c15ULL ^ (k.second * 0xbf58476d1ce4e5b9ULL);
        h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL; h ^= h >> 27;
        return size_t(h);
    }
};

static std::pair<uint64_t, uint64_t> D4CanonKey(uint64_t my, uint64_t opp) {
    uint64_t cm = my, co = opp;
    for (int sym = 1; sym < 8; ++sym) {
        const uint64_t tm = D4MapMask(sym, my), to = D4MapMask(sym, opp);
        if (tm < cm || (tm == cm && to < co)) { cm = tm; co = to; }
    }
    return {cm, co};
}

struct LivePollRes { int files = 0, added = 0, val_blocked = 0; };

static LivePollRes PollLiveInbox(
    const std::string& dir,
    std::unordered_set<std::string>& seen_files,
    const std::unordered_set<std::pair<uint64_t, uint64_t>, BoardKeyHash>& val_keys,
    std::unordered_set<std::pair<uint64_t, uint64_t>, BoardKeyHash>& live_keys,
    std::vector<DistillSampleV4>& dst) {
    LivePollRes res{};
    if (dir.empty()) return res;
    DIR* dp = opendir(dir.c_str());
    if (!dp) return res;
    std::vector<std::string> names;
    while (dirent* de = readdir(dp)) {
        std::string nm(de->d_name);
        if (nm.size() > 5 && nm[0] != '.' && nm.substr(nm.size() - 5) == ".egd4") {
            if (!seen_files.count(nm)) names.push_back(nm);
        }
    }
    closedir(dp);
    std::sort(names.begin(), names.end());
    for (const auto& nm : names) {
        const std::string fp = dir + "/" + nm;
        std::ifstream f(fp, std::ios::binary | std::ios::ate);
        if (!f) continue;
        const std::streamoff fsz = f.tellg();
        if (fsz < 16) continue;
        f.seekg(0, std::ios::beg);
        uint32_t hdr[4]{};
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (!f || hdr[0] != 0x34444745u || hdr[3] != sizeof(DistillSampleV4)) continue;
        const std::streamoff expect = 16 + std::streamoff(size_t(hdr[2]) * sizeof(DistillSampleV4));
        if (fsz < expect) continue;  // Still being written; retry on next epoch
        std::vector<DistillSampleV4> buf(hdr[2]);
        if (hdr[2] > 0) f.read(reinterpret_cast<char*>(buf.data()), std::streamsize(size_t(hdr[2]) * sizeof(DistillSampleV4)));
        if (!f) continue;
        seen_files.insert(nm);
        ++res.files;
        for (const auto& sm : buf) {
            if ((sm.my & sm.opp) != 0ULL || sm.best_sq >= 64) continue;
            if (int(sm.empty_cnt) != 64 - __builtin_popcountll(sm.my | sm.opp)) continue;
            const uint64_t leg = LegalMovesBitboard(sm.my, sm.opp);
            if (!(leg & (1ULL << sm.best_sq))) continue;
            const auto ck = D4CanonKey(sm.my, sm.opp);
            if (val_keys.count(ck)) { ++res.val_blocked; continue; }
            if (live_keys.insert(ck).second) {
                dst.push_back(sm);
                ++res.added;
            }
        }
    }
    return res;
}

static void FsyncFileOrThrow(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0)
        throw std::runtime_error("Cannot open " + path + " for fsync: " + std::strerror(errno));
    if (::fsync(fd) != 0) {
        const int e = errno;
        ::close(fd);
        throw std::runtime_error("fsync failed for " + path + ": " + std::strerror(e));
    }
    if (::close(fd) != 0)
        throw std::runtime_error("close failed after fsync for " + path + ": " + std::strerror(errno));
}

static void SaveV4CkptAtomic(const std::string& path, const V4Spec& sp, const std::vector<float>& P) {
    if (path.empty()) return;
    const std::string tmp = path + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
    try {
        SaveV4Ckpt(tmp, sp, P);
        FsyncFileOrThrow(tmp);
        if (std::rename(tmp.c_str(), path.c_str()) != 0)
            throw std::runtime_error("Atomic rename failed for " + path + ": " + std::strerror(errno));
        std::string dir = ".";
        const size_t slash = path.find_last_of('/');
        if (slash != std::string::npos) dir = (slash == 0) ? "/" : path.substr(0, slash);
        const int dfd = ::open(dir.c_str(), O_RDONLY);
        if (dfd >= 0) {
            const int fs = ::fsync(dfd);
            const int e = errno;
            ::close(dfd);
            if (fs != 0)
                throw std::runtime_error("Directory fsync failed for " + dir + ": " + std::strerror(e));
        }
    } catch (...) {
        std::remove(tmp.c_str());
        throw;
    }
}

// =============================================================================
// GPU-AZ Binary Self-Play Record (magic 0x31425A41 = "AZB1", 296 bytes/sample)
// =============================================================================
struct AzBinSample {
    uint64_t my, opp;
    float    policy[65];
    float    root_q;
    float    final_disc;
    float    weight;
    uint8_t  ply, emp, is_full, pad;
    uint32_t pad2;
};
static_assert(sizeof(AzBinSample) == 296, "AzBinSample size mismatch");

// AZB header versions (coordinated with src/marsv4.cu writers):
//   1 = legacy ambiguous self-play/Gumbel files (pre-versioning)
//   2 = GPU self-play TD targets (root_q, final_disc = exact/TD disc margin)
//   3 = Gumbel-MCTS TD(lambda) targets (root_q/final_disc = TD(lambda) value/margin)
// Unknown or mixed versions are rejected rather than silently remapped.
constexpr uint32_t kAzbMagic    = 0x31425A41u;
constexpr uint32_t kAzbVerLegacy = 1u;
constexpr uint32_t kAzbVerSelfplay = 2u;
constexpr uint32_t kAzbVerGumbel = 3u;

static void ValidateAzBinRecord(const AzBinSample& s, const std::string& path, size_t idx) {
    const auto fail = [&](const std::string& why) {
        throw std::runtime_error("Malformed AZB record " + std::to_string(idx) + " in " + path + ": " + why);
    };
    if ((s.my & s.opp) != 0ULL) fail("overlapping my/opp bitboards");
    const int obst = __builtin_popcountll(s.my | s.opp);
    if (int(s.emp) != 64 - obst)
        fail("emp=" + std::to_string(int(s.emp)) + " expected " + std::to_string(64 - obst));
    if (s.is_full > 1) fail("is_full out of range");
    if (s.pad != 0 || s.pad2 != 0) fail("non-zero reserved pad");
    if (!std::isfinite(s.root_q) || s.root_q < -1.001f || s.root_q > 1.001f) fail("root_q invalid");
    if (!std::isfinite(s.final_disc) || s.final_disc < -64.001f || s.final_disc > 64.001f) fail("final_disc invalid");
    if (!std::isfinite(s.weight) || s.weight < 0.0f) fail("weight invalid");
    const uint64_t leg = LegalMovesBitboard(s.my, s.opp);
    double psum = 0.0;
    for (int sq = 0; sq < 64; ++sq) {
        const float p = s.policy[size_t(sq)];
        if (!std::isfinite(p)) fail("non-finite policy at square " + std::to_string(sq));
        if (p < -1e-6f) fail("negative policy at square " + std::to_string(sq));
        if ((leg >> sq) & 1ULL) {
            psum += double(p);
        } else if (std::fabs(p) > 1e-5f) {
            fail("non-zero policy on illegal square " + std::to_string(sq));
        }
    }
    const float ppass = s.policy[64];
    if (!std::isfinite(ppass)) fail("non-finite pass policy");
    if (ppass < -1e-6f) fail("negative pass policy");
    if (leg != 0 && ppass > 1e-5f) fail("non-zero pass policy while legal moves exist");
    psum += double(ppass);
    if (!(psum >= 0.5 && psum <= 1.5)) fail("policy sum out of range");
}

static std::vector<AzBinSample> LoadAzBin(const std::string& paths, bool d4_dedup = true,
                                          uint32_t expected_semantics = 0) {
    std::vector<AzBinSample> raw;
    std::stringstream ss(paths);
    std::string path;
    uint32_t seen_version = 0;
    while (std::getline(ss, path, ',')) {
        if (path.empty()) continue;
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open AZB file " + path);
        const uint64_t fsz = CheckedFileSize(f, path);
        if (fsz < 16) throw std::runtime_error("Truncated AZB header: " + path);
        uint32_t hdr[4]{};
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (f.gcount() != std::streamsize(sizeof(hdr)) || f.fail())
            throw std::runtime_error("Short read of AZB header: " + path);
        if (hdr[0] != kAzbMagic)
            throw std::runtime_error("Bad AZB magic: " + path);
        const uint32_t ver = hdr[1];
        if (ver != kAzbVerLegacy && ver != kAzbVerSelfplay && ver != kAzbVerGumbel)
            throw std::runtime_error("Unknown AZB version " + std::to_string(ver) + ": " + path);
        if (expected_semantics != 0 && ver != expected_semantics)
            throw std::runtime_error("AZB version mismatch in " + path + ": got " + std::to_string(ver) +
                                     ", expected " + std::to_string(expected_semantics));
        if (seen_version == 0) seen_version = ver;
        else if (seen_version != ver)
            throw std::runtime_error("Mixed AZB semantics/versions across files at " + path);
        if (hdr[3] != uint32_t(sizeof(AzBinSample)))
            throw std::runtime_error("Bad AZB stride " + std::to_string(hdr[3]) + ": " + path);
        const size_t count = hdr[2];
        if (count == 0 || count > kMaxAzBinRecords)
            throw std::runtime_error("AZB record count out of bounds: " + path);
        if (raw.size() > kMaxAzBinRecords || count > kMaxAzBinRecords - raw.size())
            throw std::runtime_error("Combined AZB record count exceeds limit: " + path);
        const uint64_t expect = 16ull + uint64_t(count) * uint64_t(sizeof(AzBinSample));
        if (fsz != expect)
            throw std::runtime_error("AZB file size mismatch in " + path + ": got " + std::to_string(fsz) +
                                     " bytes, expected " + std::to_string(expect));
        const size_t old_sz = raw.size();
        raw.resize(old_sz + count);
        const size_t nbytes = count * sizeof(AzBinSample);
        f.read(reinterpret_cast<char*>(raw.data() + old_sz), std::streamsize(nbytes));
        if (f.gcount() != std::streamsize(nbytes) || f.fail())
            throw std::runtime_error("Short read of AZB records: " + path);
        for (size_t i = 0; i < count; ++i)
            ValidateAzBinRecord(raw[old_sz + i], path, i);
    }
    if (!d4_dedup || raw.empty()) return raw;
    // Exact D4-canonical deduplication + target averaging (kills mode collapse & 3.7x opening skew!)
    struct PairHash {
        size_t operator()(const std::pair<uint64_t, uint64_t>& k) const noexcept {
            uint64_t h = k.first * 0x9e3779b97f4a7c15ULL ^ (k.second * 0xbf58476d1ce4e5b9ULL);
            h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL; h ^= h >> 27;
            return size_t(h);
        }
    };
    struct Acc {
        AzBinSample sm{};
        int count = 0;
    };
    std::unordered_map<std::pair<uint64_t, uint64_t>, Acc, PairHash> mp;
    mp.reserve(raw.size());
    for (const auto& s : raw) {
        int best_sym = 0;
        uint64_t cm = s.my, co = s.opp;
        for (int sym = 1; sym < 8; ++sym) {
            const uint64_t tm = D4MapMask(sym, s.my), to = D4MapMask(sym, s.opp);
            if (tm < cm || (tm == cm && to < co)) { cm = tm; co = to; best_sym = sym; }
        }
        auto& a = mp[{cm, co}];
        if (a.count == 0) {
            a.sm = s;
            a.sm.my = cm; a.sm.opp = co;
            std::memset(a.sm.policy, 0, sizeof(a.sm.policy));
            a.sm.root_q = 0.0f; a.sm.final_disc = 0.0f; a.sm.weight = 0.0f;
        }
        for (int sq = 0; sq < 64; ++sq) {
            if (s.policy[sq] > 0.0f) a.sm.policy[D4MapSq(best_sym, sq)] += s.policy[sq];
        }
        a.sm.policy[64] += s.policy[64];
        a.sm.root_q     += s.root_q;
        a.sm.final_disc += s.final_disc;
        a.sm.weight     += s.weight;
        a.count += 1;
    }
    std::vector<AzBinSample> out;
    out.reserve(mp.size());
    for (auto& kv : mp) {
        auto& a = kv.second;
        const float inv = 1.0f / float(a.count);
        // Average numeric targets and weight consistently; retain first record's discrete metadata (ply/emp/is_full).
        for (int k = 0; k < 65; ++k) a.sm.policy[k] *= inv;
        a.sm.root_q     *= inv;
        a.sm.final_disc *= inv;
        a.sm.weight     *= inv;
        out.push_back(a.sm);
    }
    std::printf("  [D4-DEDUP] %zu raw AZB samples (v%u) -> %zu unique D4-canonical boards (%.1f%% dup collapsed!)\n",
                raw.size(), seen_version, out.size(),
                100.0 * double(raw.size() - out.size()) / double(raw.size()));
    return out;
}

// =============================================================================
// Probe / Dataset Helpers
// =============================================================================
struct Tier1Sample {
    uint64_t my, opp, legal_mask, near_mask;
    float value; uint8_t best_sq, empty_cnt, pad[2]; float policy[65];
};
static_assert(sizeof(Tier1Sample) == 304, "Tier1Sample size mismatch");

static std::vector<Tier1Sample> LoadTier1(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + path);
    const uint64_t fsz = CheckedFileSize(f, path);
    if (fsz < 16) throw std::runtime_error("Truncated Tier1 probe header: " + path);
    uint32_t hdr[4]{};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (f.gcount() != std::streamsize(sizeof(hdr)) || f.fail())
        throw std::runtime_error("Short read of Tier1 probe header: " + path);
    if (hdr[0] != 0x38544F53u)  // "SOT8"
        throw std::runtime_error("Bad Tier1 probe magic: " + path);
    if (hdr[1] != 1u)
        throw std::runtime_error("Unsupported Tier1 probe version " + std::to_string(hdr[1]) + ": " + path);
    if (hdr[3] != uint32_t(sizeof(Tier1Sample)))
        throw std::runtime_error("Bad Tier1 probe record size " + std::to_string(hdr[3]) + ": " + path);
    const size_t count = hdr[2];
    if (count == 0 || count > kMaxTier1Records)
        throw std::runtime_error("Tier1 probe count out of bounds: " + path);
    const uint64_t expect = 16ull + uint64_t(count) * uint64_t(sizeof(Tier1Sample));
    if (fsz != expect)
        throw std::runtime_error("Tier1 probe size mismatch in " + path + ": got " + std::to_string(fsz) +
                                 " bytes, expected " + std::to_string(expect));
    std::vector<Tier1Sample> out(count);
    const size_t nbytes = count * sizeof(Tier1Sample);
    f.read(reinterpret_cast<char*>(out.data()), std::streamsize(nbytes));
    if (f.gcount() != std::streamsize(nbytes) || f.fail())
        throw std::runtime_error("Short read of Tier1 probe records: " + path);
    for (size_t i = 0; i < count; ++i) {
        const Tier1Sample& sm = out[i];
        const auto fail = [&](const std::string& why) {
            throw std::runtime_error("Malformed Tier1 record " + std::to_string(i) + " in " + path + ": " + why);
        };
        if ((sm.my & sm.opp) != 0ULL) fail("overlapping my/opp bitboards");
        const int obst = __builtin_popcountll(sm.my | sm.opp);
        if (int(sm.empty_cnt) != 64 - obst) fail("empty_cnt mismatch");
        if (sm.legal_mask != LegalMovesBitboard(sm.my, sm.opp)) fail("legal_mask mismatch");
        if ((sm.near_mask & ~sm.legal_mask) != 0ULL) fail("near_mask outside legal moves");
        if (!std::isfinite(sm.value)) fail("non-finite value");
        if (sm.pad[0] || sm.pad[1]) fail("non-zero reserved pad");
        if (sm.legal_mask) {
            if (sm.best_sq >= 64 || !(sm.legal_mask & (1ULL << sm.best_sq)))
                fail("best_sq not legal");
        } else if (sm.best_sq != 64 && sm.best_sq != 255) {
            fail("invalid pass best_sq");
        }
        double psum = 0.0;
        for (int k = 0; k < 65; ++k) {
            const float p = sm.policy[k];
            if (!std::isfinite(p)) fail("non-finite policy");
            if (p < -1e-6f) fail("negative policy");
            psum += double(p);
        }
        if (!(psum >= 0.5 && psum <= 1.5)) fail("policy sum out of range");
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

static void RunBenchOpt(int spec_id, const std::string& ckpt_path, const std::string& val_path, int k1_ov = -1, int k2_ov = -1) {
    std::vector<float> P;
    V4Spec sp = ckpt_path.empty() ? V4Spec::Build(spec_id) : LoadV4Ckpt(ckpt_path, P);
    if (k1_ov > 0) sp.K1 = k1_ov;
    if (k2_ov > 0) sp.K2 = k2_ov;
    ValidateV4SpecForUse(sp, "RunBenchOpt");
    if (ckpt_path.empty()) P = sp.InitParams(42u);
    auto val = LoadTier1(val_path);
    const int B = int(val.size());
    std::vector<uint8_t> bds(size_t(B) * 64);
    for (int i = 0; i < B; ++i) PackBoardSym(val[i].my, val[i].opp, 0, &bds[size_t(i) * 64]);

    CudaV4Engine eng(sp, 1024, 16, false);
    eng.UploadParams(P);
    CUDA_CHECK(cudaMemcpy(eng.d_boards, bds.data(), size_t(B) * 64, cudaMemcpyHostToDevice));

    std::vector<float> f_gpu(size_t(B) * 64 * kHopfFeats), p_gpu(size_t(B) * kPhaseDim);
    std::vector<uint64_t> g_gpu(size_t(B) * 64 * kGaugeLinks);
    k_layer0_v4_swar<<<B, 64>>>(eng.d_boards, eng.d_ded_tile, eng.d_ded_feat, eng.d_phi, eng.d_gauge, B);
    CUDA_CHECK(cudaMemcpy(f_gpu.data(), eng.d_ded_feat, f_gpu.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(p_gpu.data(), eng.d_phi,      p_gpu.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_gpu.data(), eng.d_gauge,    g_gpu.size() * 8, cudaMemcpyDeviceToHost));
    double max_df = 0.0, max_dp = 0.0;
    uint64_t gauge_xor = 0ULL;
    for (int i = 0; i < B; ++i) {
        uint8_t dt[64]; double df64[64 * kHopfFeats], ph64[kPhaseDim]; uint64_t gl64[64 * kGaugeLinks];
        RunLayer0V4Cpu(&bds[size_t(i) * 64], dt, df64, ph64, gl64, false);
        for (int k = 0; k < 64 * kHopfFeats; ++k) max_df = std::max(max_df, std::fabs(double(f_gpu[size_t(i)*64*kHopfFeats + k]) - df64[k]));
        for (int k = 0; k < kPhaseDim; ++k)       max_dp = std::max(max_dp, std::fabs(double(p_gpu[size_t(i)*kPhaseDim + k]) - ph64[k]));
        for (int k = 0; k < 64 * kGaugeLinks; ++k) gauge_xor |= (g_gpu[size_t(i)*64*kGaugeLinks + k] ^ gl64[k]);
        for (int sq = 0; sq < 64; ++sq) {
            const uint64_t lo = gl64[sq*3], lm = gl64[sq*3+1], lb = gl64[sq*3+2];
            if ((lo & lm) || (lo & lb) || (lm & lb)) throw std::runtime_error("Gauge links not disjoint!");
        }
    }
    if (gauge_xor != 0ULL) throw std::runtime_error("GPU/CPU gauge links mismatch!");

    cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    auto time_gpu = [&](auto fn, int iters) {
        fn(); CUDA_CHECK(cudaDeviceSynchronize());
        cudaEventRecord(ev0);
        for (int it = 0; it < iters; ++it) fn();
        cudaEventRecord(ev1); cudaEventSynchronize(ev1);
        float ms = 0; cudaEventElapsedTime(&ms, ev0, ev1);
        return ms / float(iters);
    };
    float ms_l0_swar = time_gpu([&]{ k_layer0_v4_swar<<<B, 64>>>(eng.d_boards, eng.d_ded_tile, eng.d_ded_feat, eng.d_phi, eng.d_gauge, B); }, 200);
    float ms_fwd_s2  = time_gpu([&]{ eng.Forward(bds.data(), B, sp.K1, sp.K2, false); }, 50);

    std::vector<float> lg_s2(size_t(B)*65), v_s2(static_cast<size_t>(B));
    eng.Forward(bds.data(), B, sp.K1, sp.K2, false);
    CUDA_CHECK(cudaMemcpy(lg_s2.data(), eng.d_logits, lg_s2.size()*4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(v_s2.data(),  eng.d_val,    v_s2.size()*4,  cudaMemcpyDeviceToHost));

    CpuV4Model cm; cm.InitFromSpecParams(sp, P);
    float max_dv_cpu = 0, max_dp_cpu = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < B; ++i) {
        Othello8State st; st.my = val[i].my; st.opp = val[i].opp; st.black_to_move = true;
        auto pv = cm.Eval(st);
        max_dv_cpu = std::max(max_dv_cpu, std::fabs(pv.value - v_s2[i]));
        uint64_t leg = st.LegalMask();
        if (leg) {
            const float* lg = &lg_s2[size_t(i)*65];
            float mx = -1e30f; uint64_t m = leg;
            while (m) { int sq = __builtin_ctzll(m); m &= m-1; mx = std::max(mx, lg[sq]); }
            float sm = 0; m = leg;
            while (m) { int sq = __builtin_ctzll(m); m &= m-1; sm += std::exp(lg[sq] - mx); }
            m = leg;
            while (m) { int sq = __builtin_ctzll(m); m &= m-1; max_dp_cpu = std::max(max_dp_cpu, std::fabs(std::exp(lg[sq]-mx)/sm - pv.probs[size_t(sq)])); }
        }
    }
    double cpu_ms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / B;

    uint8_t dt_tmp[64]; float df_tmp[64*kHopfFeats], ph_tmp[kPhaseDim]; uint64_t gl_tmp[64*kGaugeLinks];
    auto tl0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < 20; ++rep)
        for (int i = 0; i < B; ++i)
            RunLayer0V4SwarCpu(val[i].my, val[i].opp, dt_tmp, df_tmp, ph_tmp, gl_tmp);
    double cpu_l0_us = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count() / (20 * B);

    std::vector<uint8_t> bds1024(1024 * 64);
    for (int i = 0; i < 1024; ++i) std::memcpy(&bds1024[size_t(i)*64], &bds[size_t(i % B)*64], 64);
    std::vector<float> tpi1024(1024 * 65, 1.0f / 65.0f), lm1024(1024 * 65, 1.0f), tv1024(1024, 0.0f), tm1024(1024, 0.0f);
    float ms_tr_fp32_512 = time_gpu([&]{ eng.ForwardBackward(bds1024.data(), tpi1024.data(), lm1024.data(), tv1024.data(), tm1024.data(), 512, sp.K1, sp.K2, 0.10f, 1.5f, 1.5f); }, 15);
    CudaV4Engine eng_tf(sp, 1024, 16, true);
    eng_tf.UploadParams(P);
    float ms_tr_tf32_1024 = time_gpu([&]{ eng_tf.ForwardBackward(bds1024.data(), tpi1024.data(), lm1024.data(), tv1024.data(), tm1024.data(), 1024, sp.K1, sp.K2, 0.10f, 1.5f, 1.5f); }, 15);

    // Exact per-kernel GPU breakdown at B=1024 (one tick + readout!)
    const int B1 = 1024, M1 = B1 * 64;
    const auto& b0 = sp.blk[0];
    float t_attn_f = time_gpu([&]{
        k_v4_attn_fwd_mp<<<B1 * sp.H, 256>>>(eng_tf.d_Shm, eng_tf.d_mqk[0], eng_tf.d_P + b0.vscale, eng_tf.d_P + b0.rv,
            eng_tf.d_efull_h[0], eng_tf.d_gcode, eng_tf.d_P + b0.wg, eng_tf.d_P + b0.beta, eng_tf.d_P + b0.omega, eng_tf.d_P + b0.gamma,
            eng_tf.d_Shm_mid, eng_tf.d_Bhm_attn, B1, sp.H);
    }, 30);
    float t_cub_f = eng_tf.use_tc_react ? time_gpu([&]{
        k_v4_react_llg_fwd_tc<<<B1, 128>>>(eng_tf.d_Shm_mid, eng_tf.d_ax_s0[0], eng_tf.d_rtc,
            eng_tf.d_P + b0.bup, eng_tf.d_P + b0.bdn, eng_tf.d_P + b0.bout, eng_tf.d_P + b0.omega_mix, eng_tf.d_P + b0.gamma_mix,
            eng_tf.d_Shm + size_t(eng_tf.max_B)*sp.H*64, B1, sp.d_hid);
    }, 30) : 0.0f;
    const int ac1 = 64, nch1 = (B1 + ac1 - 1) / ac1;
    float t_attn_b = time_gpu([&]{
        k_v4_attn_bwd_mp<<<nch1 * sp.H, 256>>>(eng_tf.d_Shm, eng_tf.d_Bhm_attn,
            eng_tf.d_mqk[0], eng_tf.d_P + b0.vscale, eng_tf.d_P + b0.rv, eng_tf.d_efull_h[0], eng_tf.d_gcode, eng_tf.d_P + b0.wg,
            eng_tf.d_P + b0.beta, eng_tf.d_P + b0.omega, eng_tf.d_P + b0.gamma,
            eng_tf.d_gShm_mid, eng_tf.d_gShm_in,
            eng_tf.d_gmqk[0], eng_tf.d_G + b0.vscale, eng_tf.d_G + b0.rv, eng_tf.d_gefull[0], eng_tf.d_G + b0.wg,
            eng_tf.d_G + b0.beta, eng_tf.d_G + b0.omega, eng_tf.d_G + b0.gamma, B1, sp.H, ac1);
    }, 30);
    const bool b_vmar  = (sp.val_mode == 0 || sp.val_mode == 3);
    const bool b_vfilm = (sp.val_mode == 1 || sp.val_mode == 3);
    const bool b_mfilm = (sp.val_mode == 1);
    const bool b_uval  = (sp.pol_ctx_mode == 1 || sp.pol_ctx_mode == 3);
    float t_val_b = time_gpu([&]{
        k_v4_val_head_bwd<<<B1, 64>>>(eng_tf.d_m_S, eng_tf.d_M_glb, eng_tf.d_M_norm, eng_tf.d_phi,
            sp.H, sp.mnorm_dim, sp.R_v, sp.R_m, sp.val_mode,
            eng_tf.d_P + sp.off_vthin, b_vmar ? (eng_tf.d_P + sp.off_vmar) : nullptr,
            eng_tf.d_P + sp.off_wvp, eng_tf.d_P + sp.off_wmp,
            eng_tf.d_P + sp.off_wvphi, eng_tf.d_P + sp.off_bv2, eng_tf.d_P + sp.off_wmphi, eng_tf.d_P + sp.off_bm2,
            b_vfilm ? (eng_tf.d_P + sp.off_wvfg) : nullptr,
            b_vfilm ? (eng_tf.d_P + sp.off_wvfb) : nullptr,
            b_vfilm ? (eng_tf.d_P + sp.off_wv2r) : nullptr,
            b_mfilm ? (eng_tf.d_P + sp.off_wm2r) : nullptr,
            b_uval ? eng_tf.d_gu_val : nullptr,
            eng_tf.d_tv, eng_tf.d_tm, nullptr, nullptr, 1.5f, 1.5f, B1,
            eng_tf.d_m_gS_cur, eng_tf.d_gM_glb, eng_tf.d_gM_norm,
            eng_tf.d_G + sp.off_vthin, b_vmar ? (eng_tf.d_G + sp.off_vmar) : nullptr,
            eng_tf.d_G + sp.off_wvp, eng_tf.d_G + sp.off_wmp,
            eng_tf.d_G + sp.off_wvphi, eng_tf.d_G + sp.off_bv2, eng_tf.d_G + sp.off_wmphi, eng_tf.d_G + sp.off_bm2,
            b_vfilm ? (eng_tf.d_G + sp.off_wvfg) : nullptr,
            b_vfilm ? (eng_tf.d_G + sp.off_wvfb) : nullptr,
            b_vfilm ? (eng_tf.d_G + sp.off_wv2r) : nullptr,
            b_mfilm ? (eng_tf.d_G + sp.off_wm2r) : nullptr,
            eng_tf.d_loss);
    }, 30);
    const int npch1 = (B1 + kPolBwdChunk - 1) / kPolBwdChunk;
    float t_pol_b = time_gpu([&]{
        k_v4_pol_bwd<<<npch1, 64>>>(eng_tf.d_S, eng_tf.d_pself, eng_tf.d_M_reg, eng_tf.d_m_S, eng_tf.d_M_glb, eng_tf.d_ded_feat, eng_tf.d_phi,
            b_uval ? eng_tf.d_u_val : nullptr,
            sp.D, sp.pol_hid, sp.R_v, sp.pol_ctx_mode,
            eng_tf.d_W_pqin, eng_tf.d_W_pqout, eng_tf.d_W_pe, eng_tf.d_W_pdc,
            (sp.pol_ctx_mode != 0) ? (eng_tf.d_P + sp.off_greg) : nullptr,
            b_uval ? (eng_tf.d_P + sp.off_wpmfin) : nullptr,
            eng_tf.d_P + sp.off_wpskip, eng_tf.d_P + sp.off_bp1, eng_tf.d_W_pfg,
            eng_tf.d_P + sp.off_wp2, eng_tf.d_P + sp.off_bp2, eng_tf.d_P + sp.off_wpass, eng_tf.d_P + sp.off_bpass,
            eng_tf.d_P + sp.off_wleg, eng_tf.d_P + sp.off_cleg, eng_tf.d_P + sp.off_aleg,
            eng_tf.d_tpi, eng_tf.d_lm, nullptr, nullptr, 0.10f, B1,
            eng_tf.d_pol_gu, eng_tf.d_gS_cur, eng_tf.d_gM_reg, eng_tf.d_m_gS_cur, eng_tf.d_gM_glb,
            b_uval ? eng_tf.d_gu_val : nullptr,
            eng_tf.d_gW_pqin, eng_tf.d_gW_pqout, eng_tf.d_gW_pe, eng_tf.d_gW_pdc,
            (sp.pol_ctx_mode != 0) ? (eng_tf.d_G + sp.off_greg) : nullptr,
            b_uval ? (eng_tf.d_G + sp.off_wpmfin) : nullptr,
            eng_tf.d_G + sp.off_wpskip, eng_tf.d_G + sp.off_bp1, eng_tf.d_gW_pfg,
            eng_tf.d_G + sp.off_wp2, eng_tf.d_G + sp.off_bp2, eng_tf.d_G + sp.off_wpass, eng_tf.d_G + sp.off_bpass,
            eng_tf.d_G + sp.off_wleg, eng_tf.d_G + sp.off_cleg, eng_tf.d_G + sp.off_aleg, eng_tf.d_loss);
        eng_tf.GemmNn(eng_tf.d_pol_gu, eng_tf.d_W_pself, eng_tf.d_gS_cur, M1, sp.pol_hid, sp.D, 1.0f);
        eng_tf.GemmTnAdd(eng_tf.d_pol_gu, eng_tf.d_S, eng_tf.d_gW_pself, M1, sp.pol_hid, sp.D);
    }, 30);
    const int Kt = sp.K1 + sp.K2;
    const int nrc1 = (B1 + kReactBwdChunk - 1) / kReactBwdChunk;
    float t_cub_b = eng_tf.use_tc_react ? time_gpu([&]{
        k_v4_react_llg_bwd_tc<<<nrc1, 128>>>(eng_tf.d_Shm_mid, eng_tf.d_ax_s0[0], eng_tf.d_rtc,
            eng_tf.d_P + b0.bup, eng_tf.d_P + b0.bdn, eng_tf.d_P + b0.bout, eng_tf.d_P + b0.omega_mix, eng_tf.d_P + b0.gamma_mix,
            eng_tf.d_gShm_in, eng_tf.d_gShm_mid, eng_tf.d_gax_s0[0],
            eng_tf.d_G + b0.pin, eng_tf.d_G + b0.wup, eng_tf.d_G + b0.bup,
            eng_tf.d_G + b0.wdn, eng_tf.d_G + b0.bdn, eng_tf.d_G + b0.qout, eng_tf.d_G + b0.bout,
            eng_tf.d_G + b0.omega_mix, eng_tf.d_G + b0.gamma_mix, B1, sp.d_hid);
    }, 30) : 0.0f;
    float t_xpose = time_gpu([&]{ k_rm_to_hm_f4<<<B1, 128>>>(eng_tf.d_S, eng_tf.d_Shm, B1, sp.H); k_hm_to_rm_f4<<<B1, 128>>>(eng_tf.d_Shm, eng_tf.d_S_mid, B1, sp.H); }, 30);
    const int nvc1 = (B1 + kVcBwdChunk - 1) / kVcBwdChunk;
    float t_vc_fb = time_gpu([&]{
        k_v4_vcycle_fused_fwd_hm<<<B1 * sp.H, 64>>>(eng_tf.d_Shm, eng_tf.d_leg_my,
            eng_tf.d_P + sp.off_vrot_vc, eng_tf.d_P + sp.off_vrot,
            eng_tf.d_P + sp.off_wvc, eng_tf.d_P + sp.off_omvc, eng_tf.d_P + sp.off_gamvc,
            eng_tf.d_Shm_vc, eng_tf.d_Bhm_vc, B1, sp.H);
        k_v4_vcycle_fused_bwd_hm<<<nvc1 * sp.H, 64>>>(eng_tf.d_Shm, eng_tf.d_Bhm_vc, eng_tf.d_leg_my,
            eng_tf.d_P + sp.off_vrot_vc, eng_tf.d_P + sp.off_vrot,
            eng_tf.d_P + sp.off_wvc, eng_tf.d_P + sp.off_omvc, eng_tf.d_P + sp.off_gamvc,
            eng_tf.d_gShm_in,
            eng_tf.d_G + sp.off_vrot_vc, eng_tf.d_G + sp.off_vrot,
            eng_tf.d_G + sp.off_wvc, eng_tf.d_G + sp.off_omvc, eng_tf.d_G + sp.off_gamvc, B1, sp.H);
    }, 30);
    float t_kad_fb = time_gpu([&]{
        k_v4_kadanoff_fwd<<<B1, 32>>>(eng_tf.d_S, eng_tf.d_P + sp.off_vrot, eng_tf.d_M_reg, eng_tf.d_M_glb, B1, sp.H);
        if (sp.val_mode != 2) k_v4_mnorm_fwd<<<B1, 32>>>(eng_tf.d_M_reg, eng_tf.d_M_norm, B1, sp.H, sp.mnorm_grp);
        if (sp.val_mode != 2) k_v4_mnorm_bwd<<<B1, 32>>>(eng_tf.d_M_reg, eng_tf.d_gM_norm, eng_tf.d_gM_reg, B1, sp.H, sp.mnorm_grp);
        k_v4_kadanoff_bwd<<<B1, 32>>>(eng_tf.d_S, eng_tf.d_P + sp.off_vrot, eng_tf.d_gM_reg, eng_tf.d_gM_glb, eng_tf.d_gS_cur, eng_tf.d_G + sp.off_vrot, B1, sp.H);
    }, 30);
    float t_emb_b = time_gpu([&]{
        k_v4_embed_bwd<<<std::min(256, (B1 * 64 * sp.H + 255) / 256), 256>>>(eng_tf.d_ded_tile, eng_tf.d_ded_feat, eng_tf.d_P + sp.off_tile, eng_tf.d_P + sp.off_hopf, eng_tf.d_P + sp.off_orbit, eng_tf.d_S, eng_tf.d_gS_cur, eng_tf.d_gS0, eng_tf.d_G + sp.off_tile, eng_tf.d_G + sp.off_hopf, eng_tf.d_G + sp.off_orbit, B1, sp.H);
    }, 30);
    std::printf("  [RTX 4090 B=1024 Profile ] Total=%.2f ms | K*AttnF=%.2f K*AttnB=%.2f (16*Xpose=%.2f) | K*ReactF=%.2f K*ReactB=%.2f | VC=%.2f Kad=%.2f ValB=%.2f PolB=%.2f EmbB=%.2f\n",
                ms_tr_tf32_1024, Kt*t_attn_f, Kt*t_attn_b, 2*Kt*t_xpose, Kt*t_cub_f, Kt*t_cub_b, t_vc_fb, t_kad_fb, t_val_b, t_pol_b, t_emb_b);

    std::printf("=====================================================================================================\n");
    std::printf("BENCHMARK Mars: %s (%d params = %.2f KB Q1.15 / %.2f KB INT8 | K=%d+%d | H=%d R_ax=%d d_hid=%d)\n",
                sp.name.c_str(), sp.total_params, sp.total_params*2.0/1024.0, sp.total_params/1024.0, sp.K1, sp.K2, sp.H, sp.R_ax, sp.d_hid);
    std::printf("  [GPU Layer-0 SWAR vs FP64] max|dFeat|=%.2e max|dPhi|=%.2e | GPU L0 B=%d: %.3f ms\n", max_df, max_dp, B, ms_l0_swar);
    std::printf("  [GPU Full Native S2 Fwd  ] B=%d: %.3f ms (%.0f K bd/s!)\n", B, ms_fwd_s2, double(B) / ms_fwd_s2);
    std::printf("  [GPU Train Fwd+Bwd       ] FP32(B=512)=%.1f K bd/s | TF32(B=1024)=%.1f K bd/s\n",
                512.0 / ms_tr_fp32_512, 1024.0 / ms_tr_tf32_1024);
    std::printf("  [CPU SoA-AVX2+S2+SWAR 1c ] Total=%.3f ms/bd (%.0f bd/s! vs v4.1 0.681 ms -> %.2fx!) | Layer-0=%.2f us/bd\n",
                cpu_ms, 1000.0 / cpu_ms, 0.681 / cpu_ms, cpu_l0_us);
    std::printf("  [CPU AVX2 vs GPU Parity  ] max|dVal|=%.2e max|dProb|=%.2e\n", max_dv_cpu, max_dp_cpu);
    // Mixed-Precision (PTX + CUDA Graph at B=1024, 3rd launch!) vs Exact FP32 Gradient Parity across ALL spans!
    auto l_fp = eng.ForwardBackward(bds1024.data(), tpi1024.data(), lm1024.data(), tv1024.data(), tm1024.data(), 1024, sp.K1, sp.K2, 0.10f, 1.5f, 1.5f);
    auto g_fp = eng.DownloadGrads();
    eng_tf.ForwardBackward(bds1024.data(), tpi1024.data(), lm1024.data(), tv1024.data(), tm1024.data(), 1024, sp.K1, sp.K2, 0.10f, 1.5f, 1.5f);
    eng_tf.ForwardBackward(bds1024.data(), tpi1024.data(), lm1024.data(), tv1024.data(), tm1024.data(), 1024, sp.K1, sp.K2, 0.10f, 1.5f, 1.5f);
    auto l_mp = eng_tf.ForwardBackward(bds1024.data(), tpi1024.data(), lm1024.data(), tv1024.data(), tm1024.data(), 1024, sp.K1, sp.K2, 0.10f, 1.5f, 1.5f);
    auto g_mp = eng_tf.DownloadGrads();
    double gdot = 0, gn1 = 0, gn2 = 0, gmaxd = 0;
    int nan_fp = 0, nan_mp = 0;
    for (size_t i = 0; i < g_fp.size(); ++i) {
        if (!std::isfinite(g_fp[i])) ++nan_fp;
        if (!std::isfinite(g_mp[i])) ++nan_mp;
        gdot += double(g_fp[i]) * double(g_mp[i]);
        gn1  += double(g_fp[i]) * double(g_fp[i]);
        gn2  += double(g_mp[i]) * double(g_mp[i]);
        gmaxd = std::max(gmaxd, std::fabs(double(g_fp[i]) - double(g_mp[i])));
    }
    const double gcos = gdot / std::sqrt(std::max(1e-30, gn1 * gn2));
    double worst_cos = 2.0; std::string worst_span = "none";
    for (const auto& s : sp.spans) {
        double sd = 0, s1 = 0, s2 = 0;
        int s_nfp = 0, s_nmp = 0;
        for (int i = s.off; i < s.off + s.sz; ++i) {
            if (!std::isfinite(g_fp[i])) ++s_nfp;
            if (!std::isfinite(g_mp[i])) ++s_nmp;
            sd += double(g_fp[i]) * double(g_mp[i]);
            s1 += double(g_fp[i]) * double(g_fp[i]);
            s2 += double(g_mp[i]) * double(g_mp[i]);
        }
        if (s_nfp || s_nmp) {
            std::printf("    [NAN SPAN %-18s] nan_fp=%d nan_mp=%d (sz=%d)\n", s.name.c_str(), s_nfp, s_nmp, s.sz);
        } else if (s1 > 1e-12 || s2 > 1e-12) {
            double sc = sd / std::sqrt(std::max(1e-30, s1 * s2));
            if (sc < worst_cos) { worst_cos = sc; worst_span = s.name; }
            if (sc < 0.999) std::printf("    [WARN SPAN %-18s] cos=%.6f norm_fp=%.3e norm_mp=%.3e\n", s.name.c_str(), sc, std::sqrt(s1), std::sqrt(s2));
        }
    }
    std::printf("  [MP-PTX vs FP32 B=1024G  ] ALL %zu params: cos=%.8f max|dG|=%.2e nan=%d/%d | worst_span=%s(%.6f) | dLoss=%.2e\n",
                g_fp.size(), gcos, gmaxd, nan_fp, nan_mp, worst_span.c_str(), worst_cos, std::fabs(double(l_fp[0]) - double(l_mp[0])));
    std::printf("=====================================================================================================\n");
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
}

struct ProbeMetrics { double leg=0, top1=0, top2=0, near=0, vals=0, mae=0, r=0; };

static ProbeMetrics EvalProbeGpu(CudaV4Engine& eng, const std::vector<Tier1Sample>& val) {
    const int N = int(val.size());
    std::vector<uint8_t> bds(size_t(N) * 64);
    for (int i = 0; i < N; ++i) PackBoardSym(val[i].my, val[i].opp, 0, &bds[size_t(i)*64]);
    std::vector<float> lgs(static_cast<size_t>(N) * 65), vs(static_cast<size_t>(N));
    eng.EvalBatch(bds.data(), N, eng.sp.K1, eng.sp.K2, lgs.data(), vs.data());
    int leg_ok=0, t1=0, t2=0, nr=0, vn=0, vs_ok=0;
    double mae=0, sx=0, sy=0, sxx=0, syy=0, sxy=0;
    for (int i = 0; i < N; ++i) {
        const auto& sm = val[i];
        const float* lg = &lgs[size_t(i) * 65];
        const uint64_t leg = LegalMovesBitboard(sm.my, sm.opp);
        int raw_top = int(std::max_element(lg, lg + 65) - lg);
        if (leg ? (raw_top < 64 && (leg & (1ULL << raw_top))) : (raw_top == 64)) ++leg_ok;
        std::vector<std::pair<float, int>> ms;
        for (int sq = 0; sq < 64; ++sq) if (leg & (1ULL << sq)) ms.push_back({lg[sq], sq});
        if (!ms.empty()) {
            std::sort(ms.begin(), ms.end(), [](auto a, auto b){ return a.first > b.first; });
            if (ms[0].second == sm.best_sq) ++t1;
            if (ms[0].second == sm.best_sq || (ms.size() > 1 && ms[1].second == sm.best_sq)) ++t2;
            if (sm.near_mask & (1ULL << ms[0].second)) ++nr;
        }
        const double pv = vs[size_t(i)], tv = sm.value;
        mae += std::fabs(pv - tv); sx += pv; sy += tv; sxx += pv*pv; syy += tv*tv; sxy += pv*tv;
        if (std::fabs(tv) >= 0.15) { ++vn; if ((pv > 0) == (tv > 0)) ++vs_ok; }
    }
    ProbeMetrics m;
    m.leg=100.0*leg_ok/N; m.top1=100.0*t1/N; m.top2=100.0*t2/N; m.near=100.0*nr/N;
    m.vals=100.0*vs_ok/std::max(1,vn); m.mae=mae/N;
    m.r=(N*sxy-sx*sy)/std::sqrt(std::max(1e-12,(N*sxx-sx*sx)*(N*syy-sy*sy)));
    return m;
}

struct Q15ParityRes {
    double leg_fp32 = 100.0, top1_fp32 = 0.0, near_fp32 = 0.0, vals_fp32 = 0.0, mae_fp32 = 0.0;
    double leg_q15 = 100.0, top1_q15 = 0.0, mae_q15 = 0.0, max_norm_err = 0.0;
    double leg_int8 = 100.0, top1_int8 = 0.0, mae_int8 = 0.0;
    bool valid = false;
};

static Q15ParityRes RunQ15ParityV4(const V4Spec& sp, const std::vector<float>& Pf, const std::vector<Tier1Sample>& val) {
    Q15ParityRes res;
    if (val.empty() || int(Pf.size()) != sp.total_params || !AllFiniteFVec(Pf)) return res;
    std::vector<double> P(Pf.begin(), Pf.end());
    // Also build per-span symmetric INT8 weights (31.91 KB = 8x BRAMs!) for simulated compression parity
    std::vector<double> P8 = P;
    for (const auto& span : sp.spans) {
        double amax = 1e-6;
        for (int i = 0; i < span.sz; ++i) amax = std::max(amax, std::fabs(P8[span.off + i]));
        const double sc = 127.0 / amax, isc = amax / 127.0;
        for (int i = 0; i < span.sz; ++i)
            P8[span.off + i] = double(std::clamp(int32_t(std::llround(P8[span.off + i] * sc)), -127, 127)) * isc;
    }
    std::printf("\n[FP64-SIMULATED Q1.15 & INT8 PARITY (not bit-accurate hardware): %s (%d params = %.2f KB Q1.15 / %.2f KB INT8)]\n",
                sp.name.c_str(), sp.total_params, sp.total_params * 2.0 / 1024.0, sp.total_params * 1.0 / 1024.0);
    int leg_f=0, t1_f=0, nr_f=0, vs_f=0, leg_q=0, t1_q=0, nr_q=0, vs_q=0, leg_8=0, t1_8=0, nr_8=0, vs_8=0, vn=0, bad=0;
    double mae_f=0, mae_q=0, mae_8=0, mne_q=0;
    #pragma omp parallel for reduction(+:leg_f,t1_f,nr_f,vs_f,leg_q,t1_q,nr_q,vs_q,leg_8,t1_8,nr_8,vs_8,vn,mae_f,mae_q,mae_8,bad) reduction(max:mne_q)
    for (int i = 0; i < int(val.size()); ++i) {
        const auto& sm = val[i];
        uint8_t bd[64]; PackBoardSym(sm.my, sm.opp, 0, bd);
        const uint64_t leg = LegalMovesBitboard(sm.my, sm.opp);
        double lgf[65], vf=0, mf=0, lgq[65], vq=0, mq=0, lg8[65], v8=0, m8=0, ne=0;
        ForwardLossFp64V4(sp, P,  bd, sp.K1, sp.K2, nullptr, nullptr, 0, 0, 0, 0, 0, lgf, &vf, &mf, false, nullptr);
        ForwardLossFp64V4(sp, P,  bd, sp.K1, sp.K2, nullptr, nullptr, 0, 0, 0, 0, 0, lgq, &vq, &mq, true, &ne);
        // INT8 arm: P8 is already per-span INT8-quantized; do not re-quantize weights through Q1.15.
        // States/features still take the q15_mode path (q15_mode=true, quantize_weights=false).
        ForwardLossFp64V4(sp, P8, bd, sp.K1, sp.K2, nullptr, nullptr, 0, 0, 0, 0, 0, lg8, &v8, &m8,
                          true, nullptr, 1.0, 1.0, 1.0, false);
        if (!std::isfinite(ne)) { ++bad; ne = 0.0; }
        mne_q = std::max(mne_q, ne);
        const bool ok_f = std::isfinite(vf) && std::isfinite(mf) && AllFiniteD(lgf, 65);
        const bool ok_q = std::isfinite(vq) && std::isfinite(mq) && AllFiniteD(lgq, 65);
        const bool ok_8 = std::isfinite(v8) && std::isfinite(m8) && AllFiniteD(lg8, 65);
        if (!ok_f || !ok_q || !ok_8) { ++bad; continue; }
        auto score = [&](const double lg[65], double v, int& lo, int& t1, int& nr, int& vs, double& ma) {
            int rtop = int(std::max_element(lg, lg + 65) - lg);
            if (leg ? (rtop < 64 && (leg & (1ULL << rtop))) : (rtop == 64)) ++lo;
            int bsq = -1; double bv = -1e30;
            for (int sq = 0; sq < 64; ++sq) if ((leg & (1ULL << sq)) && lg[sq] > bv) { bv = lg[sq]; bsq = sq; }
            if (bsq == sm.best_sq) ++t1;
            if (bsq >= 0 && (sm.near_mask & (1ULL << bsq))) ++nr;
            ma += std::fabs(v - sm.value);
            if (std::fabs(sm.value) >= 0.15 && ((v > 0) == (sm.value > 0))) ++vs;
        };
        if (std::fabs(sm.value) >= 0.15) ++vn;
        score(lgf, vf, leg_f, t1_f, nr_f, vs_f, mae_f);
        score(lgq, vq, leg_q, t1_q, nr_q, vs_q, mae_q);
        score(lg8, v8, leg_8, t1_8, nr_8, vs_8, mae_8);
    }
    const double N = double(val.size());
    std::printf("  K=%d+%d | FP32 : Leg=%5.1f%% Top1=%5.1f%% Near=%5.1f%% ValS=%5.1f%% MAE=%.3f\n",
                sp.K1, sp.K2, 100.0*leg_f/N, 100.0*t1_f/N, 100.0*nr_f/N, 100.0*vs_f/std::max(1,vn), mae_f/N);
    std::printf("        | Q1.15: Leg=%5.1f%% Top1=%5.1f%% Near=%5.1f%% ValS=%5.1f%% MAE=%.3f | max_norm_err=%.2e (FP64 simulated)\n",
                100.0*leg_q/N, 100.0*t1_q/N, 100.0*nr_q/N, 100.0*vs_q/std::max(1,vn), mae_q/N, mne_q);
    std::printf("        | INT8 : Leg=%5.1f%% Top1=%5.1f%% Near=%5.1f%% ValS=%5.1f%% MAE=%.3f (FP64 allowed; weights INT8, states Q1.15)\n",
                100.0*leg_8/N, 100.0*t1_8/N, 100.0*nr_8/N, 100.0*vs_8/std::max(1,vn), mae_8/N);
    std::fflush(stdout);
    res.leg_fp32 = 100.0 * leg_f / N; res.top1_fp32 = 100.0 * t1_f / N; res.near_fp32 = 100.0 * nr_f / N;
    res.vals_fp32 = 100.0 * vs_f / std::max(1, vn); res.mae_fp32 = mae_f / N;
    res.leg_q15 = 100.0 * leg_q / N; res.top1_q15 = 100.0 * t1_q / N; res.mae_q15 = mae_q / N; res.max_norm_err = mne_q;
    res.leg_int8 = 100.0 * leg_8 / N; res.top1_int8 = 100.0 * t1_8 / N; res.mae_int8 = mae_8 / N;
    res.valid = (bad == 0);
    return res;
}

// =============================================================================
// Phase 1a Helpers: MP-2S Matrix Spec + Law-3 ExecutionGraphIR Zero-Drift Emitter
// =============================================================================
static std::vector<std::tuple<std::string, int, int, int, bool>> BuildV4Mp2sMatrices(const V4Spec& sp) {
    std::vector<std::tuple<std::string, int, int, int, bool>> mats;
    auto add_m = [&](const std::string& nm, int off, int r, int c, bool dec) {
        if (r >= 2 && c >= 2) mats.emplace_back(nm, off, r, c, dec);
    };
    add_m("tile_emb",  sp.off_tile,  kDedTiles,  sp.D, true);
    add_m("hopf_w",    sp.off_hopf,  kHopfFeats, sp.D, true);
    add_m("orbit_emb", sp.off_orbit, kOrbits,    sp.D, true);
    for (int st = 0; st < kStages; ++st) {
        const std::string p = "b" + std::to_string(st) + "_";
        const auto& b = sp.blk[st];
        add_m(p + "U_e",   b.ue,   sp.H,           sp.R_e,      false);
        add_m(p + "U_oq",  b.uoq,  sp.H * sp.R_o,  kOrbits,     false);
        add_m(p + "U_ok",  b.uok,  sp.H * sp.R_o,  kOrbits,     false);
        add_m(p + "P_in",  b.pin,  sp.R_ax,        2 * sp.D,    true);
        add_m(p + "W_up",  b.wup,  sp.d_hid,       sp.R_ax,     true);
        add_m(p + "W_dn",  b.wdn,  sp.R_ax,        sp.d_hid,    true);
        add_m(p + "Q_out", b.qout, sp.D,           sp.R_ax,     true);
    }
    add_m("m_type_bias", sp.off_mtype, sp.H > 0 ? kRegTypes : 0, sp.D, true);
    if (sp.emacro_rank == 0) {
        add_m("m_E_macro", sp.off_m_emacro, sp.H, kMacroOrbs, true);
    } else {
        add_m("m_E_U", sp.off_m_eu, sp.H, sp.emacro_rank, true);
        add_m("m_E_V", sp.off_m_ev, sp.emacro_rank, kMacroOrbs, true);
    }
    add_m("m_P_in",  sp.off_m_pin,  sp.R_ax_m,  2 * sp.D,   true);
    add_m("m_P_phi", sp.off_m_pphi, sp.R_ax_m,  kPhaseDim,  true);
    add_m("m_W_up",  sp.off_m_wup,  sp.d_hid_m, sp.R_ax_m,  true);
    add_m("m_W_dn",  sp.off_m_wdn,  sp.R_ax_m,  sp.d_hid_m, true);
    add_m("m_Q_out", sp.off_m_qout, sp.D,       sp.R_ax_m,  true);
    if (sp.val_mode == 0 || sp.val_mode == 3) {
        add_m("V_val", sp.off_vthin, sp.R_v, sp.val_feat, true);
        add_m("V_mar", sp.off_vmar,  sp.R_m, sp.val_feat, true);
    } else {
        add_m("V_thin", sp.off_vthin, sp.R_v, sp.val_feat, true);
    }
    add_m("B_pol",    sp.off_bpol,    sp.R_pb,    sp.D,        true);
    add_m("C_p_self", sp.off_cp_self, sp.pol_hid, sp.R_pb,     true);
    add_m("C_p_Qin",  sp.off_cp_qin,  sp.pol_hid, sp.R_pb,     true);
    add_m("C_p_Qout", sp.off_cp_qout, sp.pol_hid, sp.R_pb,     true);
    add_m("C_p_E",    sp.off_cp_e,    sp.pol_hid, sp.R_pb,     true);
    add_m("C_p_DC",   sp.off_cp_dc,   sp.pol_hid, sp.R_pb,     true);
    add_m("W_p_skip", sp.off_wpskip,  sp.pol_hid, kPolSkip,    true);
    if (sp.pol_ctx_mode == 1 || sp.pol_ctx_mode == 3) {
        add_m("W_pmfin", sp.off_wpmfin, sp.pol_hid, sp.R_v, true);
    }
    return mats;
}


static bool VerifyMp2sIntegrationAndSlots() {
    bool ok = true;
    auto check_slots = [&](const V4Spec& sp, const char* label, bool require_one_sided) {
        const auto mats = BuildV4Mp2sMatrices(sp);
        std::vector<int> owner(size_t(sp.total_params), -1);
        int one_sided = 0, covered = 0;
        for (size_t mi = 0; mi < mats.size(); ++mi) {
            const auto& t = mats[mi];
            const std::string& nm = std::get<0>(t);
            const int off = std::get<1>(t), m = std::get<2>(t), n = std::get<3>(t);
            if (off < 0 || m < 2 || n < 2 || uint64_t(off) + uint64_t(m) * n > uint64_t(sp.total_params)) {
                std::printf("  [GATE 5B SLOTS %s] FAIL invalid matrix slot %s (%d,%d,%d)\n",
                            label, nm.c_str(), off, m, n);
                ok = false;
                continue;
            }
            if (m > 160 || n > 160) ++one_sided;
            for (int i = 0; i < m * n; ++i) {
                int& own = owner[size_t(off + i)];
                if (own != -1) {
                    std::printf("  [GATE 5B SLOTS %s] FAIL overlap at param %d between slot %d and %d\n",
                                label, off + i, own, int(mi));
                    ok = false;
                    break;
                }
                own = int(mi);
                ++covered;
            }
        }
        std::printf("  [GATE 5B SLOTS %-6s] %zu matrix slots cover %d/%d params; one-sided (dim>160)=%d\n",
                    label, mats.size(), covered, sp.total_params, one_sided);
        if (require_one_sided && one_sided == 0) {
            std::printf("  [GATE 5B SLOTS %s] FAIL expected documented one-sided H4 V_val/V_mar slots\n", label);
            ok = false;
        }
    };
    check_slots(V4Spec::Build(0), "TinyH1", false);
    check_slots(V4Spec::Build(4), "H4", true);

    // Exercise the actual Mp2sHybridOptimizer::Step + WSD schedule used by training.
    V4Spec tiny = V4Spec::Build(0);
    auto P = tiny.InitParams(7u);
    auto mats = BuildV4Mp2sMatrices(tiny);
    auto dec = tiny.DecayMask();
    cybernetics::Mp2sHybridOptimizer opt;
    opt.Init(tiny.total_params, dec, mats, 160);
    opt.refresh_every = 1;  // validated positive in CLI as well
    opt.mat_lr_mult = 1.5;
    opt.rms_mult = 0.25;
    std::vector<float> G(P.size());
    for (size_t i = 0; i < G.size(); ++i) G[i] = float(std::sin(0.37 * double(i) + 0.11));
    const std::vector<float> P0 = P;
    bool step_ok = true;
    for (int st = 0; st < 3; ++st) {
        try {
            opt.Step(P.data(), G.data(), 0.01f, 0.01f, 1.0f);
        } catch (const std::exception& e) {
            std::printf("  [GATE 5B OPT-INT] FAIL Step threw: %s\n", e.what());
            step_ok = false;
            break;
        }
        if (!AllFiniteFVec(P)) { step_ok = false; break; }
    }
    bool changed = false;
    if (step_ok) {
        for (size_t i = 0; i < P.size(); ++i) if (P[i] != P0[i]) { changed = true; break; }
        if (!changed) step_ok = false;
    }
    cybernetics::WsdSchedule sched{1e-2f, 1e-4f, 0.1f, 0.8f};
    const float s0 = sched.Eval(0.0f), s_half = sched.Eval(0.5f), s_end = sched.Eval(1.0f);
    const bool sched_ok = std::isfinite(s0) && std::isfinite(s_half) && std::isfinite(s_end) &&
                          std::fabs(s0) < 1e-8f && std::fabs(s_half - 1e-2f) < 1e-6f &&
                          std::fabs(s_end - 1e-4f) < 1e-5f;
    std::printf("  [GATE 5B OPT-INT] 3x Step finite=%s changed=%s | WSD finite/shape=%s\n",
                step_ok ? "yes" : "NO", changed ? "yes" : "NO", sched_ok ? "yes" : "NO");
    if (!step_ok || !sched_ok) ok = false;
    return ok;
}

static bool VerifyV4Gates(const std::string& val_path, const std::string& ckpt_path = "") {
    std::printf("================================================================================\n");
    std::printf("L2_MarsV4 VERIFICATION GATES (training-path TF32/MP/TC + FP64 + fail-closed checks)\n");
    std::printf("================================================================================\n");
    bool ok = true;

    for (int id : {0, 12, 13, 14, 1, 2, 3, 4}) {
        V4Spec sp = V4Spec::Build(id);
        std::printf("  [SPEC %-22s] params=%5d (%5.2f KB Q1.15 / %5.2f KB INT8) | H=%2d dh=%2d/%2d | K=%d+%d+Km%d | vm=%d pm=%d emr=%d Rv=%d/%d ph=%2d\n",
                    sp.name.c_str(), sp.total_params, sp.total_params * 2.0 / 1024.0, sp.total_params / 1024.0,
                    sp.H, sp.d_hid, sp.d_hid_m, sp.K1, sp.K2, sp.Km, sp.val_mode, sp.pol_ctx_mode, sp.emacro_rank, sp.R_v, sp.R_m, sp.pol_hid);
        if ((id == 1 || id == 2 || id == 3 || id == 4) && sp.total_params > 32768) {
            std::printf("    FAIL: Spec %d exceeded 64 KB (32,768 params)!\n", id);
            ok = false;
        }
    }

    // Generate 8 asymmetric test boards
    std::mt19937 rng(12345u);
    std::vector<Othello8State> boards;
    for (int i = 0; i < 8; ++i) {
        Othello8State s = Othello8State::Initial();
        int pl = 8 + i * 5;
        for (int k = 0; k < pl && !s.IsTerminal(); ++k) s = s.Apply(PickRandomMove(s, rng));
        boards.push_back(s);
    }

    // Probe is required for --verify: missing/malformed/too-small fails closed.
    std::vector<Tier1Sample> probe;
    if (val_path.empty()) {
        std::printf("  [GATE 4 PROBE] FAIL: no probe path provided\n");
        ok = false;
    } else {
        try {
            probe = LoadTier1(val_path);
            if (probe.size() < 32) {
                std::printf("  [GATE 4 PROBE] FAIL: probe has %zu boards (<32)\n", probe.size());
                ok = false;
            } else {
                std::printf("  [GATE 4 PROBE] validated %zu boards from %s\n", probe.size(), val_path.c_str());
            }
        } catch (const std::exception& e) {
            std::printf("  [GATE 4 PROBE] FAIL: %s\n", e.what());
            ok = false;
        }
    }

    // Gate 0: Layer-0 GPU SWAR vs FP64 CPU exactness check (including deg-2 quadratic phi[0..10]!)
    {
        V4Spec sp = V4Spec::Build(0);
        CudaV4Engine eng(sp, 16, 8, false);
        std::vector<uint8_t> bds(8 * 64);
        for (int i = 0; i < 8; ++i) PackBoardSym(boards[i].my, boards[i].opp, 0, &bds[i * 64]);
        CUDA_CHECK(cudaMemcpy(eng.d_boards, bds.data(), bds.size(), cudaMemcpyHostToDevice));
        k_layer0_v4_swar<<<8, 64>>>(eng.d_boards, eng.d_ded_tile, eng.d_ded_feat, eng.d_phi, eng.d_gauge, 8);
        std::vector<float> fg(8 * 64 * kHopfFeats), pg(8 * kPhaseDim);
        std::vector<uint64_t> gg(8 * 64 * kGaugeLinks);
        CUDA_CHECK(cudaMemcpy(fg.data(), eng.d_ded_feat, fg.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(pg.data(), eng.d_phi,      pg.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gg.data(), eng.d_gauge,    gg.size() * 8, cudaMemcpyDeviceToHost));
        double max_df = 0.0, max_dp = 0.0, max_sf = 0.0, max_sp = 0.0;
        uint64_t gxor = 0ULL;
        const bool gpu_finite = AllFiniteF(fg.data(), fg.size()) && AllFiniteF(pg.data(), pg.size());
        bool cpu_finite = true;
        for (int i = 0; i < 8; ++i) {
            uint8_t dt[64], dts[64];
            double df64[64 * kHopfFeats], ph64[kPhaseDim];
            float  dfs[64 * kHopfFeats],  phs[kPhaseDim];
            uint64_t gl64[64 * kGaugeLinks], gls[64 * kGaugeLinks];
            RunLayer0V4Cpu(&bds[i * 64], dt, df64, ph64, gl64, false);
            RunLayer0V4SwarCpu(boards[i].my, boards[i].opp, dts, dfs, phs, gls);
            if (!AllFiniteD(df64, 64 * kHopfFeats) || !AllFiniteD(ph64, kPhaseDim) ||
                !AllFiniteF(dfs, 64 * kHopfFeats) || !AllFiniteF(phs, kPhaseDim))
                cpu_finite = false;
            for (int k = 0; k < 64 * kHopfFeats; ++k) {
                AccMaxAbs(max_df, double(fg[i*64*kHopfFeats + k]) - df64[k]);
                AccMaxAbs(max_sf, double(dfs[k]) - df64[k]);
            }
            for (int k = 0; k < kPhaseDim; ++k) {
                AccMaxAbs(max_dp, double(pg[i*kPhaseDim + k]) - ph64[k]);
                AccMaxAbs(max_sp, double(phs[k]) - ph64[k]);
            }
            for (int k = 0; k < 64 * kGaugeLinks; ++k) gxor |= (gg[i*64*kGaugeLinks + k] ^ gl64[k]) | (gls[k] ^ gl64[k]);
        }
        const bool gate0_ok = gpu_finite && cpu_finite && std::isfinite(max_df) && std::isfinite(max_dp) &&
                              std::isfinite(max_sf) && std::isfinite(max_sp) && max_df <= 1e-6 &&
                              max_dp <= 1e-6 && max_sf <= 1e-6 && max_sp <= 1e-6 && gxor == 0ULL;
        std::printf("  [GATE 0 LAYER-0   ] GPU/SWAR vs FP64 | finite=%d/%d max|dFeat|=%.2e/%.2e max|dPhi|=%.2e/%.2e gauge_xor=%llu %s\n",
                    int(gpu_finite), int(cpu_finite), max_df, max_sf, max_dp, max_sp,
                    (unsigned long long)gxor, gate0_ok ? "PASS" : "FAIL");
        if (!gate0_ok) ok = false;
    }

    // Gate 1: Exact D4 Invariance & Equivariance + Gate 1b GPU vs CPU (including ALL 65 unmasked logits!) on Specs 1, 2, 3, 4!
    for (int sid : {1, 2, 3, 4}) {
        V4Spec sp = V4Spec::Build(sid);
        auto P = sp.InitParams(77u + uint32_t(sid));
        CudaV4Engine eng(sp, 64, 16, false);
        eng.UploadParams(P);
        std::vector<uint8_t> bds(8 * 8 * 64);
        for (int i = 0; i < 8; ++i)
            for (int sym = 0; sym < 8; ++sym)
                PackBoardSym(boards[i].my, boards[i].opp, sym, &bds[(i * 8 + sym) * 64]);
        std::vector<float> lgs(8 * 8 * 65), vs(8 * 8), ms(8 * 8);
        eng.EvalBatch(bds.data(), 64, sp.K1, sp.K2, lgs.data(), vs.data(), ms.data());
        const bool eval_finite = AllFiniteF(lgs.data(), lgs.size()) &&
                                 AllFiniteF(vs.data(), vs.size()) && AllFiniteF(ms.data(), ms.size());

        double max_dv = 0, max_dm = 0, max_dp = 0, max_dpass = 0;
        for (int i = 0; i < 8; ++i) {
            const float v0 = vs[i * 8], m0 = ms[i * 8];
            const float* lg0 = &lgs[(i * 8) * 65];
            for (int sym = 1; sym < 8; ++sym) {
                AccMaxAbs(max_dv, double(vs[i * 8 + sym]) - double(v0));
                AccMaxAbs(max_dm, double(ms[i * 8 + sym]) - double(m0));
                const float* lgsym = &lgs[(i * 8 + sym) * 65];
                AccMaxAbs(max_dpass, double(lgsym[64]) - double(lg0[64]));
                for (int sq = 0; sq < 64; ++sq) {
                    AccMaxAbs(max_dp, double(lgsym[D4MapSq(sym, sq)]) - double(lg0[sq]));
                }
            }
        }
        const bool gate1_ok = eval_finite && std::isfinite(max_dv) && std::isfinite(max_dm) &&
                              std::isfinite(max_dp) && std::isfinite(max_dpass) &&
                              max_dv <= 1e-4 && max_dm <= 1e-4 && max_dp <= 1e-4 && max_dpass <= 1e-4;
        std::printf("  [GATE 1 D4  Spec %d ] finite=%d | max|dV|=%.2e max|dM|=%.2e max|dPol|=%.2e max|dPass|=%.2e %s\n",
                    sid, int(eval_finite), max_dv, max_dm, max_dp, max_dpass, gate1_ok ? "PASS" : "FAIL");
        if (!gate1_ok) ok = false;

        CpuV4Model cm; cm.InitFromSpecParams(sp, P);
        double max_cv = 0, max_cp = 0, max_clg = 0;
        bool cpu_finite = true;
        for (int i = 0; i < 8; ++i) {
            float cpu_lgs[65]{};
            CpuV4Model::DumpTap tap{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, cpu_lgs};
            auto pv_tap = cm.Eval(boards[i], 1.0f, &tap);
            auto pv     = cm.Eval(boards[i], 1.0f, nullptr);
            if (!std::isfinite(pv.value) || !std::isfinite(pv_tap.value) || !AllFiniteF(cpu_lgs, 65))
                cpu_finite = false;
            AccMaxAbs(max_cv, double(pv.value) - double(vs[i * 8]));
            const float* lg0 = &lgs[(i * 8) * 65];
            for (int j = 0; j < 65; ++j)
                AccMaxAbs(max_clg, double(cpu_lgs[j]) - double(lg0[j]));
            uint64_t leg = boards[i].LegalMask();
            if (leg) {
                float mx = -1e30f; uint64_t m = leg;
                while (m) { int sq = __builtin_ctzll(m); m &= m-1; mx = std::max(mx, lg0[sq]); }
                float sm = 0; m = leg;
                while (m) { int sq = __builtin_ctzll(m); m &= m-1; sm += std::exp(lg0[sq] - mx); }
                m = leg;
                while (m) {
                    int sq = __builtin_ctzll(m); m &= m-1;
                    float pr = std::exp(lg0[sq]-mx)/sm;
                    AccMaxAbs(max_cp, double(pr) - double(pv.probs[size_t(sq)]));
                    AccMaxAbs(max_cp, double(pv_tap.probs[size_t(sq)]) - double(pv.probs[size_t(sq)]));
                }
            }
        }
        const bool gate1b_ok = cpu_finite && eval_finite && std::isfinite(max_cv) &&
                               std::isfinite(max_cp) && std::isfinite(max_clg) &&
                               max_cv <= 1e-4 && max_cp <= 1e-4 && max_clg <= 1e-3;
        std::printf("  [GATE 1b GPU/CPU S%d] finite=%d max|dV|=%.2e max|dProb|=%.2e max|dLogit65|=%.2e %s\n",
                    sid, int(cpu_finite && eval_finite), max_cv, max_cp, max_clg, gate1b_ok ? "PASS" : "FAIL");
        if (!gate1b_ok) ok = false;
    }

    // Gate 2: 128-Loop Native S^2 Unitarity Check (64+64 ticks in FP64!) across all 4 Tiny specs
    for (int tid : {0, 12, 13, 14}) {
        V4Spec sp = V4Spec::Build(tid);
        auto Pf = sp.InitParams(99u + uint32_t(tid));
        std::vector<double> Pd(Pf.begin(), Pf.end());
        uint8_t bd[64]; PackBoardSym(boards[2].my, boards[2].opp, 0, bd);
        double ne = 0, v = 0;
        ForwardLossFp64V4(sp, Pd, bd, 64, 64, nullptr, nullptr, 0, 0, 0, 0, 0, nullptr, &v, nullptr, false, &ne);
        const bool g2_ok = std::isfinite(ne) && std::isfinite(v) && ne <= 1e-11;
        std::printf("  [GATE 2 128-LOOP S%2d] K=64+64 max_norm_err=%.2e (val=%+.4f) %s\n",
                    tid, ne, v, g2_ok ? "PASS" : "FAIL");
        if (!g2_ok) ok = false;
    }

    // Gate 3: Exact FP64 Central-Difference Gradcheck across EVERY parameter span
    // of H1(0), H2(12), H3(13), H4(14) AND full H4 spec 4, using the exact training
    // loss weights (0.10 policy / 1.5 value / 1.5 margin) plus per-sample weights.
    for (int tid : {0, 12, 13, 14, 4}) {
        V4Spec sp = V4Spec::Build(tid);
        auto Pf = sp.InitParams(42u + uint32_t(tid));
        std::vector<double> Pd(Pf.begin(), Pf.end());
        const int B = 3;
        std::vector<uint8_t> bd(B * 64);
        std::vector<float> tpi(B * 65, 0.0f), lm(B * 65, 0.0f), tv(B), tm(B);
        std::vector<float> pw(B), mw(B), vw(B);
        for (int b = 0; b < B; ++b) {
            PackBoardSym(boards[b + 1].my, boards[b + 1].opp, 0, &bd[b * 64]);
            uint64_t leg = boards[b + 1].LegalMask();
            int cnt = __builtin_popcountll(leg);
            if (cnt == 0) { lm[b*65+64] = 1.0f; tpi[b*65+64] = 1.0f; }
            else {
                for (int sq = 0; sq < 64; ++sq) if (leg & (1ULL << sq)) { lm[b*65+sq] = 1.0f; tpi[b*65+sq] = 1.0f / float(cnt); }
            }
            tv[b] = -0.35f + 0.35f * b;
            tm[b] =  0.22f - 0.18f * b;
            pw[b] = 0.60f + 0.25f * b;
            mw[b] = 0.80f + 0.15f * b;
            vw[b] = 1.00f - 0.10f * b;
        }
        const float lam_leg = 0.10f, lam_val = 1.5f, lam_mar = 1.5f;
        CudaV4Engine eng(sp, 8, 16, false);
        eng.UploadParams(Pf);
        auto l_gpu = eng.ForwardBackward(bd.data(), tpi.data(), lm.data(), tv.data(), tm.data(), B,
                                         sp.K1, sp.K2, lam_leg, lam_val, lam_mar,
                                         pw.data(), mw.data(), vw.data());
        auto G_gpu = eng.DownloadGrads();
        const bool gpu_finite = AllFiniteF(l_gpu.data(), l_gpu.size()) && AllFiniteFVec(G_gpu);

        auto eval_cpu = [&](const std::vector<double>& Pv) {
            double l = 0.0;
            for (int b = 0; b < B; ++b) {
                double tp64[65], lm64[65];
                for (int j = 0; j < 65; ++j) { tp64[j] = tpi[b*65+j]; lm64[j] = lm[b*65+j]; }
                l += ForwardLossFp64V4(sp, Pv, &bd[b*64], sp.K1, sp.K2, tp64, lm64, tv[b], tm[b],
                                       double(lam_leg), double(lam_val), double(lam_mar),
                                       nullptr, nullptr, nullptr, false, nullptr,
                                       double(pw[b]), double(mw[b]), double(vw[b]));
            }
            return l / B;
        };
        const double l_cpu = eval_cpu(Pd);
        double max_rel = 0.0; std::string worst; double wa = 0, wn = 0;
        const double eps = 1e-5;
        int checked = 0;
        if (gpu_finite) {
            for (const auto& span : sp.spans) {
                if (span.sz <= 0) continue;
                const int ns = std::min(span.sz, 4);
                for (int k = 0; k < ns; ++k) {
                    const int idx = (ns == 1) ? span.off
                                              : span.off + (k * (span.sz - 1)) / (ns - 1);
                    const double orig = Pd[idx];
                    Pd[idx] = orig + eps; double lp = eval_cpu(Pd);
                    Pd[idx] = orig - eps; double lm_v = eval_cpu(Pd);
                    Pd[idx] = orig;
                    const double num = (lp - lm_v) / (2.0 * eps);
                    const double ana = G_gpu[idx];
                    const double rel = (std::isfinite(ana) && std::isfinite(num))
                                           ? std::fabs(ana - num) / std::max({1e-4, std::fabs(ana), std::fabs(num)})
                                           : std::numeric_limits<double>::infinity();
                    if (!(rel <= max_rel)) { max_rel = rel; worst = span.name; wa = ana; wn = num; }
                    ++checked;
                }
            }
        } else {
            max_rel = std::numeric_limits<double>::infinity();
        }
        const double loss_diff = std::fabs(double(l_gpu[0]) - l_cpu);
        const bool g3_ok = gpu_finite && std::isfinite(l_cpu) && std::isfinite(loss_diff) &&
                           std::isfinite(max_rel) && checked > 0 &&
                           max_rel <= 2e-3 && loss_diff <= 1e-4;
        std::printf("  [GATE 3 GRAD S%2d  ] %d spans (%d params) finite=%d | loss_diff=%.2e | max_rel=%.2e (%s: ana=%+.6f num=%+.6f) %s\n",
                    tid, int(sp.spans.size()), checked, int(gpu_finite), loss_diff, max_rel,
                    worst.c_str(), wa, wn, g3_ok ? "PASS" : "FAIL");
        if (!g3_ok) ok = false;
    }

    // Gate 4: Q1.15/INT8 parity on the validated probe (real checkpoint if available).
    {
        bool g4 = true;
        if (probe.empty() || probe.size() < 32) {
            if (!probe.empty()) std::printf("  [GATE 4 Q15/INT8] FAIL: probe has %zu boards (<32)\n", probe.size());
            g4 = false;
        } else {
            V4Spec sp = V4Spec::Build(1);
            std::vector<float> P = sp.InitParams(11u);
            bool real_ckpt = false;
            try {
                std::string cp = ckpt_path;
                if (cp.empty() && FileExists("weights/marsv4_champion.mars"))
                    cp = "weights/marsv4_champion.mars";
                if (!cp.empty()) {
                    sp = LoadV4Ckpt(cp, P, true);
                    real_ckpt = true;
                }
            } catch (const std::exception& e) {
                std::printf("  [GATE 4 Q15/INT8] FAIL loading checkpoint: %s\n", e.what());
                g4 = false;
            }
            if (g4) {
                Q15ParityRes r = RunQ15ParityV4(sp, P, probe);
                const bool finite = std::isfinite(r.leg_fp32) && std::isfinite(r.top1_fp32) &&
                                    std::isfinite(r.near_fp32) && std::isfinite(r.vals_fp32) &&
                                    std::isfinite(r.mae_fp32) && std::isfinite(r.leg_q15) &&
                                    std::isfinite(r.top1_q15) && std::isfinite(r.mae_q15) &&
                                    std::isfinite(r.max_norm_err) && std::isfinite(r.leg_int8) &&
                                    std::isfinite(r.top1_int8) && std::isfinite(r.mae_int8);
                g4 = r.valid && finite && r.max_norm_err <= 1e-3 &&
                     std::fabs(r.top1_fp32 - r.top1_q15) <= 5.0 &&
                     std::fabs(r.top1_fp32 - r.top1_int8) <= 8.0 &&
                     std::fabs(r.mae_fp32 - r.mae_q15) <= 0.5 &&
                     std::fabs(r.mae_fp32 - r.mae_int8) <= 1.0;
                if (real_ckpt) {
                    g4 = g4 && r.leg_fp32 >= 95.0 && r.leg_q15 >= 95.0 && r.leg_int8 >= 95.0 &&
                         r.top1_fp32 >= 25.0 && r.mae_fp32 <= 0.75;
                }
                std::printf("  [GATE 4 Q15/INT8] probe=%zu ckpt=%s valid=%d finite=%d max_norm_err=%.2e "
                            "dTop1(q15/i8)=%.2f/%.2f dMAE=%.2f/%.2f %s\n",
                            probe.size(), real_ckpt ? "real" : "init", int(r.valid), int(finite),
                            r.max_norm_err, std::fabs(r.top1_fp32 - r.top1_q15),
                            std::fabs(r.top1_fp32 - r.top1_int8),
                            std::fabs(r.mae_fp32 - r.mae_q15), std::fabs(r.mae_fp32 - r.mae_int8),
                            g4 ? "PASS" : "FAIL");
            }
        }
        if (!g4) {
            std::printf("  [GATE 4 Q15/INT8] FAIL\n");
            ok = false;
        }
    }

    // Gate 5: Proposition 4 MP-2S Q=(P4 P4^T)^2 & Exact 12-FLOP Dyadic Halving S^2
    // + actual optimizer Step integration, slot coverage, and one-sided H4 documentation.
    if (!cybernetics::VerifyMp2sAndDyadicGates(true)) ok = false;
    if (!VerifyMp2sIntegrationAndSlots()) ok = false;

    // Gate 6: Training-path kernel smoke test (TF32/MP/TC engine vs FP32 exact engine),
    // exercising non-uniform sample weights and checking every loss/gradient is finite.
    {
        V4Spec sp = V4Spec::Build(4);
        auto P = sp.InitParams(2024u);
        CudaV4Engine eng_fp(sp, 8, 16, false);
        CudaV4Engine eng_mp(sp, 8, 16, true);
        eng_fp.UploadParams(P);
        eng_mp.UploadParams(P);
        const int B = 8;
        std::vector<uint8_t> bd(B * 64);
        std::vector<float> tpi(B * 65, 0.0f), lm(B * 65, 0.0f), tv(B), tm(B);
        std::vector<float> pw(B), mw(B), vw(B);
        for (int b = 0; b < B; ++b) {
            const Othello8State& s = boards[size_t(b) % boards.size()];
            PackBoardSym(s.my, s.opp, 0, &bd[b * 64]);
            const uint64_t leg = s.LegalMask();
            const int cnt = __builtin_popcountll(leg);
            if (cnt == 0) { lm[b*65+64] = 1.0f; tpi[b*65+64] = 1.0f; }
            else for (int sq = 0; sq < 64; ++sq) if (leg & (1ULL << sq)) {
                lm[b*65+sq] = 1.0f; tpi[b*65+sq] = 1.0f / float(cnt);
            }
            tv[b] = -0.3f + 0.08f * b;
            tm[b] = 0.25f - 0.07f * b;
            pw[b] = 0.7f + 0.05f * b;
            mw[b] = 0.9f + 0.03f * b;
            vw[b] = 1.0f - 0.02f * b;
        }
        const float lam_leg = 0.10f, lam_val = 1.5f, lam_mar = 1.5f;
        bool finite_ok = true;
        auto l_fp = eng_fp.ForwardBackward(bd.data(), tpi.data(), lm.data(), tv.data(), tm.data(), B,
                                           sp.K1, sp.K2, lam_leg, lam_val, lam_mar,
                                           pw.data(), mw.data(), vw.data());
        auto g_fp = eng_fp.DownloadGrads();
        std::array<float, 5> l_mp{};
        for (int rep = 0; rep < 3; ++rep) {
            l_mp = eng_mp.ForwardBackward(bd.data(), tpi.data(), lm.data(), tv.data(), tm.data(), B,
                                          sp.K1, sp.K2, lam_leg, lam_val, lam_mar,
                                          pw.data(), mw.data(), vw.data());
            if (!AllFiniteF(l_mp.data(), l_mp.size())) finite_ok = false;
        }
        auto g_mp = eng_mp.DownloadGrads();
        finite_ok = finite_ok && AllFiniteF(l_fp.data(), l_fp.size()) &&
                    AllFiniteFVec(g_fp) && AllFiniteFVec(g_mp);
        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (size_t i = 0; i < g_fp.size() && i < g_mp.size(); ++i) {
            dot += double(g_fp[i]) * double(g_mp[i]);
            n1  += double(g_fp[i]) * double(g_fp[i]);
            n2  += double(g_mp[i]) * double(g_mp[i]);
        }
        const double cos = (n1 > 1e-30 && n2 > 1e-30)
                               ? dot / std::sqrt(n1 * n2)
                               : std::numeric_limits<double>::quiet_NaN();
        const double loss_diff = std::fabs(double(l_fp[0]) - double(l_mp[0]));
        const bool same_shape = g_fp.size() == g_mp.size() && g_fp.size() == size_t(sp.total_params);
        const bool g6_ok = finite_ok && same_shape && std::isfinite(cos) && std::isfinite(loss_diff) &&
                           cos > 0.90 && loss_diff < 0.05;
        std::printf("  [GATE 6 TRAIN-KERNELS] spec=%s MP/TC(use_tc_react=%d) finite=%d shape=%d "
                    "cos=%.6f dLoss=%.2e %s\n",
                    sp.name.c_str(), int(eng_mp.use_tc_react), int(finite_ok), int(same_shape),
                    cos, loss_diff, g6_ok ? "PASS" : "FAIL");
        if (!g6_ok) ok = false;
    }

    std::printf(ok ? "[ALL L2_Mars GATES PASSED!]\n" : "[L2_Mars GATES FAILED!]\n");
    return ok;
}

}  // namespace marsv4_trainer



// =============================================================================
// Mars v4 Accelerated Trainer Entry Point (called via `./marsv4 train ...`)
//   - TF32 Tensor Cores (`CUBLAS_TF32_TENSOR_OP_MATH`) enabled by default
//   - `--opt mp2s` (default): MP-2S(p=1/4, rms_graft) + WSD 1-sqrt(q) cooling
//   - `--opt adamw`: exact original Mars v4 AdamW + cosine reproduction
// =============================================================================
static int TrainMainImpl(int argc, char** argv) {
    using namespace marsv4_trainer;

    std::string mode           = "distill";
    int         spec_id        = 4;  // Mars v4 H4 Synthesis (32,666 params; derived 63.80 KiB Q1.15 / 31.90 KiB INT8)
    std::string data_path      = "data/eg_master_v4_clean_v4.egd4";
    std::string extra_val_path = "data/val_l22_clean.egd4";
    std::string extra_val2_path= "";
    std::string val_path       = "data/othello8_val_probe_400.bin";
    std::string out_path       = "weights/retrained.mars";
    std::string ckpt_path      = "";
    std::string opt_name       = "mp2s";
    std::string sched_name     = "";
    float       wsd_quench     = 0.80f;
    float       wsd_warmup     = 0.05f;
    float       mat_lr_mult    = 1.50f;
    float       rms_mult       = 0.25f;
    int         mp2s_refresh   = 10;
    int         epochs         = 150;
    int         batch_size     = 1024;
    int         k1_ov = -1, k2_ov = -1, swa_tail_ov = -1;
    bool        use_solver_wt  = false;
    float       lr_max         = 3.0e-3f;
    float       lr_min         = 1.5e-5f;
    float       wd             = 1.0e-2f;
    float       temp_start     = 1.30f;
    float       temp_end       = 0.90f;
    float       vscale         = 8.50f;
    float       close_boost    = 1.50f;
    float       precliff_wt    = 1.15f;
    uint32_t    seed           = 42u;
    bool        extra_val_explicit = false, extra_val2_explicit = false, probe_explicit = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&]() -> const char* {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for option " + a);
            return argv[++i];
        };
        if (a == "--help" || a == "-h") {
            std::printf(
                "Mars v4 Accelerated Trainer (TF32 Tensor Cores + MP-2S/WSD + AdamW)\n"
                "Usage:\n"
                "  ./marsv4 train [options]\n"
                "Options:\n"
                "  --data <path.egd4>         Training dataset (default: data/eg_master_v4_clean_v4.egd4)\n"
                "  --extra-val <path.egd4>    Extra held-out validation set (default: data/val_l22_clean.egd4)\n"
                "  --extra-val2 <path.egd4>   Optional second validation set (evaluated in reports)\n"
                "  --probe <path.bin>         400-board OOD probe (default: data/othello8_val_probe_400.bin)\n"
                "  --opt mp2s|adamw           Optimizer: mp2s (fast, default) or adamw (baseline)\n"
                "  --sched wsd|cos            LR schedule (default: wsd for mp2s, cos for adamw)\n"
                "  --out <path.mars>          Output checkpoint path (default: weights/retrained.mars)\n"
                "  --ckpt <path.mars>         Optional warm-start checkpoint\n"
                "  --epochs <N>               Training epochs (default: 150)\n"
                "  --batch <B>                Mini-batch size (default: 1024)\n"
                "  --lr <f> --lr-min <f>      Max/min learning rate (default: 0.003 / 1.5e-5)\n"
                "  --wd <f>                   Weight decay (default: 0.01)\n"
                "  --spec <1..4>              Mars v4 blueprint spec (default: 4 = H4 Synthesis)\n"
                "  --seed <N>                 RNG seed (default: 42)\n"
                "  --verify                   Run all verification gates (L0, D4, 128-loop, FP64 gradcheck,\n"
                "                             Q1.15/INT8 probe parity, MP-2S integration, training kernels)\n");
            return 0;
        }
        else if (a == "--verify") mode = "verify";
        else if (a == "--distill") mode = "distill";
        else if (a == "--solver-wt") use_solver_wt = true;
        else if (a == "--data") { data_path = need_val(); if (data_path.empty()) throw std::runtime_error("--data requires a non-empty path"); }
        else if (a == "--extra-val") { extra_val_path = need_val(); extra_val_explicit = true; if (extra_val_explicit && extra_val_path.empty()) throw std::runtime_error("--extra-val requires a non-empty path"); }
        else if (a == "--extra-val2") { extra_val2_path = need_val(); extra_val2_explicit = true; if (extra_val2_path.empty()) throw std::runtime_error("--extra-val2 requires a non-empty path"); }
        else if (a == "--probe" || a == "--val") { val_path = need_val(); probe_explicit = true; if (val_path.empty()) throw std::runtime_error("--probe requires a non-empty path"); }
        else if (a == "--out" || a == "--save") out_path = need_val();
        else if (a == "--ckpt") ckpt_path = need_val();
        else if (a == "--opt") opt_name = need_val();
        else if (a == "--sched") sched_name = need_val();
        else if (a == "--quench-start") wsd_quench = ParseFloatStrict(need_val(), "--quench-start", 0.0, 1.0, false, true);
        else if (a == "--warmup-frac") wsd_warmup = ParseFloatStrict(need_val(), "--warmup-frac", 0.0, 1.0, true, false);
        else if (a == "--mat-lr-mult") mat_lr_mult = ParseFloatStrict(need_val(), "--mat-lr-mult", 0.0, 1000.0, false, true);
        else if (a == "--rms-mult") rms_mult = ParseFloatStrict(need_val(), "--rms-mult", 0.0, 1000.0, false, true);
        else if (a == "--mp2s-refresh") mp2s_refresh = int(ParseIntStrict(need_val(), "--mp2s-refresh", 1, 1000000000));
        else if (a == "--spec") spec_id = int(ParseIntStrict(need_val(), "--spec", 1, 4));
        else if (a == "--k1") k1_ov = int(ParseIntStrict(need_val(), "--k1", 1, kMaxK));
        else if (a == "--k2") k2_ov = int(ParseIntStrict(need_val(), "--k2", 1, kMaxK));
        else if (a == "--epochs") epochs = int(ParseIntStrict(need_val(), "--epochs", 1, 1000000));
        else if (a == "--batch" || a == "--bs") batch_size = int(ParseIntStrict(need_val(), a.c_str(), 1, 65536));
        else if (a == "--lr") lr_max = ParseFloatStrict(need_val(), "--lr", 0.0, 100.0, false, true);
        else if (a == "--lr-min") lr_min = ParseFloatStrict(need_val(), "--lr-min", 0.0, 100.0, false, true);
        else if (a == "--wd") wd = ParseFloatStrict(need_val(), "--wd", 0.0, 100.0, true, true);
        else if (a == "--temp") temp_start = ParseFloatStrict(need_val(), "--temp", 0.0, 1000.0, false, true);
        else if (a == "--temp-end") temp_end = ParseFloatStrict(need_val(), "--temp-end", 0.0, 1000.0, false, true);
        else if (a == "--vscale") vscale = ParseFloatStrict(need_val(), "--vscale", 0.0, 1000.0, false, true);
        else if (a == "--close-boost") close_boost = ParseFloatStrict(need_val(), "--close-boost", 0.0, 1000.0, false, true);
        else if (a == "--precliff-wt") precliff_wt = ParseFloatStrict(need_val(), "--precliff-wt", 0.0, 1000.0, false, true);
        else if (a == "--swa-tail") swa_tail_ov = int(ParseIntStrict(need_val(), "--swa-tail", 1, 1000000));
        else if (a == "--seed") seed = ParseU32Strict(need_val(), "--seed");
        else throw std::runtime_error("Unknown option: " + a);
    }

    if (opt_name != "mp2s" && opt_name != "adamw")
        throw std::runtime_error("Invalid --opt '" + opt_name + "' (expected mp2s or adamw)");
    if (sched_name.empty()) sched_name = (opt_name == "mp2s") ? "wsd" : "cos";
    if (sched_name != "wsd" && sched_name != "cos")
        throw std::runtime_error("Invalid --sched '" + sched_name + "' (expected wsd or cos)");
    if (!IsTrainingSpecId(spec_id))
        throw std::runtime_error("Invalid --spec " + std::to_string(spec_id) + " (training allows 1..4)");
    if (lr_min > lr_max)
        throw std::runtime_error("--lr-min must not exceed --lr");
    if (wsd_warmup > 0.0f && wsd_warmup >= wsd_quench)
        throw std::runtime_error("--warmup-frac must be smaller than --quench-start");
    if (k1_ov > 0 && k2_ov > 0 && k1_ov + k2_ov > kMaxK)
        throw std::runtime_error("--k1 + --k2 must be <= " + std::to_string(kMaxK));
    (void)extra_val2_explicit;

    InitV4GeoTables();
    if (mode == "verify") return VerifyV4Gates(val_path, ckpt_path) ? 0 : 1;

    const bool use_mp2s = (opt_name == "mp2s");
    const bool use_wsd = (sched_name == "wsd");

    // Derive clean stem for companion _best.mars while saving final SWA directly to out_path
    std::string out_final = out_path;
    std::string out_stem  = out_path;
    if (out_stem.size() > 5 && out_stem.substr(out_stem.size() - 5) == ".mars") {
        out_stem = out_stem.substr(0, out_stem.size() - 5);
    } else if (!out_final.empty()) {
        out_final += ".mars";
    }

    auto all_data = LoadDistillV4(data_path);
    const int N_all = int(all_data.size());
    if (N_all <= 500)
        throw std::runtime_error("Dataset too small: N_all=" + std::to_string(N_all) +
                                 " (need > 500 records so N_tr > 500 is nonempty after the val split)");
    const int N_val = std::min(4000, std::max(500, N_all / 20));
    const int N_tr  = N_all - N_val;
    if (N_val <= 0 || N_tr <= 0)
        throw std::runtime_error("Invalid dataset split: N_all=" + std::to_string(N_all) +
                                 " N_val=" + std::to_string(N_val) + " N_tr=" + std::to_string(N_tr));
    if (N_tr < batch_size)
        throw std::runtime_error("Training split too small: N_tr=" + std::to_string(N_tr) +
                                 " < batch_size=" + std::to_string(batch_size));
    const int steps_ep = N_tr / batch_size;
    const int dropped_remainder = N_tr - steps_ep * batch_size;
    std::vector<DistillSampleV4> val_data(all_data.begin() + N_tr, all_data.end());
    all_data.resize(size_t(N_tr));

    std::vector<DistillSampleV4> extra_val_data, extra_val2_data;
    if (!extra_val_path.empty()) {
        std::string missing;
        if (!CsvPathsExist(extra_val_path, &missing)) {
            if (extra_val_explicit)
                throw std::runtime_error("--extra-val file not found: " + missing + " (in '" + extra_val_path + "')");
            std::printf("[WARN] default extra-val path not found: %s (skipping)\n", missing.c_str());
        } else {
            extra_val_data = LoadDistillV4(extra_val_path);
        }
    }
    if (!extra_val2_path.empty()) {
        std::string missing;
        if (!CsvPathsExist(extra_val2_path, &missing)) {
            throw std::runtime_error("--extra-val2 file not found: " + missing + " (in '" + extra_val2_path + "')");
        }
        extra_val2_data = LoadDistillV4(extra_val2_path);
    }
    const int N_xval  = int(extra_val_data.size());
    const int N_xval2 = int(extra_val2_data.size());

    PrintLabelCoverage("train", all_data);
    PrintLabelCoverage("val", val_data);
    if (N_xval > 0) PrintLabelCoverage("xval", extra_val_data);
    if (N_xval2 > 0) PrintLabelCoverage("xval2", extra_val2_data);

    V4Spec sp = V4Spec::Build(spec_id);
    std::vector<float> P;
    if (ckpt_path.empty()) {
        P = sp.InitParams(seed);
    } else {
        sp = LoadV4Ckpt(ckpt_path, P, false);
    }
    if (k1_ov > 0) sp.K1 = k1_ov;
    if (k2_ov > 0) sp.K2 = k2_ov;
    ValidateV4SpecForUse(sp, "training configuration");
    CheckFiniteVec(P, "Initial parameters");

    CudaV4Engine eng(sp, std::max(batch_size, 1024), kMaxK, true);
    eng.UploadParams(P);

    cybernetics::Mp2sHybridOptimizer mp2s_opt;
    std::vector<float> h_P_cur = P;
    if (use_mp2s) {
        auto dec_mask = sp.DecayMask();
        auto mat_list = BuildV4Mp2sMatrices(sp);
        mp2s_opt.Init(sp.total_params, dec_mask, mat_list, 160);
        mp2s_opt.mat_lr_mult   = double(mat_lr_mult);
        mp2s_opt.rms_mult      = double(rms_mult);
        mp2s_opt.refresh_every = mp2s_refresh;  // validated >= 1
        int m_params = 0, one_sided = 0;
        for (auto flag : mp2s_opt.is_matrix_param) m_params += int(flag);
        for (const auto& sl : mp2s_opt.mat_slots) if (!sl.use_L || !sl.use_R) ++one_sided;
        std::printf("  [OPT MP-2S(p=1/4, rms_graft)] %zu matrix slots (%d/%d params = %.1f%%) | rms_mult=%.2f mat_lr=%.2fx refresh=%d | sched=%s(quench=%.2f)\n",
                    mp2s_opt.mat_slots.size(), m_params, sp.total_params, 100.0 * m_params / sp.total_params,
                    rms_mult, mat_lr_mult, mp2s_refresh, sched_name.c_str(), wsd_quench);
        if (one_sided > 0) {
            std::printf("  [OPT MP-2S] NOTE: %d matrix slot(s) exceed max_precond_dim=160 and use documented one-sided preconditioning (use_R/use_L=false)\n",
                        one_sided);
        }
    } else {
        std::printf("  [OPT AdamW] lr=%.4f->%.1e wd=%.3f | sched=%s | TF32=ON\n",
                    lr_max, lr_min, wd, sched_name.c_str());
    }
    cybernetics::WsdSchedule wsd{lr_max, lr_min, wsd_warmup, wsd_quench};

    std::printf("=====================================================================================================\n");
    std::printf("MARS v4 TRAINING: %s | %d params (%.2f KB Q1.15 / %.2f KB INT8) | K=%d+%d+Km%d\n",
                sp.name.c_str(), sp.total_params, sp.total_params * 2.0 / 1024.0, sp.total_params / 1024.0,
                sp.K1, sp.K2, sp.Km);
    std::printf("  Dataset: %d train + %d val%s%s | ep=%d B=%d lr=%.4f->%.1e wd=%.3f T=%.2f->%.2f vscale=%.2f\n",
                N_tr, N_val,
                N_xval > 0 ? (" + " + std::to_string(N_xval) + " extra_val").c_str() : "",
                N_xval2 > 0 ? (" + " + std::to_string(N_xval2) + " extra_val2").c_str() : "",
                epochs, batch_size, lr_max, lr_min, wd, temp_start, temp_end, vscale);
    std::printf("  Split: N_all=%d -> N_tr=%d N_val=%d | batches/epoch=%d x %d = %d used, %d remainder unused per epoch | seed=%u\n",
                N_all, N_tr, N_val, steps_ep, batch_size, steps_ep * batch_size, dropped_remainder, seed);
    std::printf("  Data: %s%s%s\n", data_path.c_str(),
                N_xval > 0 ? (" | xval=" + extra_val_path).c_str() : "",
                N_xval2 > 0 ? (" | xval2=" + extra_val2_path).c_str() : "");
    std::printf("=====================================================================================================\n");
    std::fflush(stdout);

    DetRng perm_rng(uint64_t(seed) ^ 0xD157111ULL);
    std::vector<int> perm(static_cast<size_t>(N_tr));
    std::iota(perm.begin(), perm.end(), 0);

    const int64_t tot_steps64 = int64_t(epochs) * int64_t(steps_ep);
    if (tot_steps64 > int64_t(std::numeric_limits<int>::max()))
        throw std::runtime_error("epochs * steps_per_epoch overflows int32: " +
                                 std::to_string(tot_steps64));
    const int tot_steps = int(tot_steps64);
    const int warm_st   = std::min(std::max(1, tot_steps / 20), 15 * steps_ep);
    const float warm_frac = float(warm_st) / float(std::max(1, tot_steps));
    const int swa_tail  = (swa_tail_ov > 0) ? swa_tail_ov : std::min(15, std::max(1, epochs / 10));
    const bool use_wt   = use_solver_wt || (std::fabs(close_boost - 1.0f) > 1e-4f) || (std::fabs(precliff_wt - 1.0f) > 1e-4f);

    std::vector<uint8_t> bds(static_cast<size_t>(batch_size) * 64);
    std::vector<float> tpi(static_cast<size_t>(batch_size) * 65), lm(static_cast<size_t>(batch_size) * 65);
    std::vector<float> pmask(static_cast<size_t>(batch_size) * 65);
    std::vector<float> tv(static_cast<size_t>(batch_size)), tm(static_cast<size_t>(batch_size));
    std::vector<float> pw(static_cast<size_t>(batch_size), 1.0f), vw(static_cast<size_t>(batch_size), 1.0f), mw(static_cast<size_t>(batch_size), 1.0f);
    std::vector<std::vector<float>> swa;

    const int N_tr_eval = std::min(N_val, N_tr);
    if (N_tr_eval <= 0)
        throw std::runtime_error("Validation slice would be empty: N_tr=" + std::to_string(N_tr));
    std::vector<uint8_t> vbds(static_cast<size_t>(N_val) * 64), tbds(static_cast<size_t>(N_tr_eval) * 64);
    std::vector<uint8_t> xvbds(static_cast<size_t>(N_xval) * 64), x2vbds(static_cast<size_t>(N_xval2) * 64);
    for (int i = 0; i < N_val; ++i) PackBoardSym(val_data[i].my, val_data[i].opp, 0, &vbds[size_t(i) * 64]);
    for (int i = 0; i < N_tr_eval; ++i) {
        const size_t idx = size_t(i) * size_t(N_tr) / size_t(N_tr_eval);
        PackBoardSym(all_data[idx].my, all_data[idx].opp, 0, &tbds[size_t(i) * 64]);
    }
    for (int i = 0; i < N_xval; ++i) PackBoardSym(extra_val_data[i].my, extra_val_data[i].opp, 0, &xvbds[size_t(i) * 64]);
    for (int i = 0; i < N_xval2; ++i) PackBoardSym(extra_val2_data[i].my, extra_val2_data[i].opp, 0, &x2vbds[size_t(i) * 64]);

    struct VR { double top1, w2, drop, vals, mae, score; };
    auto eval_slice = [&](const uint8_t* packed_bds, int count, const std::vector<DistillSampleV4>& vec,
                          bool strided) -> VR {
        if (count <= 0) return VR{0.0, 0.0, 0.0, 0.0, 0.0, -1e30};
        if (!packed_bds || vec.empty())
            throw std::runtime_error("eval_slice called with invalid datasets");
        std::vector<float> vlgs(static_cast<size_t>(count) * 65), vvs(static_cast<size_t>(count)), vms(static_cast<size_t>(count));
        eng.EvalBatch(packed_bds, count, sp.K1, sp.K2, vlgs.data(), vvs.data(), vms.data());
        if (!AllFiniteFVec(vlgs) || !AllFiniteFVec(vvs) || !AllFiniteFVec(vms))
            throw std::runtime_error("Non-finite model output during evaluation");
        int t1 = 0, w2 = 0, vs_ok = 0, vn = 0, scored = 0;
        double dmae = 0.0, ddrop = 0.0;
        for (int i = 0; i < count; ++i) {
            const size_t idx = strided ? (size_t(i) * vec.size() / size_t(count)) : size_t(i);
            if (idx >= vec.size()) throw std::runtime_error("eval_slice index out of bounds");
            const auto& sm = vec[idx];
            const uint64_t leg = LegalMovesBitboard(sm.my, sm.opp);
            if (!leg) throw std::runtime_error("Terminal distill record unsupported in eval_slice");
            const float* lg = &vlgs[size_t(i) * 65];
            ++scored;
            int bsq = -1; float bv = 0.0f;
            for (int sq = 0; sq < 64; ++sq)
                if ((leg & (1ULL << sq)) && (bsq < 0 || lg[sq] > bv)) { bv = lg[sq]; bsq = sq; }
            if (bsq >= 0) {
                const int chosen = int(sm.move_score[size_t(bsq)]);
                if (chosen > -120) {
                    const int gap = std::max(0, int(sm.best_score) - chosen);
                    if (gap == 0) ++t1;
                    if (gap <= 2) ++w2;
                    ddrop += double(gap);
                } else {
                    // Unlabeled legal choice: conservative (never a hit, worst-case drop), never silently 0.
                    ddrop += double(std::max(0, int(sm.best_score) + 64));
                }
            }
            dmae += std::fabs(double(vms[size_t(i)]) * 64.0 - double(sm.best_score));
            if (std::abs(int(sm.best_score)) >= 2) {
                ++vn;
                if ((vvs[size_t(i)] > 0) == (sm.best_score > 0)) ++vs_ok;
            }
        }
        const double denom = double(std::max(1, scored));
        const double tp = 100.0 * double(t1) / denom;
        const double w2p = 100.0 * double(w2) / denom;
        const double dp = ddrop / denom;
        const double vsp = 100.0 * double(vs_ok) / double(std::max(1, vn));
        const double maep = dmae / double(std::max(1, count));
        return VR{tp, w2p, dp, vsp, maep, tp + 2.0 * vsp - 10.0 * dp - 3.0 * maep};
    };

    const auto t0 = std::chrono::steady_clock::now();
    int gstep = 0;
    double best_score = -1e30;

    for (int ep = 1; ep <= epochs; ++ep) {
        DeterministicShuffle(perm, perm_rng);
        const float prog_ep = (epochs > 1) ? float(ep - 1) / float(epochs - 1) : 1.0f;
        const float cur_temp = temp_end + 0.5f * (temp_start - temp_end) * (1.0f + std::cos(3.14159265f * prog_ep));
        const auto et0 = std::chrono::steady_clock::now();
        float last_lr = lr_max;
        float ep_last_loss = 0.0f;

        for (int s = 0; s < steps_ep; ++s) {
            ++gstep;
            const float prog = (float(ep - 1) + float(s + 1) / float(steps_ep)) / float(std::max(1, epochs));
            const float lr = use_wsd
                ? wsd.Eval(prog)
                : ((prog <= warm_frac && warm_frac > 0.0f)
                    ? (lr_max * prog / warm_frac)
                    : (lr_min + 0.5f * (lr_max - lr_min) * (1.0f + std::cos(3.14159265f * std::clamp((prog - warm_frac) / std::max(1e-6f, 1.0f - warm_frac), 0.0f, 1.0f)))));
            last_lr = lr;
            const uint32_t step_seed = seed ^ uint32_t(gstep * 2654435761u);

            #pragma omp parallel for num_threads(8) schedule(static)
            for (int b = 0; b < batch_size; ++b) {
                const auto& sm = all_data[size_t(perm[size_t(s * batch_size + b)])];
                uint32_t h = step_seed ^ uint32_t(b * 2246822519u);
                h ^= h >> 15; h *= 0x85ebca6bu; h ^= h >> 13;
                const int sym = int(h & 7u);
                PackBoardSym(sm.my, sm.opp, sym, &bds[size_t(b) * 64]);
                float* tpib = &tpi[size_t(b) * 65];
                float* lmb  = &lm[size_t(b) * 65];
                float* pmb  = &pmask[size_t(b) * 65];
                std::memset(tpib, 0, 65 * 4);
                std::memset(lmb,  0, 65 * 4);
                // Default: all 65 logits (illegal squares + pass) stay in the KL softmax with target 0.
                for (int j = 0; j < 65; ++j) pmb[j] = 1.0f;
                const uint64_t leg = LegalMovesBitboard(sm.my, sm.opp);
                if (leg == 0) {
                    // Terminal records are rejected by LoadDistillV4; keep a defensive pass target only.
                    lmb[64] = 1.0f; tpib[64] = 1.0f;
                } else {
                    float mx = -128.0f;
                    uint64_t m = leg;
                    while (m) {
                        const int sq = __builtin_ctzll(m); m &= m - 1;
                        const int ms = int(sm.move_score[size_t(sq)]);
                        if (ms > -120) mx = std::max(mx, float(ms));
                    }
                    float psum = 0.0f;
                    m = leg;
                    while (m) {
                        const int sq = __builtin_ctzll(m); m &= m - 1;
                        const int msq = D4MapSq(sym, sq);
                        // Legality BCE target is every legal square; only unlabeled legal moves leave the policy softmax.
                        lmb[msq] = 1.0f;
                        const int ms = int(sm.move_score[size_t(sq)]);
                        if (ms <= -120) { pmb[msq] = 0.0f; continue; }
                        const float e = std::exp((float(ms) - mx) / cur_temp);
                        tpib[msq] = e; psum += e;
                    }
                    if (psum > 0.0f) {
                        const float inv = 1.0f / psum;
                        m = leg;
                        while (m) {
                            const int sq = __builtin_ctzll(m); m &= m - 1;
                            if (int(sm.move_score[size_t(sq)]) <= -120) continue;
                            tpib[D4MapSq(sym, sq)] *= inv;
                        }
                    } else {
                        // Validated nonterminal records always have a labeled legal move.
                        lmb[64] = 1.0f; tpib[64] = 1.0f;
                    }
                }
                tv[size_t(b)] = std::tanh(float(sm.best_score) / vscale);
                tm[size_t(b)] = std::clamp(float(sm.best_score) / 64.0f, -1.0f, 1.0f);
                if (use_wt) {
                    const int emp = __builtin_popcountll(~(sm.my | sm.opp));
                    const float sw = use_solver_wt ? ((emp >= 24) ? 1.0f : ((emp >= 17) ? 0.70f : 0.35f)) : 1.0f;
                    const float pcw = (emp >= 17 && emp <= 30) ? precliff_wt : 1.0f;
                    const float sc = float(sm.best_score) * 0.1f;
                    const float cw = 1.0f + (close_boost - 1.0f) * std::exp(-0.5f * sc * sc);
                    pw[size_t(b)] = sw * pcw;
                    vw[size_t(b)] = sw * cw * pcw;
                    mw[size_t(b)] = sw * cw * pcw;
                }
            }

            auto fb_loss = eng.ForwardBackward(bds.data(), tpi.data(), lm.data(), tv.data(), tm.data(),
                                               batch_size, sp.K1, sp.K2, 0.10f, 1.5f, 1.5f,
                                               use_wt ? pw.data() : nullptr,
                                               use_wt ? mw.data() : nullptr,
                                               use_wt ? vw.data() : nullptr,
                                               pmask.data());
            for (int li = 0; li < 5; ++li) {
                if (!std::isfinite(fb_loss[li]))
                    throw std::runtime_error("Non-finite training loss component " + std::to_string(li) +
                                             " at epoch " + std::to_string(ep) + " step " + std::to_string(s));
            }
            ep_last_loss = fb_loss[0];
            if (use_mp2s) {
                auto h_G = eng.DownloadGrads();
                CheckFiniteVec(h_G, "MP-2S gradient");
                CheckFiniteVec(h_P_cur, "MP-2S parameters before Step");
                try {
                    mp2s_opt.Step(h_P_cur.data(), h_G.data(), lr, wd, 1.0f);
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string("MP-2S Step failed at epoch ") +
                                             std::to_string(ep) + ": " + e.what());
                }
                CheckFiniteVec(h_P_cur, "MP-2S parameters after Step");
                eng.UploadParams(h_P_cur, false);
            } else {
                auto h_G = eng.DownloadGrads();
                CheckFiniteVec(h_G, "AdamW gradient");
                eng.AdamWStep(lr, wd, 1.0f);
                auto h_P = eng.DownloadParams();
                CheckFiniteVec(h_P, "AdamW parameters after Step");
            }
        }
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - et0).count();
        if (ep > epochs - swa_tail) {
            auto snap = eng.DownloadParams();
            CheckFiniteVec(snap, "SWA snapshot");
            swa.push_back(std::move(snap));
        }
        const int eval_every = (epochs <= 10) ? 1 : ((epochs > 120) ? 10 : 5);
        if (ep == 1 || ep == 5 || ep % eval_every == 0 || ep == epochs) {
            auto vr = eval_slice(vbds.data(), N_val, val_data, false);
            auto tr = eval_slice(tbds.data(), N_tr_eval, all_data, true);
            if (!std::isfinite(vr.score) || !std::isfinite(tr.score))
                throw std::runtime_error("Non-finite evaluation score at epoch " + std::to_string(ep));
            bool is_best = false;
            if (vr.score > best_score) {
                best_score = vr.score;
                is_best = true;
                if (!out_stem.empty()) {
                    auto Pbest = eng.DownloadParams();
                    CheckFiniteVec(Pbest, "Best checkpoint parameters");
                    SaveV4CkptAtomic(out_stem + "_best.mars", sp, Pbest);
                }
            }
            std::printf("  [ep %3d/%3d | %4.1fs | lr=%.1e T=%.2f L=%.4f] Tr(T1=%4.1f%% MAE=%.2fd) | Val(%d): Top1=%5.1f%% <=2d=%5.1f%% Drop=%.2fd ValS=%5.1f%% MAE=%.2fd (Gap=%.2fd)%s\n",
                        ep, epochs, dt, last_lr, cur_temp, ep_last_loss, tr.top1, tr.mae,
                        N_val, vr.top1, vr.w2, vr.drop, vr.vals, vr.mae, vr.mae - tr.mae, is_best ? " *BEST*" : "");
            const bool eval_x = (ep % 20 == 0 || ep == epochs);
            if (eval_x && N_xval > 0) {
                auto xv = eval_slice(xvbds.data(), N_xval, extra_val_data, false);
                std::printf("    [ExtraVal(%d) ep %3d] Top1=%5.1f%% <=2d=%5.1f%% Drop=%.2fd ValS=%5.1f%% MAE=%.2fd\n",
                            N_xval, ep, xv.top1, xv.w2, xv.drop, xv.vals, xv.mae);
            }
            if (eval_x && N_xval2 > 0) {
                auto xv2 = eval_slice(x2vbds.data(), N_xval2, extra_val2_data, false);
                std::printf("    [ExtraVal2(%d) ep %3d] Top1=%5.1f%% <=2d=%5.1f%% Drop=%.2fd ValS=%5.1f%% MAE=%.2fd\n",
                            N_xval2, ep, xv2.top1, xv2.w2, xv2.drop, xv2.vals, xv2.mae);
            }
            std::fflush(stdout);
        }
    }

    const double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::vector<float> P_final = eng.DownloadParams();
    CheckFiniteVec(P_final, "Final parameters");
    if (!swa.empty()) {
        std::vector<float> P_swa(size_t(sp.total_params), 0.0f);
        for (const auto& c : swa) {
            if (c.size() != P_swa.size()) throw std::runtime_error("SWA snapshot size mismatch");
            CheckFiniteVec(c, "SWA snapshot");
            for (size_t i = 0; i < P_swa.size(); ++i) P_swa[i] += c[i] / float(swa.size());
        }
        CheckFiniteVec(P_swa, "SWA averaged parameters");
        P_final = std::move(P_swa);
        eng.UploadParams(P_final, false);
        auto vs = eval_slice(vbds.data(), N_val, val_data, false);
        std::printf("  [SWA-%02d     ] Val(%d): Top1=%5.1f%% <=2d=%5.1f%% Drop=%.2fd ValS=%5.1f%% MAE=%.2fd\n",
                    int(swa.size()), N_val, vs.top1, vs.w2, vs.drop, vs.vals, vs.mae);
        if (N_xval > 0) {
            auto xvs = eval_slice(xvbds.data(), N_xval, extra_val_data, false);
            std::printf("  [SWA-%02d XVAL] ExtraVal(%d): Top1=%5.1f%% <=2d=%5.1f%% Drop=%.2fd ValS=%5.1f%% MAE=%.2fd\n",
                        int(swa.size()), N_xval, xvs.top1, xvs.w2, xvs.drop, xvs.vals, xvs.mae);
        }
        if (N_xval2 > 0) {
            auto xvs2 = eval_slice(x2vbds.data(), N_xval2, extra_val2_data, false);
            std::printf("  [SWA-%02d XV2 ] ExtraVal2(%d): Top1=%5.1f%% <=2d=%5.1f%% Drop=%.2fd ValS=%5.1f%% MAE=%.2fd\n",
                        int(swa.size()), N_xval2, xvs2.top1, xvs2.w2, xvs2.drop, xvs2.vals, xvs2.mae);
        }
    }
    if (!out_final.empty()) {
        CheckFiniteVec(P_final, "Final parameters before save");
        SaveV4CkptAtomic(out_final, sp, P_final);
        std::printf("  [SAVED] %s (%d params = %.2f KB Q1.15 / %.2f KB INT8)\n",
                    out_final.c_str(), sp.total_params, sp.total_params * 2.0 / 1024.0, sp.total_params / 1024.0);
    }
    if (!val_path.empty()) {
        if (!FileExists(val_path)) {
            if (probe_explicit)
                throw std::runtime_error("--probe file not found: " + val_path);
            std::printf("[WARN] default probe file not found: %s (skipping final parity report)\n", val_path.c_str());
        } else {
            auto pv = LoadTier1(val_path);
            auto pr = RunQ15ParityV4(sp, P_final, pv);
            const bool finite = std::isfinite(pr.leg_fp32) && std::isfinite(pr.top1_fp32) &&
                                std::isfinite(pr.mae_fp32) && std::isfinite(pr.max_norm_err) &&
                                std::isfinite(pr.top1_q15) && std::isfinite(pr.mae_q15) &&
                                std::isfinite(pr.top1_int8) && std::isfinite(pr.mae_int8);
            if (!pr.valid || !finite)
                throw std::runtime_error("Final Q1.15/INT8 parity produced non-finite metrics");
        }
    }
    std::printf("[TRAIN DONE in %.1fs (%.2fs/epoch)]\n", wall_sec, wall_sec / double(std::max(1, epochs)));
    return 0;
}

int marsv4_train_main(int argc, char** argv) {
    try {
        return TrainMainImpl(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[TRAIN ERROR] %s\n", e.what());
        return 1;
    }
}
