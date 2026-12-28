#pragma once
// =============================================================================
// Mars v4 — Apple Silicon (ARM64 NEON) Parallel <immintrin.h> Compatibility Header
//
// Placed in mac/ so that compiling with `-Imac -Isrc` on Apple Silicon maps the
// x86-64 AVX2 / FMA / BMI2 intrinsics used by src/marsv4_cpu_ref.h and the
// ExactEndgameSolver directly onto native ARM64 NEON 128-bit vector pairs,
// without modifying any file in src/.
//
// Shim semantics that differ from x86-64 (kept exact for the counts/modes used
// by the local models):
//  - _mm256_round_ps: bits [1:0] select nearest-even/floor/ceil/trunc and bit 2
//    (_MM_FROUND_CUR_DIRECTION) uses the current FPCR rounding mode via FRINTI;
//    the exception-control bit (_MM_FROUND_NO_EXC) is accepted but FP status
//    flags are not modeled.
//  - _mm256_cvtps_epi32 always rounds to nearest-even (vcvtnq_s32_f32), while
//    x86 VCVTPS2DQ follows MXCSR.RC; exact for integral inputs such as those
//    produced by _mm256_round_ps.
//  - _mm256_srlv_epi64 / _mm256_sllv_epi64 use ARM64 USHL, which takes the
//    signed low byte of each count lane. Counts 0..63 match x86 exactly; counts
//    >=64 can produce zero or wrap modulo 256 instead of x86's guaranteed zero
//    for count >=64. Local callers only use shift counts <= 63.
// =============================================================================

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include_next <immintrin.h>
#elif defined(__aarch64__) || defined(__ARM_NEON)

#include <arm_neon.h>
#include <cstdint>
#include <cstring>

typedef float32x4_t __m128;
typedef int64x2_t   __m128i;

struct alignas(32) __m256 {
    float32x4_t lo;
    float32x4_t hi;
};

struct alignas(32) __m256i {
    int64x2_t lo;
    int64x2_t hi;
};

// Rounding mode constants (matching x86-64 smmintrin.h)
#ifndef _MM_FROUND_TO_NEAREST_INT
#define _MM_FROUND_TO_NEAREST_INT 0x00
#define _MM_FROUND_TO_NEG_INF     0x01
#define _MM_FROUND_TO_POS_INF     0x02
#define _MM_FROUND_TO_ZERO        0x03
#define _MM_FROUND_CUR_DIRECTION  0x04
#define _MM_FROUND_RAISE_EXC      0x00
#define _MM_FROUND_NO_EXC         0x08
#define _MM_FROUND_NINT           (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_RAISE_EXC)
#define _MM_FROUND_FLOOR          (_MM_FROUND_TO_NEG_INF     | _MM_FROUND_RAISE_EXC)
#define _MM_FROUND_CEIL           (_MM_FROUND_TO_POS_INF     | _MM_FROUND_RAISE_EXC)
#define _MM_FROUND_TRUNC          (_MM_FROUND_TO_ZERO        | _MM_FROUND_RAISE_EXC)
#endif

// -----------------------------------------------------------------------------
// 128-bit Float Intrinsics
// -----------------------------------------------------------------------------
static inline __m128 _mm_add_ps(__m128 a, __m128 b) { return vaddq_f32(a, b); }
static inline __m128 _mm_max_ps(__m128 a, __m128 b) { return vmaxq_f32(a, b); }

static inline __m128 _mm_add_ss(__m128 a, __m128 b) {
    return vsetq_lane_f32(vgetq_lane_f32(a, 0) + vgetq_lane_f32(b, 0), a, 0);
}

static inline float _mm_cvtss_f32(__m128 a) { return vgetq_lane_f32(a, 0); }

static inline __m128 _mm_movehl_ps(__m128 a, __m128 b) {
    return vcombine_f32(vget_high_f32(b), vget_high_f32(a));
}

static inline __m128 _mm_shuffle_ps(__m128 a, __m128 b, int imm) {
    alignas(16) float fa[4], fb[4], out[4];
    vst1q_f32(fa, a);
    vst1q_f32(fb, b);
    out[0] = fa[(imm >> 0) & 3];
    out[1] = fa[(imm >> 2) & 3];
    out[2] = fb[(imm >> 4) & 3];
    out[3] = fb[(imm >> 6) & 3];
    return vld1q_f32(out);
}

// -----------------------------------------------------------------------------
// 256-bit Float Intrinsics (2 x 128-bit NEON)
// -----------------------------------------------------------------------------
static inline __m256 _mm256_setzero_ps() {
    const float32x4_t z = vdupq_n_f32(0.0f);
    return {z, z};
}

static inline __m256 _mm256_set1_ps(float x) {
    const float32x4_t v = vdupq_n_f32(x);
    return {v, v};
}

static inline __m256 _mm256_broadcast_ss(const float* p) {
    const float32x4_t v = vdupq_n_f32(*p);
    return {v, v};
}

static inline __m256 _mm256_load_ps(const float* p)  { return {vld1q_f32(p), vld1q_f32(p + 4)}; }
static inline __m256 _mm256_loadu_ps(const float* p) { return {vld1q_f32(p), vld1q_f32(p + 4)}; }

static inline void _mm256_store_ps(float* p, __m256 v) {
    vst1q_f32(p, v.lo);
    vst1q_f32(p + 4, v.hi);
}

static inline __m256 _mm256_add_ps(__m256 a, __m256 b) { return {vaddq_f32(a.lo, b.lo), vaddq_f32(a.hi, b.hi)}; }
static inline __m256 _mm256_sub_ps(__m256 a, __m256 b) { return {vsubq_f32(a.lo, b.lo), vsubq_f32(a.hi, b.hi)}; }
static inline __m256 _mm256_mul_ps(__m256 a, __m256 b) { return {vmulq_f32(a.lo, b.lo), vmulq_f32(a.hi, b.hi)}; }
static inline __m256 _mm256_max_ps(__m256 a, __m256 b) { return {vmaxq_f32(a.lo, b.lo), vmaxq_f32(a.hi, b.hi)}; }
static inline __m256 _mm256_min_ps(__m256 a, __m256 b) { return {vminq_f32(a.lo, b.lo), vminq_f32(a.hi, b.hi)}; }

// a * b + c
static inline __m256 _mm256_fmadd_ps(__m256 a, __m256 b, __m256 c) {
    return {vfmaq_f32(c.lo, a.lo, b.lo), vfmaq_f32(c.hi, a.hi, b.hi)};
}

// a * b - c
static inline __m256 _mm256_fmsub_ps(__m256 a, __m256 b, __m256 c) {
    return {vfmaq_f32(vnegq_f32(c.lo), a.lo, b.lo), vfmaq_f32(vnegq_f32(c.hi), a.hi, b.hi)};
}

// -(a * b) + c
static inline __m256 _mm256_fnmadd_ps(__m256 a, __m256 b, __m256 c) {
    return {vfmsq_f32(c.lo, a.lo, b.lo), vfmsq_f32(c.hi, a.hi, b.hi)};
}

// Refined NEON reciprocal (~16-bit before caller's Newton-Raphson -> full FP32!)
static inline __m256 _mm256_rcp_ps(__m256 a) {
    float32x4_t r0 = vrecpeq_f32(a.lo);
    r0 = vmulq_f32(r0, vrecpsq_f32(a.lo, r0));
    float32x4_t r1 = vrecpeq_f32(a.hi);
    r1 = vmulq_f32(r1, vrecpsq_f32(a.hi, r1));
    return {r0, r1};
}

// Refined NEON rsqrt (~16-bit before caller's Newton-Raphson -> full FP32!)
static inline __m256 _mm256_rsqrt_ps(__m256 a) {
    float32x4_t r0 = vrsqrteq_f32(a.lo);
    r0 = vmulq_f32(r0, vrsqrtsq_f32(vmulq_f32(a.lo, r0), r0));
    float32x4_t r1 = vrsqrteq_f32(a.hi);
    r1 = vmulq_f32(r1, vrsqrtsq_f32(vmulq_f32(a.hi, r1), r1));
    return {r0, r1};
}

static inline __m256 _mm256_round_ps(__m256 a, int mode) {
    // x86 imm8 layout: bits [1:0] explicit rounding mode, bit 2
    // (_MM_FROUND_CUR_DIRECTION) selects the current FP control word rounding
    // mode, bit 3 (_MM_FROUND_NO_EXC) suppresses the inexact exception. Match
    // all three rounding modes plus current-direction with NEON FRINTI
    // (vrndiq_f32, rounds using FPCR without raising inexact). Exception status
    // flags are not modeled by the shim.
    if (mode & _MM_FROUND_CUR_DIRECTION) {
        return {vrndiq_f32(a.lo), vrndiq_f32(a.hi)};
    }
    switch (mode & 0x03) {
        case _MM_FROUND_TO_NEG_INF: return {vrndmq_f32(a.lo), vrndmq_f32(a.hi)};
        case _MM_FROUND_TO_POS_INF: return {vrndpq_f32(a.lo), vrndpq_f32(a.hi)};
        case _MM_FROUND_TO_ZERO:    return {vrndq_f32(a.lo),  vrndq_f32(a.hi)};
        default:                    return {vrndnq_f32(a.lo), vrndnq_f32(a.hi)};
    }
}

static inline __m128 _mm256_castps256_ps128(__m256 a) { return a.lo; }
static inline __m128 _mm256_extractf128_ps(__m256 a, int imm) { return (imm & 1) ? a.hi : a.lo; }

static inline __m256 _mm256_castsi256_ps(__m256i a) {
    return {vreinterpretq_f32_s64(a.lo), vreinterpretq_f32_s64(a.hi)};
}

// NOTE: Always rounds to nearest-even (vcvtnq_s32_f32); x86 VCVTPS2DQ uses
// MXCSR.RC instead. Exact for integral float inputs (e.g. after round_ps);
// non-integral inputs can differ under a non-nearest MXCSR rounding mode.
static inline __m256i _mm256_cvtps_epi32(__m256 a) {
    return {vreinterpretq_s64_s32(vcvtnq_s32_f32(a.lo)),
            vreinterpretq_s64_s32(vcvtnq_s32_f32(a.hi))};
}

// -----------------------------------------------------------------------------
// 128-bit & 256-bit Integer Intrinsics (32-bit & 64-bit)
// -----------------------------------------------------------------------------
static inline __m256i _mm256_setzero_si256() {
    const int64x2_t z = vdupq_n_s64(0);
    return {z, z};
}

static inline __m256i _mm256_set1_epi32(int32_t x) {
    const int64x2_t v = vreinterpretq_s64_s32(vdupq_n_s32(x));
    return {v, v};
}

static inline __m256i _mm256_add_epi32(__m256i a, __m256i b) {
    return {vreinterpretq_s64_s32(vaddq_s32(vreinterpretq_s32_s64(a.lo), vreinterpretq_s32_s64(b.lo))),
            vreinterpretq_s64_s32(vaddq_s32(vreinterpretq_s32_s64(a.hi), vreinterpretq_s32_s64(b.hi)))};
}

static inline __m256i _mm256_slli_epi32(__m256i a, int imm) {
    const int32x4_t sh = vdupq_n_s32(imm);
    return {vreinterpretq_s64_s32(vshlq_s32(vreinterpretq_s32_s64(a.lo), sh)),
            vreinterpretq_s64_s32(vshlq_s32(vreinterpretq_s32_s64(a.hi), sh))};
}

static inline __m256i _mm256_set1_epi64x(int64_t x) {
    const int64x2_t v = vdupq_n_s64(x);
    return {v, v};
}

static inline __m256i _mm256_set_epi64x(int64_t e3, int64_t e2, int64_t e1, int64_t e0) {
    const int64_t lo_arr[2] = {e0, e1};
    const int64_t hi_arr[2] = {e2, e3};
    return {vld1q_s64(lo_arr), vld1q_s64(hi_arr)};
}

static inline __m256i _mm256_load_si256(const __m256i* p) {
    const int64_t* q = reinterpret_cast<const int64_t*>(p);
    return {vld1q_s64(q), vld1q_s64(q + 2)};
}

static inline __m256i _mm256_and_si256(__m256i a, __m256i b) {
    return {vandq_s64(a.lo, b.lo), vandq_s64(a.hi, b.hi)};
}

// x86 _mm256_andnot_si256(a, b) == (~a) & b == NEON vbicq_s64(b, a)
static inline __m256i _mm256_andnot_si256(__m256i a, __m256i b) {
    return {vbicq_s64(b.lo, a.lo), vbicq_s64(b.hi, a.hi)};
}

static inline __m256i _mm256_or_si256(__m256i a, __m256i b) {
    return {vorrq_s64(a.lo, b.lo), vorrq_s64(a.hi, b.hi)};
}

static inline __m256i _mm256_sub_epi64(__m256i a, __m256i b) {
    return {vsubq_s64(a.lo, b.lo), vsubq_s64(a.hi, b.hi)};
}

static inline __m256i _mm256_cmpeq_epi64(__m256i a, __m256i b) {
    return {vreinterpretq_s64_u64(vceqq_s64(a.lo, b.lo)),
            vreinterpretq_s64_u64(vceqq_s64(a.hi, b.hi))};
}

// ARM64 USHL reads the signed low byte of each count lane:
//   - counts 0..63: identical to x86 VPSLLVQ / VPSRLVQ;
//   - counts 64..192: zero, like x86;
//   - counts >=193: USHL can reverse shift direction or wrap modulo 256
//     (e.g. srlv count 255 becomes a left shift by 1, count 256 becomes a
//     shift by 0 and returns the input) instead of x86's guaranteed zero for
//     any count >= 64.
// The solver only passes constant counts <= 63 (1, 2, 7, 8, 9, 14, 16, 18);
// callers needing exact x86 behavior for arbitrary counts must clamp/mask
// counts to 0..63 and select zero when the original count exceeds 63.
static inline __m256i _mm256_sllv_epi64(__m256i a, __m256i cnt) {
    return {vreinterpretq_s64_u64(vshlq_u64(vreinterpretq_u64_s64(a.lo), cnt.lo)),
            vreinterpretq_s64_u64(vshlq_u64(vreinterpretq_u64_s64(a.hi), cnt.hi))};
}

static inline __m256i _mm256_srlv_epi64(__m256i a, __m256i cnt) {
    return {vreinterpretq_s64_u64(vshlq_u64(vreinterpretq_u64_s64(a.lo), vnegq_s64(cnt.lo))),
            vreinterpretq_s64_u64(vshlq_u64(vreinterpretq_u64_s64(a.hi), vnegq_s64(cnt.hi)))};
}

static inline __m128i _mm256_castsi256_si128(__m256i a) { return a.lo; }
static inline __m128i _mm256_extracti128_si256(__m256i a, int imm) { return (imm & 1) ? a.hi : a.lo; }
static inline __m128i _mm_or_si128(__m128i a, __m128i b) { return vorrq_s64(a, b); }
static inline int64_t _mm_cvtsi128_si64(__m128i a) { return vgetq_lane_s64(a, 0); }
static inline int64_t _mm_extract_epi64(__m128i a, int imm) { return (imm & 1) ? vgetq_lane_s64(a, 1) : vgetq_lane_s64(a, 0); }

// Fast ARM64 fallback for BMI2 _pext_u64 (for 8-bit Othello lines, <= 8 iterations)
static inline uint64_t _pext_u64(uint64_t src, uint64_t mask) {
    uint64_t res = 0ULL;
    uint64_t bb  = 1ULL;
    while (mask) {
        const uint64_t lsb = mask & (~mask + 1ULL);
        if (src & lsb) res |= bb;
        mask ^= lsb;
        bb <<= 1;
    }
    return res;
}

#else
#error "mac/immintrin.h supports x86-64 (via include_next) and ARM64 NEON"
#endif
