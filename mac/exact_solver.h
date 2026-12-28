#pragma once
// =============================================================================
// Mars v4 — Portable Exact Bitboard Endgame Solver (ARM64 NEON via mac/immintrin.h)
// =============================================================================
#include "othello8.h"
#include <immintrin.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace marsv4_mac {

using namespace marsv4::othello8;

struct ExactEndgameSolver {
    // TTEntry/TTBucket keep the original 32 B / 64 B layout, but every payload
    // field is now an atomic so concurrent OpenMP readers/writers never touch
    // non-atomic memory. Writers serialize per slot through the even/odd
    // sequence counter; readers are wait-free and validate the sequence with
    // acquire/release fence semantics.
    struct alignas(32) TTEntry {
        std::atomic<uint64_t> seq{0};
        std::atomic<uint64_t> my{0};
        std::atomic<uint64_t> opp{0};
        std::atomic<int8_t> lo{-64};
        std::atomic<int8_t> hi{64};
        std::atomic<int8_t> best_sq{-1};
        std::atomic<uint8_t> emp{0};
    };
    struct alignas(64) TTBucket {
        TTEntry slot[2];
    };
    static_assert(sizeof(TTEntry) == 32, "TTEntry layout/size changed");
    static_assert(alignof(TTEntry) == 32, "TTEntry alignment changed");
    static_assert(sizeof(TTBucket) == 64, "TTBucket layout/size changed");
    static_assert(alignof(TTBucket) == 64, "TTBucket alignment changed");
    static_assert(std::atomic<uint64_t>::is_always_lock_free, "TT requires lock-free 64-bit atomics");
    static_assert(std::atomic<int8_t>::is_always_lock_free, "TT requires lock-free 8-bit atomics");
    static_assert(std::atomic<uint8_t>::is_always_lock_free, "TT requires lock-free 8-bit atomics");
    static constexpr size_t kTTBuckets = 1u << 22;
    static constexpr uint64_t kCorners = 0x8100000000000081ULL;
    static constexpr uint64_t kQuad[4] = {
        0x000000000F0F0F0FULL, 0x00000000F0F0F0F0ULL,
        0x0F0F0F0F00000000ULL, 0xF0F0F0F000000000ULL
    };
    struct alignas(64) RayTables {
        alignas(32) uint64_t pos_ray[64][4];
        alignas(32) uint64_t neg_ray[64][4];
        uint64_t adj8[64];
        uint64_t quad_of_sq[64];
        uint64_t line_m[64][4];
        uint8_t  lp[64][4];
        uint8_t  row_sh[64];
        uint8_t  f1_my[34][256];
        uint8_t  f1_op[34][256];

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
                        int k = pos + 1;
                        while (k < len && !((b >> k) & 1)) ++k;
                        if (k < len) fm += uint8_t(k - pos - 1);
                        k = pos - 1;
                        while (k >= 0 && !((b >> k) & 1)) --k;
                        if (k >= 0) fm += uint8_t(pos - 1 - k);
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
    std::vector<TTBucket> mpc_tt;
    static constexpr size_t kMpcTTBuckets = 1u << 20;
    int num_threads = 10;
    std::atomic<uint64_t> nodes{0};

    explicit ExactEndgameSolver(int threads = 10)
        : tt(kTTBuckets), mpc_tt(kMpcTTBuckets), num_threads(std::max(1, threads)) {
        InitRays();
    }

    void ClearTT() {
        for (auto& b : tt) {
            ClearSlot(b.slot[0]);
            ClearSlot(b.slot[1]);
        }
        for (auto& b : mpc_tt) {
            ClearSlot(b.slot[0]);
            ClearSlot(b.slot[1]);
        }
    }

    static inline uint64_t LegalMovesSimd(uint64_t P, uint64_t O) {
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

    static inline uint64_t FlipsSimd(uint64_t P, uint64_t O, int sq) {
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
    // acquire load of seq and the acquire fence before the re-check prevent a
    // reader from accepting payload torn across a concurrent writer. The
    // seqlock sequence is monotonically increasing (never reset) to avoid ABA.
    static inline bool ReadSlot(const TTEntry& e, uint64_t my, uint64_t opp, int& lo, int& hi, int& bsq) {
        const uint64_t s1 = e.seq.load(std::memory_order_acquire);
        if (s1 & 1ULL) return false;
        const uint64_t em = e.my.load(std::memory_order_relaxed);
        const uint64_t eo = e.opp.load(std::memory_order_relaxed);
        const int elo = int(e.lo.load(std::memory_order_relaxed));
        const int ehi = int(e.hi.load(std::memory_order_relaxed));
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

    // Writer half of the seqlock. The slot is held odd while payload is
    // updated; acquire on the CAS synchronizes with the previous writer's
    // release store so merges see the latest bounds. The release fence after
    // publishing the odd sequence orders that marker before the payload stores
    // (ARM64 requires StoreStore ordering here), and UnlockEntry publishes the
    // completed payload with a release store.
    static inline void LockEntry(TTEntry& e, uint64_t& s1) {
        for (;;) {
            uint64_t s = e.seq.load(std::memory_order_relaxed);
            if (s & 1ULL) continue;
            if (e.seq.compare_exchange_weak(s, s + 1, std::memory_order_acquire, std::memory_order_relaxed)) {
                s1 = s;
                break;
            }
        }
        std::atomic_thread_fence(std::memory_order_release);
    }

    static inline void UnlockEntry(TTEntry& e, uint64_t s1) {
        e.seq.store(s1 + 2, std::memory_order_release);
    }

    // Merge bounds only when lo <= hi. Returns false if intersecting the
    // stored interval with [new_lo, new_hi] would invert it (possible across
    // MPC bound writes); the caller then replaces with valid new bounds or
    // leaves the slot alone. Never leaves a merged lo > hi in the entry.
    static inline bool MergeSlotLocked(TTEntry& e, int new_lo, int new_hi, int bsq, uint8_t emp) {
        int lo = int(e.lo.load(std::memory_order_relaxed));
        int hi = int(e.hi.load(std::memory_order_relaxed));
        int b  = int(e.best_sq.load(std::memory_order_relaxed));
        int em = int(e.emp.load(std::memory_order_relaxed));
        if (new_lo > lo) lo = new_lo;
        if (new_hi < hi) hi = new_hi;
        if (lo > hi) return false;
        if (bsq >= 0)    b = bsq;
        if (int(emp) > em) em = int(emp);
        e.lo.store(int8_t(lo), std::memory_order_relaxed);
        e.hi.store(int8_t(hi), std::memory_order_relaxed);
        e.best_sq.store(int8_t(b), std::memory_order_relaxed);
        e.emp.store(uint8_t(em), std::memory_order_relaxed);
        return true;
    }

    static inline void ResetSlotLocked(TTEntry& e) {
        e.my.store(0, std::memory_order_relaxed);
        e.opp.store(0, std::memory_order_relaxed);
        e.lo.store(int8_t(-64), std::memory_order_relaxed);
        e.hi.store(int8_t(64), std::memory_order_relaxed);
        e.best_sq.store(int8_t(-1), std::memory_order_relaxed);
        e.emp.store(uint8_t(0), std::memory_order_relaxed);
    }

    // Replace only the payload of an entry whose key already matched while
    // keeping the keys intact. Requires valid bounds new_lo <= new_hi.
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

    static inline void WriteSlotLocked(TTEntry& e, uint64_t my, uint64_t opp, int new_lo, int new_hi, int bsq, uint8_t emp) {
        if (e.my.load(std::memory_order_relaxed) == my &&
            e.opp.load(std::memory_order_relaxed) == opp) {
            if (MergeSlotLocked(e, new_lo, new_hi, bsq, emp)) return;
            if (new_lo <= new_hi) ReplacePayloadLocked(e, new_lo, new_hi, bsq, emp);
            else                  ResetSlotLocked(e); // never keep an inverted/invalid interval
            return;
        }
        if (new_lo > new_hi) return; // refuse to store an invalid bound interval
        e.my.store(my, std::memory_order_relaxed);
        e.opp.store(opp, std::memory_order_relaxed);
        e.lo.store(int8_t(new_lo), std::memory_order_relaxed);
        e.hi.store(int8_t(new_hi), std::memory_order_relaxed);
        e.best_sq.store(int8_t(bsq), std::memory_order_relaxed);
        e.emp.store(emp, std::memory_order_relaxed);
    }

    static inline void WriteSlot(TTEntry& e, uint64_t my, uint64_t opp, int new_lo, int new_hi, int bsq, uint8_t emp) {
        uint64_t s1;
        LockEntry(e, s1);
        WriteSlotLocked(e, my, opp, new_lo, new_hi, bsq, emp);
        UnlockEntry(e, s1);
    }

    inline void StoreTT(size_t h, uint64_t my, uint64_t opp, int new_lo, int new_hi, int bsq, int emp, bool is_mpc = false) {
        TTBucket& bk = (is_mpc && emp >= 12) ? mpc_tt[h & (kMpcTTBuckets - 1)] : tt[h];
        // Lock both slots in slot order (writers only, so no deadlock) and do
        // every key comparison under the locks; no unlocked payload compare.
        uint64_t s0, s1;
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
        // Replacement policy: keep the original depth-based victim choice;
        // both slots' keys are already known to differ under their locks.
        const int e0 = int(bk.slot[0].emp.load(std::memory_order_relaxed));
        if (emp >= e0) WriteSlotLocked(bk.slot[0], my, opp, new_lo, new_hi, bsq, uint8_t(emp));
        else           WriteSlotLocked(bk.slot[1], my, opp, new_lo, new_hi, bsq, uint8_t(emp));
        UnlockEntry(bk.slot[1], s1);
        UnlockEntry(bk.slot[0], s0);
    }

    static inline void ClearSlot(TTEntry& e) {
        // Fast path: skip slots that are already empty/default. The acquire
        // fence before re-reading seq pairs with a concurrent writer's release
        // store; if seq changed, fall through to the locked clear path.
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
        uint64_t s1;
        LockEntry(e, s1);
        ResetSlotLocked(e);
        UnlockEntry(e, s1);
    }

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

    static inline int Eval2(uint64_t my, uint64_t opp, int alpha, int beta, int e0, int e1, uint64_t& loc_nodes) {
        ++loc_nodes;
        const uint64_t f0 = FlipsSimd(my, opp, e0);
        if (f0) {
            const int v0 = -Eval1(opp & ~f0, my | (1ULL << e0) | f0, e1);
            if (v0 >= beta) return v0;
            const uint64_t f1 = FlipsSimd(my, opp, e1);
            if (!f1) return v0;
            const int v1 = -Eval1(opp & ~f1, my | (1ULL << e1) | f1, e0);
            return (v1 > v0) ? v1 : v0;
        }
        const uint64_t f1 = FlipsSimd(my, opp, e1);
        if (f1) return -Eval1(opp & ~f1, my | (1ULL << e1) | f1, e0);

        const uint64_t of0 = FlipsSimd(opp, my, e0);
        if (of0) {
            const int v0 = -Eval1(my & ~of0, opp | (1ULL << e0) | of0, e1);
            if (v0 >= -alpha) return -v0;
            const uint64_t of1 = FlipsSimd(opp, my, e1);
            if (!of1) return -v0;
            const int v1 = -Eval1(my & ~of1, opp | (1ULL << e1) | of1, e0);
            return -((v1 > v0) ? v1 : v0);
        }
        const uint64_t of1 = FlipsSimd(opp, my, e1);
        if (of1) return Eval1(my & ~of1, opp | (1ULL << e1) | of1, e0);
        return __builtin_popcountll(my) - __builtin_popcountll(opp);
    }

    static inline int Eval3(uint64_t my, uint64_t opp, int alpha, int beta, int e0, int e1, int e2, bool prev_pass, uint64_t& loc_nodes) {
        ++loc_nodes;
        int best = -65; bool played = false;
        const int es[3] = {e0, e1, e2}, r0[3] = {e1, e0, e0}, r1[3] = {e2, e2, e1};
        for (int k = 0; k < 3; ++k) {
            const uint64_t fl = FlipsSimd(my, opp, es[k]);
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

    static inline int Eval4Direct(uint64_t my, uint64_t opp, int alpha, int beta,
                                  int e0, int e1, int e2, int e3, uint64_t odd_m, bool prev_pass, uint64_t& loc_nodes) {
        ++loc_nodes;
        int e[4] = {e0, e1, e2, e3};
        if (odd_m) {
            int pos = 0;
            for (int k = 0; k < 4; ++k) {
                if ((1ULL << e[k]) & odd_m) { if (k != pos) std::swap(e[k], e[pos]); ++pos; }
            }
        }
        int best = -65; bool played = false;
        static constexpr int kRem[4][3] = {{1,2,3},{0,2,3},{0,1,3},{0,1,2}};
        for (int k = 0; k < 4; ++k) {
            const uint64_t fl = FlipsSimd(my, opp, e[k]);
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

    static inline uint64_t OddParityMask(uint64_t emp_bb) {
        uint64_t m = 0ULL;
        if (__builtin_popcountll(emp_bb & kQuad[0]) & 1) m |= kQuad[0];
        if (__builtin_popcountll(emp_bb & kQuad[1]) & 1) m |= kQuad[1];
        if (__builtin_popcountll(emp_bb & kQuad[2]) & 1) m |= kQuad[2];
        if (__builtin_popcountll(emp_bb & kQuad[3]) & 1) m |= kQuad[3];
        return m;
    }

    static inline int Eval4(uint64_t my, uint64_t opp, int alpha, int beta, uint64_t emp_bb, bool prev_pass, uint64_t& loc_nodes) {
        uint64_t rem = emp_bb;
        const int e0 = __builtin_ctzll(rem); rem &= rem - 1;
        const int e1 = __builtin_ctzll(rem); rem &= rem - 1;
        const int e2 = __builtin_ctzll(rem); rem &= rem - 1;
        const int e3 = __builtin_ctzll(rem);
        return Eval4Direct(my, opp, alpha, beta, e0, e1, e2, e3, OddParityMask(emp_bb), prev_pass, loc_nodes);
    }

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
                if ((1ULL << e[k]) & odd_m) { if (k != pos) std::swap(e[k], e[pos]); ++pos; }
            }
        }
        for (int k = pos; k < 5; ++k) {
            if ((1ULL << e[k]) & kCorners) { if (k != pos) std::swap(e[k], e[pos]); ++pos; }
        }
        static constexpr int kRem5[5][4] = {{1,2,3,4},{0,2,3,4},{0,1,3,4},{0,1,2,4},{0,1,2,3}};
        const RayTables& R = Rays();
        int best = -65; bool played = false;
        for (int k = 0; k < 5; ++k) {
            const uint64_t fl = FlipsSimd(my, opp, e[k]);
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

    // Timeout / abort plumbing. When abort_flag is null, every check is a
    // cheap null test; when set, the flag is polled per node and the clock is
    // sampled every 256 nodes so timed searches also stop promptly inside the
    // shallow evaluation and ordering helpers.
    struct AbortState {
        const std::atomic<bool>* flag = nullptr;
        std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::time_point::max();
        mutable uint64_t ticks = 0;

        inline bool aborted() const {
            return flag && flag->load(std::memory_order_relaxed);
        }
        inline bool poll() const {
            if (!flag) return false;
            if (flag->load(std::memory_order_relaxed)) return true;
            if ((ticks++ & 255ULL) == 0ULL &&
                std::chrono::steady_clock::now() >= deadline) {
                const_cast<std::atomic<bool>*>(flag)->store(true, std::memory_order_relaxed);
                return true;
            }
            return false;
        }
    };

    static inline std::chrono::steady_clock::time_point DeadlineAfterMs(double timeout_ms) {
        if (!(timeout_ms > 0.0)) return std::chrono::steady_clock::time_point::max();
        const double us_d = timeout_ms * 1000.0;
        constexpr double kMaxUs = 1.0e15; // ~31.7 years; fits steady_clock ns span
        int64_t us = (us_d >= kMaxUs) ? int64_t(kMaxUs) : int64_t(us_d);
        if (us < 1) us = 1; // positive sub-microsecond timeouts never truncate to 0
        return std::chrono::steady_clock::now() + std::chrono::microseconds(us);
    }

    static inline int FastDiscEval16(uint64_t my, uint64_t opp, int emp) {
        const uint64_t occ   = my | opp;
        const uint64_t my_l  = LegalMovesSimd(my, opp);
        const uint64_t opp_l = LegalMovesSimd(opp, my);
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
        if (emp <= 17) return -34 + 41 * d_cor + 23 * d_stab - 16 * d_x - 10 * d_c + 50 * d_mob + 43 * d_cmob - 4 * d_disc;
        return -50 + 104 * d_cor + 27 * d_stab - 39 * d_x - 23 * d_c + 44 * d_mob + 59 * d_cmob - 12 * d_disc;
    }

    static inline int ShallowEvalAB16(uint64_t my, uint64_t opp, int alpha16, int beta16, int d, int emp,
                                      bool prev_pass = false, const AbortState* abort = nullptr) {
        if (abort && abort->poll()) return 0;
        if (emp == 0) return 16 * (__builtin_popcountll(my) - __builtin_popcountll(opp));
        if (d <= 0) return FastDiscEval16(my, opp, emp);
        const uint64_t leg = LegalMovesSimd(my, opp);
        if (!leg) {
            if (prev_pass) return 16 * (__builtin_popcountll(my) - __builtin_popcountll(opp));
            const int r = -ShallowEvalAB16(opp, my, -beta16, -alpha16, d, emp, true, abort);
            return (abort && abort->aborted()) ? 0 : r;
        }
        uint64_t ord[2] = { leg & kCorners, leg & ~kCorners };
        int best = -2048;
        for (int g = 0; g < 2; ++g) {
            uint64_t rem = ord[g];
            while (rem) {
                const int sq = __builtin_ctzll(rem); rem &= rem - 1;
                const uint64_t fl = FlipsSimd(my, opp, sq);
                const int v = -ShallowEvalAB16(opp & ~fl, my | (1ULL << sq) | fl, -beta16, -alpha16, d - 1, emp - 1, false, abort);
                if (abort && abort->aborted()) return 0;
                if (v > best) best = v;
                if (v > alpha16) { alpha16 = v; if (alpha16 >= beta16) return best; }
            }
        }
        return best;
    }

    static inline int ShallowOrder2(uint64_t n_opp, uint64_t n_my, int sq, uint64_t occ, uint64_t odd_m,
                                    const AbortState* abort = nullptr) {
        if (abort && abort->poll()) return 0;
        const uint64_t ol = LegalMovesSimd(n_opp, n_my);
        if (!ol) return 3000 + StaticSqBonus(sq, occ);
        const int mob_pen = 32 * __builtin_popcountll(ol) + 110 * __builtin_popcountll(ol & kCorners);
        int worst_for_me = -100000;
        const uint64_t occ2 = n_opp | n_my;
        uint64_t rr = ol;
        while (rr) {
            if (abort && abort->poll()) return 0;
            const int rsq = __builtin_ctzll(rr); rr &= rr - 1;
            const uint64_t rfl = FlipsSimd(n_opp, n_my, rsq);
            const uint64_t gm = n_my & ~rfl, go = n_opp | (1ULL << rsq) | rfl;
            const uint64_t ml2 = LegalMovesSimd(gm, go);
            int opp_sc = StaticSqBonus(rsq, occ2) - 40 * __builtin_popcountll(ml2) - 120 * __builtin_popcountll(ml2 & kCorners);
            if (!ml2) opp_sc += 1800;
            if (opp_sc > worst_for_me) worst_for_me = opp_sc;
        }
        return StaticSqBonus(sq, occ) + (((1ULL << sq) & odd_m) ? 70 : 0) - mob_pen - worst_for_me;
    }

    static inline int ShallowAB(uint64_t my, uint64_t opp, int alpha, int beta, int d,
                                const AbortState* abort = nullptr) {
        return ShallowEvalAB16(my, opp, alpha, beta, d, __builtin_popcountll(~(my | opp)), false, abort);
    }

    int NegaMax(uint64_t my, uint64_t opp, int alpha, int beta, int emp, bool prev_pass, uint64_t& loc_nodes,
                float mpc_z = 0.0f, const AbortState* abort = nullptr) {
        if (abort && abort->poll()) return 0;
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

        const uint64_t leg = LegalMovesSimd(my, opp);
        if (!leg) {
            if (prev_pass) return __builtin_popcountll(my) - __builtin_popcountll(opp);
            const int v = -NegaMax(opp, my, -beta, -alpha, emp, true, loc_nodes, mpc_z, abort);
            return (abort && abort->aborted()) ? 0 : v;
        }

        const uint64_t occ = my | opp;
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

        if (emp == 6) {
            const uint64_t odd_m = OddParityMask(emp_bb);
            uint64_t ord[3] = { leg & odd_m, leg & ~odd_m & kCorners, leg & ~odd_m & ~kCorners };
            int best = -65;
            for (int g = 0; g < 3; ++g) {
                uint64_t rem = ord[g];
                while (rem) {
                    if (abort && abort->poll()) return 0;
                    const int sq = __builtin_ctzll(rem); rem &= rem - 1;
                    const uint64_t fl = FlipsSimd(my, opp, sq);
                    const int val = -Eval5(opp & ~fl, my | (1ULL << sq) | fl, -beta, -alpha, emp_bb ^ (1ULL << sq), false, loc_nodes);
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

        if (is_mpc && emp >= 12) {
            const int sd = (emp >= 17) ? 4 : 2;
            const double sigma = (sd == 4) ? (4.8 + 0.28 * double(emp - 4)) : (6.8 + 0.35 * double(emp - 2));
            const int margin = int(std::ceil(double(mpc_z) * sigma * 16.0));
            const int b16 = beta * 16 + margin;
            if (b16 <= 1024) {
                const int se = ShallowEvalAB16(my, opp, b16 - 1, b16, sd, emp, false, abort);
                if (abort && abort->aborted()) return 0;
                if (se >= b16) {
                    StoreTT(h, my, opp, beta, 64, tt_mv, emp, true);
                    return beta;
                }
            }
            const int a16 = alpha * 16 - margin;
            if (a16 >= -1024) {
                const int se = ShallowEvalAB16(my, opp, a16, a16 + 1, sd, emp, false, abort);
                if (abort && abort->aborted()) return 0;
                if (se <= a16) {
                    StoreTT(h, my, opp, -64, alpha, tt_mv, emp, true);
                    return alpha;
                }
            }
        }

        int best = -65, best_sq = -1;
        uint64_t rem = leg;
        bool searched_first = false;
        if (tt_mv >= 0 && (leg & (1ULL << tt_mv))) {
            const uint64_t fl = FlipsSimd(my, opp, tt_mv);
            const int val = -NegaMax(opp & ~fl, my | (1ULL << tt_mv) | fl, -beta, -alpha, emp - 1, false, loc_nodes, mpc_z, abort);
            if (abort && abort->aborted()) return 0;
            best = val; best_sq = tt_mv; searched_first = true;
            if (val > alpha) alpha = val;
            if (alpha >= beta) { StoreTT(h, my, opp, best, 64, tt_mv, emp, is_mpc); return best; }
            rem ^= (1ULL << tt_mv);
            if (!rem) {
                StoreTT(h, my, opp, (best > orig_a) ? best : -64, (best < orig_b) ? best : 64, best_sq, emp, is_mpc);
                return best;
            }
        }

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
                if (abort && abort->poll()) return 0;
                const int sq = mvs[i];
                const uint64_t fl = FlipsSimd(my, opp, sq);
                const uint64_t nm_b = my | (1ULL << sq) | fl, no_b = opp & ~fl;
                int val;
                if (!searched_first && i == 0) val = -NegaMax(no_b, nm_b, -beta, -alpha, 6, false, loc_nodes, mpc_z, abort);
                else {
                    val = -NegaMax(no_b, nm_b, -alpha - 1, -alpha, 6, false, loc_nodes, mpc_z, abort);
                    if (abort && abort->aborted()) return 0;
                    if (val > alpha && val < beta) {
                        val = -NegaMax(no_b, nm_b, -beta, -val, 6, false, loc_nodes, mpc_z, abort);
                    }
                }
                if (abort && abort->aborted()) return 0;
                if (val > best) { best = val; best_sq = sq; }
                if (val > alpha) { alpha = val; if (alpha >= beta) break; }
            }
            if (abort && abort->aborted()) return 0;
            StoreTT(h, my, opp, (best > orig_a) ? best : -64, (best < orig_b) ? best : 64, best_sq, 7, is_mpc);
            return best;
        }

        int mvs[36], scs[36], nm = 0;
        uint64_t ch_my[36], ch_opp[36];
        const uint64_t odd_m = (emp <= 14) ? OddParityMask(emp_bb) : 0ULL;
        while (rem) {
            const int sq = __builtin_ctzll(rem); rem &= rem - 1;
            const uint64_t fl = FlipsSimd(my, opp, sq);
            const uint64_t n_my = my | (1ULL << sq) | fl, n_opp = opp & ~fl;

            int clo, chi, cbsq;
            if (ProbeTT(Hash(n_opp, n_my), n_opp, n_my, clo, chi, cbsq, is_mpc)) {
                if (-chi >= beta) { StoreTT(h, my, opp, -chi, 64, sq, emp, is_mpc); return -chi; }
                if (-clo <= alpha) { if (-clo > best) { best = -clo; best_sq = sq; } continue; }
                int sc = 6000 - 40 * chi - 20 * clo;
                mvs[nm] = sq; scs[nm] = sc; ch_my[nm] = n_my; ch_opp[nm] = n_opp; ++nm;
                continue;
            }
            int sc = StaticSqBonus(sq, occ) / 2;
            if ((1ULL << sq) & odd_m) sc += 120;
            const uint64_t opp_leg = LegalMovesSimd(n_opp, n_my);
            if (!opp_leg) sc += 4000;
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
            if (abort && abort->poll()) return 0;
            int val;
            if (!searched_first && i == 0) val = -NegaMax(ch_opp[i], ch_my[i], -beta, -alpha, emp - 1, false, loc_nodes, mpc_z, abort);
            else {
                val = -NegaMax(ch_opp[i], ch_my[i], -alpha - 1, -alpha, emp - 1, false, loc_nodes, mpc_z, abort);
                if (abort && abort->aborted()) return 0;
                if (val > alpha && val < beta) {
                    val = -NegaMax(ch_opp[i], ch_my[i], -beta, -val, emp - 1, false, loc_nodes, mpc_z, abort);
                }
            }
            if (abort && abort->aborted()) return 0;
            if (val > best) { best = val; best_sq = mvs[i]; }
            if (val > alpha) alpha = val;
            if (alpha >= beta) break;
        }
        if (abort && abort->aborted()) return 0;
        StoreTT(h, my, opp, (best > orig_a) ? best : -64, (best < orig_b) ? best : 64, best_sq, emp, is_mpc);
        return best;
    }

    int NegaMaxTask(uint64_t my, uint64_t opp, int alpha, int beta, int emp, bool prev_pass,
                    const std::atomic<bool>* abort_flag = nullptr,
                    std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::time_point::max(),
                    const float* ply1_vals = nullptr, float mpc_z = 0.0f) {
        AbortState ab{abort_flag, deadline};
        if (ab.poll()) return 0;
        if (emp < 14 || num_threads <= 1) {
            uint64_t ln = 0;
            const int v = NegaMax(my, opp, alpha, beta, emp, prev_pass, ln, mpc_z, abort_flag ? &ab : nullptr);
            nodes.fetch_add(ln, std::memory_order_relaxed);
            if (abort_flag && ab.aborted()) return 0;
            return v;
        }
        const uint64_t leg = LegalMovesSimd(my, opp);
        if (!leg) {
            if (prev_pass) return __builtin_popcountll(my) - __builtin_popcountll(opp);
            const int v = -NegaMaxTask(opp, my, -beta, -alpha, emp, true, abort_flag, deadline, nullptr, mpc_z);
            return (abort_flag && abort_flag->load(std::memory_order_relaxed)) ? 0 : v;
        }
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
        if (is_mpc && emp >= 14) {
            const int sd = (emp >= 21) ? 5 : 4;
            const double sigma = (sd == 5) ? (4.0 + 0.24 * double(emp - 5)) : (4.8 + 0.28 * double(emp - 4));
            const int margin = int(std::ceil(double(mpc_z) * sigma * 16.0));
            const int b16 = beta * 16 + margin;
            if (b16 <= 1024) {
                const int se = ShallowEvalAB16(my, opp, b16 - 1, b16, sd, emp, false, abort_flag ? &ab : nullptr);
                if (abort_flag && ab.aborted()) return 0;
                if (se >= b16) {
                    StoreTT(h, my, opp, beta, 64, tt_mv, emp, true);
                    return beta;
                }
            }
            const int a16 = alpha * 16 - margin;
            if (a16 >= -1024) {
                const int se = ShallowEvalAB16(my, opp, a16, a16 + 1, sd, emp, false, abort_flag ? &ab : nullptr);
                if (abort_flag && ab.aborted()) return 0;
                if (se <= a16) {
                    StoreTT(h, my, opp, -64, alpha, tt_mv, emp, true);
                    return alpha;
                }
            }
        }

        int best = -65, best_sq = -1;
        uint64_t rem = leg;
        bool searched_first = false;
        if (tt_mv >= 0 && (leg & (1ULL << tt_mv))) {
            const uint64_t fl = FlipsSimd(my, opp, tt_mv);
            best = -NegaMaxTask(opp & ~fl, my | (1ULL << tt_mv) | fl, -beta, -alpha, emp - 1, false, abort_flag, deadline, nullptr, mpc_z);
            if (abort_flag && abort_flag->load(std::memory_order_relaxed)) return 0;
            best_sq = tt_mv; searched_first = true;
            if (best > alpha) alpha = best;
            if (alpha >= beta) { StoreTT(h, my, opp, best, 64, tt_mv, emp, is_mpc); return best; }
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
            if (abort_flag && ab.poll()) return 0;
            const int sq = __builtin_ctzll(rem); rem &= rem - 1;
            const uint64_t fl = FlipsSimd(my, opp, sq);
            const uint64_t n_my = my | (1ULL << sq) | fl, n_opp = opp & ~fl;
            int clo, chi, cbsq;
            if (ProbeTT(Hash(n_opp, n_my), n_opp, n_my, clo, chi, cbsq, is_mpc)) {
                if (-chi >= beta) {
                    if (abort_flag && ab.aborted()) return 0;
                    StoreTT(h, my, opp, -chi, 64, sq, emp, is_mpc);
                    return -chi;
                }
                if (-clo <= alpha) { if (-clo > best) { best = -clo; best_sq = sq; } continue; }
                int sc = 6000 - 40 * chi - 20 * clo;
                mvs[nm] = sq; scs[nm] = sc; ch_my[nm] = n_my; ch_opp[nm] = n_opp; ++nm;
                continue;
            }
            int sc = 0;
            if (ply1_vals && ply1_vals[sq] > -1.5f) sc = int(10000.0f * (-ply1_vals[sq]));
            else if (emp >= 19) {
                sc = -ShallowAB(n_opp, n_my, -100000, 100000, 2, abort_flag ? &ab : nullptr);
                if (abort_flag && ab.aborted()) return 0;
            } else if (emp >= 17) {
                sc = ShallowOrder2(n_opp, n_my, sq, my | opp, odd_m, abort_flag ? &ab : nullptr);
                if (abort_flag && ab.aborted()) return 0;
            } else {
                const uint64_t bit = 1ULL << sq;
                sc += StaticSqBonus(sq, my | opp) / 2;
                if (bit & odd_m) sc += 120;
                const uint64_t ol = LegalMovesSimd(n_opp, n_my);
                if (!ol) sc += 4000;
                else sc -= 128 * __builtin_popcountll(ol) + 96 * __builtin_popcountll(ol & kCorners);
            }
            mvs[nm] = sq; scs[nm] = sc; ch_my[nm] = n_my; ch_opp[nm] = n_opp; ++nm;
        }
        if (nm == 0) {
            if (abort_flag && ab.aborted()) return 0;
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

        int start_i = 0;
        if (!searched_first) {
            best = -NegaMaxTask(ch_opp[0], ch_my[0], -beta, -alpha, emp - 1, false, abort_flag, deadline, nullptr, mpc_z);
            if (abort_flag && abort_flag->load(std::memory_order_relaxed)) return 0;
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

        #ifdef _OPENMP
        #pragma omp taskgroup
        #endif
        {
            for (int i = start_i; i < nm; ++i) {
                const uint64_t cm = ch_my[i], co = ch_opp[i];
                const int mv = mvs[i];
                #ifdef _OPENMP
                #pragma omp task firstprivate(cm, co, mv, beta, emp, abort_flag, deadline, mpc_z) shared(shared_a, cutoff, lock, best, best_sq)
                #endif
                {
                    if (!cutoff.load(std::memory_order_acquire) &&
                        !(abort_flag && abort_flag->load(std::memory_order_relaxed))) {
                        int a = shared_a.load(std::memory_order_acquire);
                        if (a < beta) {
                            int val = -NegaMaxTask(co, cm, -a - 1, -a, emp - 1, false, abort_flag, deadline, nullptr, mpc_z);
                            if (!(abort_flag && abort_flag->load(std::memory_order_relaxed))) {
                                if (val > a && val < beta && !cutoff.load(std::memory_order_acquire)) {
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
        }
        if (abort_flag && (ab.aborted() || ab.poll())) return 0;
        StoreTT(h, my, opp, (best > orig_a) ? best : -64, (best < orig_b) ? best : 64, best_sq, emp, is_mpc);
        return best;
    }

    int SortRootMoves(const Othello8State& st, const float* policy_logits,
                      int mvs[36], uint64_t ch_my[36], uint64_t ch_opp[36],
                      const float* child_vals = nullptr) const {
        const uint64_t leg = LegalMovesSimd(st.my, st.opp);
        if (!leg) return 0;
        const int emp = __builtin_popcountll(~(st.my | st.opp));
        int tt_mv = -1;
        if (emp >= 6) {
            int tlo, thi, tbsq;
            if (ProbeTT(Hash(st.my, st.opp), st.my, st.opp, tlo, thi, tbsq)) tt_mv = tbsq;
        }
        float scs[36]; int nm = 0;
        const uint64_t occ = st.my | st.opp;
        const uint64_t odd_m = OddParityMask(~occ);
        uint64_t rem = leg;
        while (rem) {
            const int sq = __builtin_ctzll(rem); rem &= rem - 1;
            const uint64_t fl = FlipsSimd(st.my, st.opp, sq);
            const uint64_t n_my = st.my | (1ULL << sq) | fl, n_opp = st.opp & ~fl;
            float sc = (sq == tt_mv) ? 1e6f : 0.0f;
            if (child_vals) {
                sc += 10000.0f * (-child_vals[nm]);
                if (policy_logits) sc += 100.0f * policy_logits[sq];
            } else if (policy_logits) {
                sc += 500.0f * policy_logits[sq];
            } else {
                const uint64_t bit = 1ULL << sq;
                sc += float(StaticSqBonus(sq, occ));
                if (bit & odd_m) sc += 80.0f;
                const uint64_t ol = LegalMovesSimd(n_opp, n_my);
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

    // Solves the exact score and best move. timeout_ms <= 0 disables the
    // deadline (backward compatible). out_timed_out (optional) is set true
    // whenever the deadline/abort path is taken, false otherwise. On timeout,
    // returns the best move from root searches that completed before the
    // deadline with their exact score; if none completed, returns an exact
    // root TT move/score when available, otherwise the best-known legal
    // fallback move (WDL move with sign bound if proven, else best-ordered
    // legal move with score 0). Incomplete results are never stored as exact
    // TT entries, and a WDL pre-search timeout is never treated as a proven
    // exact draw/score.
    int SolveBestMove(const Othello8State& st, int& out_score, const float* policy_logits = nullptr,
                      const float* child_vals = nullptr, double timeout_ms = 0.0,
                      bool* out_timed_out = nullptr) {
        if (out_timed_out) *out_timed_out = false;
        nodes.store(0, std::memory_order_relaxed);
        const bool timed = (timeout_ms > 0.0);
        const auto deadline = DeadlineAfterMs(timeout_ms);
        std::atomic<bool> abort_flag{false};
        const std::atomic<bool>* abp = timed ? &abort_flag : nullptr;
        auto timed_out = [&]() -> bool {
            if (!timed) return false;
            if (abort_flag.load(std::memory_order_relaxed)) return true;
            if (std::chrono::steady_clock::now() >= deadline) {
                abort_flag.store(true, std::memory_order_relaxed);
                return true;
            }
            return false;
        };

        int mvs[36]; uint64_t ch_my[36], ch_opp[36];
        const int nm = SortRootMoves(st, policy_logits, mvs, ch_my, ch_opp, child_vals);
        if (nm == 0) { out_score = 0; return -1; }
        const int emp = __builtin_popcountll(~(st.my | st.opp));

        int fallback_sq = mvs[0];
        int fallback_score = 0;
        bool have_tt_exact = false;
        if (emp >= 6) {
            int tlo, thi, tbsq;
            if (ProbeTT(Hash(st.my, st.opp), st.my, st.opp, tlo, thi, tbsq) &&
                tlo == thi && tbsq >= 0 && tbsq < 64 &&
                (LegalMovesSimd(st.my, st.opp) & (1ULL << tbsq))) {
                fallback_sq = tbsq;
                fallback_score = tlo;
                have_tt_exact = true;
            }
        }
        if (timed_out()) {
            if (out_timed_out) *out_timed_out = true;
            out_score = fallback_score;
            return fallback_sq;
        }

        if (num_threads <= 1 || emp < 12 || nm == 1) {
            uint64_t ln = 0;
            AbortState ab{abp, deadline};
            const AbortState* ab_ptr = abp ? &ab : nullptr;
            int alpha = -65, best_sq = fallback_sq;
            bool have_best = false;
            for (int i = 0; i < nm; ++i) {
                if (timed_out()) break;
                int v;
                if (i == 0) v = -NegaMax(ch_opp[i], ch_my[i], -65, -alpha, emp - 1, false, ln, 0.0f, ab_ptr);
                else {
                    v = -NegaMax(ch_opp[i], ch_my[i], -alpha - 1, -alpha, emp - 1, false, ln, 0.0f, ab_ptr);
                    if (abp && ab.aborted()) break;
                    if (v > alpha) v = -NegaMax(ch_opp[i], ch_my[i], -65, -v, emp - 1, false, ln, 0.0f, ab_ptr);
                }
                if (abp && ab.aborted()) break;
                if (v > alpha) { alpha = v; best_sq = mvs[i]; have_best = true; }
            }
            nodes.store(ln, std::memory_order_relaxed);
            if (timed) {
                const bool to = timed_out();
                if (to) {
                    if (out_timed_out) *out_timed_out = true;
                    if (have_best) { out_score = alpha; return best_sq; }
                    out_score = fallback_score;
                    return fallback_sq;
                }
            }
            out_score = alpha;
            return best_sq;
        }

        int init_a = -65, init_b = 65;
        if (emp >= 16) {
            double wdl_timeout = 0.0;
            if (timed) {
                const auto now = std::chrono::steady_clock::now();
                if (now >= deadline) {
                    if (out_timed_out) *out_timed_out = true;
                    out_score = fallback_score;
                    return fallback_sq;
                }
                wdl_timeout = std::chrono::duration<double, std::milli>(deadline - now).count();
                if (!(wdl_timeout > 0.0)) {
                    if (out_timed_out) *out_timed_out = true;
                    out_score = fallback_score;
                    return fallback_sq;
                }
            }
            int wdl = 0;
            bool wdl_timed_out = false;
            int wmv = SolveWdlBestMove(st, wdl, policy_logits, wdl_timeout, child_vals,
                                       nullptr, 0.0f, &wdl_timed_out);
            if (wdl_timed_out) {
                if (out_timed_out) *out_timed_out = true;
                // A proven win still supplies a best-known legal move, but do
                // not treat a timed-out WDL result as an exact score.
                if (wdl == 1 && wmv >= 0 && !have_tt_exact) {
                    fallback_sq = wmv;
                    fallback_score = 1;
                }
                out_score = fallback_score;
                return fallback_sq;
            }
            if (wdl == -2 || wmv < 0) {
                if (out_timed_out && timed_out()) *out_timed_out = true;
                out_score = fallback_score;
                return fallback_sq;
            }
            if (!have_tt_exact && wmv >= 0) {
                fallback_sq = wmv;
                fallback_score = wdl; // exact draw or sign bound when no TT exact
            }
            if (timed_out()) {
                // Our own deadline elapsed around the WDL pre-search; do not
                // return an exact draw/score from this path.
                if (out_timed_out) *out_timed_out = true;
                out_score = fallback_score;
                return fallback_sq;
            }
            if (wdl == 0 && wmv >= 0) { out_score = 0; return wmv; }
            for (int i = 1; i < nm; ++i) {
                if (mvs[i] == wmv) {
                    std::swap(mvs[0], mvs[i]);
                    std::swap(ch_my[0], ch_my[i]);
                    std::swap(ch_opp[0], ch_opp[i]);
                    break;
                }
            }
            if (wdl > 0) init_a = 1;
            else         init_b = -1; // wdl == -1 (proven loss)
        }

        int best_val = -65, best_sq = fallback_sq, best_idx = 0;
        bool have_best = false;
        #ifdef _OPENMP
        #pragma omp parallel num_threads(num_threads)
        #endif
        {
            #ifdef _OPENMP
            #pragma omp single
            #endif
            {
                if (!(abp && abp->load(std::memory_order_relaxed)) &&
                    !(timed && std::chrono::steady_clock::now() >= deadline)) {
                    int v0 = -NegaMaxTask(ch_opp[0], ch_my[0], -init_b, -init_a, emp - 1, false, abp, deadline);
                    if (!(abp && abp->load(std::memory_order_relaxed))) {
                        if (v0 < init_a || v0 > init_b) {
                            v0 = -NegaMaxTask(ch_opp[0], ch_my[0], -65, 65, emp - 1, false, abp, deadline);
                        }
                        if (!(abp && abp->load(std::memory_order_relaxed))) {
                            best_val = v0;
                            best_sq = mvs[0];
                            best_idx = 0;
                            have_best = true;
                        }
                    }
                }
                if (have_best) {
                    std::atomic<int> shared_a{std::max(best_val, init_a - 1)};
                    std::atomic_flag lock = ATOMIC_FLAG_INIT;
                    #ifdef _OPENMP
                    #pragma omp taskgroup
                    #endif
                    {
                        for (int i = 1; i < nm; ++i) {
                            if (abp && abp->load(std::memory_order_relaxed)) break;
                            if (timed && std::chrono::steady_clock::now() >= deadline) {
                                abort_flag.store(true, std::memory_order_relaxed);
                                break;
                            }
                            const uint64_t cm = ch_my[i], co = ch_opp[i];
                            const int mv = mvs[i], idx = i;
                            #ifdef _OPENMP
                            #pragma omp task firstprivate(cm, co, mv, idx, emp, init_b, abp, deadline) shared(shared_a, lock, best_val, best_sq, best_idx)
                            #endif
                            {
                                if (!(abp && abp->load(std::memory_order_relaxed))) {
                                    int a = shared_a.load(std::memory_order_acquire);
                                    if (a < init_b) {
                                        int v = -NegaMaxTask(co, cm, -a - 1, -a, emp - 1, false, abp, deadline);
                                        if (!(abp && abp->load(std::memory_order_relaxed))) {
                                            if (v > a) v = -NegaMaxTask(co, cm, -init_b, -v, emp - 1, false, abp, deadline);
                                            if (!(abp && abp->load(std::memory_order_relaxed))) {
                                                while (lock.test_and_set(std::memory_order_acquire)) {}
                                                if (v > best_val || (v == best_val && idx < best_idx)) {
                                                    best_val = v; best_sq = mv; best_idx = idx;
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
        }
        const bool to = timed_out();
        if (to && out_timed_out) *out_timed_out = true;
        if (have_best && !to) {
            StoreTT(Hash(st.my, st.opp), st.my, st.opp, best_val, best_val, best_sq, emp);
            out_score = best_val;
            return best_sq;
        }
        if (have_best) { out_score = best_val; return best_sq; }
        out_score = fallback_score;
        return fallback_sq;
    }

    // Existing timeout semantics preserved: timeout_ms <= 0 disables timeout,
    // and on timeout without a proven result out_wdl = -2 and -1 is returned.
    // out_timed_out (optional) is set true whenever deadline/abort fires.
    // On timeout, a proven win (best_wdl == 1) remains a valid proof, but a
    // draw/loss or unknown result is not reported as proven because not all
    // root moves completed; those return out_wdl = -2 / -1 instead.
    int SolveWdlBestMove(const Othello8State& st, int& out_wdl, const float* policy_logits = nullptr,
                         double timeout_ms = 0.0, const float* child_vals = nullptr,
                         const float (*ply1_vals_by_sq)[64] = nullptr, float mpc_z = 0.0f,
                         bool* out_timed_out = nullptr) {
        if (out_timed_out) *out_timed_out = false;
        nodes.store(0, std::memory_order_relaxed);
        const bool timed = (timeout_ms > 0.0);
        std::atomic<bool> abort_flag{false};
        const std::atomic<bool>* abp = timed ? &abort_flag : nullptr;
        const auto deadline = DeadlineAfterMs(timeout_ms);
        int mvs[36]; uint64_t ch_my[36], ch_opp[36];
        const int nm = SortRootMoves(st, policy_logits, mvs, ch_my, ch_opp, child_vals);
        if (nm == 0) { out_wdl = 0; return -1; }
        const int emp = __builtin_popcountll(~(st.my | st.opp));

        int best_wdl = -2, best_sq = mvs[0];
        #ifdef _OPENMP
        #pragma omp parallel num_threads(num_threads)
        #endif
        {
            #ifdef _OPENMP
            #pragma omp single
            #endif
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
                        #ifdef _OPENMP
                        #pragma omp taskgroup
                        #endif
                        {
                            for (int i = 1; i < nm; ++i) {
                                if (abp && abp->load(std::memory_order_relaxed)) break;
                                const uint64_t cm = ch_my[i], co = ch_opp[i];
                                const int mv = mvs[i];
                                const float* p1_i = ply1_vals_by_sq ? ply1_vals_by_sq[mv] : nullptr;
                                #ifdef _OPENMP
                                #pragma omp task firstprivate(cm, co, mv, emp, abp, deadline, p1_i, mpc_z) shared(shared_a, won, lock, best_wdl, best_sq)
                                #endif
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
        if (timed && !aborted && std::chrono::steady_clock::now() >= deadline) {
            abort_flag.store(true, std::memory_order_relaxed);
            aborted = true;
        }
        if (out_timed_out) *out_timed_out = aborted;
        if (aborted && best_wdl < 1) {
            // Draw/loss/unknown was not fully proven across all root moves.
            out_wdl = -2;
            return -1;
        }
        out_wdl = best_wdl;
        return best_sq;
    }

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

}  // namespace marsv4_mac
