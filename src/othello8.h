// =============================================================================
// Mars v4 — Standalone 64-Bit SWAR 8x8 Othello Bitboard & D4 Symmetry Utilities
// =============================================================================
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace marsv4::othello8 {

constexpr int kBoardN  = 8;
constexpr int kSquares = 64;
constexpr int kWinBase = 10000;

constexpr uint64_t kNotA = 0xFEFEFEFEFEFEFEFEULL;
constexpr uint64_t kNotH = 0x7F7F7F7F7F7F7F7FULL;

static inline uint64_t LegalMovesBitboard(uint64_t my, uint64_t opp) {
    const uint64_t empty = ~(my | opp);
    uint64_t leg = 0;

    auto sweep = [&](auto shift_fn, uint64_t mask) {
        const uint64_t mo = opp & mask;
        uint64_t f = mo & shift_fn(my);
        f |= mo & shift_fn(f);
        f |= mo & shift_fn(f);
        f |= mo & shift_fn(f);
        f |= mo & shift_fn(f);
        f |= mo & shift_fn(f);
        leg |= empty & shift_fn(f);
    };

    sweep([](uint64_t x) { return (x & kNotH) << 1; }, kNotA);
    sweep([](uint64_t x) { return (x & kNotA) >> 1; }, kNotH);
    sweep([](uint64_t x) { return x << 8; },           ~0ULL);
    sweep([](uint64_t x) { return x >> 8; },           ~0ULL);
    sweep([](uint64_t x) { return (x & kNotH) << 9; }, kNotA);
    sweep([](uint64_t x) { return (x & kNotA) << 7; }, kNotH);
    sweep([](uint64_t x) { return (x & kNotH) >> 7; }, kNotA);
    sweep([](uint64_t x) { return (x & kNotA) >> 9; }, kNotH);
    return leg;
}

static inline uint64_t FlipsBitboard(uint64_t my, uint64_t opp, int sq) {
    const uint64_t p = 1ULL << sq;
    uint64_t flips = 0;

    auto dir = [&](auto shift_fn, uint64_t mask) {
        const uint64_t mo = opp & mask;
        uint64_t f = mo & shift_fn(p);
        f |= mo & shift_fn(f);
        f |= mo & shift_fn(f);
        f |= mo & shift_fn(f);
        f |= mo & shift_fn(f);
        f |= mo & shift_fn(f);
        if (shift_fn(f) & my) flips |= f;
    };

    dir([](uint64_t x) { return (x & kNotH) << 1; }, kNotA);
    dir([](uint64_t x) { return (x & kNotA) >> 1; }, kNotH);
    dir([](uint64_t x) { return x << 8; },           ~0ULL);
    dir([](uint64_t x) { return x >> 8; },           ~0ULL);
    dir([](uint64_t x) { return (x & kNotH) << 9; }, kNotA);
    dir([](uint64_t x) { return (x & kNotA) << 7; }, kNotH);
    dir([](uint64_t x) { return (x & kNotH) >> 7; }, kNotA);
    dir([](uint64_t x) { return (x & kNotA) >> 9; }, kNotH);
    return flips;
}

static inline uint64_t FlipV(uint64_t x) { return __builtin_bswap64(x); }

static inline uint64_t FlipH(uint64_t x) {
    x = ((x >> 1) & 0x5555555555555555ULL) | ((x & 0x5555555555555555ULL) << 1);
    x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
    x = ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((x & 0x0F0F0F0F0F0F0F0FULL) << 4);
    return x;
}

static inline uint64_t Transpose8x8Bits(uint64_t x) {
    uint64_t t;
    t = (x ^ (x >> 7))  & 0x00AA00AA00AA00AAULL; x ^= t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCULL; x ^= t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ULL; x ^= t ^ (t << 28);
    return x;
}

static inline uint64_t D4MapMask(int sym, uint64_t x) {
    if (sym & 1) x = FlipH(x);
    if (sym & 2) x = FlipV(x);
    if (sym & 4) x = Transpose8x8Bits(x);
    return x;
}

static inline int D4MapSq(int sym, int sq) {
    int r = sq >> 3, c = sq & 7;
    if (sym & 1) c = 7 - c;
    if (sym & 2) r = 7 - r;
    if (sym & 4) std::swap(r, c);
    return (r << 3) | c;
}

static inline int D4InvSq(int sym, int csq) {
    int r = csq >> 3, c = csq & 7;
    if (sym & 4) std::swap(r, c);
    if (sym & 2) r = 7 - r;
    if (sym & 1) c = 7 - c;
    return (r << 3) | c;
}

struct Othello8State {
    uint64_t my            = 0;
    uint64_t opp           = 0;
    bool     black_to_move = true;
    bool     passed_last   = false;

    static Othello8State Initial() {
        Othello8State s;
        // Standard Othello opening: d4=W(27), e4=B(28), d5=B(35), e5=W(36)
        s.my            = (1ULL << 28) | (1ULL << 35);
        s.opp           = (1ULL << 27) | (1ULL << 36);
        s.black_to_move = true;
        s.passed_last   = false;
        return s;
    }

    bool operator==(const Othello8State& o) const {
        return my == o.my && opp == o.opp && black_to_move == o.black_to_move &&
               passed_last == o.passed_last;
    }

    uint64_t LegalMask()  const { return LegalMovesBitboard(my, opp); }
    uint64_t EmptyMask()  const { return ~(my | opp); }
    int      EmptyCount() const { return __builtin_popcountll(EmptyMask()); }
    int      MyCount()    const { return __builtin_popcountll(my); }
    int      OppCount()   const { return __builtin_popcountll(opp); }
    int      BlackCount() const { return black_to_move ? MyCount() : OppCount(); }
    int      WhiteCount() const { return black_to_move ? OppCount() : MyCount(); }

    bool IsTerminal() const {
        if ((my | opp) == ~0ULL || my == 0 || opp == 0) return true;
        if (LegalMask() != 0) return false;
        return LegalMovesBitboard(opp, my) == 0;
    }

    Othello8State Apply(int sq) const {
        if ((my & opp) != 0) {
            throw std::invalid_argument("Othello8State::Apply: overlapping my/opp bitboards");
        }
        if (sq < -1 || sq >= 64) {
            throw std::invalid_argument("Othello8State::Apply: square " + std::to_string(sq) +
                                        " out of range [-1, 63]");
        }
        Othello8State nxt;
        nxt.black_to_move = !black_to_move;
        if (sq == -1) {
            if (LegalMask() != 0) {
                throw std::invalid_argument("Othello8State::Apply: pass (-1) only allowed when no legal move exists");
            }
            if (LegalMovesBitboard(opp, my) == 0) {
                throw std::invalid_argument("Othello8State::Apply: ambiguous pass in terminal position");
            }
            nxt.my          = opp;
            nxt.opp         = my;
            nxt.passed_last = true;
            return nxt;
        }
        const uint64_t bit = 1ULL << sq;
        if (((my | opp) & bit) != 0) {
            throw std::invalid_argument("Othello8State::Apply: square " + std::to_string(sq) + " is occupied");
        }
        const uint64_t fl = FlipsBitboard(my, opp, sq);
        if (fl == 0) {
            throw std::invalid_argument("Othello8State::Apply: illegal move at square " + std::to_string(sq));
        }
        nxt.my          = opp & ~fl;
        nxt.opp         = my | bit | fl;
        nxt.passed_last = false;
        return nxt;
    }

    int FinalDiscDiff() const {
        const int mc = MyCount(), oc = OppCount();
        if (mc > oc) return 64 - 2 * oc;
        if (oc > mc) return 2 * mc - 64;
        return 0;
    }
};

struct PolicyValue {
    std::array<float, 64> probs{};
    float value = 0.0f;
};

static inline std::string SquareToCoord(int sq) {
    if (sq < 0 || sq >= 64) return "pass";
    std::string out(2, ' ');
    out[0] = static_cast<char>('a' + (sq & 7));
    out[1] = static_cast<char>('1' + (sq >> 3));
    return out;
}

static inline int CoordToSquare(const std::string& coord) {
    if (coord == "pass" || coord == "PASS" || coord == "--") return -1;
    if (coord.size() != 2) return -2;
    const char c0 = static_cast<char>(std::tolower(static_cast<unsigned char>(coord[0])));
    const char c1 = coord[1];
    if (c0 < 'a' || c0 > 'h' || c1 < '1' || c1 > '8') return -2;
    return (c1 - '1') * 8 + (c0 - 'a');
}

static inline Othello8State ParseBoard64(const std::string& raw, bool black_to_move) {
    if (raw.empty()) {
        throw std::invalid_argument("ParseBoard64: empty board string");
    }
    std::string s;
    s.reserve(64);
    for (size_t i = 0; i < raw.size(); ++i) {
        const char c = raw[i];
        if (c == '/' || c == '|' || std::isspace(static_cast<unsigned char>(c))) {
            // Formatting separators are allowed only between complete ranks.
            if (s.empty() || s.size() >= 64 || (s.size() % 8) != 0) {
                throw std::invalid_argument("ParseBoard64: misplaced row separator or whitespace");
            }
            continue;
        }
        s.push_back(c);
        if (s.size() > 64) {
            throw std::invalid_argument("ParseBoard64: expected exactly 64 squares, got extra characters");
        }
    }
    if (s.size() != 64) {
        throw std::invalid_argument("ParseBoard64: expected 64 board squares (X/O/.), got " +
                                    std::to_string(s.size()));
    }
    uint64_t blk = 0, wht = 0;
    for (int sq = 0; sq < 64; ++sq) {
        const char ch = static_cast<char>(std::toupper(static_cast<unsigned char>(s[size_t(sq)])));
        if (ch == 'X')      blk |= (1ULL << sq);
        else if (ch == 'O') wht |= (1ULL << sq);
        else if (ch == '.') { /* empty */ }
        else {
            throw std::invalid_argument(std::string("ParseBoard64: invalid board character '") + s[size_t(sq)] +
                                        "' (expected X/O/.)");
        }
    }
    if ((blk & wht) != 0) {
        throw std::invalid_argument("ParseBoard64: overlapping X/O pieces");
    }
    if (blk == 0 || wht == 0) {
        throw std::invalid_argument("ParseBoard64: board must contain both X and O pieces (not playable)");
    }
    if (__builtin_popcountll(blk) + __builtin_popcountll(wht) < 4) {
        throw std::invalid_argument("ParseBoard64: board has fewer than 4 discs (not a legal Othello position)");
    }
    Othello8State st;
    st.black_to_move = black_to_move;
    st.my  = black_to_move ? blk : wht;
    st.opp = black_to_move ? wht : blk;
    st.passed_last = false;
    return st;
}

static inline std::string FormatBoard64(const Othello8State& s) {
    const uint64_t blk = s.black_to_move ? s.my : s.opp;
    const uint64_t wht = s.black_to_move ? s.opp : s.my;
    std::string out(64, '.');
    for (int sq = 0; sq < 64; ++sq) {
        const uint64_t b = 1ULL << sq;
        if (blk & b) out[size_t(sq)] = 'X';
        else if (wht & b) out[size_t(sq)] = 'O';
    }
    return out;
}

static inline std::string FormatOthello8BoardAscii(const Othello8State& s, int highlight_sq = -1) {
    const uint64_t blk = s.black_to_move ? s.my : s.opp;
    const uint64_t wht = s.black_to_move ? s.opp : s.my;
    const uint64_t leg = s.LegalMask();
    std::ostringstream oss;
    oss << "    a b c d e f g h\n"
        << "  +-----------------+\n";
    for (int r = 0; r < 8; ++r) {
        oss << (r + 1) << " | ";
        for (int c = 0; c < 8; ++c) {
            const int sq = (r << 3) | c;
            const uint64_t b = 1ULL << sq;
            char ch = '.';
            if (blk & b)      ch = (sq == highlight_sq) ? 'x' : 'X';
            else if (wht & b) ch = (sq == highlight_sq) ? 'o' : 'O';
            else if (leg & b) ch = '*';
            oss << ch << ' ';
        }
        oss << "| " << (r + 1) << "\n";
    }
    oss << "  +-----------------+\n"
        << "    a b c d e f g h   Black(X)=" << s.BlackCount()
        << "  White(O)=" << s.WhiteCount()
        << "  Empty=" << s.EmptyCount()
        << " | Turn: " << (s.black_to_move ? "Black(X)" : "White(O)") << "\n";
    return oss.str();
}

static inline uint64_t PerftOthello8(const Othello8State& s, int depth) {
    if (depth < 0) {
        throw std::invalid_argument("PerftOthello8: negative depth " + std::to_string(depth));
    }
    if ((s.my & s.opp) != 0) {
        throw std::invalid_argument("PerftOthello8: overlapping my/opp bitboards");
    }
    if (depth == 0) return 1ULL;
    const uint64_t leg = s.LegalMask();
    if (!leg) {
        if (LegalMovesBitboard(s.opp, s.my) == 0) return 1ULL;
        return PerftOthello8(s.Apply(-1), depth - 1);
    }
    uint64_t nodes = 0;
    uint64_t m = leg;
    while (m) {
        const int sq = __builtin_ctzll(m);
        m &= m - 1;
        nodes += PerftOthello8(s.Apply(sq), depth - 1);
    }
    return nodes;
}

template <class Rng>
static inline int PickRandomMove(const Othello8State& s, Rng& rng) {
    uint64_t leg = s.LegalMask();
    if (!leg) return -1;
    int mvs[36], nm = 0;
    while (leg) { mvs[nm++] = __builtin_ctzll(leg); leg &= leg - 1; }
    return mvs[rng() % nm];
}

}  // namespace marsv4::othello8
