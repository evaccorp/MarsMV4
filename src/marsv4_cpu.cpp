// =============================================================================
// Mars v4 — Pure C++20 CPU Reference Evaluator & CLI (Zero CUDA / Zero nvcc)
// Supports: test, eval, bench, play
// =============================================================================
#include "othello8.h"
#include "marsv4_cpu_ref.h"
#include "mp2s_optimizer.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace marsv4::othello8;
using namespace marsv4::cpu;

static void PrintUsage() {
    std::printf(
        "Mars v4 Pure-CPU Reference Evaluator (C++20 / AVX2, no CUDA required)\n"
        "Usage:\n"
        "  ./marsv4_cpu test  [--ckpt weights/marsv4_champion.mars] [--probe data/othello8_val_probe_400.bin] [--full]\n"
        "                      (default: full probe; fail-closed gate requires >=400 boards)\n"
        "  ./marsv4_cpu eval  [--board <64-char X/O/.>] [--turn B|W] [--ckpt weights/marsv4_champion.mars]\n"
        "  ./marsv4_cpu bench [--ckpt weights/marsv4_champion.mars] [--probe data/othello8_val_probe_400.bin] [--iters 200]\n"
        "  ./marsv4_cpu play  [--human black|white] [--ckpt weights/marsv4_champion.mars]\n");
}

// -----------------------------------------------------------------------------
// CLI argument & probe validation helpers
// -----------------------------------------------------------------------------
static std::string LowerAscii(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    return out;
}

static bool ParseTurnFlag(const std::string& raw) {
    const std::string s = LowerAscii(raw);
    if (s == "b" || s == "black" || s == "x") return true;
    if (s == "w" || s == "white" || s == "o") return false;
    throw std::invalid_argument("Invalid --turn value '" + raw + "' (expected B or W)");
}

static bool ParseHumanFlag(const std::string& raw) {
    const std::string s = LowerAscii(raw);
    if (s == "black" || s == "b" || s == "x") return true;
    if (s == "white" || s == "w" || s == "o") return false;
    throw std::invalid_argument("Invalid --human value '" + raw + "' (expected black or white)");
}

static int ParsePositiveIntFlag(const std::string& flag, const std::string& raw) {
    if (raw.empty()) {
        throw std::invalid_argument("Missing value for " + flag);
    }
    for (char c : raw) {
        if (c < '0' || c > '9') {
            throw std::invalid_argument("Invalid value for " + flag + ": '" + raw + "' (expected positive integer)");
        }
    }
    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(raw.c_str(), &end, 10);
    if (errno == ERANGE || end == raw.c_str() || *end != '\0' || v <= 0 || v > INT_MAX) {
        throw std::invalid_argument("Invalid value for " + flag + ": '" + raw + "' (expected positive integer)");
    }
    return static_cast<int>(v);
}

static Othello8State DefaultInitialStateForTurn(bool black_to_move) {
    Othello8State s = Othello8State::Initial();
    if (!black_to_move) {
        std::swap(s.my, s.opp);
        s.black_to_move = false;
    }
    return s;
}

static std::vector<Tier1Sample> LoadProbeChecked(const std::string& path) {
    if (path.empty()) {
        throw std::invalid_argument("Probe path is empty");
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("Cannot open probe file: " + path);
    }
    f.seekg(0, std::ios::end);
    const std::streamoff size_off = f.tellg();
    if (size_off < 0) {
        throw std::runtime_error("Cannot determine probe file size: " + path);
    }
    const uint64_t file_size = static_cast<uint64_t>(size_off);
    static constexpr uint64_t kHeaderBytes = 16;
    if (file_size < kHeaderBytes) {
        throw std::runtime_error("Probe file is shorter than the 16-byte header: " + path);
    }
    f.seekg(0, std::ios::beg);
    uint32_t hdr[4]{};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!f || f.gcount() != static_cast<std::streamsize>(sizeof(hdr))) {
        throw std::runtime_error("Failed to read probe header: " + path);
    }
    static constexpr uint32_t kProbeMagic = 0x38544F53u;  // "SOT8"
    static constexpr uint32_t kProbeVersion = 1u;
    if (hdr[0] != kProbeMagic) {
        throw std::runtime_error("Bad probe magic in " + path + " (expected SOT8)");
    }
    if (hdr[1] != kProbeVersion) {
        throw std::runtime_error("Unsupported probe version " + std::to_string(hdr[1]) + " in " + path);
    }
    if (hdr[3] != static_cast<uint32_t>(sizeof(Tier1Sample))) {
        throw std::runtime_error("Probe record size mismatch in " + path + ": header " +
                                 std::to_string(hdr[3]) + ", expected " +
                                 std::to_string(sizeof(Tier1Sample)));
    }
    const uint64_t count = hdr[2];
    if (count == 0) {
        throw std::runtime_error("Probe contains zero boards: " + path);
    }
    if (count > 1'000'000ULL) {
        throw std::runtime_error("Probe row count is implausibly large: " +
                                 std::to_string(count) + " in " + path);
    }
    const uint64_t expected_size = kHeaderBytes + count * static_cast<uint64_t>(hdr[3]);
    if (file_size != expected_size) {
        throw std::runtime_error("Probe file size mismatch in " + path + ": expected " +
                                 std::to_string(expected_size) + " bytes, got " +
                                 std::to_string(file_size) + " (truncated or trailing data)");
    }
    std::vector<Tier1Sample> out = LoadTier1(path);
    if (out.size() != static_cast<size_t>(count)) {
        throw std::runtime_error("Probe loader returned " + std::to_string(out.size()) +
                                 " rows, expected " + std::to_string(count) + ": " + path);
    }
    for (size_t i = 0; i < out.size(); ++i) {
        const Tier1Sample& s = out[i];
        const std::string row = std::to_string(i);
        if (s.my == 0 || s.opp == 0 || (s.my & s.opp) != 0) {
            throw std::runtime_error("Invalid probe board at row " + row + " in " + path);
        }
        const uint64_t legal = LegalMovesBitboard(s.my, s.opp);
        if (legal == 0 || s.legal_mask != legal) {
            throw std::runtime_error("Invalid probe legal mask at row " + row + " in " + path);
        }
        if (s.best_sq >= 64 || (legal & (1ULL << s.best_sq)) == 0 ||
            (s.near_mask & (1ULL << s.best_sq)) == 0 || (s.near_mask & ~legal) != 0) {
            throw std::runtime_error("Invalid probe best/near mask at row " + row + " in " + path);
        }
        if (static_cast<int>(s.empty_cnt) != 64 - __builtin_popcountll(s.my | s.opp)) {
            throw std::runtime_error("Invalid probe empty count at row " + row + " in " + path);
        }
        if (!std::isfinite(s.value) || std::fabs(s.value) > 1.000001f) {
            throw std::runtime_error("Invalid probe value at row " + row + " in " + path);
        }
        double psum = 0.0;
        for (int k = 0; k < 65; ++k) {
            const float p = s.policy[k];
            if (!std::isfinite(p) || p < -1e-6f || p > 1.000001f) {
                throw std::runtime_error("Invalid probe policy at row " + row + " in " + path);
            }
            psum += double(p);
        }
        if (!std::isfinite(psum) || std::fabs(psum - 1.0) > 1e-3) {
            throw std::runtime_error("Probe policy does not sum to 1 at row " + row + " in " + path);
        }
    }
    return out;
}

static bool ProbeGatePasses(const Q15ParityRes& r, int n_eval, bool full_probe,
                            std::string* reason = nullptr) {
    auto fail = [&](const std::string& msg) {
        if (reason) *reason = msg;
        return false;
    };
    const int min_n = full_probe ? 400 : 32;
    if (!r.valid) return fail("qres.valid is false");
    if (n_eval < min_n) {
        return fail("n=" + std::to_string(n_eval) + " is below required minimum " + std::to_string(min_n));
    }
    const std::pair<const char*, double> metrics[] = {
        {"leg_fp32", r.leg_fp32}, {"top1_fp32", r.top1_fp32}, {"near_fp32", r.near_fp32},
        {"vals_fp32", r.vals_fp32}, {"mae_fp32", r.mae_fp32},
        {"leg_q15", r.leg_q15}, {"top1_q15", r.top1_q15}, {"mae_q15", r.mae_q15},
        {"max_norm_err", r.max_norm_err},
        {"leg_int8", r.leg_int8}, {"top1_int8", r.top1_int8}, {"mae_int8", r.mae_int8},
    };
    for (const auto& m : metrics) {
        if (!std::isfinite(m.second)) {
            return fail(std::string(m.first) + " is non-finite");
        }
    }
    auto in_range = [](double v, double lo, double hi) { return v >= lo && v <= hi; };
    if (!in_range(r.leg_fp32, 0.0, 100.0) || !in_range(r.top1_fp32, 0.0, 100.0) ||
        !in_range(r.near_fp32, 0.0, 100.0) || !in_range(r.vals_fp32, 0.0, 100.0) ||
        !in_range(r.leg_q15, 0.0, 100.0) || !in_range(r.top1_q15, 0.0, 100.0) ||
        !in_range(r.leg_int8, 0.0, 100.0) || !in_range(r.top1_int8, 0.0, 100.0)) {
        return fail("percentage metric out of range [0,100]");
    }
    if (!in_range(r.mae_fp32, 0.0, 2.0) || !in_range(r.mae_q15, 0.0, 2.0) ||
        !in_range(r.mae_int8, 0.0, 2.0)) {
        return fail("MAE out of range [0,2]");
    }
    if (!in_range(r.max_norm_err, 0.0, 1e-3)) {
        return fail("max_norm_err out of range [0,1e-3]");
    }
    if (r.leg_fp32 < 99.0 || r.leg_q15 < 99.0 || r.leg_int8 < 99.0) {
        return fail("legality below 99%");
    }
    if (r.top1_fp32 < 40.0 || r.top1_q15 < 40.0 || r.top1_int8 < 40.0) {
        return fail("Top1 below 40%");
    }
    if (r.near_fp32 < 60.0) return fail("Near below 60%");
    if (r.vals_fp32 < 90.0) return fail("ValS below 90%");
    if (r.mae_fp32 > 0.40 || r.mae_q15 > 0.40 || r.mae_int8 > 0.40) {
        return fail("MAE above 0.40");
    }
    if (reason) reason->clear();
    return true;
}

static int RunCpuTests(const std::string& ckpt_path, const std::string& probe_path, bool full_probe) {
    bool ok = true;
    std::printf("================================================================================\n");
    std::printf("MARS v4 PURE-CPU VERIFICATION SUITE\n");

    // 1. SWAR bitboard movegen, Perft(1..9), and Othello8 API validation
    {
        static constexpr uint64_t kPerftRef[9] = {
            4ULL, 12ULL, 56ULL, 244ULL, 1396ULL,
            8200ULL, 55092ULL, 390216ULL, 3005288ULL
        };
        const Othello8State init = Othello8State::Initial();
        bool perft_ok = true;
        for (int d = 1; d <= 9; ++d) {
            const uint64_t got = PerftOthello8(init, d);
            if (got != kPerftRef[d - 1]) {
                std::printf("  [1/5 Perft depth %d] got %llu expected %llu -> [FAIL]\n", d,
                            static_cast<unsigned long long>(got),
                            static_cast<unsigned long long>(kPerftRef[d - 1]));
                perft_ok = false;
            }
        }
        if (PerftOthello8(init, 0) != 1ULL) perft_ok = false;

        bool api_ok = true;
        bool parse_ok = true;
        auto expect_invalid_argument = [&](auto&& fn, const char* what, bool& flag) {
            try {
                fn();
                std::printf("  [1/5 API] expected std::invalid_argument for %s\n", what);
                flag = false;
            } catch (const std::invalid_argument&) {
            } catch (...) {
                std::printf("  [1/5 API] wrong exception type for %s\n", what);
                flag = false;
            }
        };

        // Apply() validation: range, occupied, illegal, pass with legal moves, terminal pass.
        expect_invalid_argument([&] { (void)init.Apply(-2); }, "Apply(-2) out of range", api_ok);
        expect_invalid_argument([&] { (void)init.Apply(64); }, "Apply(64) out of range", api_ok);
        expect_invalid_argument([&] { (void)init.Apply(27); }, "Apply occupied square", api_ok);
        expect_invalid_argument([&] { (void)init.Apply(0); }, "Apply illegal square", api_ok);
        expect_invalid_argument([&] { (void)init.Apply(-1); }, "Apply pass with legal moves", api_ok);

        const uint64_t init_leg = init.LegalMask();
        if (init_leg == 0) {
            api_ok = false;
        } else {
            const int legal_sq = __builtin_ctzll(init_leg);
            const Othello8State moved = init.Apply(legal_sq);
            if (moved.black_to_move || moved.passed_last || moved == init) api_ok = false;
        }
        {
            Othello8State same_board = init;
            same_board.passed_last = !init.passed_last;
            if (same_board == init) api_ok = false;  // equality must include passed_last
        }

        // Pass state: current side has no legal move, opponent has 3 legal moves.
        Othello8State pass_state;
        pass_state.my = 0x00001018180C0200ULL;
        pass_state.opp = 0x000000000000081CULL;
        pass_state.black_to_move = true;
        pass_state.passed_last = false;
        if (pass_state.IsTerminal() || pass_state.LegalMask() != 0) api_ok = false;
        const uint64_t opp_leg = LegalMovesBitboard(pass_state.opp, pass_state.my);
        if (opp_leg == 0) api_ok = false;
        if (PerftOthello8(pass_state, 1) != 1ULL) api_ok = false;
        if (PerftOthello8(pass_state, 2) != static_cast<uint64_t>(__builtin_popcountll(opp_leg))) {
            api_ok = false;
        }
        const Othello8State passed = pass_state.Apply(-1);
        if (!passed.passed_last || passed.my != pass_state.opp || passed.opp != pass_state.my ||
            passed.black_to_move != !pass_state.black_to_move) {
            api_ok = false;
        }

        // Terminal full board: Perft counts one leaf and pass/moves are rejected.
        Othello8State terminal;
        terminal.my = 0x5555555555555555ULL;
        terminal.opp = ~terminal.my;
        terminal.black_to_move = true;
        terminal.passed_last = false;
        if (!terminal.IsTerminal()) api_ok = false;
        if (PerftOthello8(terminal, 5) != 1ULL) api_ok = false;
        expect_invalid_argument([&] { (void)terminal.Apply(-1); }, "Apply(-1) terminal pass", api_ok);
        expect_invalid_argument([&] { (void)terminal.Apply(__builtin_ctzll(terminal.opp)); },
                                "Apply occupied terminal square", api_ok);
        expect_invalid_argument([&] { (void)PerftOthello8(init, -1); }, "Perft negative depth", api_ok);

        // ParseBoard64 validation and round trip.
        const std::string init_str = FormatBoard64(init);
        try {
            const Othello8State parsed_b = ParseBoard64(init_str, true);
            const Othello8State parsed_w = ParseBoard64(init_str, false);
            if (!(parsed_b == init)) parse_ok = false;
            if (parsed_w.black_to_move || parsed_w.my != init.opp || parsed_w.opp != init.my) parse_ok = false;
            std::string rows;
            for (int r = 0; r < 8; ++r) {
                if (r) rows.push_back('/');
                rows.append(init_str, size_t(r * 8), 8);
            }
            if (!(ParseBoard64(rows, true) == init)) parse_ok = false;
        } catch (...) {
            parse_ok = false;
        }
        const std::string dots(64, '.');
        expect_invalid_argument([&] { (void)ParseBoard64("", true); }, "ParseBoard64 empty string", parse_ok);
        expect_invalid_argument([&] { (void)ParseBoard64("   ", true); }, "ParseBoard64 whitespace", parse_ok);
        expect_invalid_argument([&] { (void)ParseBoard64(dots, true); }, "ParseBoard64 empty board", parse_ok);
        expect_invalid_argument([&] { (void)ParseBoard64(std::string(63, '.'), true); }, "ParseBoard64 short", parse_ok);
        expect_invalid_argument([&] { (void)ParseBoard64(dots + ".", true); }, "ParseBoard64 extra char", parse_ok);
        expect_invalid_argument([&] { (void)ParseBoard64(init_str + "/", true); },
                                "ParseBoard64 trailing separator", parse_ok);
        expect_invalid_argument([&] { (void)ParseBoard64(std::string(64, 'X'), true); },
                                "ParseBoard64 one color", parse_ok);
        {
            std::string bad = init_str;
            bad[0] = 'Q';
            expect_invalid_argument([&] { (void)ParseBoard64(bad, true); }, "ParseBoard64 invalid char", parse_ok);
        }

        const bool pass = perft_ok && api_ok && parse_ok;
        std::printf("  [1/5 Bitboard/Perft 1..9 + API] %s (perft=%s api=%s parse=%s)\n",
                    pass ? "PASS" : "FAIL", perft_ok ? "ok" : "bad",
                    api_ok ? "ok" : "bad", parse_ok ? "ok" : "bad");
        ok = ok && pass;
    }

    // 2. Exact 12-FLOP dyadic halving on S^2: Phi(dt/2) o Phi(dt/2) == Phi(dt)
    {
        const double s0[3] = {0.2672612419124244, -0.5345224838248488, 0.8017837257372732};
        const double B[3]  = {0.75, -1.10, 0.42};
        double s_full[3], s_h1[3], s_h2[3];
        cybernetics::S2LlgDyadicF64(s0, B, 0.90, 0.45, 1.25, 0, s_full);
        cybernetics::S2LlgDyadicF64(s0, B, 0.90, 0.45, 1.25, 1, s_h1);
        cybernetics::S2LlgDyadicF64(s_h1, B, 0.90, 0.45, 1.25, 1, s_h2);
        double err = 0.0;
        for (int i = 0; i < 3; ++i) err = std::max(err, std::fabs(s_full[i] - s_h2[i]));
        // 128-loop S^2 unitarity check
        double sc[3] = {s0[0], s0[1], s0[2]}, sn[3];
        double max_norm_err = 0.0;
        for (int k = 0; k < 128; ++k) {
            cybernetics::S2LlgDyadicF64(sc, B, 0.90, 0.45, 1.25, 0, sn);
            const double nrm = std::sqrt(sn[0]*sn[0] + sn[1]*sn[1] + sn[2]*sn[2]);
            max_norm_err = std::max(max_norm_err, std::fabs(nrm - 1.0));
            sc[0] = sn[0]; sc[1] = sn[1]; sc[2] = sn[2];
        }
        const bool pass = (err < 1e-14 && max_norm_err < 1e-12);
        std::printf("  [2/5 S^2 Dyadic + Unitarity] halving_err=%.2e | 128-loop |norm-1|=%.2e -> [%s]\n",
                    err, max_norm_err, pass ? "PASS" : "FAIL");
        ok = ok && pass;
    }

    // 3. Checkpoint LOMG v11 load
    CpuV4Model model;
    model.Load(ckpt_path);
    {
        const bool pass = (model.sp.id == 4 && model.sp.total_params == 32666 &&
                           model.sp.K1 == 3 && model.sp.K2 == 6 && model.sp.Km == 4);
        std::printf("  [3/5 LOMG v11 Checkpoint   ] %s | %d params (%.2f KB Q1.15 / %.2f KB INT8) K=%d+%d+Km%d -> [%s]\n",
                    model.sp.name.c_str(), model.sp.total_params,
                    model.sp.total_params * 2.0 / 1024.0, model.sp.total_params / 1024.0,
                    model.sp.K1, model.sp.K2, model.sp.Km, pass ? "PASS" : "FAIL");
        ok = ok && pass;
    }

    // 4. D4 Equivariance on CpuV4Model across multiple asymmetric boards (NaN-aware)
    {
        std::vector<Othello8State> boards;
        const int target_plies[3] = {5, 17, 33};
        for (int bi = 0; bi < 3; ++bi) {
            bool added = false;
            for (unsigned attempt = 0; attempt < 8 && !added; ++attempt) {
                std::mt19937 rng(20261225u + unsigned(bi) * 1000u + attempt * 97u);
                Othello8State s = Othello8State::Initial();
                int played = 0;
                while (!s.IsTerminal() && played < target_plies[bi]) {
                    const uint64_t leg = s.LegalMask();
                    if (!leg) {
                        if (LegalMovesBitboard(s.opp, s.my) == 0) break;
                        s = s.Apply(-1);
                        continue;
                    }
                    s = s.Apply(PickRandomMove(s, rng));
                    ++played;
                }
                if (s.IsTerminal()) continue;
                bool asym = false;
                for (int sym = 1; sym < 8; ++sym) {
                    if (D4MapMask(sym, s.my) != s.my || D4MapMask(sym, s.opp) != s.opp) {
                        asym = true;
                        break;
                    }
                }
                if (asym) {
                    boards.push_back(s);
                    added = true;
                }
            }
        }
        bool finite_ok = true;
        double max_dv = 0.0, max_dm = 0.0, max_dl = 0.0;
        auto update_absmax = [&](double& mx, double v) {
            if (!std::isfinite(v)) {
                finite_ok = false;
                return;
            }
            if (v > mx) mx = v;
        };
        for (const Othello8State& s : boards) {
            float mar0 = 0.0f, lgs0[65]{};
            CpuV4Model::DumpTap t0{nullptr, nullptr, nullptr, nullptr, nullptr, &mar0, lgs0};
            const PolicyValue pv0 = model.Eval(s, 1.0f, &t0);
            if (!std::isfinite(pv0.value) || !std::isfinite(mar0) || !std::isfinite(lgs0[64])) {
                finite_ok = false;
            }
            for (int sq = 0; sq < 64; ++sq) {
                if (!std::isfinite(lgs0[sq]) || !std::isfinite(pv0.probs[size_t(sq)])) finite_ok = false;
            }
            for (int sym = 1; sym < 8; ++sym) {
                Othello8State st = s;
                st.my  = D4MapMask(sym, s.my);
                st.opp = D4MapMask(sym, s.opp);
                float mar1 = 0.0f, lgs1[65]{};
                CpuV4Model::DumpTap t1{nullptr, nullptr, nullptr, nullptr, nullptr, &mar1, lgs1};
                const PolicyValue pv1 = model.Eval(st, 1.0f, &t1);
                if (!std::isfinite(pv1.value) || !std::isfinite(mar1) || !std::isfinite(lgs1[64])) {
                    finite_ok = false;
                }
                for (int sq = 0; sq < 64; ++sq) {
                    if (!std::isfinite(lgs1[sq]) || !std::isfinite(pv1.probs[size_t(sq)])) finite_ok = false;
                }
                update_absmax(max_dv, std::fabs(double(pv0.value) - double(pv1.value)));
                update_absmax(max_dm, std::fabs(double(mar0) - double(mar1)));
                for (int sq = 0; sq < 64; ++sq) {
                    const int msq = D4MapSq(sym, sq);
                    update_absmax(max_dl, std::fabs(double(lgs0[sq]) - double(lgs1[msq])));
                }
            }
        }
        const bool pass = (boards.size() == 3 && finite_ok &&
                           max_dv < 1e-5 && max_dm < 1e-5 && max_dl < 1e-4);
        std::printf("  [4/5 D4 Equivariance x%zu   ] max|dV|=%.2e max|dM|=%.2e max|dLogit|=%.2e finite=%s -> [%s]\n",
                    boards.size(), max_dv, max_dm, max_dl, finite_ok ? "yes" : "NO",
                    pass ? "PASS" : "FAIL");
        ok = ok && pass;
    }

    // 5. Probe-400 FP64-simulated Q1.15/INT8 parity gate + local gate self-tests
    {
        Q15ParityRes base;
        base.valid = true;
        base.leg_fp32 = 100.0; base.top1_fp32 = 43.2; base.near_fp32 = 63.5;
        base.vals_fp32 = 93.9; base.mae_fp32 = 0.350;
        base.leg_q15 = 100.0; base.top1_q15 = 43.2; base.mae_q15 = 0.350;
        base.max_norm_err = 3e-5;
        base.leg_int8 = 100.0; base.top1_int8 = 42.8; base.mae_int8 = 0.349;

        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        bool gate_ok = true;
        gate_ok = gate_ok && ProbeGatePasses(base, 400, true);
        gate_ok = gate_ok && !ProbeGatePasses(base, 399, true);
        gate_ok = gate_ok && ProbeGatePasses(base, 32, false);
        gate_ok = gate_ok && !ProbeGatePasses(base, 31, false);
        {
            Q15ParityRes r = base;
            r.valid = false;
            gate_ok = gate_ok && !ProbeGatePasses(r, 400, true);
        }
        {
            double Q15ParityRes::* fields[] = {
                &Q15ParityRes::leg_fp32, &Q15ParityRes::top1_fp32, &Q15ParityRes::near_fp32,
                &Q15ParityRes::vals_fp32, &Q15ParityRes::mae_fp32,
                &Q15ParityRes::leg_q15, &Q15ParityRes::top1_q15, &Q15ParityRes::mae_q15,
                &Q15ParityRes::max_norm_err,
                &Q15ParityRes::leg_int8, &Q15ParityRes::top1_int8, &Q15ParityRes::mae_int8
            };
            for (double Q15ParityRes::* field : fields) {
                Q15ParityRes r = base;
                r.*field = nan;
                gate_ok = gate_ok && !ProbeGatePasses(r, 400, true);
                r = base;
                r.*field = inf;
                gate_ok = gate_ok && !ProbeGatePasses(r, 400, true);
            }
        }
        auto mutate_rejected = [&](auto&& fn) {
            Q15ParityRes r = base;
            fn(r);
            return !ProbeGatePasses(r, 400, true);
        };
        gate_ok = gate_ok &&
            mutate_rejected([](Q15ParityRes& r) { r.leg_fp32 = 98.0; }) &&
            mutate_rejected([](Q15ParityRes& r) { r.top1_fp32 = 39.9; }) &&
            mutate_rejected([](Q15ParityRes& r) { r.near_fp32 = 59.9; }) &&
            mutate_rejected([](Q15ParityRes& r) { r.vals_fp32 = 89.9; }) &&
            mutate_rejected([](Q15ParityRes& r) { r.mae_fp32 = 0.401; }) &&
            mutate_rejected([](Q15ParityRes& r) { r.leg_q15 = 98.0; }) &&
            mutate_rejected([](Q15ParityRes& r) { r.top1_q15 = 0.0; }) &&
            mutate_rejected([](Q15ParityRes& r) { r.mae_q15 = 0.401; }) &&
            mutate_rejected([](Q15ParityRes& r) { r.leg_int8 = 98.0; }) &&
            mutate_rejected([](Q15ParityRes& r) { r.top1_int8 = 0.0; }) &&
            mutate_rejected([](Q15ParityRes& r) { r.mae_int8 = 0.401; }) &&
            mutate_rejected([](Q15ParityRes& r) { r.max_norm_err = 2e-3; }) &&
            mutate_rejected([](Q15ParityRes& r) { r.leg_q15 = -1.0; }) &&
            mutate_rejected([](Q15ParityRes& r) { r.top1_int8 = 101.0; }) &&
            mutate_rejected([](Q15ParityRes& r) { r.mae_q15 = -0.01; }) &&
            mutate_rejected([](Q15ParityRes& r) { r.max_norm_err = -1e-6; });
        std::printf("  [5/5 FP64-simulated probe gate self-test] thresholds/NaN/Inf/n/all-arms -> [%s]\n",
                    gate_ok ? "PASS" : "FAIL");
        ok = ok && gate_ok;

        // Requested probe is mandatory: fail closed on missing/empty/truncated/invalid files.
        try {
            const auto probe = LoadProbeChecked(probe_path);
            const int n_eval = full_probe ? int(probe.size()) : std::min<int>(32, int(probe.size()));
            if (n_eval <= 0) throw std::runtime_error("Probe has no boards: " + probe_path);
            const std::vector<Tier1Sample> sub(probe.begin(), probe.begin() + n_eval);
            std::printf("  [5/5 FP64-simulated Q1.15/INT8 parity] RunQ15ParityV4 n=%d (%s; FP64 simulator, NOT FP32/INT8 runtime)\n",
                        n_eval, full_probe ? "full" : "partial");
            const auto qres = RunQ15ParityV4(model.sp, model.P, sub);
            std::string why;
            const bool pass = ProbeGatePasses(qres, n_eval, full_probe, &why);
            std::printf("  [5/5 FP64-simulated parity] n=%d Leg=%.1f/%.1f/%.1f%% Top1=%.1f/%.1f/%.1f%% Near=%.1f%% ValS=%.1f%% MAE=%.3f/%.3f/%.3f max_norm_err=%.2e -> [%s]\n",
                        n_eval, qres.leg_fp32, qres.leg_q15, qres.leg_int8,
                        qres.top1_fp32, qres.top1_q15, qres.top1_int8,
                        qres.near_fp32, qres.vals_fp32,
                        qres.mae_fp32, qres.mae_q15, qres.mae_int8, qres.max_norm_err,
                        pass ? "PASS" : "FAIL");
            if (!pass) std::printf("       probe gate failure: %s\n", why.c_str());
            ok = ok && pass;
        } catch (const std::exception& e) {
            std::printf("  [5/5 FP64-simulated Q1.15/INT8 parity] probe error: %s -> [FAIL]\n", e.what());
            std::fprintf(stderr, "Error: %s\n", e.what());
            ok = false;
        }
    }
    std::printf("================================================================================\n");
    std::printf("OVERALL: %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}

static int RunMain(int argc, char** argv) {
    // --help must work before geometry initialization or checkpoint access.
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            PrintUsage();
            return 0;
        }
    }
    if (argc < 2) { PrintUsage(); return 0; }

    const std::string cmd = argv[1];
    if (cmd != "test" && cmd != "eval" && cmd != "bench" && cmd != "play") {
        std::fprintf(stderr, "Error: unknown command '%s'\n", cmd.c_str());
        PrintUsage();
        return 1;
    }

    std::string ckpt = "weights/marsv4_champion.mars";
    std::string probe = "data/othello8_val_probe_400.bin";
    std::string board_str;
    bool board_provided = false;
    bool black_to_move = true;
    bool human_black = true;
    int iters = 200;
    bool full_probe = true;  // default: full 400-board probe (fail-closed gate)

    auto is_option_token = [](const std::string& v) {
        return v == "--ckpt" || v == "-c" || v == "--probe" || v == "--val" ||
               v == "--board" || v == "--turn" || v == "--human" || v == "--iters" ||
               v == "--full" || v == "--help" || v == "-h";
    };

    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto need_value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + a);
            const std::string v = argv[i + 1];
            if (is_option_token(v) || v.rfind("--", 0) == 0) {
                throw std::invalid_argument("Missing value for " + a);
            }
            ++i;
            return v;
        };
        if (a == "--ckpt" || a == "-c") {
            ckpt = need_value();
            if (ckpt.empty()) throw std::invalid_argument("Missing value for " + a);
        } else if (a == "--probe" || a == "--val") {
            probe = need_value();
            if (probe.empty()) throw std::invalid_argument("Missing value for " + a);
        } else if (a == "--board") {
            board_str = need_value();
            board_provided = true;
        } else if (a == "--turn") {
            black_to_move = ParseTurnFlag(need_value());
        } else if (a == "--human") {
            human_black = ParseHumanFlag(need_value());
        } else if (a == "--iters") {
            iters = ParsePositiveIntFlag(a, need_value());
        } else if (a == "--full") {
            full_probe = true;
        } else if (a == "--help" || a == "-h") {
            PrintUsage();
            return 0;
        } else {
            throw std::invalid_argument("Unknown flag or argument: '" + a + "'");
        }
    }

    // Validate an explicit board before any checkpoint/model work.
    Othello8State explicit_board;
    if (board_provided) {
        explicit_board = ParseBoard64(board_str, black_to_move);
    }

    // Host geometry tables must be initialized before Eval; --help returned above.
    InitHostGeoTables();

    if (cmd == "test") return RunCpuTests(ckpt, probe, full_probe);

    CpuV4Model model;
    model.Load(ckpt);

    if (cmd == "eval") {
        const Othello8State s = board_provided ? explicit_board : DefaultInitialStateForTurn(black_to_move);
        float mar = 0.0f, logits[65]{};
        CpuV4Model::DumpTap tap{nullptr, nullptr, nullptr, nullptr, nullptr, &mar, logits};
        const auto t0 = std::chrono::steady_clock::now();
        const PolicyValue pv = model.Eval(s, 1.0f, &tap);
        const double ms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!std::isfinite(pv.value) || !std::isfinite(mar)) {
            throw std::runtime_error("Non-finite model output in eval (value/margin)");
        }
        for (int sq = 0; sq < 64; ++sq) {
            if (!std::isfinite(pv.probs[size_t(sq)])) {
                throw std::runtime_error("Non-finite model policy in eval");
            }
        }

        uint64_t leg = s.LegalMask();
        std::vector<std::pair<float, int>> cands;
        while (leg) {
            int sq = __builtin_ctzll(leg); leg &= leg - 1;
            cands.emplace_back(pv.probs[size_t(sq)], sq);
        }
        std::sort(cands.begin(), cands.end(), [](auto a, auto b) { return a.first > b.first; });
        const int best_sq = cands.empty() ? -1 : cands[0].second;
        std::printf("%s", FormatOthello8BoardAscii(s).c_str());
        std::printf("Mode: CPU Reference (FP32 AVX2) | Time: %.3f ms\n", ms);
        std::printf("Best move: %s | Value: %+.4f (winrate %.1f%%) | Est. Margin: %+.1f discs\n",
                    SquareToCoord(best_sq).c_str(), pv.value, 50.0 * (1.0 + pv.value), 64.0f * mar);
        std::printf("Top moves:");
        for (size_t k = 0; k < std::min<size_t>(5, cands.size()); ++k) {
            std::printf(" %s(%.1f%%)", SquareToCoord(cands[k].second).c_str(), 100.0f * cands[k].first);
        }
        std::printf("\n");
        return 0;
    }

    if (cmd == "bench") {
        const auto val = LoadProbeChecked(probe);
        const int N = int(val.size());
        if (N <= 0) throw std::runtime_error("Probe has no boards: " + probe);
        if (iters <= 0) throw std::invalid_argument("Invalid --iters value");
        const auto t0 = std::chrono::steady_clock::now();
        int leg_ok = 0, t1 = 0, nr = 0, vs_ok = 0, vn = 0;
        double mae = 0.0;
        for (int i = 0; i < N; ++i) {
            Othello8State st; st.my = val[i].my; st.opp = val[i].opp; st.black_to_move = true;
            float lgs[65]{};
            CpuV4Model::DumpTap tap{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, lgs};
            const auto pv = model.Eval(st, 1.0f, &tap);
            if (!std::isfinite(pv.value)) {
                throw std::runtime_error("Non-finite model value on probe board " + std::to_string(i));
            }
            for (int sq = 0; sq < 64; ++sq) {
                if (!std::isfinite(pv.probs[size_t(sq)])) {
                    throw std::runtime_error("Non-finite model policy on probe board " + std::to_string(i));
                }
            }
            for (int k = 0; k < 65; ++k) {
                if (!std::isfinite(lgs[k])) {
                    throw std::runtime_error("Non-finite model logit on probe board " + std::to_string(i));
                }
            }
            const uint64_t leg = LegalMovesBitboard(st.my, st.opp);
            int rtop = int(std::max_element(lgs, lgs + 65) - lgs);
            if (leg ? (rtop < 64 && (leg & (1ULL << rtop))) : (rtop == 64)) ++leg_ok;
            int bsq = -1; float bp = -1.0f;
            for (int sq = 0; sq < 64; ++sq) if ((leg & (1ULL << sq)) && pv.probs[size_t(sq)] > bp) { bp = pv.probs[size_t(sq)]; bsq = sq; }
            if (bsq == val[i].best_sq) ++t1;
            if (bsq >= 0 && (val[i].near_mask & (1ULL << bsq))) ++nr;
            mae += std::fabs(double(pv.value) - val[i].value);
            if (std::fabs(val[i].value) >= 0.15) { ++vn; if ((pv.value > 0) == (val[i].value > 0)) ++vs_ok; }
        }
        const double ms_probe = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!std::isfinite(ms_probe)) throw std::runtime_error("Non-finite probe benchmark timing");
        Othello8State init = Othello8State::Initial();
        const auto t1s = std::chrono::steady_clock::now();
        volatile float sink = 0.0f;
        for (int it = 0; it < iters; ++it) {
            const auto pv_it = model.Eval(init);
            if (!std::isfinite(pv_it.value)) {
                throw std::runtime_error("Non-finite model value during latency benchmark");
            }
            sink += pv_it.value;
        }
        const double ms_single = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t1s).count();
        (void)sink;
        if (!std::isfinite(ms_single) || !(ms_single > 0.0)) {
            throw std::runtime_error("Invalid latency benchmark timing (non-positive elapsed time)");
        }
        const double leg_pct = 100.0 * double(leg_ok) / double(N);
        const double top1_pct = 100.0 * double(t1) / double(N);
        const double near_pct = 100.0 * double(nr) / double(N);
        const double vals_pct = vn > 0 ? 100.0 * double(vs_ok) / double(vn) : 0.0;
        const double mae_avg = mae / double(N);
        const double ms_per_board = ms_probe / double(N);
        const double ms_per_eval = ms_single / double(iters);
        const double boards_per_s = 1000.0 * double(iters) / ms_single;
        if (!std::isfinite(leg_pct) || !std::isfinite(top1_pct) || !std::isfinite(near_pct) ||
            !std::isfinite(vals_pct) || !std::isfinite(mae_avg) || !std::isfinite(ms_per_board) ||
            !std::isfinite(ms_per_eval) || !std::isfinite(boards_per_s)) {
            throw std::runtime_error("Non-finite benchmark metrics");
        }
        std::printf("Mars v4 CPU Benchmark [%s | %d params = %.2f KB Q1.15 / %.2f KB INT8]\n",
                    model.sp.name.c_str(), model.sp.total_params,
                    model.sp.total_params * 2.0 / 1024.0, model.sp.total_params / 1024.0);
        std::printf("  Probe-%d: Leg=%.1f%% Top1=%.1f%% Near=%.1f%% ValS=%.1f%% MAE=%.4f (%.2f ms/bd)\n",
                    N, leg_pct, top1_pct, near_pct, vals_pct, mae_avg, ms_per_board);
        std::printf("  1-Core AVX2 Latency: %.3f ms/board (%.1f boards/s)\n",
                    ms_per_eval, boards_per_s);
        return 0;
    }

    if (cmd == "play") {
        Othello8State s = Othello8State::Initial();
        int last_sq = -1;
        std::printf("Mars v4 Interactive Othello (CPU Policy Mode) | You play %s\n",
                    human_black ? "Black (X)" : "White (O)");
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
            } else {
                float mar = 0.0f;
                CpuV4Model::DumpTap tap{nullptr, nullptr, nullptr, nullptr, nullptr, &mar, nullptr};
                auto t0 = std::chrono::steady_clock::now();
                auto pv = model.Eval(s, 1.0f, &tap);
                double ms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                int best_sq = -1; float bp = -1.0f;
                uint64_t m = leg;
                while (m) {
                    int sq = __builtin_ctzll(m); m &= m - 1;
                    if (pv.probs[size_t(sq)] > bp) { bp = pv.probs[size_t(sq)]; best_sq = sq; }
                }
                std::printf("Mars v4 plays %s | val=%+.3f (margin %+.1fd) | prior=%.1f%% | %.2f ms (CPU)\n",
                            SquareToCoord(best_sq).c_str(), pv.value, 64.0f * mar, 100.0f * bp, ms);
                s = s.Apply(best_sq); last_sq = best_sq;
            }
        }
        std::printf("\n%sFinal Score: Black(X) %d - %d White(O)\n",
                    FormatOthello8BoardAscii(s, last_sq).c_str(), s.BlackCount(), s.WhiteCount());
        return 0;
    }

    PrintUsage();
    return 1;
}

int main(int argc, char** argv) {
    try {
        return RunMain(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    } catch (...) {
        std::fprintf(stderr, "Error: unknown fatal exception\n");
        return 1;
    }
}
