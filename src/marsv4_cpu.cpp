// =============================================================================
// Mars v4 — Pure C++20 CPU Reference Evaluator & CLI (Zero CUDA / Zero nvcc)
// Supports: test, eval, bench, play
// =============================================================================
#include "othello8.h"
#include "marsv4_cpu_ref.h"
#include "mp2s_optimizer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace marsv4::othello8;
using namespace marsv4::cpu;

static void PrintUsage() {
    std::printf(
        "Mars v4 Pure-CPU Reference Evaluator (C++20 / AVX2, no CUDA required)\n"
        "Usage:\n"
        "  ./marsv4_cpu test  [--ckpt weights/marsv4_champion.mars] [--probe data/othello8_val_probe_400.bin] [--full]\n"
        "  ./marsv4_cpu eval  [--board <64-char X/O/.>] [--turn B|W] [--ckpt weights/marsv4_champion.mars]\n"
        "  ./marsv4_cpu bench [--ckpt weights/marsv4_champion.mars] [--probe data/othello8_val_probe_400.bin] [--iters 200]\n"
        "  ./marsv4_cpu play  [--human black|white] [--ckpt weights/marsv4_champion.mars]\n");
}

static int RunCpuTests(const std::string& ckpt_path, const std::string& probe_path, bool full_probe) {
    bool ok = true;
    std::printf("================================================================================\n");
    std::printf("MARS v4 PURE-CPU VERIFICATION SUITE\n");

    // 1. SWAR bitboard movegen & Perft(1..5)
    {
        static constexpr uint64_t kPerftRef[5] = {4ULL, 12ULL, 56ULL, 244ULL, 1396ULL};
        const Othello8State init = Othello8State::Initial();
        bool perft_ok = true;
        for (int d = 1; d <= 5; ++d) {
            const uint64_t got = PerftOthello8(init, d);
            if (got != kPerftRef[d - 1]) perft_ok = false;
        }
        std::printf("  [1/5 Bitboard & Perft 1..5 ] 4, 12, 56, 244, 1396 -> [%s]\n", perft_ok ? "PASS" : "FAIL");
        ok = ok && perft_ok;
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

    // 4. Exact D4 Equivariance on CpuV4Model
    {
        std::mt19937 rng(20261225u);
        Othello8State s = Othello8State::Initial();
        for (int k = 0; k < 18 && !s.IsTerminal(); ++k) s = s.Apply(PickRandomMove(s, rng));
        float mar0 = 0.0f, lgs0[65]{};
        CpuV4Model::DumpTap t0{nullptr, nullptr, nullptr, nullptr, nullptr, &mar0, lgs0};
        const PolicyValue pv0 = model.Eval(s, 1.0f, &t0);
        double max_dv = 0.0, max_dm = 0.0, max_dl = 0.0;
        for (int sym = 1; sym < 8; ++sym) {
            Othello8State st = s;
            st.my  = D4MapMask(sym, s.my);
            st.opp = D4MapMask(sym, s.opp);
            float mar1 = 0.0f, lgs1[65]{};
            CpuV4Model::DumpTap t1{nullptr, nullptr, nullptr, nullptr, nullptr, &mar1, lgs1};
            const PolicyValue pv1 = model.Eval(st, 1.0f, &t1);
            max_dv = std::max(max_dv, std::fabs(double(pv0.value) - double(pv1.value)));
            max_dm = std::max(max_dm, std::fabs(double(mar0) - double(mar1)));
            for (int sq = 0; sq < 64; ++sq) {
                const int msq = D4MapSq(sym, sq);
                max_dl = std::max(max_dl, std::fabs(double(lgs0[sq]) - double(lgs1[msq])));
            }
        }
        const bool pass = (max_dv < 1e-4 && max_dm < 1e-4 && max_dl < 1e-3);
        std::printf("  [4/5 Exact D4 Equivariance ] max|dV|=%.2e max|dM|=%.2e max|dLogit|=%.2e -> [%s]\n",
                    max_dv, max_dm, max_dl, pass ? "PASS" : "FAIL");
        ok = ok && pass;
    }

    // 5. Probe-400 CPU FP32 + Bit-Accurate Q1.15/INT8 Parity
    {
        std::ifstream f(probe_path);
        if (f.good()) {
            auto probe = LoadTier1(probe_path);
            const int n_eval = full_probe ? int(probe.size()) : std::min<int>(32, int(probe.size()));
            std::vector<Tier1Sample> sub(probe.begin(), probe.begin() + n_eval);
            auto qres = RunQ15ParityV4(model.sp, model.P, sub);
            const bool pass = (qres.valid && qres.leg_fp32 >= 99.0 && qres.leg_int8 >= 99.0 && qres.max_norm_err < 1e-3);
            std::printf("  [5/5 CPU Q1.15/INT8 Probe  ] n=%d Leg=%.1f%% MAE(FP32/Q1.15/INT8)=%.3f/%.3f/%.3f -> [%s]\n",
                        n_eval, qres.leg_fp32, qres.mae_fp32, qres.mae_q15, qres.mae_int8, pass ? "PASS" : "FAIL");
            ok = ok && pass;
        } else {
            std::printf("  [5/5 CPU Q1.15/INT8 Probe  ] skipped (probe file not found: %s)\n", probe_path.c_str());
        }
    }
    std::printf("================================================================================\n");
    std::printf("OVERALL: %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    InitHostGeoTables();
    if (argc < 2) { PrintUsage(); return 0; }
    std::string cmd = argv[1];
    std::string ckpt = "weights/marsv4_champion.mars";
    std::string probe = "data/othello8_val_probe_400.bin";
    std::string board_str = "";
    std::string turn_str = "B";
    std::string human_str = "black";
    int iters = 200;
    bool full_probe = false;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--ckpt" || a == "-c") && i + 1 < argc) ckpt = argv[++i];
        else if ((a == "--probe" || a == "--val") && i + 1 < argc) probe = argv[++i];
        else if (a == "--board" && i + 1 < argc) board_str = argv[++i];
        else if (a == "--turn" && i + 1 < argc) turn_str = argv[++i];
        else if (a == "--human" && i + 1 < argc) human_str = argv[++i];
        else if (a == "--iters" && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
        else if (a == "--full") full_probe = true;
        else if (a == "--help" || a == "-h") { PrintUsage(); return 0; }
    }

    if (cmd == "test") return RunCpuTests(ckpt, probe, full_probe);

    CpuV4Model model;
    model.Load(ckpt);

    if (cmd == "eval") {
        const bool blk = !(turn_str == "W" || turn_str == "w" || turn_str == "white" || turn_str == "O");
        Othello8State s = board_str.empty() ? Othello8State::Initial() : ParseBoard64(board_str, blk);
        float mar = 0.0f, logits[65]{};
        CpuV4Model::DumpTap tap{nullptr, nullptr, nullptr, nullptr, nullptr, &mar, logits};
        const auto t0 = std::chrono::steady_clock::now();
        const PolicyValue pv = model.Eval(s, 1.0f, &tap);
        const double ms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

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
        auto val = LoadTier1(probe);
        const int N = int(val.size());
        if (N == 0) {
            std::fprintf(stderr, "No probe positions in %s\n", probe.c_str());
            return 1;
        }
        const auto t0 = std::chrono::steady_clock::now();
        int leg_ok = 0, t1 = 0, nr = 0, vs_ok = 0, vn = 0;
        double mae = 0.0;
        for (int i = 0; i < N; ++i) {
            Othello8State st; st.my = val[i].my; st.opp = val[i].opp; st.black_to_move = true;
            float lgs[65]{};
            CpuV4Model::DumpTap tap{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, lgs};
            auto pv = model.Eval(st, 1.0f, &tap);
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
        Othello8State init = Othello8State::Initial();
        const auto t1s = std::chrono::steady_clock::now();
        volatile float sink = 0.0f;
        for (int it = 0; it < iters; ++it) sink += model.Eval(init).value;
        const double ms_single = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t1s).count();
        (void)sink;
        std::printf("Mars v4 CPU Benchmark [%s | %d params = %.2f KB Q1.15 / %.2f KB INT8]\n",
                    model.sp.name.c_str(), model.sp.total_params,
                    model.sp.total_params * 2.0 / 1024.0, model.sp.total_params / 1024.0);
        std::printf("  Probe-%d: Leg=%.1f%% Top1=%.1f%% Near=%.1f%% ValS=%.1f%% MAE=%.4f (%.2f ms/bd)\n",
                    N, 100.0 * leg_ok / N, 100.0 * t1 / N, 100.0 * nr / N,
                    100.0 * vs_ok / std::max(1, vn), mae / N, ms_probe / N);
        std::printf("  1-Core AVX2 Latency: %.3f ms/board (%.1f boards/s)\n",
                    ms_single / iters, 1000.0 * iters / ms_single);
        return 0;
    }

    if (cmd == "play") {
        const bool human_black = !(human_str == "white" || human_str == "W" || human_str == "w");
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
