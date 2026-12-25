# =============================================================================
# Mars v4 — Apple Silicon (Metal 3.1 + ARM64 NEON) Build
# Self-contained inside mac/ (zero edits to src/ or Linux CUDA build).
# =============================================================================
CXX ?= clang++

# Auto-detect Homebrew libomp if installed; falls back cleanly to single-thread OpenMP-off if absent
LIBOMP_PREFIX := $(shell brew --prefix libomp 2>/dev/null || echo /opt/homebrew/opt/libomp)
ifneq ($(wildcard $(LIBOMP_PREFIX)/include/omp.h),)
  OMP_FLAGS := -Xpreprocessor -fopenmp -I$(LIBOMP_PREFIX)/include -L$(LIBOMP_PREFIX)/lib -lomp
else
  OMP_FLAGS :=
endif

COMMON_FLAGS := -O3 -std=c++20 -mcpu=native -I. -I../src $(OMP_FLAGS)
METAL_FLAGS  := $(COMMON_FLAGS) -fobjc-arc -framework Metal -framework Foundation

.PHONY: all cpu metal test test-cpu bench clean help

all: metal cpu

marsv4_metal_src.inc: marsv4_metal.metal
	xxd -i marsv4_metal.metal > $@

metal: marsv4_metal

marsv4_metal: marsv4_metal.mm marsv4_metal_src.inc exact_solver.h immintrin.h ../src/othello8.h ../src/marsv4_cpu_ref.h ../src/mp2s_optimizer.h
	$(CXX) $(METAL_FLAGS) marsv4_metal.mm -o $@

cpu: marsv4_cpu

marsv4_cpu: ../src/marsv4_cpu.cpp immintrin.h ../src/othello8.h ../src/marsv4_cpu_ref.h ../src/mp2s_optimizer.h
	$(CXX) $(COMMON_FLAGS) ../src/marsv4_cpu.cpp -o $@

test: marsv4_metal
	cd .. && ./mac/marsv4_metal test

test-cpu: marsv4_cpu
	cd .. && ./mac/marsv4_cpu test

bench: marsv4_metal
	cd .. && ./mac/marsv4_metal bench --movetime 50

clean:
	rm -f marsv4_metal marsv4_cpu marsv4_metal_src.inc

help:
	@echo "Apple Silicon Targets (run from mac/):"
	@echo "  make          Build ./marsv4_metal (Metal 3.1 + NEON) and ./marsv4_cpu"
	@echo "  make metal    Build ./marsv4_metal (Metal GPU-MCTS + NEON exact endgame solver)"
	@echo "  make cpu      Build ./marsv4_cpu (pure C++20/NEON CPU reference via mac/immintrin.h)"
	@echo "  make test     Run full CPU + Metal parity verification suite"
	@echo "  make bench    Run Metal forward throughput + Probe-400 + GPU-MCTS benchmark"
	@echo "  make clean    Remove mac/ build artifacts"
