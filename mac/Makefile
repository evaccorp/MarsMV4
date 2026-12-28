# =============================================================================
# Mars v4 — Apple Silicon (Metal 3.1 + ARM64 NEON) Build
# Self-contained inside mac/ (zero edits to src/ or Linux CUDA build).
#
# Overrides:
#   CXX=...               Compiler command (default: clang++)
#   NATIVE_ARCH=1|0       1: -mcpu=native; 0: portable compiler default
#   OPENMP=auto|1|0       auto: enable when libomp is found; 1: require libomp;
#                         0: disable OpenMP
#   LIBOMP_PREFIX=...     Explicit libomp installation prefix
# =============================================================================
ifeq ($(origin CXX),default)
CXX := clang++
endif

UNAME_M := $(shell uname -m)
NATIVE_ARCH ?= 1
OPENMP ?= auto
LIBOMP_PREFIX ?= $(shell brew --prefix libomp 2>/dev/null || pkg-config --variable=prefix omp 2>/dev/null || true)

ifneq ($(filter arm64 aarch64,$(UNAME_M)),)
  ifeq ($(NATIVE_ARCH),1)
    ARCH_FLAGS := -mcpu=native
  else
    ARCH_FLAGS :=
  endif
else
  ifeq ($(NATIVE_ARCH),1)
    ARCH_FLAGS := -march=native
  else
    ARCH_FLAGS := -mavx2 -mfma -mbmi2 -mpopcnt
  endif
endif

OMP_AVAILABLE := 0
ifneq ($(strip $(LIBOMP_PREFIX)),)
  ifneq ($(wildcard $(LIBOMP_PREFIX)/include/omp.h),)
    ifneq ($(wildcard $(LIBOMP_PREFIX)/lib/libomp.*),)
      OMP_AVAILABLE := 1
    endif
  endif
endif

ifeq ($(OPENMP),0)
  OMP_COMPILE_FLAGS :=
  OMP_LINK_FLAGS :=
else ifeq ($(OPENMP),1)
  ifneq ($(OMP_AVAILABLE),1)
    $(error OPENMP=1 requested but libomp/omp.h was not found; install libomp or set LIBOMP_PREFIX/OPENMP=0)
  endif
  OMP_COMPILE_FLAGS := -Xpreprocessor -fopenmp -I$(LIBOMP_PREFIX)/include
  OMP_LINK_FLAGS := -L$(LIBOMP_PREFIX)/lib -lomp
else ifeq ($(OPENMP),auto)
  ifeq ($(OMP_AVAILABLE),1)
    OMP_COMPILE_FLAGS := -Xpreprocessor -fopenmp -I$(LIBOMP_PREFIX)/include
    OMP_LINK_FLAGS := -L$(LIBOMP_PREFIX)/lib -lomp
  else
    OMP_COMPILE_FLAGS :=
    OMP_LINK_FLAGS :=
  endif
else
  $(error Unsupported OPENMP=$(OPENMP); use auto, 1, or 0)
endif

COMMON_FLAGS := -O3 -std=c++20 $(ARCH_FLAGS) -I. -I../src $(OMP_COMPILE_FLAGS)
OBJC_FLAGS   := $(COMMON_FLAGS) -fobjc-arc
METAL_FLAGS  := $(OBJC_FLAGS) -framework Metal -framework Foundation

.PHONY: all cpu metal test test-cpu bench check-syntax check-clean clean help
.DELETE_ON_ERROR:

all: metal cpu

marsv4_metal_src.inc: marsv4_metal.metal
	LC_ALL=C od -A n -v -t u1 "$<" | LC_ALL=C awk 'BEGIN { print "unsigned char marsv4_metal_metal[] = {"; n = 0; line = ""; } { for (i = 1; i <= NF; ++i) { tok = sprintf("0x%02x", $$i); if (n % 12 == 0) line = "  " tok; else line = line ", " tok; ++n; if (n % 12 == 0) { print line ","; line = ""; } } } END { if (line != "") print line; printf "};\nunsigned int marsv4_metal_metal_len = %d;\n", n; }' > "$@"

metal: marsv4_metal

marsv4_metal: marsv4_metal.mm marsv4_metal_src.inc exact_solver.h immintrin.h ../src/othello8.h ../src/marsv4_cpu_ref.h ../src/mp2s_optimizer.h
	$(CXX) $(METAL_FLAGS) marsv4_metal.mm $(OMP_LINK_FLAGS) -o $@

cpu: marsv4_cpu

marsv4_cpu: ../src/marsv4_cpu.cpp immintrin.h ../src/othello8.h ../src/marsv4_cpu_ref.h ../src/mp2s_optimizer.h
	$(CXX) $(COMMON_FLAGS) ../src/marsv4_cpu.cpp $(OMP_LINK_FLAGS) -o $@

test: marsv4_metal
	cd .. && ./mac/marsv4_metal test --full

test-cpu: marsv4_cpu
	cd .. && ./mac/marsv4_cpu test --full

bench: marsv4_metal
	cd .. && ./mac/marsv4_metal bench --movetime 50

check-syntax: marsv4_metal_src.inc
	$(CXX) $(OBJC_FLAGS) -fsyntax-only marsv4_metal.mm

check-clean:
	bash ../tools/check_clean_release.sh

clean:
	rm -f marsv4_metal marsv4_cpu marsv4_metal_src.inc

help:
	@echo "Apple Silicon Targets (run from mac/):"
	@echo "  make          Build ./marsv4_metal (Metal 3.1 + NEON) and ./marsv4_cpu"
	@echo "  make metal    Build ./marsv4_metal (Metal GPU-MCTS + NEON exact endgame solver)"
	@echo "  make cpu      Build ./marsv4_cpu (pure C++20/NEON CPU reference via mac/immintrin.h)"
	@echo "  make test     Run full NEON CPU + Metal-vs-CPU parity verification suite (--full)"
	@echo "  make test-cpu Run full NEON CPU-only verification suite (--full)"
	@echo "  make bench    Run Metal forward throughput + Probe-400 + GPU-MCTS benchmark"
	@echo "  make check-syntax  Compile-check marsv4_metal.mm without linking or running Metal"
	@echo "  make check-clean   Run release hygiene and SHA-256 manifest audit"
	@echo "  make clean    Remove mac/ generated build artifacts only"
	@echo "Overrides: CXX=... NATIVE_ARCH=$(NATIVE_ARCH) OPENMP=$(OPENMP) LIBOMP_PREFIX=$(LIBOMP_PREFIX)"
