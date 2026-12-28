# =============================================================================
# Mars v4 — Standalone GPU-MCTS Engine, CPU Reference, and Accelerated Trainer
#
# Build targets:
#   make          GPU engine/trainer (Linux x86-64, CUDA toolkit + nvcc)
#   make cpu      Pure C++20 CPU reference: Linux x86-64 AVX2+FMA (GCC/OpenMP
#                 by default), macOS clang++ via the ARM64 NEON compat header
#   make -C mac   Apple Silicon Metal 3.1 + ARM64 NEON build
#
# Overrides:
#   CUDA_ARCH=sm_89|sm_86|sm_90   CUDA virtual architecture
#   NVCC=... CXX=...              Compiler commands
#   NATIVE_ARCH=1|0               1: -march/-mcpu=native; 0: portable baseline
#   OPENMP=1|0                    Enable/disable OpenMP (Linux default 1;
#                                 macOS default 0 because Apple clang has no
#                                 bundled OpenMP runtime)
# =============================================================================
CUDA_ARCH   ?= sm_89
NVCC        ?= nvcc
NATIVE_ARCH ?= 1

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
ifeq ($(UNAME_S),Darwin)
  OPENMP ?= 0
else
  OPENMP ?= 1
endif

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

ifeq ($(origin CXX),default)
  ifeq ($(UNAME_S),Darwin)
    CXX := clang++
  else
    CXX := g++
  endif
endif

ifeq ($(UNAME_S),Darwin)
  PLATFORM_INCLUDES := -Imac
  ifeq ($(OPENMP),1)
    LIBOMP_PREFIX ?= $(shell brew --prefix libomp 2>/dev/null || pkg-config --variable=prefix omp 2>/dev/null || true)
    ifeq ($(strip $(LIBOMP_PREFIX)),)
      $(error OPENMP=1 requested on macOS but libomp was not found; install libomp or build with OPENMP=0)
    endif
    ifeq ($(wildcard $(LIBOMP_PREFIX)/include/omp.h),)
      $(error OPENMP=1 requested on macOS but no omp.h found under LIBOMP_PREFIX=$(LIBOMP_PREFIX); install libomp or build with OPENMP=0)
    endif
    ifeq ($(wildcard $(LIBOMP_PREFIX)/lib/libomp.*),)
      $(error OPENMP=1 requested on macOS but no libomp library found under LIBOMP_PREFIX=$(LIBOMP_PREFIX); install libomp or build with OPENMP=0)
    endif
    OMP_COMPILE_FLAGS := -Xpreprocessor -fopenmp -I$(LIBOMP_PREFIX)/include
    OMP_LINK_FLAGS    := -L$(LIBOMP_PREFIX)/lib -lomp
  else
    OMP_COMPILE_FLAGS :=
    OMP_LINK_FLAGS    :=
  endif
else
  PLATFORM_INCLUDES :=
  ifeq ($(OPENMP),1)
    OMP_COMPILE_FLAGS := -fopenmp
    OMP_LINK_FLAGS    := -fopenmp
  else
    OMP_COMPILE_FLAGS :=
    OMP_LINK_FLAGS    :=
  endif
endif

COMMON_HOST_FLAGS := -O3 -std=c++20 $(ARCH_FLAGS) $(OMP_COMPILE_FLAGS)
NVCC_FLAGS        := -O3 -std=c++20 -arch=$(CUDA_ARCH) --use_fast_math \
                     -Xcompiler "$(COMMON_HOST_FLAGS)" -Isrc
NVCC_LINK_FLAGS   := -O3 -std=c++20 -arch=$(CUDA_ARCH)
ifneq ($(strip $(OMP_LINK_FLAGS)),)
NVCC_LINK_FLAGS   += -Xcompiler "$(OMP_LINK_FLAGS)"
endif
CXX_FLAGS         := -O3 -std=c++20 $(ARCH_FLAGS) $(OMP_COMPILE_FLAGS) $(PLATFORM_INCLUDES) -Isrc

.PHONY: all cpu test test-cpu check-clean clean help

all: marsv4

marsv4_engine.o: src/marsv4.cu src/othello8.h src/marsv4_cpu_ref.h src/mp2s_optimizer.h
	$(NVCC) $(NVCC_FLAGS) -c src/marsv4.cu -o $@

marsv4_train.o: src/marsv4_train.cu src/othello8.h src/mp2s_optimizer.h
	$(NVCC) $(NVCC_FLAGS) -c src/marsv4_train.cu -o $@

marsv4: marsv4_engine.o marsv4_train.o
	$(NVCC) $(NVCC_LINK_FLAGS) marsv4_engine.o marsv4_train.o -lcublas -o $@

cpu: marsv4_cpu

marsv4_cpu: src/marsv4_cpu.cpp src/othello8.h src/marsv4_cpu_ref.h src/mp2s_optimizer.h
	$(CXX) $(CXX_FLAGS) src/marsv4_cpu.cpp $(OMP_LINK_FLAGS) -o $@

test: marsv4
	./marsv4 test

test-cpu: marsv4_cpu
	./marsv4_cpu test --full

check-clean:
	bash tools/check_clean_release.sh

clean:
	rm -f marsv4 marsv4_cpu marsv4_engine.o marsv4_train.o

help:
	@echo "Targets:"
	@echo "  make              Build ./marsv4 (CUDA/PTX engine + exact solver + trainer; Linux x86-64 + nvcc; CUDA_ARCH=$(CUDA_ARCH))"
	@echo "  make cpu          Build ./marsv4_cpu (Linux x86-64 AVX2+FMA, GCC/OpenMP; macOS clang++/NEON shim)"
	@echo "  make test         Run GPU-vs-CPU verification tests (requires CUDA GPU)"
	@echo "  make test-cpu     Run full pure-CPU verification suite (./marsv4_cpu test --full)"
	@echo "  make check-clean  Run release hygiene scans and SHA-256 manifest audit via bash"
	@echo "  make clean        Remove generated root build artifacts only"
	@echo "  make -C mac       Build Apple Silicon Metal 3.1 + ARM64 NEON binaries"
	@echo "Overrides: CXX=... NVCC=... CUDA_ARCH=$(CUDA_ARCH) NATIVE_ARCH=$(NATIVE_ARCH) OPENMP=$(OPENMP)"
