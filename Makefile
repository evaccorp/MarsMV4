# =============================================================================
# Mars v4 — Standalone GPU-MCTS Engine, CPU Reference, and Accelerated Trainer
# =============================================================================
CUDA_ARCH ?= sm_89
NVCC      ?= nvcc
CXX       ?= g++

COMMON_HOST_FLAGS := -O3 -march=native -fopenmp
NVCC_FLAGS        := -O3 -std=c++20 -arch=$(CUDA_ARCH) --use_fast_math \
                     -Xcompiler "$(COMMON_HOST_FLAGS)" -Isrc
CXX_FLAGS         := -O3 -std=c++20 $(COMMON_HOST_FLAGS) -Isrc

.PHONY: all cpu test test-cpu check-clean clean help

all: marsv4

marsv4_engine.o: src/marsv4.cu src/othello8.h src/marsv4_cpu_ref.h src/mp2s_optimizer.h
	$(NVCC) $(NVCC_FLAGS) -c src/marsv4.cu -o $@

marsv4_train.o: src/marsv4_train.cu src/othello8.h src/mp2s_optimizer.h
	$(NVCC) $(NVCC_FLAGS) -c src/marsv4_train.cu -o $@

marsv4: marsv4_engine.o marsv4_train.o
	$(NVCC) -O3 -std=c++20 -arch=$(CUDA_ARCH) -Xcompiler "-fopenmp" \
		marsv4_engine.o marsv4_train.o -lcublas -o $@

cpu: marsv4_cpu

marsv4_cpu: src/marsv4_cpu.cpp src/othello8.h src/marsv4_cpu_ref.h src/mp2s_optimizer.h
	$(CXX) $(CXX_FLAGS) src/marsv4_cpu.cpp -o $@

test: marsv4
	./marsv4 test

test-cpu: marsv4_cpu
	./marsv4_cpu test

check-clean:
	./tools/check_clean_release.sh

clean:
	rm -f marsv4 marsv4_cpu marsv4_engine.o marsv4_train.o

help:
	@echo "Targets:"
	@echo "  make              Build ./marsv4 (CUDA/PTX engine + exact solver + trainer, CUDA_ARCH=$(CUDA_ARCH))"
	@echo "  make cpu          Build ./marsv4_cpu (pure C++20 CPU reference binary, no nvcc required)"
	@echo "  make test         Run full unit + GPU-vs-CPU parity tests (requires CUDA GPU)"
	@echo "  make test-cpu     Run pure-CPU unit + checkpoint + Q1.15/INT8 parity tests"
	@echo "  make check-clean  Run zero-PII and SHA-256 dataset integrity audit"
	@echo "  make clean        Remove build artifacts"
