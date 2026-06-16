# Makefile – Opstan GPU Miner (Linux / vast.ai)
# Image: cuda:12.0.1-devel-ubuntu20.04
# Usage: make
#         make run POOL=188.137.225.141 PORT=4444 ACCOUNT=your_address

CXX      := g++
NVCC     := nvcc
OUT      := opstan_miner

# Fat binary: GTX 10xx + RTX 20xx + RTX 30xx + RTX 40xx
GENCODE  := \
    -gencode arch=compute_61,code=sm_61 \
    -gencode arch=compute_75,code=sm_75 \
    -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_89,code=sm_89

NVCCFLAGS := $(GENCODE) \
    -O3 \
    --use_fast_math \
    -Xptxas=-v \
    -Xcompiler -O3,-fPIC

CXXFLAGS  := -O3 -std=c++17 -pthread -fPIC
LDFLAGS   := -lcudart -lpthread

CUDA_PATH ?= /usr/local/cuda

.PHONY: all clean run

all: $(OUT)
	@echo ""
	@echo "=== Build OK: ./$(OUT) ==="
	@echo "Run: ./$(OUT) <host> <port> <account>"

opstan_gpu.o: opstan_gpu.cu cuda/kernel.cuh cuda/sha256d.cuh
	$(NVCC) $(NVCCFLAGS) -I$(CUDA_PATH)/include -c $< -o $@

opstan_miner.o: opstan_miner.cpp
	$(CXX) $(CXXFLAGS) -I$(CUDA_PATH)/include -c $< -o $@

$(OUT): opstan_miner.o opstan_gpu.o
	$(CXX) $(CXXFLAGS) $^ -o $@ -L$(CUDA_PATH)/lib64 $(LDFLAGS)

run: $(OUT)
	./$(OUT) $(POOL) $(PORT) $(ACCOUNT)

clean:
	rm -f *.o $(OUT)
