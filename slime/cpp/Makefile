# Build both the portable shared library (libslime.so) and the native server
# (slime_server). Never link the native server against the portable shared
# library: the solver translation units use different -march flags.
CXX ?= g++
NVCC ?= $(shell command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
CUDA_ARCH ?= sm_89
COMMON := -std=c++20 -O3
SOLVER := slime_geom.cpp slime_router.cpp slime_prep.cpp slime_solver.cpp slime_capi.cpp
HEADERS := slime_types.hpp slime_capi.h slime_wire.hpp Makefile

HAS_NVCC := $(shell test -x "$(NVCC)" && echo 1 || echo 0)
ifeq ($(HAS_NVCC),1)
CUDA_OBJ := physarum_cuda.o
CUDA_DEFS := -DSLIME_HAS_CUDA=1
CUDA_LIBS := -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcudart
else
CUDA_OBJ :=
CUDA_DEFS :=
CUDA_LIBS :=
endif

.PHONY: all clean
.DELETE_ON_ERROR:
all: libslime.so slime_server

libslime.so: $(SOLVER) $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(COMMON) -march=x86-64-v3 -fopenmp -shared -fPIC -Wl,-z,defs $(SOLVER) $(LDFLAGS) $(LDLIBS) -o $@.new
	mv -f $@.new $@

physarum_cuda.o: physarum_cuda.cu slime_capi.h Makefile
	$(NVCC) -O3 -arch=$(CUDA_ARCH) -Xcompiler -fPIC -c physarum_cuda.cu -o $@.new
	mv -f $@.new $@

slime_server: slime_server.cpp $(SOLVER) $(HEADERS) $(CUDA_OBJ)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(COMMON) -march=native -fopenmp -pthread $(CUDA_DEFS) slime_server.cpp $(SOLVER) $(CUDA_OBJ) $(LDFLAGS) $(LDLIBS) $(CUDA_LIBS) -o $@.new
	mv -f $@.new $@

clean:
	rm -f libslime.so libslime.so.new slime_server slime_server.new physarum_cuda.o physarum_cuda.o.new
