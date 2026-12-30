# Build both the portable shared library (libslime.so) and the native server
# (slime_server). Never link the native server against the portable shared
# library: the solver translation units use different -march flags.
CC ?= cc
CXX ?= g++
CUDA_HOME ?= $(firstword $(wildcard $(CUDA_PATH) /usr/local/cuda /opt/cuda /usr/lib/cuda))
NVCC ?= $(if $(CUDA_HOME),$(wildcard $(CUDA_HOME)/bin/nvcc),$(shell command -v nvcc 2>/dev/null))
CUDA_ARCH ?= sm_89
COMMON := -std=c++20 -O3 -Wall -Wextra -MMD -MP
SOLVER := slime_geom.cpp slime_router.cpp slime_prep.cpp slime_solver.cpp slime_capi.cpp
PIC_OBJS := $(SOLVER:.cpp=.pic.o)
NAT_OBJS := $(SOLVER:.cpp=.nat.o)
HEADERS := slime_proto.h slime_types.hpp slime_capi.h slime_wire.hpp Makefile
TESTS := test_geom_router test_prep test_solver
ROUTE_SRC := ../route/kernel.c

HAS_NVCC := $(shell test -n "$(NVCC)" && test -x "$(NVCC)" && echo 1 || echo 0)
ifeq ($(HAS_NVCC),1)
CUDA_OBJ := physarum_cuda.o
CUDA_DEFS := -DSLIME_HAS_CUDA=1
CUDA_LIB_DIR := $(if $(CUDA_HOME),$(CUDA_HOME)/lib64,/usr/local/cuda/lib64)
CUDA_LIBS := -L$(CUDA_LIB_DIR) -Wl,-rpath,$(CUDA_LIB_DIR) -lcudart
else
CUDA_OBJ :=
CUDA_DEFS :=
CUDA_LIBS :=
endif

.PHONY: all clean test
.DELETE_ON_ERROR:
all: libslime.so slime_server

%.pic.o: %.cpp $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(COMMON) -march=x86-64-v3 -fopenmp -fPIC -c $< -o $@

%.nat.o: %.cpp $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(COMMON) -march=native -fopenmp $(CUDA_DEFS) -c $< -o $@

libslime.so.new: $(PIC_OBJS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(COMMON) -march=x86-64-v3 -fopenmp -shared -fPIC -Wl,-z,defs $(PIC_OBJS) $(LDFLAGS) $(LDLIBS) -o $@

libslime.so: $(PIC_OBJS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(COMMON) -march=x86-64-v3 -fopenmp -shared -fPIC -Wl,-z,defs $(PIC_OBJS) $(LDFLAGS) $(LDLIBS) -o $@.new
	mv -f $@.new $@

libslime_route.so: $(ROUTE_SRC)
	$(CC) -O3 -Wall -Wextra -shared -fPIC $(ROUTE_SRC) -lm -o $@.new
	mv -f $@.new $@

physarum_cuda.o: physarum_cuda.cu slime_capi.h slime_proto.h Makefile
	$(NVCC) -std=c++20 -O3 -arch=$(CUDA_ARCH) -Xcompiler -Wall,-Wextra,-fPIC -c physarum_cuda.cu -o $@.new
	mv -f $@.new $@

slime_server.o: slime_server.cpp $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(COMMON) -march=native -fopenmp -pthread $(CUDA_DEFS) -c $< -o $@

slime_server.new: slime_server.o $(NAT_OBJS) $(CUDA_OBJ)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(COMMON) -march=native -fopenmp -pthread $(CUDA_DEFS) slime_server.o $(NAT_OBJS) $(CUDA_OBJ) $(LDFLAGS) $(LDLIBS) $(CUDA_LIBS) -o $@

slime_server: slime_server.o $(NAT_OBJS) $(CUDA_OBJ)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(COMMON) -march=native -fopenmp -pthread $(CUDA_DEFS) slime_server.o $(NAT_OBJS) $(CUDA_OBJ) $(LDFLAGS) $(LDLIBS) $(CUDA_LIBS) -o $@.new
	mv -f $@.new $@

test_geom_router: test_geom_router.cpp slime_geom.pic.o slime_router.pic.o $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(COMMON) -march=x86-64-v3 -fopenmp test_geom_router.cpp slime_geom.pic.o slime_router.pic.o $(LDFLAGS) $(LDLIBS) -o $@.new
	mv -f $@.new $@

test_prep: test_prep.cpp slime_geom.pic.o slime_prep.pic.o $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(COMMON) -march=x86-64-v3 -fopenmp test_prep.cpp slime_geom.pic.o slime_prep.pic.o $(LDFLAGS) $(LDLIBS) -o $@.new
	mv -f $@.new $@

test_solver: test_solver.cpp $(PIC_OBJS) $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(COMMON) -march=x86-64-v3 -fopenmp test_solver.cpp $(PIC_OBJS) $(LDFLAGS) $(LDLIBS) -o $@.new
	mv -f $@.new $@

test: $(TESTS)
	./test_geom_router
	./test_prep
	./test_solver

clean:
	rm -f libslime.so libslime.so.new libslime_route.so libslime_route.so.new \
		slime_server slime_server.new slime_server.bak \
		physarum_cuda.o physarum_cuda.o.new slime_server.o slime_server.d \
		*.pic.o *.pic.d *.nat.o *.nat.d *.d \
		$(TESTS) $(addsuffix .new,$(TESTS))

-include $(PIC_OBJS:.o=.d) $(NAT_OBJS:.o=.d) slime_server.d $(addsuffix .d,$(TESTS))
