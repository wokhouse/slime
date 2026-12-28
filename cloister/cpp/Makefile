# Both targets build on Bing Bong. Never link the native server against the
# portable shared library: the solver translation units need different -march.
CXX ?= g++
COMMON := -std=c++20 -O3
SOLVER := rf_geom.cpp rf_router.cpp rf_prep.cpp rf_solver.cpp rf_capi.cpp
HEADERS := rf_types.hpp rf_capi.h rf_wire.hpp Makefile

.PHONY: all clean
.DELETE_ON_ERROR:
all: librouteflow.so routeflow_server

librouteflow.so: $(SOLVER) $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(COMMON) -march=x86-64-v3 -fopenmp -shared -fPIC -Wl,-z,defs $(SOLVER) $(LDFLAGS) $(LDLIBS) -o $@.new
	mv -f $@.new $@

routeflow_server: rf_server.cpp $(SOLVER) $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(COMMON) -march=native -fopenmp -pthread rf_server.cpp $(SOLVER) $(LDFLAGS) $(LDLIBS) -o $@.new
	mv -f $@.new $@

clean:
	rm -f librouteflow.so librouteflow.so.new routeflow_server routeflow_server.new
