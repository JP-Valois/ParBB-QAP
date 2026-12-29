# make            NVIDIA GPUs (CUDA)
# make GPU=hip    AMD GPUs (HIP)
# make stats      instrumented executables, with counters in the kernels
#
# Run make clean before changing any of the variables below.

GPU     ?= cuda
SIZEMAX ?= 32
CXX     ?= g++
MPICXX  ?= mpic++

FLAGS = -std=c++17 -O3 -DSIZEMAX=$(SIZEMAX) -Iinclude $(DEFS)

ifeq ($(GPU), hip)
    ROCM_PATH ?= /opt/rocm
    GPU_ARCH  ?= gfx90a
    FLAGS     += -DUSE_HIP
    GPUCXX    ?= hipcc
    GPUFLAGS   = --offload-arch=$(GPU_ARCH)
    GPU_INC   ?= -I$(ROCM_PATH)/include
    GPU_LIB   ?= -L$(ROCM_PATH)/lib -lamdhip64
else
    CUDA_HOME ?= /usr/local/cuda
    GPU_ARCH  ?= 80 90
    GPUCXX    ?= nvcc
    GPUFLAGS   = $(foreach a,$(GPU_ARCH),-gencode arch=compute_$(a),code=sm_$(a))
    GPU_INC   ?= -I$(CUDA_HOME)/include
    GPU_LIB   ?= -L$(CUDA_HOME)/lib64 -lcudart
endif

# Boost.MPI, if it is not installed in a standard location.
ifdef BOOST_HOME
    BOOST_INC = -I$(BOOST_HOME)/include
    BOOST_LIB = -L$(BOOST_HOME)/lib -Wl,-rpath,$(BOOST_HOME)/lib
endif

BUILD   = build
HEADERS = $(wildcard include/*.hpp)
OBJECTS = $(addprefix $(BUILD)/, engine.o bound_qpb.o heuristics.o utils.o)

.PHONY: all single mpi stats clean
all: single mpi
single: parbb_qap$(SUFFIX)
mpi: parbb_qap_mpi$(SUFFIX)

stats:
	$(MAKE) all BUILD=build/stats SUFFIX=_stats DEFS=-DSTATS

parbb_qap$(SUFFIX): $(BUILD)/main.o $(OBJECTS)
	$(CXX) $^ -o $@ $(GPU_LIB)

parbb_qap_mpi$(SUFFIX): $(BUILD)/main_mpi.o $(OBJECTS)
	$(MPICXX) $^ -o $@ $(GPU_LIB) $(BOOST_LIB) -lboost_mpi -lboost_serialization

$(BUILD)/main_mpi.o: src/main_mpi.cpp $(HEADERS) | $(BUILD)
	$(MPICXX) $(FLAGS) -Wall $(GPU_INC) $(BOOST_INC) -c $< -o $@

$(BUILD)/%.o: src/%.cpp $(HEADERS) | $(BUILD)
	$(CXX) $(FLAGS) -Wall $(GPU_INC) -c $< -o $@

$(BUILD)/%.o: src/%.cu $(HEADERS) | $(BUILD)
	$(GPUCXX) $(FLAGS) $(GPUFLAGS) -c $< -o $@

$(BUILD):
	mkdir -p $@

clean:
	rm -rf build parbb_qap parbb_qap_mpi parbb_qap_stats parbb_qap_mpi_stats
