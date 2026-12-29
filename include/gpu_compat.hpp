// CUDA runtime, or its HIP equivalents on AMD GPUs (USE_HIP).
#pragma once

#include <cstdlib>
#include <iostream>

#ifdef USE_HIP

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif
#include <hip/hip_runtime.h>

#define cudaError_t              hipError_t
#define cudaStream_t             hipStream_t
#define cudaEvent_t              hipEvent_t
#define cudaDeviceProp           hipDeviceProp_t
#define cudaSuccess              hipSuccess
#define cudaMemcpyHostToDevice   hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost   hipMemcpyDeviceToHost

#define cudaMalloc               hipMalloc
#define cudaFree                 hipFree
#define cudaMallocHost           hipHostMalloc
#define cudaFreeHost             hipHostFree
#define cudaMemcpy               hipMemcpy
#define cudaMemcpyAsync          hipMemcpyAsync
#define cudaMemGetInfo           hipMemGetInfo

#define cudaStreamCreate         hipStreamCreate
#define cudaStreamDestroy        hipStreamDestroy
#define cudaStreamSynchronize    hipStreamSynchronize
#define cudaEventCreate          hipEventCreate
#define cudaEventDestroy         hipEventDestroy
#define cudaEventRecord          hipEventRecord
#define cudaEventElapsedTime     hipEventElapsedTime

#define cudaSetDevice            hipSetDevice
#define cudaGetDeviceCount       hipGetDeviceCount
#define cudaGetDeviceProperties  hipGetDeviceProperties
#define cudaGetErrorString       hipGetErrorString
#define cudaGetLastError         hipGetLastError

#else

#include <cuda_runtime.h>

#endif

// Stops the program if a runtime call fails.
#define GPU_CHECK(call)                                                       \
    do {                                                                      \
        const cudaError_t err_ = (call);                                      \
        if (err_ != cudaSuccess) {                                            \
            std::cerr << "GPU error at " << __FILE__ << ":" << __LINE__       \
                      << ": " << cudaGetErrorString(err_) << std::endl;       \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)
