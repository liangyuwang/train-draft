#pragma once

#include "gdn_parameter_reduce.hpp"
#include "gdn_cuda_compute.cuh"
#include <algorithm>

namespace gdn { namespace parameter_reduce_cuda {

template<class T,class Storage> __global__ void partial_kernel(
    Config c,std::size_t n,std::size_t batches,int wy_chunk,
    const Storage* input,const T* initial_state,const T* workspace,T* partials,
    std::size_t parameters,std::size_t tiles,std::size_t rows_per_tile=parameter_reduce::row_tile) {
    const std::size_t parameter_tiles=1+(parameters-1)/parameter_reduce::threads;
    const std::size_t tasks=parameter_tiles*tiles;
    for (std::size_t task=blockIdx.x;task<tasks;task+=gridDim.x) {
        const std::size_t tile=task/parameter_tiles;
        const std::size_t compressed=(task%parameter_tiles)*parameter_reduce::threads+threadIdx.x;
        if (compressed<parameters)
            partials[tile*parameters+compressed]=parameter_reduce::partial_sum<T,Storage>(
                compressed,tile,c,n,batches,wy_chunk,input,initial_state,workspace,rows_per_tile);
    }
}

template<class T> __global__ void finalize_kernel(
    ParamLayout a,std::size_t parameters,std::size_t tiles,const T* partials,T* dp) {
    for (std::size_t compressed=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
         compressed<parameters;compressed+=std::size_t(blockDim.x)*gridDim.x)
        parameter_reduce::finalize(compressed,a,parameters,tiles,partials,dp);
}

// Caller owns stream-ordered scratch of Plan(c,n,batches,tile_rows).elements T values.
// Separate kernels provide the dependency; exactly one final writer per dW,
// no atomics, no host synchronization and no allocation in this dispatch.
template<class T,class Storage> inline void launch(
    cudaStream_t stream,const Config& c,std::size_t n,std::size_t batches,int wy_chunk,
    const Storage* input,const T* initial_state,const T* workspace,T* parameter_grad,T* partials,
    std::size_t tile_rows=parameter_reduce::row_tile) {
    if (!parameter_grad || !n || !batches) return;
    const parameter_reduce::Plan plan(c,n,batches,tile_rows);
    if (!plan.parameters || !plan.tiles) return;
    if (!partials) throw std::invalid_argument("parameter reduction scratch is null");
    const std::size_t parameter_tiles=1+(plan.parameters-1)/parameter_reduce::threads;
    const auto tasks=parameter_reduce::multiply(parameter_tiles,plan.tiles);
    const unsigned grid=unsigned(std::min<std::size_t>(65535,tasks));
    partial_kernel<T,Storage><<<grid,parameter_reduce::threads,0,stream>>>(c,n,batches,wy_chunk,
        input,initial_state,workspace,partials,plan.parameters,plan.tiles,plan.rows_per_tile);
    cuda_compute::cuda_check(cudaGetLastError(),"launch nonmatrix dW partial reduction");
    const unsigned final_grid=unsigned(std::min<std::size_t>(65535,parameter_tiles));
    finalize_kernel<T><<<final_grid,parameter_reduce::threads,0,stream>>>(
        ParamLayout(c),plan.parameters,plan.tiles,partials,parameter_grad);
    cuda_compute::cuda_check(cudaGetLastError(),"launch nonmatrix dW deterministic finalize");
}

} } // namespace gdn::parameter_reduce_cuda
