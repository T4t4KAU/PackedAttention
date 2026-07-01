#pragma once

#include "namespace_config.h"

#include "static_switch.h"
#include "pat.h"
#include "pat_fwd_kernel.h"
#include <c10/util/Exception.h>
#include <cstdlib>

namespace PAT_NAMESPACE {

// Determine if the architecture supports PAT and define a macro to handle
// parameter modifiers
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  #define ARCH_SUPPORTS_PAT
  #define KERNEL_PARAM_MODIFIER __grid_constant__
#else
  #define KERNEL_PARAM_MODIFIER
#endif

#define PAT_UNSUPPORTED_ARCH                                                   \
  printf(                                                                      \
      "FATAL: PAT requires building with sm version sm80-sm90, but was built " \
      "for < 8.0!");

inline void pat_cuda_check(cudaError_t error, const char* file, int line) {
  TORCH_CHECK(error == cudaSuccess, "PAT CUDA error: ",
              cudaGetErrorString(error), " at ", file, ":", line);
}

#define PAT_CUDA_CHECK(expr) \
  PAT_NAMESPACE::pat_cuda_check((expr), __FILE__, __LINE__)
#define PAT_CUDA_KERNEL_LAUNCH_CHECK() PAT_CUDA_CHECK(cudaGetLastError())

#define DEFINE_PAT_FORWARD_KERNEL(kernelName, ...)    \
  template <typename Kernel_traits, typename... Args> \
  __global__ void kernelName(                         \
      KERNEL_PARAM_MODIFIER const pat_fwd_params params)

DEFINE_PAT_FORWARD_KERNEL(pat_fwd_splitkv_kernel) {
#if defined(ARCH_SUPPORTS_PAT)
  PAT_NAMESPACE::forward<Kernel_traits>(params);
#else
  PAT_UNSUPPORTED_ARCH
#endif
}

template <typename fwd_kernel_traits>
void launch(pat_fwd_params& params, cudaStream_t stream) {
  dim3 grid(params.CTAs, params.h_k);
  constexpr size_t smem_size =
      fwd_kernel_traits::SmemSize >= fwd_kernel_traits::kSmemQSize * 2
          ? fwd_kernel_traits::SmemSize
          : fwd_kernel_traits::kSmemQSize * 2;
  auto kernel = &pat_fwd_splitkv_kernel<fwd_kernel_traits>;

  if (smem_size >= 48 * 1024) {
    PAT_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
  }
  kernel<<<grid, fwd_kernel_traits::kNWarps * 32, smem_size, stream>>>(params);
  PAT_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename elem_type, int Headdim>
void pat_run_mha_fwd_splitkv_dispatch(std::vector<pat_fwd_params>& params,
                                      const stream_context& streams) {
  HRatio_SWITCH(params[0].h / params[0].h_k, HRatio, [&]() {
    const int num_kernels = params.size();
    const bool use_multi_stream = streams.use_multi_stream && num_kernels > 1;
    if (use_multi_stream) {
      PAT_CUDA_CHECK(cudaEventRecord(streams.ready_event, streams.main_stream));
    }

    for (int i = 0; i < num_kernels; i++) {
      cudaStream_t launch_stream = streams.main_stream;
      if (use_multi_stream) {
        launch_stream = (*streams.worker_streams)[i];
        PAT_CUDA_CHECK(
            cudaStreamWaitEvent(launch_stream, streams.ready_event, 0));
      }

      if (params[0].max_split_per_seq == 1) {
        MNW_SWITCH(params[i].tile_q, params[i].tile_kv, params[i].Warps,
                   kBlockM, kBlockN, Warps, [&]() {
                     launch<fwd_kernel_traits<elem_type, elem_type, kBlockM,
                                              kBlockN, Headdim, Warps, HRatio>>(
                         params[i], launch_stream);
                   });
      } else {
        MNW_SWITCH(params[i].tile_q, params[i].tile_kv, params[i].Warps,
                   kBlockM, kBlockN, Warps, [&]() {
                     launch<fwd_kernel_traits<elem_type, float, kBlockM,
                                              kBlockN, Headdim, Warps, HRatio>>(
                         params[i], launch_stream);
                   });
      }

      if (use_multi_stream) {
        PAT_CUDA_CHECK(
            cudaEventRecord((*streams.done_events)[i], launch_stream));
      }
    }

    if (use_multi_stream) {
      for (int i = 0; i < num_kernels; i++) {
        PAT_CUDA_CHECK(cudaStreamWaitEvent(streams.main_stream,
                                           (*streams.done_events)[i], 0));
      }
    }

    if (params[0].max_split_per_seq > 1) {
      dim3 grid_gather(params[0].b, params[0].h);
      constexpr int WARPS = Headdim == 64 ? 2 : 4;
      GBLOCKM_SWITCH(params[0].max_split_per_seq, [&]() {
        gather_kernel<elem_type, Headdim, BLOCKM, WARPS>
            <<<grid_gather, WARPS * 32, 0, streams.main_stream>>>(params[0]);
      });
      PAT_CUDA_KERNEL_LAUNCH_CHECK();
    }
  });
}

}  // namespace PAT_NAMESPACE
