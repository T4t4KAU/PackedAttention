#include "ops.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cutlass/numeric_types.h>
#include <cute/tensor.hpp>

#include <cmath>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace ATTENTION_OP_NAMESPACE {
namespace {

void check_cuda_runtime(cudaError_t error, const char* operation) {
  TORCH_CHECK(error == cudaSuccess, operation,
              " failed: ", cudaGetErrorString(error));
}

class StreamPool {
 public:
  void ensure_size(size_t size) {
    if (ready_event_ == nullptr) {
      check_cuda_runtime(
          cudaEventCreateWithFlags(&ready_event_, cudaEventDisableTiming),
          "creating attention ready event");
    }
    while (streams_.size() < size) {
      cudaStream_t stream;
      cudaEvent_t done_event;
      check_cuda_runtime(
          cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
          "creating attention worker stream");
      check_cuda_runtime(
          cudaEventCreateWithFlags(&done_event, cudaEventDisableTiming),
          "creating attention done event");
      streams_.push_back(stream);
      done_events_.push_back(done_event);
    }
  }

  std::mutex mutex_;
  std::vector<cudaStream_t> streams_;
  std::vector<cudaEvent_t> done_events_;
  cudaEvent_t ready_event_ = nullptr;
};

StreamPool& get_stream_pool(int device_index) {
  // CUDA resources intentionally live until process exit.
  static auto* pools =
      new std::unordered_map<int, std::unique_ptr<StreamPool>>();
  static auto* pools_mutex = new std::mutex();
  std::lock_guard<std::mutex> lock(*pools_mutex);
  auto& pool = (*pools)[device_index];
  if (pool == nullptr) {
    pool = std::make_unique<StreamPool>();
  }
  return *pool;
}

bool multi_stream_enabled() {
  if constexpr (!ATTENTION_USE_MULTI_STREAM) {
    return false;
  }
  const char* value = std::getenv(ATTENTION_MULTI_STREAM_ENV);
  if (value == nullptr) {
    return true;
  }
  const std::string setting(value);
  return setting != "0" && setting != "false" && setting != "False" &&
         setting != "no";
}

void check_cuda(const at::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be on CUDA");
}

void check_dtype(const at::Tensor& tensor, at::ScalarType dtype,
                 const char* name) {
  TORCH_CHECK(tensor.scalar_type() == dtype, name, " has wrong dtype");
}

void check_last_dim_contiguous(const at::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.stride(tensor.dim() - 1) == 1, name,
              " must have contiguous last dimension");
}

void check_shape_1d(const at::Tensor& tensor, int64_t dim0,
                    const char* name) {
  TORCH_CHECK(tensor.dim() == 1 && tensor.size(0) == dim0, name,
              " has wrong shape");
}

void check_device_match(const at::Tensor& tensor,
                        const at::Tensor& reference, const char* name) {
  TORCH_CHECK(tensor.get_device() == reference.get_device(), name,
              " must be on the same CUDA device as query");
}

void set_params_base(PACKED_ATTENTION_NAMESPACE::base_params& params, const at::Tensor& q,
                     const at::Tensor& k, const at::Tensor& v,
                     at::Tensor& out, const at::Tensor& num_split_per_seq,
                     at::Tensor& softmax_lse, at::Tensor& split_out,
                     at::Tensor& split_lse, int64_t max_split_per_seq,
                     double softmax_scale) {
  params = {};
  params.q_ptr = q.data_ptr();
  params.k_ptr = k.data_ptr();
  params.v_ptr = v.data_ptr();
  params.kv_row_stride = k.stride(1);
  params.q_head_stride = q.stride(2);
  params.kv_head_stride = k.stride(2);
  params.q_batch_stride = q.stride(0);
  params.kv_batch_stride = k.stride(0);
  params.o_ptr = out.data_ptr();
  params.o_head_stride = out.stride(2);
  params.o_batch_stride = out.stride(0);
  params.softmax_lse_ptr = softmax_lse.data_ptr();
  params.softmax_lse_batch_stride = softmax_lse.stride(0);
  params.b = q.size(0);
  params.h = q.size(2);
  params.h_k = k.size(2);
  params.page_block_size = k.size(1);
  params.scale_softmax = static_cast<float>(softmax_scale);
  params.scale_softmax_log2 = static_cast<float>(softmax_scale * M_LOG2E);
  params.max_split_per_seq = max_split_per_seq;
  params.num_split_per_seq_ptr = num_split_per_seq.data_ptr();

  if (max_split_per_seq == 1) {
    params.oaccum_ptr = out.data_ptr();
    params.softmax_lseaccum_ptr = softmax_lse.data_ptr();
    params.oaccum_batch_stride = out.stride(0);
    params.oaccum_head_stride = out.stride(2);
    params.oaccum_rank_stride = 1;
    params.softmax_lseaccum_batch_stride = softmax_lse.stride(0);
    params.softmax_lseaccum_head_stride = softmax_lse.stride(1);
  } else {
    params.oaccum_ptr = split_out.data_ptr();
    params.softmax_lseaccum_ptr = split_lse.data_ptr();
    params.oaccum_batch_stride = split_out.stride(0);
    params.oaccum_head_stride = split_out.stride(1);
    params.oaccum_rank_stride = split_out.stride(2);
    params.softmax_lseaccum_batch_stride = split_lse.stride(0);
    params.softmax_lseaccum_head_stride = split_lse.stride(1);
  }
}

void set_params_kernel(PACKED_ATTENTION_NAMESPACE::packed_fwd_params& params,
                       const at::Tensor& query_table,
                       const at::Tensor& block_table,
                       const at::Tensor& num_seqs_per_cta,
                       const at::Tensor& cta_rank,
                       const at::Tensor& kv_in_cta, int64_t tile_q,
                       int64_t tile_kv, int64_t warps) {
  params.query_tables_ptr = query_table.data_ptr();
  params.block_tables_ptr = block_table.data_ptr();
  params.num_seqs_per_CTA_ptr = num_seqs_per_cta.data_ptr();
  params.CTA_rank_ptr = cta_rank.data_ptr();
  params.kv_in_CTA_ptr = kv_in_cta.data_ptr();
  params.block_tables_row_stride = block_table.stride(0);
  params.query_tables_row_stride = query_table.stride(0);
  params.CTAs = query_table.size(0);
  params.tile_q = tile_q;
  params.tile_kv = tile_kv;
  params.Warps = warps;
}

void validate_metadata(const at::Tensor& q, const TensorList& query_tables,
                       const TensorList& block_tables,
                       const TensorList& num_seqs_per_ctas,
                       const TensorList& cta_ranks,
                       const TensorList& kv_in_ctas,
                       const std::vector<int64_t>& mnw) {
  const size_t count = query_tables.size();
  TORCH_CHECK(count > 0, "attention metadata must contain a kernel group");
  TORCH_CHECK(block_tables.size() == count &&
                  num_seqs_per_ctas.size() == count &&
                  cta_ranks.size() == count && kv_in_ctas.size() == count,
              "attention metadata tensor lists have inconsistent lengths");
  TORCH_CHECK(mnw.size() == count * 3,
              "mnw must contain one [M, N, W] triple per group");

  for (size_t i = 0; i < count; ++i) {
    const at::Tensor tensors[] = {
        query_tables[i], block_tables[i], num_seqs_per_ctas[i],
        cta_ranks[i], kv_in_ctas[i]};
    for (const auto& tensor : tensors) {
      check_cuda(tensor, "metadata tensor");
      check_device_match(tensor, q, "metadata tensor");
      check_dtype(tensor, at::kInt, "metadata tensor");
      check_last_dim_contiguous(tensor, "metadata tensor");
    }
    TORCH_CHECK(query_tables[i].dim() == 2 &&
                    block_tables[i].dim() == 2,
                "query and block tables must be 2D");
    const int64_t ctas = query_tables[i].size(0);
    TORCH_CHECK(block_tables[i].size(0) == ctas,
                "query and block table CTA counts differ");
    check_shape_1d(num_seqs_per_ctas[i], ctas, "num_seqs_per_cta");
    check_shape_1d(cta_ranks[i], ctas, "cta_rank");
    check_shape_1d(kv_in_ctas[i], ctas, "kv_in_cta");
  }
}

}  // namespace

void attention(at::Tensor out, at::Tensor softmax_lse,
               at::Tensor split_out, at::Tensor split_lse,
               const at::Tensor& q, const at::Tensor& k_cache,
               const at::Tensor& v_cache,
               const at::Tensor& num_split_per_seq,
               const TensorList& query_tables,
               const TensorList& block_tables,
               const TensorList& num_seqs_per_ctas,
               const TensorList& cta_ranks, const TensorList& kv_in_ctas,
               const std::vector<int64_t>& mnw,
               int64_t max_split_per_seq, double softmax_scale) {
  const at::Tensor tensors[] = {q,          k_cache,    v_cache,
                                out,        softmax_lse,
                                split_out,  split_lse,
                                num_split_per_seq};
  for (const auto& tensor : tensors) {
    check_cuda(tensor, "attention tensor");
    check_device_match(tensor, q, "attention tensor");
  }

  TORCH_CHECK(q.scalar_type() == at::kHalf ||
                  q.scalar_type() == at::kBFloat16,
              "attention supports only fp16 and bf16");
  check_dtype(k_cache, q.scalar_type(), "k_cache");
  check_dtype(v_cache, q.scalar_type(), "v_cache");
  check_dtype(out, q.scalar_type(), "out");
  check_dtype(softmax_lse, at::kFloat, "softmax_lse");
  check_dtype(split_out, at::kFloat, "split_out");
  check_dtype(split_lse, at::kFloat, "split_lse");
  check_dtype(num_split_per_seq, at::kInt, "num_split_per_seq");

  TORCH_CHECK(q.dim() == 4 && q.size(1) == 1,
              "q must have shape [B, 1, H, D]");
  TORCH_CHECK(k_cache.dim() == 4 && v_cache.sizes() == k_cache.sizes(),
              "K/V cache must have matching 4D shapes");
  TORCH_CHECK(out.sizes() == q.sizes(), "out and q shape mismatch");
  TORCH_CHECK(q.size(3) == 64 || q.size(3) == 128,
              "head dimension must be 64 or 128");
  TORCH_CHECK(k_cache.size(1) % 16 == 0,
              "page block size must be divisible by 16");
  TORCH_CHECK(k_cache.size(2) > 0 &&
                  q.size(2) % k_cache.size(2) == 0,
              "query heads must be divisible by KV heads");
  const int64_t h_ratio = q.size(2) / k_cache.size(2);
  TORCH_CHECK(h_ratio == 1 || h_ratio == 2 || h_ratio == 4 ||
                  h_ratio == 8,
              "supported GQA ratios are 1, 2, 4, and 8");
  TORCH_CHECK(max_split_per_seq > 0 && max_split_per_seq <= 32,
              "max_split_per_seq must be in [1, 32]");
  check_shape_1d(num_split_per_seq, q.size(0), "num_split_per_seq");
  TORCH_CHECK(softmax_lse.sizes() ==
                  at::IntArrayRef({q.size(0), q.size(2), 1}),
              "softmax_lse shape mismatch");
  TORCH_CHECK(split_out.dim() == 4 && split_out.size(0) == q.size(0) &&
                  split_out.size(1) == q.size(2) &&
                  split_out.size(2) >= max_split_per_seq &&
                  split_out.size(3) == q.size(3),
              "split_out shape mismatch");
  TORCH_CHECK(split_lse.dim() == 3 &&
                  split_lse.size(0) == q.size(0) &&
                  split_lse.size(1) == q.size(2) &&
                  split_lse.size(2) >= max_split_per_seq,
              "split_lse shape mismatch");

  for (const auto& tensor : tensors) {
    check_last_dim_contiguous(tensor, "attention tensor");
  }
  validate_metadata(q, query_tables, block_tables, num_seqs_per_ctas,
                    cta_ranks, kv_in_ctas, mnw);

  PACKED_ATTENTION_NAMESPACE::base_params base_param;
  set_params_base(base_param, q, k_cache, v_cache, out,
                  num_split_per_seq, softmax_lse, split_out, split_lse,
                  max_split_per_seq, softmax_scale);

  std::vector<PACKED_ATTENTION_NAMESPACE::packed_fwd_params> params;
  params.reserve(query_tables.size());
  for (size_t i = 0; i < query_tables.size(); ++i) {
    params.emplace_back(base_param);
    set_params_kernel(params.back(), query_tables[i], block_tables[i],
                      num_seqs_per_ctas[i], cta_ranks[i], kv_in_ctas[i],
                      mnw[3 * i], mnw[3 * i + 1], mnw[3 * i + 2]);
  }

  const c10::cuda::CUDAGuard device_guard(q.device());
  const int device_index = q.get_device();
  const cudaStream_t main_stream =
      c10::cuda::getCurrentCUDAStream(device_index).stream();
  const bool use_multi_stream =
      multi_stream_enabled() && query_tables.size() > 1;
  StreamPool* stream_pool = nullptr;
  std::unique_lock<std::mutex> stream_pool_lock;
  if (use_multi_stream) {
    stream_pool = &get_stream_pool(device_index);
    stream_pool_lock =
        std::unique_lock<std::mutex>(stream_pool->mutex_);
    stream_pool->ensure_size(query_tables.size());
  }
  const PACKED_ATTENTION_NAMESPACE::stream_context streams{
      main_stream,
      use_multi_stream ? &stream_pool->streams_ : nullptr,
      use_multi_stream ? &stream_pool->done_events_ : nullptr,
      use_multi_stream ? stream_pool->ready_event_ : nullptr,
      use_multi_stream,
  };

  if (q.scalar_type() == at::kHalf) {
    if (q.size(3) == 64) {
      PACKED_ATTENTION_NAMESPACE::packed_run_mha_fwd_splitkv_dispatch<cute::half_t, 64>(
          params, streams);
    } else {
      PACKED_ATTENTION_NAMESPACE::packed_run_mha_fwd_splitkv_dispatch<cute::half_t, 128>(
          params, streams);
    }
  } else if (q.size(3) == 64) {
    PACKED_ATTENTION_NAMESPACE::packed_run_mha_fwd_splitkv_dispatch<cutlass::bfloat16_t, 64>(
        params, streams);
  } else {
    PACKED_ATTENTION_NAMESPACE::packed_run_mha_fwd_splitkv_dispatch<cutlass::bfloat16_t, 128>(
        params, streams);
  }
}

}  // namespace ATTENTION_OP_NAMESPACE

#undef ATTENTION_MULTI_STREAM_ENV
#undef ATTENTION_OP_NAMESPACE
#undef ATTENTION_USE_MULTI_STREAM
