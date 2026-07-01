#pragma once

#include <torch/extension.h>

#include <cstdint>
#include <vector>

using TensorList = std::vector<at::Tensor>;

namespace packed_attention_op {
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
               int64_t max_split_per_seq, double softmax_scale);
}
