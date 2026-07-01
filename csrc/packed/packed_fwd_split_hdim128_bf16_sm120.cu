#include "packed_fwd_launch_template.h"

namespace PACKED_ATTENTION_NAMESPACE {

template void packed_run_mha_fwd_splitkv_dispatch<cutlass::bfloat16_t, 128>(
    std::vector<packed_fwd_params>& params, const stream_context& streams);

}
