#include "ops.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.doc() = "SM120 PackedAttention CUDA candidate";
  module.def("packed_attention", &packed_attention_op::attention);
}
