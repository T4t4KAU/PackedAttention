#include "ops.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.doc() = "Frozen standalone PAT CUDA baseline";
  module.def("pat_attention", &pat_baseline_op::attention);
}
