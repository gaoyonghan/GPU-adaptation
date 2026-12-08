#include <ATen/ATen.h>
#include <torch/library.h>

std::tuple<at::Tensor, at::Tensor> IoUBox3DCpu(
    const at::Tensor& boxes1, const at::Tensor& boxes2);

TORCH_LIBRARY(wilddet3d, m) {
  m.def("iou_box3d(Tensor boxes1, Tensor boxes2) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(wilddet3d, CPU, m) {
  m.impl("iou_box3d", IoUBox3DCpu);
}
