#pragma once

#include <cstdint>
#include <vector>

struct bfloat16 {
  uint16_t bits;
};

float bf16_to_f32(bfloat16);

bfloat16 f32_to_bf16(float);

enum class DType { F32, BF16 };

struct Tensor {
  std::vector<int64_t> shape;
  DType dtype;
  std::vector<uint8_t> data;
};

int64_t numel(const Tensor &t);
