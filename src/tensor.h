#pragma once

#include <cstdint>

struct bfloat16 {
  uint16_t bits;
};

float bf16_to_f32(bfloat16);

bfloat16 f32_to_bf16(float);
