#include "tensor.h"
#include <cstdint>
#include <cstring>

float bf16_to_f32(bfloat16 bf16) {
  uint32_t ui32 = bf16.bits;
  ui32 = ui32 << 16;

  float f;
  std::memcpy(&f, &ui32, sizeof(float));

  return f;
}

bfloat16 f32_to_bf16(float f) {
  uint32_t ui32;
  std::memcpy(&ui32, &f, sizeof(float));

  // find out if the it even or odd
  uint32_t lsb = (ui32 >> 16) & 1;

  // if it's odd, it will turn 0x7FFF to 0x8000 which
  // is the half of fraction.
  ui32 += 0x7FFF + lsb;

  // turn to bfloat16
  ui32 = ui32 >> 16;

  bfloat16 bf16;
  bf16.bits = ui32;

  return bf16;
}

int64_t numel(const Tensor &t) {
  int64_t n = 1;

  for (int64_t dim : t.shape) {
    n *= dim;
  }
  return n;
}
