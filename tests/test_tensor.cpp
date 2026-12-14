#include <cstdio>
#include <cstring>
#include "tensor.h"

// Makes a float from raw bits, e.g. 0x3F800000 -> 1.0f
static float float_from_bits(uint32_t bits) {
  float f;
  std::memcpy(&f, &bits, sizeof(float));
  return f;
}

int main() {
  int failures = 0;

  // ---- bf16_to_f32: BF16 bits -> float ----
  {
    uint16_t inputs[] = {0x3F80, 0xC000, 0x4049, 0x0000};
    float expected[] = {1.0f, -2.0f, 3.140625f, 0.0f};

    for (int i = 0; i < 4; i++) {
      float got = bf16_to_f32({inputs[i]});
      if (got != expected[i]) {
        std::printf("FAIL bf16_to_f32(0x%04X): got %g, expected %g\n",
                    inputs[i], got, expected[i]);
        failures++;
      }
    }
  }

  // ---- f32_to_bf16: float -> BF16 bits, with rounding ----
  {
    uint32_t inputs[] = {0x3F800000,  // 1.0          no rounding needed
                         0x3F811234,  // below half   round down
                         0x3F817FFF,  // just below   round down
                         0x3F81FFFF,  // above half   round up
                         0x3F818000,  // tie, odd     round up to even
                         0x3F808000,  // tie, even    stay
                         0x3F7FFFFF}; // carry into the exponent -> 1.0
    uint16_t expected[] = {0x3F80, 0x3F81, 0x3F81, 0x3F82,
                           0x3F82, 0x3F80, 0x3F80};

    for (int i = 0; i < 7; i++) {
      uint16_t got = f32_to_bf16(float_from_bits(inputs[i])).bits;
      if (got != expected[i]) {
        std::printf("FAIL f32_to_bf16(0x%08X): got 0x%04X, expected 0x%04X\n",
                    inputs[i], got, expected[i]);
        failures++;
      }
    }
  }

  // ---- numel: number of elements = all shape sizes multiplied ----
  {
    Tensor t;
    t.dtype = DType::F32;

    t.shape = {2, 3};
    if (numel(t) != 6) {
      std::printf("FAIL numel {2,3}: got %lld, expected 6\n",
                  (long long)numel(t));
      failures++;
    }

    t.shape = {1024};
    if (numel(t) != 1024) {
      std::printf("FAIL numel {1024}: got %lld, expected 1024\n",
                  (long long)numel(t));
      failures++;
    }

    t.shape = {151936, 1024}; // Qwen3 embedding
    if (numel(t) != 155582464) {
      std::printf("FAIL numel {151936,1024}: got %lld, expected 155582464\n",
                  (long long)numel(t));
      failures++;
    }
  }

  if (failures == 0) {
    std::printf("all tests passed\n");
    return 0;
  }
  std::printf("%d test(s) failed\n", failures);
  return 1;
}
