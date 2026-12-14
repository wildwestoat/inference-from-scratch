#include <ios>
#include <iostream>
#include "tensor.h"
#include <iomanip>

int main(int argc, char *argv[]) {
  // float x = bf16_to_f32({0x3F80});
  // std::cout << x << "\n";

  bfloat16 b = f32_to_bf16(1.0f);

  std::cout << "0x" << std::hex << std::uppercase << std::setw(4)
            << std::setfill('0') << b.bits << std::dec << "\n";

  return 0;
}
