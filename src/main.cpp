#include "ops.h"
#include <cstdio>

int main(int argc, char *argv[]) {
  if (argc < 2) {
    std::printf("usage: %s <tokenizer.json>\n", argv[0]);
    return 1;
  }

  // cat, was, it
  std::vector<std::vector<float>> queries = {
      {1, 0, 0, 1}, {0, 1, 0, 1}, {1, 0, 0, 1}};
  std::vector<std::vector<float>> keys = {
      {4, 0, 4, 0}, {0, 4, 0, 4}, {0, 0, 0, 0}};
  std::vector<std::vector<float>> values = {
      {10, 0, 10, 0}, {0, 10, 0, 10}, {5, 5, 5, 5}};
  size_t head_count = 2;

  for (const std::vector<float> &output :
       multi_head_attention(queries, keys, values, head_count)) {
    for (float number : output) {
      std::printf("%f ", number);
    }
    std::printf("\n");
  }
}
