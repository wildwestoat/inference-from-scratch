#include "ops.h"
#include <cstdio>

int main(int argc, char *argv[]) {
  if (argc < 2) {
    std::printf("usage: %s <tokenizer.json>\n", argv[0]);
    return 1;
  }

  AttentionWeights weights;
  weights.query = {{1, 0, 1}, {0, 1, 0}};
  weights.key = {{4, 0, 0}, {0, 4, 0}};
  weights.value = {{10, 0, 5}, {0, 10, 5}};

  // cat, was, it
  std::vector<std::vector<float>> words = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};

  for (const std::vector<float> &output : attention_layer(weights, words)) {
    std::printf("%f %f\n", output[0], output[1]);
  }
  return 0;
}
