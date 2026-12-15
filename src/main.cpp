#include <cstdio>
#include "ops.h"

int main(int argc, char *argv[]) {
  if (argc < 2) {
    std::printf("usage: %s <tokenizer.json>\n", argv[0]);
    return 1;
  }

  std::vector<float> query = {1, 0};
  std::vector<std::vector<float>> keys = {{4, 0}, {0, 4}, {0, 0}};
  std::vector<std::vector<float>> values = {{10, 0}, {0, 10}, {5, 5}};

  std::vector<float> output = attend(query, keys, values);
  std::printf("%f %f\n", output[0], output[1]);
  return 0;
}
