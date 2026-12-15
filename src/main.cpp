#include <cstdio>
#include "loader.h"

int main(int argc, char *argv[]) {
  if (argc < 2) {
    std::printf("usage: %s <model.safetensors>\n", argv[0]);
    return 1;
  }

  SafetensorsFile sf = open_safetensors(argv[1]);
  Tensor t = load_tensor(sf, "model.layers.0.mlp.down_proj.weight");

  std::printf("dims: %zu\n", t.shape.size());
  std::printf("numel: %lld\n", (long long)numel(t));
  std::printf("bytes: %zu\n", t.data.size());

  return 0;
}
