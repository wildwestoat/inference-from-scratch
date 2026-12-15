#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <nlohmann/json.hpp>

int main(int argc, char *argv[]) {
  if (argc < 2) {
    std::printf("usage: %s <model.safetensors>\n", argv[0]);
    return 1;
  }

  std::ifstream file(argv[1], std::ios::binary);
  if (!file) {
    std::printf("cannot open %s\n", argv[1]);
    return 1;
  }

  uint64_t header_size = 0;
  file.read(reinterpret_cast<char *>(&header_size), 8);

  std::printf("header size: %llu bytes\n", (unsigned long long)header_size);

  std::string header(header_size, '\0');
  file.read(&header[0], header_size);

  nlohmann::json doc = nlohmann::json::parse(header);

  int count = 0;
  for (auto &[name, info] : doc.items()) {
    if (name == "__metadata__")
      continue;

    std::string dtype = info["dtype"];
    std::printf("%s %s [ ", name.c_str(), dtype.c_str());

    for (int64_t dim : info["shape"]) {
      std::printf("%lld ", (long long)dim);
    }
    std::cout << "]\n";

    count++;
  }

  std::printf("tensor: %d\n", count);

  return 0;
}
