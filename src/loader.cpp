#include "loader.h"
#include "nlohmann/json_fwd.hpp"
#include "tensor.h"
#include <cstdint>
#include <stdexcept>

SafetensorsFile open_safetensors(const std::string &path) {
  SafetensorsFile sf;
  sf.file.open(path, std::ios::binary);
  if (!sf.file) {
    throw std::runtime_error("cannot open " + path);
  }

  uint64_t header_size = 0;
  sf.file.read(reinterpret_cast<char *>(&header_size), sizeof(uint64_t));

  std::string text(header_size, '\0');
  sf.file.read(&text[0], header_size);

  sf.header = nlohmann::json::parse(text);
  sf.data_start = sizeof(uint64_t) + header_size;

  return sf;
}

Tensor load_tensor(SafetensorsFile &sf, const std::string &name) {
  auto &info = sf.header.at(name);
  int64_t begin = info.at("data_offsets")[0];
  int64_t end = info.at("data_offsets")[1];

  Tensor t;
  std::string dtype = info.at("dtype");
  if (dtype == "F32") {
    t.dtype = DType::F32;
  } else if (dtype == "BF16") {
    t.dtype = DType::BF16;
  } else {
    throw std::runtime_error("unsupported dtype " + dtype + " in " + name);
  }

  auto &shape = info.at("shape");
  for (int64_t dim : shape) {
    t.shape.push_back(dim);
  }

  int64_t nbytes = end - begin;

  t.data.resize(nbytes);
  sf.file.seekg(sf.data_start + begin);
  sf.file.read(reinterpret_cast<char *>(t.data.data()), nbytes);

  return t;
}
