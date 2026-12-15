#pragma once

#include "tensor.h"
#include <cstdint>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>

struct SafetensorsFile {
  std::ifstream file;
  nlohmann::json header;
  uint64_t data_start = 0;
};

SafetensorsFile open_safetensors(const std::string &path);
Tensor load_tensor(SafetensorsFile &sf, const std::string &name);
