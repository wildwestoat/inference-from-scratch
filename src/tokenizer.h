#pragma once

#include <string>
#include <vector>

struct Tokenizer {
  std::vector<std::string> vocab;
};

Tokenizer load_tokenizer(const std::string &path);
std::string decode(const Tokenizer &tokenizer,
                   const std::vector<int> &token_ids);
std::vector<int> build_symbol_numbers();
