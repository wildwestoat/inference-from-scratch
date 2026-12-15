#include "tokenizer.h"
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

constexpr int kSymbolCount = 256; // a byte can be 0 to 255

bool is_visible(int byte) {
  return (byte >= 0x21 && byte <= 0x7E) ||
         (byte >= 0xA1 && byte <= 0xFF && byte != 0xAD);
}

Tokenizer load_tokenizer(const std::string &path) {
  std::ifstream file(path);
  if (!file) {
    throw std::runtime_error("cannot open " + path);
  }

  nlohmann::json doc = nlohmann::json::parse(file);
  auto &doc_vocab = doc.at("model").at("vocab");

  Tokenizer tokenizer;
  tokenizer.vocab.resize(doc_vocab.size());
  for (auto &[token, id] : doc_vocab.items()) {
    tokenizer.vocab.at(id) = token;
  }
  return tokenizer;
}

std::string decode(const Tokenizer &tokenizer,
                   const std::vector<int> &token_ids) {
  const std::string space_symbol = "Ġ";

  std::string text;
  for (auto id : token_ids) {
    text += tokenizer.vocab.at(id);
  }

  size_t pos = text.find(space_symbol);
  while (pos != std::string::npos) {
    text.replace(pos, space_symbol.size(), " ");
    pos = text.find(space_symbol);
  }
  return text;
}

std::vector<int> build_symbol_numbers() {
  std::vector<int> symbol_numbers(kSymbolCount);
  int next_free = kSymbolCount;

  for (int byte = 0; byte < kSymbolCount; byte++) {
    if (is_visible(byte)) {
      symbol_numbers[byte] = byte;
    } else {
      symbol_numbers[byte] = next_free;
      next_free++;
    }
  }

  return symbol_numbers;
}
