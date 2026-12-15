#include "tokenizer.h"
#include <cstdio>

int main(int argc, char *argv[]) {
  if (argc < 2) {
    std::printf("usage: %s <tokenizer.json>\n", argv[0]);
    return 1;
  }

  Tokenizer tokenizer = load_tokenizer(argv[1]);
  std::printf("tokens: %zu\n", tokenizer.vocab.size());

  std::vector<int> ids = {785, 6722, 315, 9625, 374, 12095};
  std::string text = decode(tokenizer, ids);
  std::printf("%s\n", text.c_str());

  std::vector<int> symbol_numbers = build_symbol_numbers();
  std::printf("H: %d\n", symbol_numbers['H']);
  std::printf("new line: %d\n", symbol_numbers['\n']);
  std::printf("space: %d\n", symbol_numbers[' ']);
  return 0;
}
