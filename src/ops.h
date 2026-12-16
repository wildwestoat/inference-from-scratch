#pragma once

#include <vector>

float dot(const std::vector<float> &a, const std::vector<float> &b);

std::vector<float> softmax(const std::vector<float> &scores);

std::vector<float> attend(const std::vector<float> &query,
                          const std::vector<std::vector<float>> &keys,
                          const std::vector<std::vector<float>> &values);

std::vector<std::vector<float>>

self_attention(const std::vector<std::vector<float>> &queries,
               const std::vector<std::vector<float>> &keys,
               const std::vector<std::vector<float>> &values);
std::vector<float> matvec(const std::vector<std::vector<float>> &matrix,
                          const std::vector<float> &input);

std::vector<std::vector<float>>
linear(const std::vector<std::vector<float>> &weights,
       const std::vector<std::vector<float>> &words);

struct AttentionWeights {
  std::vector<std::vector<float>> query;
  std::vector<std::vector<float>> key;
  std::vector<std::vector<float>> value;
};

std::vector<std::vector<float>>
attention_layer(const AttentionWeights &weights,
                const std::vector<std::vector<float>> &words);

std::vector<std::vector<float>>
take_head(const std::vector<std::vector<float>> &rows, size_t head,
          size_t head_dim);

std::vector<std::vector<float>>
multi_head_attention(const std::vector<std::vector<float>> &queries,
                     const std::vector<std::vector<float>> &keys,
                     const std::vector<std::vector<float>> &values,
                     size_t head_count);
