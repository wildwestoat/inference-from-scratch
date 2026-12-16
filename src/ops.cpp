#include "ops.h"
#include <cmath>
#include <stdexcept>

float dot(const std::vector<float> &a, const std::vector<float> &b) {
  if (a.size() != b.size()) {
    throw std::runtime_error("dot: a and b have different sizes");
  }

  float sum = 0.0f;
  for (size_t i = 0; i < a.size(); i++) {
    sum += (a[i] * b[i]);
  }
  return sum;
}

std::vector<float> softmax(const std::vector<float> &scores) {
  std::vector<float> weights(scores.size());

  float sum = 0.0f;
  for (size_t i = 0; i < scores.size(); i++) {
    weights[i] = std::exp(scores[i]);
    sum += weights[i];
  }

  for (size_t i = 0; i < weights.size(); i++) {
    weights[i] = weights[i] / sum;
  }
  return weights;
}

std::vector<float> attend(const std::vector<float> &query,
                          const std::vector<std::vector<float>> &keys,
                          const std::vector<std::vector<float>> &values) {
  float scale = std::sqrt(static_cast<float>(query.size()));
  if (keys.empty() || keys.size() != values.size()) {
    throw std::runtime_error(
        "attend: need one key and one value for each word");
  }

  std::vector<float> scores(keys.size());
  for (size_t i = 0; i < keys.size(); i++) {
    scores[i] = dot(query, keys[i]) / scale;
  }

  std::vector<float> weights = softmax(scores);

  std::vector<float> output(values[0].size(), 0.0f);
  for (size_t i = 0; i < values.size(); i++) {
    for (size_t j = 0; j < output.size(); j++) {
      output[j] += weights[i] * values[i][j];
    }
  }
  return output;
}

std::vector<std::vector<float>>
self_attention(const std::vector<std::vector<float>> &queries,
               const std::vector<std::vector<float>> &keys,
               const std::vector<std::vector<float>> &values) {
  if (queries.size() != keys.size() || keys.size() != values.size()) {
    throw std::runtime_error(
        "self_attention: need one query, key and value for each word");
  }

  std::vector<std::vector<float>> seen_keys;
  std::vector<std::vector<float>> seen_values;
  std::vector<std::vector<float>> outputs;

  for (size_t i = 0; i < queries.size(); i++) {
    seen_keys.push_back(keys[i]);
    seen_values.push_back(values[i]);

    outputs.push_back(attend(queries[i], seen_keys, seen_values));
  }
  return outputs;
}

std::vector<float> matvec(const std::vector<std::vector<float>> &matrix,
                          const std::vector<float> &input) {
  std::vector<float> output(matrix.size());
  for (size_t row = 0; row < matrix.size(); row++) {
    output[row] = dot(matrix[row], input);
  }
  return output;
}

std::vector<std::vector<float>>
linear(const std::vector<std::vector<float>> &weights,
       const std::vector<std::vector<float>> &words) {
  std::vector<std::vector<float>> outputs;
  for (const std::vector<float> &word : words) {
    outputs.push_back(matvec(weights, word));
  }
  return outputs;
}

std::vector<std::vector<float>>
attention_layer(const AttentionWeights &weights,
                const std::vector<std::vector<float>> &words) {
  std::vector<std::vector<float>> queries = linear(weights.query, words);
  std::vector<std::vector<float>> keys = linear(weights.key, words);
  std::vector<std::vector<float>> values = linear(weights.value, words);

  return self_attention(queries, keys, values);
}
