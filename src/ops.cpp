#include "ops.h"
#include <stdexcept>
#include <cmath>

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
