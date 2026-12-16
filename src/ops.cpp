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

std::vector<std::vector<float>>
take_head(const std::vector<std::vector<float>> &rows, size_t head,
          size_t head_dim) {
  size_t start = head * head_dim;
  size_t end = start + head_dim;

  std::vector<std::vector<float>> head_rows;
  for (const std::vector<float> &row : rows) {
    std::vector<float> part;

    for (size_t i = start; i < end; i++) {
      part.push_back(row.at(i));
    }

    head_rows.push_back(part);
  }
  return head_rows;
}

std::vector<std::vector<float>>
multi_head_attention(const std::vector<std::vector<float>> &queries,
                     const std::vector<std::vector<float>> &keys,
                     const std::vector<std::vector<float>> &values,
                     size_t head_count) {
  size_t head_dim = queries.at(0).size() / head_count;

  std::vector<std::vector<float>> outputs(queries.size());
  for (size_t head = 0; head < head_count; head++) {
    std::vector<std::vector<float>> head_queries =
        take_head(queries, head, head_dim);
    std::vector<std::vector<float>> head_keys = take_head(keys, head, head_dim);
    std::vector<std::vector<float>> head_values =
        take_head(values, head, head_dim);

    std::vector<std::vector<float>> head_outputs =
        self_attention(head_queries, head_keys, head_values);

    for (size_t word = 0; word < outputs.size(); word++) {
      for (float number : head_outputs[word]) {
        outputs[word].push_back(number);
      }
    }
  }
  return outputs;
}
