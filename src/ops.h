#pragma once

#include <vector>

float dot(const std::vector<float> &a, const std::vector<float> &b);
std::vector<float> softmax(const std::vector<float> &scores);
std::vector<float> attend(const std::vector<float> &query,
                          const std::vector<std::vector<float>> &keys,
                          const std::vector<std::vector<float>> &values);
