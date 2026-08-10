#include "preprocess.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace sam3 {
namespace {

struct FilterRow { int first = 0; std::vector<int16_t> weights; };
struct FilterTable { unsigned precision = 0; std::vector<FilterRow> rows; };

FilterTable linear_filters(int input_size, int output_size) {
  const double scale = static_cast<double>(input_size) / output_size;
  const double support = scale >= 1.0 ? scale : 1.0;
  const int max_interp_size = static_cast<int>(std::ceil(support)) * 2 + 1;
  std::vector<std::vector<double>> float_weights(output_size);
  FilterTable result; result.rows.resize(output_size);
  double global_max = 0.0;
  for (int out = 0; out < output_size; ++out) {
    const double center = (out + 0.5) * scale;
    const double inverse_scale = scale >= 1.0 ? 1.0 / scale : 1.0;
    int first = std::max(static_cast<int>(center - support + 0.5), 0);
    int size = std::min(static_cast<int>(center + support + 0.5), input_size) - first;
    size = std::clamp(size, 0, max_interp_size);
    auto& row = result.rows[out]; row.first = first;
    auto& weights = float_weights[out]; weights.resize(size);
    double total = 0.0;
    for (int offset = 0; offset < size; ++offset) {
      const double distance = std::abs((offset + first - center + 0.5) * inverse_scale);
      const double value = distance < 1.0 ? 1.0 - distance : 0.0;
      weights[offset] = value; total += value;
    }
    if (total != 0.0) for (double& value : weights) { value /= total; global_max = std::max(global_max, value); }
  }
  for (result.precision = 0; result.precision < 22; ++result.precision) {
    const int next = static_cast<int>(0.5 + global_max * (uint64_t(1) << (result.precision + 1)));
    if (next >= (1 << 15)) break;
  }
  const double multiplier = static_cast<double>(uint64_t(1) << result.precision);
  for (int out = 0; out < output_size; ++out) {
    auto& row = result.rows[out]; row.weights.resize(float_weights[out].size());
    for (size_t index = 0; index < row.weights.size(); ++index) {
      const double value = float_weights[out][index] * multiplier;
      row.weights[index] = static_cast<int16_t>(value < 0.0 ? static_cast<int>(value - 0.5) : static_cast<int>(value + 0.5));
    }
  }
  return result;
}

} // namespace

std::vector<float> preprocess_image(const uint8_t* image, int height, int width, int channels,
                                    int64_t stride, int output_size) {
  if (!image || height <= 0 || width <= 0 || (channels != 1 && channels != 3 && channels != 4) ||
      stride < int64_t(width) * channels || output_size <= 0)
    throw std::invalid_argument("invalid image passed to preprocess_image");
  const auto horizontal = linear_filters(width, output_size);
  const auto vertical = linear_filters(height, output_size);
  // The official path resizes uint8 first. Keep an 8-bit horizontal intermediate,
  // matching Pillow/TorchVision's two-pass quantization more closely than float-only resize.
  std::vector<uint8_t> temp(static_cast<size_t>(height) * output_size * 3);
  for (int y = 0; y < height; ++y) {
    const uint8_t* row = image + int64_t(y) * stride;
    for (int x = 0; x < output_size; ++x) {
      for (int rgb = 0; rgb < 3; ++rgb) {
        int sum = 1 << (horizontal.precision - 1);
        const auto& filter = horizontal.rows[x];
        for (size_t k = 0; k < filter.weights.size(); ++k) {
          const int source_x = filter.first + static_cast<int>(k);
          int source_channel = 0;
          if (channels != 1) source_channel = 2 - rgb; // BGR/BGRA -> RGB, alpha ignored.
          sum += row[source_x * channels + source_channel] * filter.weights[k];
        }
        temp[(static_cast<size_t>(y) * output_size + x) * 3 + rgb] =
            static_cast<uint8_t>(std::clamp(sum >> horizontal.precision, 0, 255));
      }
    }
  }
  std::vector<float> output(static_cast<size_t>(3) * output_size * output_size);
  const size_t plane = static_cast<size_t>(output_size) * output_size;
  for (int y = 0; y < output_size; ++y) {
    for (int x = 0; x < output_size; ++x) {
      for (int channel = 0; channel < 3; ++channel) {
        int sum = 1 << (vertical.precision - 1);
        const auto& filter = vertical.rows[y];
        for (size_t k = 0; k < filter.weights.size(); ++k) {
          const int source_y = filter.first + static_cast<int>(k);
          sum += temp[(static_cast<size_t>(source_y) * output_size + x) * 3 + channel] * filter.weights[k];
        }
        const uint8_t resized = static_cast<uint8_t>(std::clamp(sum >> vertical.precision, 0, 255));
        output[static_cast<size_t>(channel) * plane + static_cast<size_t>(y) * output_size + x] =
            static_cast<float>(resized) * (2.0f / 255.0f) - 1.0f;
      }
    }
  }
  return output;
}

} // namespace sam3
