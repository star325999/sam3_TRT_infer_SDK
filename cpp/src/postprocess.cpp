#include "postprocess.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <limits>
#include <stdexcept>

namespace sam3 {
namespace {
float sigmoid(float value) {
  value = std::clamp(value, -80.0f, 80.0f);
  return 1.0f / (1.0f + std::exp(-value));
}
} // namespace

NativePrediction postprocess_streaming(const float* boxes, const float* logits, float presence_logit,
                                       const float* mask_logits, int query_count, int mask_height,
                                       int mask_width, int output_height, int output_width,
                                       float score_threshold, float mask_threshold) {
  if (!boxes || !logits || !mask_logits || query_count <= 0 || mask_height <= 0 || mask_width <= 0 ||
      output_height <= 0 || output_width <= 0) throw std::invalid_argument("invalid decoder output");
  NativePrediction result; result.height = output_height; result.width = output_width;
  result.union_mask.assign(static_cast<size_t>(output_height) * output_width, 0);
  const float presence = sigmoid(presence_logit);
  std::vector<std::pair<float, int>> selected;
  for (int index = 0; index < query_count; ++index) {
    const float score = sigmoid(logits[index]) * presence;
    if (score > score_threshold) selected.emplace_back(score, index);
  }
  std::sort(selected.begin(), selected.end(), [](const auto& left, const auto& right) {
    return left.first > right.first || (left.first == right.first && left.second < right.second);
  });
  cv::Mat union_mat(output_height, output_width, CV_8UC1, result.union_mask.data());
  const float logit_threshold = mask_threshold <= 0.0f ? -std::numeric_limits<float>::infinity() :
      (mask_threshold >= 1.0f ? std::numeric_limits<float>::infinity() :
       std::log(mask_threshold / (1.0f - mask_threshold)));
  for (size_t rank = 0; rank < selected.size(); ++rank) {
    const int index = selected[rank].second;
    cv::Mat low(mask_height, mask_width, CV_32FC1,
                const_cast<float*>(mask_logits + static_cast<size_t>(index) * mask_height * mask_width));
    cv::Mat resized, binary;
    cv::resize(low, resized, cv::Size(output_width, output_height), 0.0, 0.0, cv::INTER_LINEAR);
    cv::compare(resized, logit_threshold, binary, cv::CMP_GT);
    cv::bitwise_or(union_mat, binary, union_mat);
    std::vector<std::vector<cv::Point>> found;
    cv::findContours(binary, found, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    const float cx = boxes[index * 4], cy = boxes[index * 4 + 1];
    const float bw = boxes[index * 4 + 2], bh = boxes[index * 4 + 3];
    sam3_instance_v1 instance{};
    instance.id = static_cast<uint32_t>(rank + 1); instance.score = selected[rank].first;
    instance.x1 = std::clamp((cx - bw * 0.5f) * output_width, 0.0f, float(output_width));
    instance.y1 = std::clamp((cy - bh * 0.5f) * output_height, 0.0f, float(output_height));
    instance.x2 = std::clamp((cx + bw * 0.5f) * output_width, 0.0f, float(output_width));
    instance.y2 = std::clamp((cy + bh * 0.5f) * output_height, 0.0f, float(output_height));
    instance.first_contour = static_cast<uint32_t>(result.contours.size());
    for (const auto& contour_points : found) {
      if (contour_points.empty()) continue;
      sam3_contour_v1 contour{};
      contour.first_point = static_cast<uint32_t>(result.points.size());
      contour.point_count = static_cast<uint32_t>(contour_points.size());
      for (const cv::Point& point : contour_points) result.points.push_back({point.x, point.y});
      result.contours.push_back(contour);
    }
    instance.contour_count = static_cast<uint32_t>(result.contours.size()) - instance.first_contour;
    result.instances.push_back(instance);
    // resized/binary go out of scope here: no [N,H,W] full-resolution allocation exists.
  }
  return result;
}

} // namespace sam3
