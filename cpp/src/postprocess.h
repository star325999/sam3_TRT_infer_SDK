#pragma once

#include "sam3_c_api.h"
#include <cstdint>
#include <vector>

namespace sam3 {

struct NativePrediction {
  int height = 0;
  int width = 0;
  std::vector<uint8_t> union_mask;
  std::vector<sam3_instance_v1> instances;
  std::vector<sam3_contour_v1> contours;
  std::vector<sam3_point_i32> points;
};

NativePrediction postprocess_streaming(const float* boxes, const float* logits, float presence_logit,
                                       const float* mask_logits, int query_count, int mask_height,
                                       int mask_width, int output_height, int output_width,
                                       float score_threshold, float mask_threshold);

} // namespace sam3
