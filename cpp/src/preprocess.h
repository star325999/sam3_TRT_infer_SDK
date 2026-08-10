#pragma once

#include <cstdint>
#include <vector>

namespace sam3 {

// TorchVision-compatible uint8 antialiased bilinear resize followed by
// RGB conversion and (x / 255 - .5) / .5 normalization into NCHW.
std::vector<float> preprocess_image(const uint8_t* image, int height, int width, int channels,
                                    int64_t stride, int output_size = 1008);

} // namespace sam3
