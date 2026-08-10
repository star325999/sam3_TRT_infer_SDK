#pragma once

#include "postprocess.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace sam3 {

struct TileRect {
  int x = 0;
  int y = 0;
  int width = 0;
  int height = 0;
};

struct TilePrediction {
  TileRect tile;
  NativePrediction prediction;
};

struct TiledInferenceStats {
  size_t tile_count = 0;
  size_t raw_instances = 0;
  size_t merged_instances = 0;
};

using TilePredictor = std::function<NativePrediction(
    const uint8_t* image, int height, int width, int channels, int64_t row_stride)>;

std::vector<TileRect> make_tile_grid(int height, int width, int tile_size, float overlap);

NativePrediction merge_tile_predictions(int height, int width, std::vector<TilePrediction> tiles,
                                        TiledInferenceStats* stats = nullptr);

NativePrediction predict_tiled(const uint8_t* image, int height, int width, int channels,
                               int64_t row_stride, int tile_size, float overlap,
                               const TilePredictor& predictor, TiledInferenceStats* stats = nullptr);

} // namespace sam3
