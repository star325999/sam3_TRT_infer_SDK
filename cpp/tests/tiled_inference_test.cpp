#include "tiled_inference.h"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void add_global_rectangle(sam3::TilePrediction& tile_prediction, int x, int y, int width, int height,
                          float score) {
  const cv::Rect tile(tile_prediction.tile.x, tile_prediction.tile.y,
                      tile_prediction.tile.width, tile_prediction.tile.height);
  const cv::Rect clipped = tile & cv::Rect(x, y, width, height);
  if (clipped.empty()) return;
  auto& prediction = tile_prediction.prediction;
  sam3_instance_v1 instance{};
  instance.id = static_cast<uint32_t>(prediction.instances.size() + 1);
  instance.score = score;
  instance.x1 = float(clipped.x - tile.x); instance.y1 = float(clipped.y - tile.y);
  instance.x2 = float(clipped.x + clipped.width - tile.x);
  instance.y2 = float(clipped.y + clipped.height - tile.y);
  instance.first_contour = static_cast<uint32_t>(prediction.contours.size());
  sam3_contour_v1 contour{};
  contour.first_point = static_cast<uint32_t>(prediction.points.size()); contour.point_count = 4;
  const int left = clipped.x - tile.x, top = clipped.y - tile.y;
  const int right = left + clipped.width - 1, bottom = top + clipped.height - 1;
  prediction.points.insert(prediction.points.end(), {{left, top}, {right, top}, {right, bottom}, {left, bottom}});
  prediction.contours.push_back(contour); instance.contour_count = 1;
  prediction.instances.push_back(instance);
}

sam3::TilePrediction make_tile(int x, int y, int width, int height) {
  sam3::TilePrediction value;
  value.tile = {x, y, width, height};
  value.prediction.width = width; value.prediction.height = height;
  return value;
}

void test_grid() {
  const auto grid = sam3::make_tile_grid(180, 220, 100, 0.1f);
  require(grid.size() == 6, "unexpected tile count");
  require(grid.front().x == 0 && grid.front().y == 0, "grid origin is wrong");
  require(grid.back().x == 120 && grid.back().y == 80, "last tile is not edge-anchored");
  const auto small = sam3::make_tile_grid(40, 60, 100, 0.1f);
  require(small.size() == 1 && small[0].width == 60 && small[0].height == 40,
          "small image should use one unpadded tile");
  bool rejected = false;
  try { (void)sam3::make_tile_grid(100, 100, 1, 0.9f); }
  catch (const std::invalid_argument&) { rejected = true; }
  require(rejected, "zero-stride tiling was accepted");
}

void test_horizontal_merge() {
  std::vector<sam3::TilePrediction> tiles;
  tiles.push_back(make_tile(0, 0, 100, 100));
  tiles.push_back(make_tile(80, 0, 100, 100));
  add_global_rectangle(tiles[0], 70, 30, 41, 11, 0.8f);
  add_global_rectangle(tiles[1], 70, 30, 41, 11, 0.9f);
  sam3::TiledInferenceStats stats;
  const auto result = sam3::merge_tile_predictions(100, 180, std::move(tiles), &stats);
  require(stats.tile_count == 2 && stats.raw_instances == 2 && stats.merged_instances == 1,
          "horizontal instance did not merge");
  require(result.instances.size() == 1 && std::abs(result.instances[0].score - 0.9f) < 1e-6f,
          "merged score is wrong");
  require(result.instances[0].x1 == 70.0f && result.instances[0].x2 == 111.0f,
          "merged absolute box is wrong");
  require(result.union_mask[35 * 180 + 70] == 255 && result.union_mask[35 * 180 + 110] == 255,
          "merged union mask lost a tile fragment");
}

void test_distinct_instances() {
  std::vector<sam3::TilePrediction> tiles;
  tiles.push_back(make_tile(0, 0, 100, 100));
  tiles.push_back(make_tile(80, 0, 100, 100));
  add_global_rectangle(tiles[0], 80, 10, 31, 8, 0.9f);
  add_global_rectangle(tiles[1], 80, 40, 31, 8, 0.8f);
  const auto result = sam3::merge_tile_predictions(100, 180, std::move(tiles));
  require(result.instances.size() == 2, "different instances were incorrectly merged");
  require(result.instances[0].id == 1 && result.instances[1].id == 2 &&
          result.instances[0].score >= result.instances[1].score, "IDs or score order are wrong");
}

void test_four_tile_corner_merge() {
  std::vector<sam3::TilePrediction> tiles;
  tiles.push_back(make_tile(0, 0, 100, 100));
  tiles.push_back(make_tile(80, 0, 100, 100));
  tiles.push_back(make_tile(0, 80, 100, 100));
  tiles.push_back(make_tile(80, 80, 100, 100));
  for (size_t index = 0; index < tiles.size(); ++index)
    add_global_rectangle(tiles[index], 70, 70, 41, 41, 0.9f - float(index) * 0.05f);
  const auto result = sam3::merge_tile_predictions(180, 180, std::move(tiles));
  require(result.instances.size() == 1, "four-tile instance did not merge transitively");
  require(result.instances[0].contour_count == 1, "merged rectangle should have one external contour");
  require(result.instances[0].x1 == 70.0f && result.instances[0].y1 == 70.0f &&
          result.instances[0].x2 == 111.0f && result.instances[0].y2 == 111.0f,
          "four-tile merged box is wrong");
}

} // namespace

int main() {
  try {
    test_grid(); test_horizontal_merge(); test_distinct_instances(); test_four_tile_corner_merge();
    std::cout << "tiled inference synthetic tests: PASS\n";
    return 0;
  } catch (const std::exception& exception) {
    std::cerr << "tiled inference synthetic tests: FAIL: " << exception.what() << '\n';
    return 1;
  }
}
