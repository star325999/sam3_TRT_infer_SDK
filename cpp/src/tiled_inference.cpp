#include "tiled_inference.h"
#include "protocol.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace sam3 {
namespace {

std::vector<int> make_axis_starts(int length, int tile_size, int stride) {
  if (length <= tile_size) return {0};
  const int final_start = length - tile_size;
  std::vector<int> starts{0};
  while (starts.back() < final_start) {
    const int next = std::min(final_start, starts.back() + stride);
    if (next <= starts.back()) throw std::invalid_argument("tile stride does not advance");
    starts.push_back(next);
  }
  return starts;
}

struct Candidate {
  size_t tile_index = 0;
  size_t stable_index = 0;
  float score = 0.0f;
  float model_box[4]{};
  cv::Rect bounds;
  std::vector<std::vector<cv::Point>> contours;
};

cv::Rect tile_cv_rect(const TileRect& tile) {
  return {tile.x, tile.y, tile.width, tile.height};
}

void draw_candidate(cv::Mat& destination, const Candidate& candidate, const cv::Rect& roi) {
  if (candidate.contours.empty() || destination.empty()) return;
  cv::drawContours(destination, candidate.contours, -1, cv::Scalar(255), cv::FILLED, cv::LINE_8,
                   cv::noArray(), std::numeric_limits<int>::max(), cv::Point(-roi.x, -roi.y));
}

double overlap_similarity(const Candidate& left, const Candidate& right, const cv::Rect& overlap) {
  if (left.contours.empty() || right.contours.empty() || (left.bounds & overlap).empty() ||
      (right.bounds & overlap).empty()) return 0.0;
  cv::Mat left_mask(overlap.height, overlap.width, CV_8UC1, cv::Scalar(0));
  cv::Mat right_mask(overlap.height, overlap.width, CV_8UC1, cv::Scalar(0));
  draw_candidate(left_mask, left, overlap);
  draw_candidate(right_mask, right, overlap);
  if (cv::countNonZero(left_mask) == 0 || cv::countNonZero(right_mask) == 0) return 0.0;
  const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
  cv::dilate(left_mask, left_mask, kernel);
  cv::dilate(right_mask, right_mask, kernel);
  cv::Mat intersection, union_mask;
  cv::bitwise_and(left_mask, right_mask, intersection);
  cv::bitwise_or(left_mask, right_mask, union_mask);
  const int union_pixels = cv::countNonZero(union_mask);
  return union_pixels ? static_cast<double>(cv::countNonZero(intersection)) / union_pixels : 0.0;
}

class DisjointSets {
 public:
  explicit DisjointSets(const std::vector<Candidate>& candidates)
      : parent_(candidates.size()), size_(candidates.size(), 1), tile_sets_(candidates.size()) {
    std::iota(parent_.begin(), parent_.end(), size_t(0));
    for (size_t index = 0; index < candidates.size(); ++index)
      tile_sets_[index].insert(candidates[index].tile_index);
  }

  size_t find(size_t value) {
    if (parent_[value] != value) parent_[value] = find(parent_[value]);
    return parent_[value];
  }

  bool unite(size_t left, size_t right) {
    left = find(left); right = find(right);
    if (left == right) return true;
    for (size_t tile : tile_sets_[left]) if (tile_sets_[right].contains(tile)) return false;
    if (size_[left] < size_[right]) std::swap(left, right);
    parent_[right] = left; size_[left] += size_[right];
    tile_sets_[left].insert(tile_sets_[right].begin(), tile_sets_[right].end());
    tile_sets_[right].clear();
    return true;
  }

 private:
  std::vector<size_t> parent_;
  std::vector<size_t> size_;
  std::vector<std::unordered_set<size_t>> tile_sets_;
};

struct Match {
  double similarity = 0.0;
  size_t left = 0;
  size_t right = 0;
};

struct MergedInstance {
  size_t stable_index = 0;
  float score = 0.0f;
  float box[4]{};
  std::vector<std::vector<cv::Point>> contours;
};

} // namespace

std::vector<TileRect> make_tile_grid(int height, int width, int tile_size, float overlap) {
  if (height <= 0 || width <= 0 || tile_size <= 0 || !std::isfinite(overlap) ||
      overlap < 0.0f || overlap >= 1.0f)
    throw std::invalid_argument("invalid sliding-window dimensions or overlap");
  const int overlap_pixels = static_cast<int>(std::lround(static_cast<double>(tile_size) * overlap));
  const int stride = tile_size - overlap_pixels;
  if (stride <= 0) throw std::invalid_argument("tile overlap leaves a zero-pixel stride");
  const auto xs = make_axis_starts(width, tile_size, stride);
  const auto ys = make_axis_starts(height, tile_size, stride);
  if (xs.size() > kMaxTileCount || ys.size() > kMaxTileCount || xs.size() * ys.size() > kMaxTileCount)
    throw std::invalid_argument("sliding-window request exceeds the 4096-tile limit");
  std::vector<TileRect> tiles;
  tiles.reserve(xs.size() * ys.size());
  for (int y : ys) for (int x : xs)
    tiles.push_back({x, y, std::min(tile_size, width - x), std::min(tile_size, height - y)});
  return tiles;
}

NativePrediction merge_tile_predictions(int height, int width, std::vector<TilePrediction> tiles,
                                        TiledInferenceStats* stats) {
  if (height <= 0 || width <= 0) throw std::invalid_argument("invalid full-image dimensions");
  NativePrediction result;
  result.height = height; result.width = width;
  result.union_mask.assign(static_cast<size_t>(height) * width, 0);
  cv::Mat full_union(height, width, CV_8UC1, result.union_mask.data());
  const cv::Rect image_bounds(0, 0, width, height);

  std::vector<Candidate> candidates;
  std::vector<std::vector<size_t>> candidates_by_tile(tiles.size());
  for (size_t tile_index = 0; tile_index < tiles.size(); ++tile_index) {
    const auto& tile = tiles[tile_index].tile;
    const auto& prediction = tiles[tile_index].prediction;
    const cv::Rect tile_rect = tile_cv_rect(tile);
    if (tile.width <= 0 || tile.height <= 0 || prediction.width != tile.width ||
        prediction.height != tile.height || (tile_rect & image_bounds) != tile_rect)
      throw std::invalid_argument("tile prediction dimensions are inconsistent");
    for (const auto& instance : prediction.instances) {
      Candidate candidate;
      candidate.tile_index = tile_index; candidate.stable_index = candidates.size();
      candidate.score = instance.score;
      candidate.model_box[0] = std::clamp(instance.x1 + tile.x, 0.0f, float(width));
      candidate.model_box[1] = std::clamp(instance.y1 + tile.y, 0.0f, float(height));
      candidate.model_box[2] = std::clamp(instance.x2 + tile.x, 0.0f, float(width));
      candidate.model_box[3] = std::clamp(instance.y2 + tile.y, 0.0f, float(height));
      if (instance.first_contour > prediction.contours.size() ||
          instance.contour_count > prediction.contours.size() - instance.first_contour)
        throw std::invalid_argument("tile instance contour range is invalid");
      std::vector<cv::Point> all_points;
      for (uint32_t contour_index = instance.first_contour;
           contour_index < instance.first_contour + instance.contour_count; ++contour_index) {
        const auto& contour = prediction.contours[contour_index];
        if (contour.first_point > prediction.points.size() ||
            contour.point_count > prediction.points.size() - contour.first_point)
          throw std::invalid_argument("tile contour point range is invalid");
        std::vector<cv::Point> points;
        points.reserve(contour.point_count);
        for (uint32_t point_index = contour.first_point;
             point_index < contour.first_point + contour.point_count; ++point_index) {
          const auto& point = prediction.points[point_index];
          const cv::Point shifted(std::clamp(point.x + tile.x, 0, width - 1),
                                  std::clamp(point.y + tile.y, 0, height - 1));
          points.push_back(shifted); all_points.push_back(shifted);
        }
        if (!points.empty()) candidate.contours.push_back(std::move(points));
      }
      if (!all_points.empty()) candidate.bounds = cv::boundingRect(all_points) & image_bounds;
      candidates_by_tile[tile_index].push_back(candidates.size());
      candidates.push_back(std::move(candidate));
    }
  }

  DisjointSets sets(candidates);
  for (size_t left_tile = 0; left_tile < tiles.size(); ++left_tile) {
    for (size_t right_tile = left_tile + 1; right_tile < tiles.size(); ++right_tile) {
      const cv::Rect overlap = tile_cv_rect(tiles[left_tile].tile) & tile_cv_rect(tiles[right_tile].tile);
      if (overlap.empty()) continue;
      std::vector<Match> matches;
      for (size_t left : candidates_by_tile[left_tile]) {
        for (size_t right : candidates_by_tile[right_tile]) {
          const double similarity = overlap_similarity(candidates[left], candidates[right], overlap);
          if (similarity >= 0.3) matches.push_back({similarity, left, right});
        }
      }
      std::sort(matches.begin(), matches.end(), [](const Match& left, const Match& right) {
        if (left.similarity != right.similarity) return left.similarity > right.similarity;
        if (left.left != right.left) return left.left < right.left;
        return left.right < right.right;
      });
      std::unordered_set<size_t> used_left, used_right;
      for (const auto& match : matches) {
        if (used_left.contains(match.left) || used_right.contains(match.right)) continue;
        if (sets.unite(match.left, match.right)) {
          used_left.insert(match.left); used_right.insert(match.right);
        }
      }
    }
  }

  std::unordered_map<size_t, std::vector<size_t>> groups;
  for (size_t index = 0; index < candidates.size(); ++index) groups[sets.find(index)].push_back(index);
  std::vector<MergedInstance> merged;
  merged.reserve(groups.size());
  for (const auto& [unused_root, members] : groups) {
    (void)unused_root;
    MergedInstance value;
    value.stable_index = *std::min_element(members.begin(), members.end());
    value.score = -std::numeric_limits<float>::infinity();
    const Candidate* highest = nullptr;
    std::vector<std::vector<cv::Point>> source_contours;
    std::vector<cv::Point> source_points;
    for (size_t member : members) {
      const Candidate& candidate = candidates[member];
      if (!highest || candidate.score > highest->score) highest = &candidate;
      value.score = std::max(value.score, candidate.score);
      for (const auto& contour : candidate.contours) {
        source_contours.push_back(contour);
        source_points.insert(source_points.end(), contour.begin(), contour.end());
      }
    }
    if (source_points.empty()) {
      std::copy(std::begin(highest->model_box), std::end(highest->model_box), value.box);
      merged.push_back(std::move(value)); continue;
    }
    const cv::Rect roi = cv::boundingRect(source_points) & image_bounds;
    cv::Mat group_mask(roi.height, roi.width, CV_8UC1, cv::Scalar(0));
    cv::drawContours(group_mask, source_contours, -1, cv::Scalar(255), cv::FILLED, cv::LINE_8,
                     cv::noArray(), std::numeric_limits<int>::max(), cv::Point(-roi.x, -roi.y));
    if (cv::countNonZero(group_mask) == 0) {
      std::copy(highest->model_box, highest->model_box + 4, value.box);
      merged.push_back(std::move(value)); continue;
    }
    cv::bitwise_or(full_union(roi), group_mask, full_union(roi));
    std::vector<cv::Point> nonzero;
    cv::findNonZero(group_mask, nonzero);
    const cv::Rect local_box = cv::boundingRect(nonzero);
    value.box[0] = float(roi.x + local_box.x); value.box[1] = float(roi.y + local_box.y);
    value.box[2] = float(roi.x + local_box.x + local_box.width);
    value.box[3] = float(roi.y + local_box.y + local_box.height);
    std::vector<std::vector<cv::Point>> found;
    cv::findContours(group_mask, found, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    for (auto& contour : found) {
      for (auto& point : contour) point += roi.tl();
      if (!contour.empty()) value.contours.push_back(std::move(contour));
    }
    merged.push_back(std::move(value));
  }

  std::sort(merged.begin(), merged.end(), [](const MergedInstance& left, const MergedInstance& right) {
    return left.score > right.score || (left.score == right.score && left.stable_index < right.stable_index);
  });
  for (size_t index = 0; index < merged.size(); ++index) {
    sam3_instance_v1 instance{};
    instance.id = static_cast<uint32_t>(index + 1); instance.score = merged[index].score;
    instance.x1 = merged[index].box[0]; instance.y1 = merged[index].box[1];
    instance.x2 = merged[index].box[2]; instance.y2 = merged[index].box[3];
    instance.first_contour = static_cast<uint32_t>(result.contours.size());
    for (const auto& contour_points : merged[index].contours) {
      sam3_contour_v1 contour{};
      contour.first_point = static_cast<uint32_t>(result.points.size());
      contour.point_count = static_cast<uint32_t>(contour_points.size());
      for (const auto& point : contour_points) result.points.push_back({point.x, point.y});
      result.contours.push_back(contour);
    }
    instance.contour_count = static_cast<uint32_t>(result.contours.size()) - instance.first_contour;
    result.instances.push_back(instance);
  }
  if (stats) {
    stats->tile_count = tiles.size(); stats->raw_instances = candidates.size();
    stats->merged_instances = result.instances.size();
  }
  return result;
}

NativePrediction predict_tiled(const uint8_t* image, int height, int width, int channels,
                               int64_t row_stride, int tile_size, float overlap,
                               const TilePredictor& predictor, TiledInferenceStats* stats) {
  if (!image || !predictor || (channels != 1 && channels != 3 && channels != 4) ||
      row_stride < int64_t(width) * channels)
    throw std::invalid_argument("invalid tiled inference input");
  const auto grid = make_tile_grid(height, width, tile_size, overlap);
  if (grid.size() == 1) {
    auto result = predictor(image, height, width, channels, row_stride);
    if (stats) {
      stats->tile_count = 1; stats->raw_instances = result.instances.size();
      stats->merged_instances = result.instances.size();
    }
    return result;
  }
  std::vector<TilePrediction> predictions;
  predictions.reserve(grid.size());
  for (const auto& tile : grid) {
    const uint8_t* tile_image = image + int64_t(tile.y) * row_stride + int64_t(tile.x) * channels;
    NativePrediction prediction = predictor(tile_image, tile.height, tile.width, channels, row_stride);
    if (prediction.height != tile.height || prediction.width != tile.width)
      throw std::runtime_error("tile predictor returned the wrong dimensions");
    prediction.union_mask.clear(); prediction.union_mask.shrink_to_fit();
    predictions.push_back({tile, std::move(prediction)});
  }
  return merge_tile_predictions(height, width, std::move(predictions), stats);
}

} // namespace sam3
