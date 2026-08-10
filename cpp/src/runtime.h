#pragma once

#include "postprocess.h"
#include "tokenizer.h"

#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace sam3 {

class InferenceRuntime {
 public:
  InferenceRuntime(const std::filesystem::path& package_root, int device_id,
                   float score_threshold, float mask_threshold);
  ~InferenceRuntime();
  InferenceRuntime(const InferenceRuntime&) = delete;
  InferenceRuntime& operator=(const InferenceRuntime&) = delete;

  NativePrediction predict(const uint8_t* image, int height, int width, int channels,
                           int64_t stride, const std::string& prompt_utf8);
  uint64_t shared_context_bytes() const { return shared_context_bytes_; }
  uint64_t persistent_device_bytes() const { return persistent_device_bytes_; }
  uint64_t text_execution_count() const { return text_execution_count_; }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  float score_threshold_;
  float mask_threshold_;
  uint64_t shared_context_bytes_ = 0;
  uint64_t persistent_device_bytes_ = 0;
  uint64_t text_execution_count_ = 0;
  uint64_t baseline_device_used_bytes_ = 0;
};

} // namespace sam3
