#pragma once

#include <cstdint>
#include "sam3_c_api.h"

namespace sam3 {

constexpr uint32_t kProtocolMagic = 0x334D4153u; // SAM3 little endian
constexpr uint32_t kProtocolVersion = 2;
constexpr uint32_t kMaxPromptBytes = 1024 * 1024;
constexpr uint64_t kMaxMappingBytes = 16ull * 1024 * 1024 * 1024;
constexpr uint32_t kMaxTileCount = 4096;

enum class MessageType : uint32_t { hello = 1, ready = 2, predict = 3, result = 4, ack = 5, shutdown = 6 };

#pragma pack(push, 1)
struct MessageHeader {
  uint32_t magic;
  uint32_t version;
  uint32_t type;
  uint32_t size;
  uint64_t request_id;
};

struct HelloMessage {
  MessageHeader header;
  uint32_t abi_version;
  int32_t device_id;
  float score_threshold;
  float mask_threshold;
};

struct ReadyMessage {
  MessageHeader header;
  int32_t status;
  uint32_t error_bytes;
};

struct PredictMessage {
  MessageHeader header;
  int32_t height;
  int32_t width;
  int32_t channels;
  int64_t row_stride;
  uint64_t image_bytes;
  uint32_t mapping_name_chars;
  uint32_t prompt_bytes;
  int32_t tile_size;
  float overlap;
};

struct ResultMessage {
  MessageHeader header;
  int32_t status;
  uint32_t mapping_name_chars;
  uint64_t mapping_bytes;
  uint32_t error_bytes;
};

struct PackedResultHeader {
  uint32_t magic;
  uint32_t version;
  int32_t height;
  int32_t width;
  int64_t mask_stride;
  uint32_t instance_count;
  uint32_t contour_count;
  uint32_t point_count;
  uint32_t reserved;
  uint64_t mask_offset;
  uint64_t instances_offset;
  uint64_t contours_offset;
  uint64_t points_offset;
  uint64_t total_bytes;
};
#pragma pack(pop)

static_assert(sizeof(sam3_instance_v1) == 32);
static_assert(sizeof(sam3_contour_v1) == 8);
static_assert(sizeof(sam3_point_i32) == 8);
static_assert(sizeof(sam3_predict_options_v1) == 16);

} // namespace sam3
