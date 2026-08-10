#ifndef SAM3_C_API_H
#define SAM3_C_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(SAM3_CLIENT_EXPORTS)
#define SAM3_API extern "C" __declspec(dllexport)
#elif defined(_WIN32)
#define SAM3_API extern "C" __declspec(dllimport)
#else
#define SAM3_API extern "C"
#endif

#if defined(_WIN32)
#define SAM3_CALL __cdecl
#else
#define SAM3_CALL
#endif

#define SAM3_ABI_VERSION 1u

typedef void* sam3_handle_t;
typedef void* sam3_result_t;

typedef enum sam3_status_t {
  SAM3_OK = 0,
  SAM3_E_INVALID_ARGUMENT = 1,
  SAM3_E_ABI_MISMATCH = 2,
  SAM3_E_IO = 3,
  SAM3_E_WORKER_START = 4,
  SAM3_E_WORKER_DIED = 5,
  SAM3_E_TIMEOUT = 6,
  SAM3_E_PROTOCOL = 7,
  SAM3_E_GPU_BUSY = 8,
  SAM3_E_MODEL = 9,
  SAM3_E_CUDA = 10,
  SAM3_E_TENSORRT = 11,
  SAM3_E_OUT_OF_MEMORY = 12,
  SAM3_E_INTERNAL = 13,
  SAM3_E_DESTROYED = 14
} sam3_status_t;

typedef struct sam3_create_options_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  const wchar_t* package_root;
  int32_t device_id;
  float score_threshold;
  float mask_threshold;
  uint32_t timeout_ms;
} sam3_create_options_v1;

typedef struct sam3_predict_options_v1 {
  uint32_t struct_size;
  int32_t tile_size;
  float overlap;
  uint32_t reserved;
} sam3_predict_options_v1;

typedef struct sam3_instance_v1 {
  uint32_t id;
  float score;
  float x1;
  float y1;
  float x2;
  float y2;
  uint32_t first_contour;
  uint32_t contour_count;
} sam3_instance_v1;

typedef struct sam3_contour_v1 {
  uint32_t first_point;
  uint32_t point_count;
} sam3_contour_v1;

typedef struct sam3_point_i32 {
  int32_t x;
  int32_t y;
} sam3_point_i32;

SAM3_API int32_t SAM3_CALL sam3_create(const sam3_create_options_v1* options, sam3_handle_t* out_handle);
SAM3_API int32_t SAM3_CALL sam3_predict(sam3_handle_t handle, const uint8_t* image,
                                        int32_t height, int32_t width, int32_t channels,
                                        int64_t row_stride, const char* prompt_utf8,
                                        sam3_result_t* out_result);
SAM3_API int32_t SAM3_CALL sam3_predict_ex(sam3_handle_t handle, const uint8_t* image,
                                           int32_t height, int32_t width, int32_t channels,
                                           int64_t row_stride, const char* prompt_utf8,
                                           const sam3_predict_options_v1* options,
                                           sam3_result_t* out_result);
SAM3_API int32_t SAM3_CALL sam3_result_get_mask(sam3_result_t result, const uint8_t** data,
                                                int32_t* height, int32_t* width, int64_t* row_stride);
SAM3_API int32_t SAM3_CALL sam3_result_get_instances(sam3_result_t result,
                                                     const sam3_instance_v1** data, uint32_t* count);
SAM3_API int32_t SAM3_CALL sam3_result_get_contours(sam3_result_t result,
                                                    const sam3_contour_v1** data, uint32_t* count);
SAM3_API int32_t SAM3_CALL sam3_result_get_points(sam3_result_t result,
                                                  const sam3_point_i32** data, uint32_t* count);
SAM3_API int32_t SAM3_CALL sam3_result_destroy(sam3_result_t result);
SAM3_API int32_t SAM3_CALL sam3_destroy(sam3_handle_t handle);
SAM3_API int32_t SAM3_CALL sam3_get_last_error(sam3_handle_t handle, char* buffer, size_t buffer_size,
                                               size_t* required_size);
SAM3_API uint32_t SAM3_CALL sam3_get_abi_version(void);

#endif
