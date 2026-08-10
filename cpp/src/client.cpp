#include "sam3_c_api.h"
#include "common.h"
#include "protocol.h"

#include <Windows.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <new>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

thread_local std::string g_error;
std::mutex g_registry_mutex;

struct Client {
  sam3::WinHandle pipe;
  sam3::WinHandle process;
  std::filesystem::path package_root;
  uint32_t timeout_ms = 120000;
  uint64_t request_id = 0;
  std::mutex mutex;
  std::string error;
};

struct Result {
  sam3::WinHandle mapping;
  const uint8_t* view = nullptr;
  uint64_t bytes = 0;
  const sam3::PackedResultHeader* header = nullptr;
  const uint8_t* mask = nullptr;
  const sam3_instance_v1* instances = nullptr;
  const sam3_contour_v1* contours = nullptr;
  const sam3_point_i32* points = nullptr;
  ~Result() { if (view) UnmapViewOfFile(view); }
};

std::unordered_set<Client*> g_clients;
std::unordered_set<Result*> g_results;

int32_t fail(Client* client, int32_t code, std::string message) {
  g_error = message;
  if (client) client->error = std::move(message);
  return code;
}

bool valid_client(Client* client) {
  std::lock_guard lock(g_registry_mutex);
  return client && g_clients.contains(client);
}

bool valid_result(Result* result) {
  std::lock_guard lock(g_registry_mutex);
  return result && g_results.contains(result);
}

std::wstring quote(const std::wstring& value) {
  std::wstring out = L"\"";
  size_t slashes = 0;
  for (wchar_t ch : value) {
    if (ch == L'\\') { ++slashes; continue; }
    if (ch == L'\"') { out.append(slashes * 2 + 1, L'\\'); out.push_back(ch); slashes = 0; continue; }
    out.append(slashes, L'\\'); slashes = 0; out.push_back(ch);
  }
  out.append(slashes * 2, L'\\'); out.push_back(L'\"');
  return out;
}

int32_t wait_for_pipe(Client* client, uint32_t needed, std::string& error) {
  const ULONGLONG deadline = GetTickCount64() + client->timeout_ms;
  for (;;) {
    DWORD available = 0;
    if (!PeekNamedPipe(client->pipe.value, nullptr, 0, nullptr, &available, nullptr)) {
      error = "PeekNamedPipe: " + sam3::win_error(); return SAM3_E_WORKER_DIED;
    }
    if (available >= needed) return SAM3_OK;
    if (WaitForSingleObject(client->process.value, 0) == WAIT_OBJECT_0) {
      error = "SAM3 Worker exited while waiting for a response"; return SAM3_E_WORKER_DIED;
    }
    if (GetTickCount64() >= deadline) {
      error = "SAM3 Worker request timed out after " + std::to_string(client->timeout_ms) + " ms";
      TerminateProcess(client->process.value, SAM3_E_TIMEOUT); return SAM3_E_TIMEOUT;
    }
    Sleep(2);
  }
}

int32_t receive_ready(Client* client) {
  sam3::ReadyMessage ready{};
  std::string error;
  const int32_t wait_status = wait_for_pipe(client, sizeof(ready), error);
  if (wait_status != SAM3_OK) { client->error = error; return wait_status; }
  if (!sam3::read_exact(client->pipe.value, &ready, sizeof(ready), error)) {
    client->error = error; return SAM3_E_WORKER_DIED;
  }
  if (ready.header.magic != sam3::kProtocolMagic || ready.header.version != sam3::kProtocolVersion ||
      ready.header.type != static_cast<uint32_t>(sam3::MessageType::ready) ||
      ready.header.size != sizeof(ready) + ready.error_bytes || ready.error_bytes > (1u << 20)) {
    client->error = "invalid Worker ready message"; return SAM3_E_PROTOCOL;
  }
  std::string detail(ready.error_bytes, '\0');
  if (ready.error_bytes && !sam3::read_exact(client->pipe.value, detail.data(), ready.error_bytes, error)) {
    client->error = error; return SAM3_E_WORKER_DIED;
  }
  if (ready.status != SAM3_OK) {
    client->error = detail.empty() ? "Worker initialization failed" : detail; return ready.status;
  }
  return SAM3_OK;
}

bool checked_region(const Result* result, uint64_t offset, uint64_t elements, uint64_t item_size,
                    const void** target) {
  if (offset > result->bytes || item_size == 0 || elements > (result->bytes - offset) / item_size) return false;
  *target = result->view + offset;
  return true;
}

bool valid_tiling(int32_t height, int32_t width, int32_t tile_size, float overlap, std::string& error) {
  if (tile_size == 0) return true;
  if (tile_size < 0 || !std::isfinite(overlap) || overlap < 0.0f || overlap >= 1.0f) {
    error = "tile_size must be positive and overlap must be finite in [0,1)"; return false;
  }
  const int64_t overlap_pixels = std::lround(static_cast<double>(tile_size) * overlap);
  const int64_t stride = int64_t(tile_size) - overlap_pixels;
  if (stride <= 0) { error = "tile overlap leaves a zero-pixel stride"; return false; }
  const auto axis_count = [tile_size, stride](int32_t length) -> uint64_t {
    if (length <= tile_size) return 1;
    return (uint64_t(length - tile_size) + uint64_t(stride) - 1) / uint64_t(stride) + 1;
  };
  const uint64_t rows = axis_count(height), columns = axis_count(width);
  if (rows > sam3::kMaxTileCount || columns > sam3::kMaxTileCount ||
      rows * columns > sam3::kMaxTileCount) {
    error = "sliding-window request exceeds the 4096-tile limit"; return false;
  }
  return true;
}

} // namespace

SAM3_API uint32_t SAM3_CALL sam3_get_abi_version(void) { return SAM3_ABI_VERSION; }

SAM3_API int32_t SAM3_CALL sam3_create(const sam3_create_options_v1* options, sam3_handle_t* out_handle) {
  if (out_handle) *out_handle = nullptr;
  if (!options || !out_handle || options->struct_size < sizeof(sam3_create_options_v1) || !options->package_root)
    return fail(nullptr, SAM3_E_INVALID_ARGUMENT, "invalid create options");
  if (options->abi_version != SAM3_ABI_VERSION)
    return fail(nullptr, SAM3_E_ABI_MISMATCH, "C ABI version mismatch");
  if (!(options->score_threshold >= 0.0f && options->score_threshold <= 1.0f) ||
      !(options->mask_threshold >= 0.0f && options->mask_threshold <= 1.0f))
    return fail(nullptr, SAM3_E_INVALID_ARGUMENT, "threshold must be in [0,1]");

  auto client = std::make_unique<Client>();
  client->package_root = std::filesystem::absolute(options->package_root);
  client->timeout_ms = options->timeout_ms ? options->timeout_ms : 120000;
  const auto worker = client->package_root / L"worker" / L"sam3_worker.exe";
  if (!std::filesystem::is_regular_file(worker))
    return fail(nullptr, SAM3_E_WORKER_START, "sam3_worker.exe not found under package_root/worker");

  std::wstring object_name;
  try { object_name = sam3::random_object_name(L"SAM3_PIPE_"); }
  catch (const std::exception& exception) { return fail(nullptr, SAM3_E_INTERNAL, exception.what()); }
  const std::wstring pipe_path = L"\\\\.\\pipe\\" + object_name.substr(6);
  std::wstring command = quote(worker.wstring()) + L" --pipe " + quote(pipe_path) + L" --package-root " +
                         quote(client->package_root.wstring()) + L" --device " + std::to_wstring(options->device_id);
  STARTUPINFOW startup{}; startup.cb = sizeof(startup);
  PROCESS_INFORMATION process{};
  std::vector<wchar_t> mutable_command(command.begin(), command.end()); mutable_command.push_back(L'\0');
  if (!CreateProcessW(worker.c_str(), mutable_command.data(), nullptr, nullptr, FALSE,
                      CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT, nullptr, worker.parent_path().c_str(),
                      &startup, &process))
    return fail(nullptr, SAM3_E_WORKER_START, "CreateProcess(sam3_worker): " + sam3::win_error());
  CloseHandle(process.hThread);
  client->process = sam3::WinHandle(process.hProcess);
  const ULONGLONG connect_deadline = GetTickCount64() + client->timeout_ms;
  for (;;) {
    client->pipe = sam3::WinHandle(CreateFileW(pipe_path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                                               OPEN_EXISTING, 0, nullptr));
    if (client->pipe) break;
    const DWORD pipe_error = GetLastError();
    if (WaitForSingleObject(client->process.value, 0) == WAIT_OBJECT_0)
      return fail(nullptr, SAM3_E_WORKER_DIED, "SAM3 Worker exited before creating its control pipe");
    if (GetTickCount64() >= connect_deadline) {
      TerminateProcess(client->process.value, SAM3_E_TIMEOUT);
      return fail(nullptr, SAM3_E_TIMEOUT, "timed out waiting for SAM3 Worker control pipe");
    }
    if (pipe_error != ERROR_FILE_NOT_FOUND && pipe_error != ERROR_PIPE_BUSY)
      return fail(nullptr, SAM3_E_IO, "CreateFile(Worker pipe): " + sam3::win_error(pipe_error));
    if (pipe_error == ERROR_PIPE_BUSY) WaitNamedPipeW(pipe_path.c_str(), 10); else Sleep(2);
  }

  sam3::HelloMessage hello{};
  hello.header = {sam3::kProtocolMagic, sam3::kProtocolVersion,
                  static_cast<uint32_t>(sam3::MessageType::hello), sizeof(hello), 0};
  hello.abi_version = SAM3_ABI_VERSION;
  hello.device_id = options->device_id;
  hello.score_threshold = options->score_threshold;
  hello.mask_threshold = options->mask_threshold;
  std::string error;
  const bool hello_sent = sam3::write_exact(client->pipe.value, &hello, sizeof(hello), error);
  const int32_t ready_status = hello_sent ? receive_ready(client.get()) : SAM3_E_WORKER_DIED;
  if (!hello_sent || ready_status != SAM3_OK) {
    if (client->process) TerminateProcess(client->process.value, 1);
    return fail(nullptr, ready_status, client->error.empty() ? error : client->error);
  }
  Client* raw = client.release();
  {
    std::lock_guard lock(g_registry_mutex); g_clients.insert(raw);
  }
  *out_handle = raw;
  return SAM3_OK;
}

int32_t predict_impl(sam3_handle_t handle, const uint8_t* image,
                     int32_t height, int32_t width, int32_t channels,
                     int64_t row_stride, const char* prompt_utf8,
                     int32_t tile_size, float overlap, sam3_result_t* out_result) {
  auto* client = static_cast<Client*>(handle);
  if (out_result) *out_result = nullptr;
  if (!valid_client(client)) return fail(nullptr, SAM3_E_DESTROYED, "invalid or destroyed SAM3 handle");
  if (!image || !prompt_utf8 || !out_result || height <= 0 || width <= 0 ||
      (channels != 1 && channels != 3 && channels != 4) || row_stride < int64_t(width) * channels)
    return fail(client, SAM3_E_INVALID_ARGUMENT, "invalid image/result argument");
  const size_t prompt_bytes = std::strlen(prompt_utf8);
  if (!prompt_bytes || prompt_bytes > sam3::kMaxPromptBytes)
    return fail(client, SAM3_E_INVALID_ARGUMENT, "prompt must be non-empty UTF-8 and at most 1 MiB");
  try { (void)sam3::utf8_to_wide(std::string(prompt_utf8, prompt_bytes)); }
  catch (...) { return fail(client, SAM3_E_INVALID_ARGUMENT, "prompt is not valid UTF-8"); }
  const uint64_t image_bytes = uint64_t(row_stride) * uint64_t(height);
  if (image_bytes > sam3::kMaxMappingBytes)
    return fail(client, SAM3_E_INVALID_ARGUMENT, "image mapping is too large");
  std::string tiling_error;
  if (!valid_tiling(height, width, tile_size, overlap, tiling_error))
    return fail(client, SAM3_E_INVALID_ARGUMENT, std::move(tiling_error));

  std::lock_guard call_lock(client->mutex);
  if (WaitForSingleObject(client->process.value, 0) == WAIT_OBJECT_0)
    return fail(client, SAM3_E_WORKER_DIED, "SAM3 Worker exited before predict");
  std::wstring mapping_name;
  try { mapping_name = sam3::random_object_name(L"SAM3_IN_"); }
  catch (const std::exception& exception) { return fail(client, SAM3_E_INTERNAL, exception.what()); }
  sam3::WinHandle mapping(CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
      static_cast<DWORD>(image_bytes >> 32), static_cast<DWORD>(image_bytes), mapping_name.c_str()));
  if (!mapping) return fail(client, SAM3_E_IO, "CreateFileMapping(input): " + sam3::win_error());
  void* input_view = MapViewOfFile(mapping.value, FILE_MAP_WRITE, 0, 0, static_cast<SIZE_T>(image_bytes));
  if (!input_view) return fail(client, SAM3_E_IO, "MapViewOfFile(input): " + sam3::win_error());
  std::memcpy(input_view, image, static_cast<size_t>(image_bytes));
  UnmapViewOfFile(input_view);

  sam3::PredictMessage request{};
  request.header = {sam3::kProtocolMagic, sam3::kProtocolVersion,
                    static_cast<uint32_t>(sam3::MessageType::predict),
                    static_cast<uint32_t>(sizeof(request) + mapping_name.size() * sizeof(wchar_t) + prompt_bytes),
                    ++client->request_id};
  request.height = height; request.width = width; request.channels = channels; request.row_stride = row_stride;
  request.image_bytes = image_bytes; request.mapping_name_chars = static_cast<uint32_t>(mapping_name.size());
  request.prompt_bytes = static_cast<uint32_t>(prompt_bytes); request.tile_size = tile_size; request.overlap = overlap;
  std::string error;
  if (!sam3::write_exact(client->pipe.value, &request, sizeof(request), error) ||
      !sam3::write_exact(client->pipe.value, mapping_name.data(), request.mapping_name_chars * sizeof(wchar_t), error) ||
      !sam3::write_exact(client->pipe.value, prompt_utf8, request.prompt_bytes, error))
    return fail(client, SAM3_E_WORKER_DIED, error);

  sam3::ResultMessage response{};
  const int32_t wait_status = wait_for_pipe(client, sizeof(response), error);
  if (wait_status != SAM3_OK) return fail(client, wait_status, error);
  if (!sam3::read_exact(client->pipe.value, &response, sizeof(response), error))
    return fail(client, SAM3_E_WORKER_DIED, error);
  if (response.header.magic != sam3::kProtocolMagic || response.header.version != sam3::kProtocolVersion ||
      response.header.type != static_cast<uint32_t>(sam3::MessageType::result) ||
      response.header.request_id != request.header.request_id || response.mapping_bytes > sam3::kMaxMappingBytes ||
      response.header.size != sizeof(response) + response.mapping_name_chars * sizeof(wchar_t) + response.error_bytes)
    return fail(client, SAM3_E_PROTOCOL, "invalid Worker result message");
  std::wstring result_name(response.mapping_name_chars, L'\0');
  std::string detail(response.error_bytes, '\0');
  if ((response.mapping_name_chars && !sam3::read_exact(client->pipe.value, result_name.data(),
          response.mapping_name_chars * sizeof(wchar_t), error)) ||
      (response.error_bytes && !sam3::read_exact(client->pipe.value, detail.data(), response.error_bytes, error)))
    return fail(client, SAM3_E_WORKER_DIED, error);
  if (response.status != SAM3_OK) return fail(client, response.status, detail.empty() ? "Worker predict failed" : detail);

  auto result = std::make_unique<Result>();
  result->bytes = response.mapping_bytes;
  result->mapping = sam3::WinHandle(OpenFileMappingW(FILE_MAP_READ, FALSE, result_name.c_str()));
  if (!result->mapping) return fail(client, SAM3_E_IO, "OpenFileMapping(result): " + sam3::win_error());
  result->view = static_cast<const uint8_t*>(MapViewOfFile(result->mapping.value, FILE_MAP_READ, 0, 0,
                                                           static_cast<SIZE_T>(result->bytes)));
  if (!result->view) return fail(client, SAM3_E_IO, "MapViewOfFile(result): " + sam3::win_error());
  sam3::MessageHeader ack{sam3::kProtocolMagic, sam3::kProtocolVersion,
                          static_cast<uint32_t>(sam3::MessageType::ack), sizeof(ack), request.header.request_id};
  if (!sam3::write_exact(client->pipe.value, &ack, sizeof(ack), error))
    return fail(client, SAM3_E_WORKER_DIED, error);
  if (result->bytes < sizeof(sam3::PackedResultHeader)) return fail(client, SAM3_E_PROTOCOL, "result mapping too small");
  result->header = reinterpret_cast<const sam3::PackedResultHeader*>(result->view);
  const auto& h = *result->header;
  const void* pointer = nullptr;
  if (h.magic != sam3::kProtocolMagic || h.version != sam3::kProtocolVersion || h.total_bytes != result->bytes ||
      h.height != height || h.width != width || h.mask_stride < width ||
      !checked_region(result.get(), h.mask_offset, uint64_t(h.mask_stride) * h.height, 1, &pointer))
    return fail(client, SAM3_E_PROTOCOL, "invalid packed result header/mask");
  result->mask = static_cast<const uint8_t*>(pointer);
  if (!checked_region(result.get(), h.instances_offset, h.instance_count, sizeof(sam3_instance_v1), &pointer))
    return fail(client, SAM3_E_PROTOCOL, "invalid instance table");
  result->instances = static_cast<const sam3_instance_v1*>(pointer);
  if (!checked_region(result.get(), h.contours_offset, h.contour_count, sizeof(sam3_contour_v1), &pointer))
    return fail(client, SAM3_E_PROTOCOL, "invalid contour table");
  result->contours = static_cast<const sam3_contour_v1*>(pointer);
  if (!checked_region(result.get(), h.points_offset, h.point_count, sizeof(sam3_point_i32), &pointer))
    return fail(client, SAM3_E_PROTOCOL, "invalid point table");
  result->points = static_cast<const sam3_point_i32*>(pointer);
  for (uint32_t i = 0; i < h.instance_count; ++i)
    if (result->instances[i].first_contour > h.contour_count ||
        result->instances[i].contour_count > h.contour_count - result->instances[i].first_contour)
      return fail(client, SAM3_E_PROTOCOL, "instance contour range is invalid");
  for (uint32_t i = 0; i < h.contour_count; ++i)
    if (result->contours[i].first_point > h.point_count ||
        result->contours[i].point_count > h.point_count - result->contours[i].first_point)
      return fail(client, SAM3_E_PROTOCOL, "contour point range is invalid");
  Result* raw = result.release();
  { std::lock_guard lock(g_registry_mutex); g_results.insert(raw); }
  *out_result = raw;
  return SAM3_OK;
}

SAM3_API int32_t SAM3_CALL sam3_predict(sam3_handle_t handle, const uint8_t* image,
                                        int32_t height, int32_t width, int32_t channels,
                                        int64_t row_stride, const char* prompt_utf8,
                                        sam3_result_t* out_result) {
  return predict_impl(handle, image, height, width, channels, row_stride, prompt_utf8, 0, 0.1f, out_result);
}

SAM3_API int32_t SAM3_CALL sam3_predict_ex(sam3_handle_t handle, const uint8_t* image,
                                           int32_t height, int32_t width, int32_t channels,
                                           int64_t row_stride, const char* prompt_utf8,
                                           const sam3_predict_options_v1* options,
                                           sam3_result_t* out_result) {
  if (out_result) *out_result = nullptr;
  auto* client = static_cast<Client*>(handle);
  if (!options || options->struct_size < sizeof(sam3_predict_options_v1) || options->reserved != 0 ||
      options->tile_size <= 0)
    return fail(valid_client(client) ? client : nullptr, SAM3_E_INVALID_ARGUMENT, "invalid tiled predict options");
  return predict_impl(handle, image, height, width, channels, row_stride, prompt_utf8,
                      options->tile_size, options->overlap, out_result);
}

SAM3_API int32_t SAM3_CALL sam3_result_get_mask(sam3_result_t result_handle, const uint8_t** data,
                                                int32_t* height, int32_t* width, int64_t* row_stride) {
  auto* result = static_cast<Result*>(result_handle);
  if (!valid_result(result) || !data || !height || !width || !row_stride) return SAM3_E_INVALID_ARGUMENT;
  *data = result->mask; *height = result->header->height; *width = result->header->width;
  *row_stride = result->header->mask_stride; return SAM3_OK;
}

SAM3_API int32_t SAM3_CALL sam3_result_get_instances(sam3_result_t result_handle,
                                                     const sam3_instance_v1** data, uint32_t* count) {
  auto* result = static_cast<Result*>(result_handle);
  if (!valid_result(result) || !data || !count) return SAM3_E_INVALID_ARGUMENT;
  *data = result->instances; *count = result->header->instance_count; return SAM3_OK;
}

SAM3_API int32_t SAM3_CALL sam3_result_get_contours(sam3_result_t result_handle,
                                                    const sam3_contour_v1** data, uint32_t* count) {
  auto* result = static_cast<Result*>(result_handle);
  if (!valid_result(result) || !data || !count) return SAM3_E_INVALID_ARGUMENT;
  *data = result->contours; *count = result->header->contour_count; return SAM3_OK;
}

SAM3_API int32_t SAM3_CALL sam3_result_get_points(sam3_result_t result_handle,
                                                  const sam3_point_i32** data, uint32_t* count) {
  auto* result = static_cast<Result*>(result_handle);
  if (!valid_result(result) || !data || !count) return SAM3_E_INVALID_ARGUMENT;
  *data = result->points; *count = result->header->point_count; return SAM3_OK;
}

SAM3_API int32_t SAM3_CALL sam3_result_destroy(sam3_result_t result_handle) {
  auto* result = static_cast<Result*>(result_handle);
  if (!result) return SAM3_OK;
  { std::lock_guard lock(g_registry_mutex); if (!g_results.erase(result)) return SAM3_OK; }
  delete result; return SAM3_OK;
}

SAM3_API int32_t SAM3_CALL sam3_destroy(sam3_handle_t handle) {
  auto* client = static_cast<Client*>(handle);
  if (!client) return SAM3_OK;
  { std::lock_guard lock(g_registry_mutex); if (!g_clients.erase(client)) return SAM3_OK; }
  { std::lock_guard call_lock(client->mutex);
    sam3::MessageHeader shutdown{sam3::kProtocolMagic, sam3::kProtocolVersion,
      static_cast<uint32_t>(sam3::MessageType::shutdown), sizeof(shutdown), ++client->request_id};
    std::string ignored; sam3::write_exact(client->pipe.value, &shutdown, sizeof(shutdown), ignored);
  }
  if (client->process && WaitForSingleObject(client->process.value, 5000) == WAIT_TIMEOUT)
    TerminateProcess(client->process.value, 1);
  delete client; return SAM3_OK;
}

SAM3_API int32_t SAM3_CALL sam3_get_last_error(sam3_handle_t handle, char* buffer, size_t buffer_size,
                                               size_t* required_size) {
  const auto* client = static_cast<Client*>(handle);
  const std::string* value = &g_error;
  if (client && valid_client(const_cast<Client*>(client))) value = &client->error;
  const size_t needed = value->size() + 1;
  if (required_size) *required_size = needed;
  if (!buffer || !buffer_size) return SAM3_OK;
  const size_t copied = std::min(buffer_size - 1, value->size());
  std::memcpy(buffer, value->data(), copied); buffer[copied] = '\0';
  return buffer_size >= needed ? SAM3_OK : SAM3_E_INVALID_ARGUMENT;
}
