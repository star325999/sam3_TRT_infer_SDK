#include "common.h"
#include "protocol.h"
#include "runtime.h"
#include "tiled_inference.h"

#include <Windows.h>
#include <wincodec.h>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <future>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <string>
#include <thread>
#include <vector>
#include <cstdio>

namespace fs = std::filesystem;

namespace {

struct Options { std::wstring pipe; fs::path package_root; int device = 0; };

struct DecodedImage { int width = 0; int height = 0; int64_t stride = 0; std::vector<uint8_t> bgr; };
struct DecodedMask { int width = 0; int height = 0; std::vector<uint8_t> pixels; };

template <class T> struct ComRelease { void operator()(T* value) const { if (value) value->Release(); } };
template <class T> using ComPtr = std::unique_ptr<T, ComRelease<T>>;

DecodedImage decode_bgr_wic(const fs::path& path) {
  IWICImagingFactory* raw_factory = nullptr;
  HRESULT status = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                    IID_PPV_ARGS(&raw_factory));
  if (FAILED(status)) throw std::runtime_error("WIC factory creation failed");
  ComPtr<IWICImagingFactory> factory(raw_factory);
  IWICBitmapDecoder* raw_decoder = nullptr;
  status = factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnDemand,
                                               &raw_decoder);
  if (FAILED(status)) throw std::runtime_error("WIC could not decode self-test image");
  ComPtr<IWICBitmapDecoder> decoder(raw_decoder);
  IWICBitmapFrameDecode* raw_frame = nullptr; status = decoder->GetFrame(0, &raw_frame);
  if (FAILED(status)) throw std::runtime_error("WIC could not read self-test frame");
  ComPtr<IWICBitmapFrameDecode> frame(raw_frame);
  IWICFormatConverter* raw_converter = nullptr; status = factory->CreateFormatConverter(&raw_converter);
  if (FAILED(status)) throw std::runtime_error("WIC format converter creation failed");
  ComPtr<IWICFormatConverter> converter(raw_converter);
  status = converter->Initialize(frame.get(), GUID_WICPixelFormat24bppBGR, WICBitmapDitherTypeNone, nullptr, 0,
                                 WICBitmapPaletteTypeCustom);
  if (FAILED(status)) throw std::runtime_error("WIC BGR conversion failed");
  UINT width = 0, height = 0; converter->GetSize(&width, &height);
  DecodedImage output; output.width = static_cast<int>(width); output.height = static_cast<int>(height);
  output.stride = int64_t(width) * 3; output.bgr.resize(static_cast<size_t>(output.stride) * height);
  status = converter->CopyPixels(nullptr, static_cast<UINT>(output.stride), static_cast<UINT>(output.bgr.size()),
                                 output.bgr.data());
  if (FAILED(status)) throw std::runtime_error("WIC CopyPixels failed");
  return output;
}

DecodedMask decode_gray_wic(const fs::path& path) {
  IWICImagingFactory* raw_factory = nullptr;
  HRESULT status = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                    IID_PPV_ARGS(&raw_factory));
  if (FAILED(status)) throw std::runtime_error("WIC factory creation failed");
  ComPtr<IWICImagingFactory> factory(raw_factory);
  IWICBitmapDecoder* raw_decoder = nullptr;
  status = factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnDemand,
                                               &raw_decoder);
  if (FAILED(status)) throw std::runtime_error("WIC could not decode golden mask");
  ComPtr<IWICBitmapDecoder> decoder(raw_decoder);
  IWICBitmapFrameDecode* raw_frame = nullptr; status = decoder->GetFrame(0, &raw_frame);
  if (FAILED(status)) throw std::runtime_error("WIC could not read golden mask frame");
  ComPtr<IWICBitmapFrameDecode> frame(raw_frame);
  IWICFormatConverter* raw_converter = nullptr; status = factory->CreateFormatConverter(&raw_converter);
  if (FAILED(status)) throw std::runtime_error("WIC format converter creation failed");
  ComPtr<IWICFormatConverter> converter(raw_converter);
  status = converter->Initialize(frame.get(), GUID_WICPixelFormat8bppGray, WICBitmapDitherTypeNone, nullptr, 0,
                                 WICBitmapPaletteTypeCustom);
  if (FAILED(status)) throw std::runtime_error("WIC grayscale conversion failed");
  UINT width = 0, height = 0; converter->GetSize(&width, &height);
  DecodedMask output; output.width = static_cast<int>(width); output.height = static_cast<int>(height);
  output.pixels.resize(static_cast<size_t>(width) * height);
  status = converter->CopyPixels(nullptr, width, static_cast<UINT>(output.pixels.size()), output.pixels.data());
  if (FAILED(status)) throw std::runtime_error("WIC golden-mask CopyPixels failed");
  return output;
}

bool parse_options(int argc, wchar_t** argv, Options& options) {
  for (int i = 1; i < argc; ++i) {
    const std::wstring arg = argv[i];
    if (arg == L"--pipe" && i + 1 < argc) options.pipe = argv[++i];
    else if (arg == L"--package-root" && i + 1 < argc) options.package_root = argv[++i];
    else if (arg == L"--device" && i + 1 < argc) options.device = std::stoi(argv[++i]);
    else return false;
  }
  return !options.pipe.empty() && !options.package_root.empty();
}

std::wstring quote(const fs::path& path) { return L"\"" + path.wstring() + L"\""; }

bool engine_set_exists(const fs::path& root) {
  const auto dir = root / L"models";
  return fs::is_regular_file(dir / L"vision-encoder.engine") && fs::is_regular_file(dir / L"text-encoder.engine") &&
         fs::is_regular_file(dir / L"decoder.engine");
}

void mark_cache_ready(const fs::path& root, int device, size_t self_test_instances, double golden_iou) {
  const fs::path cache = root / L"cache";
  std::ifstream active(cache / (L"active_device_" + std::to_wstring(device) + L".txt"), std::ios::binary);
  std::string key; std::getline(active, key);
  if (key.empty() || key.find_first_of("\\/:") != std::string::npos) return;
  const fs::path selected = cache / sam3::utf8_to_wide(key);
  if (!fs::is_regular_file(selected / L"build_complete.json")) return;
  const fs::path temporary = selected / L"ready.json.tmp";
  std::ofstream stream(temporary, std::ios::binary);
  stream << "{\n  \"abi_version\": " << SAM3_ABI_VERSION << ",\n  \"self_test\": \"41_0.jpg + gold wire\",\n"
         << "  \"instances\": " << self_test_instances << ",\n  \"golden_mask_iou\": " << golden_iou
         << ",\n  \"passed\": true\n}\n";
  stream.close();
  MoveFileExW(temporary.c_str(), (selected / L"ready.json").c_str(),
              MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
}

int run_builder(const Options& options) {
  if (engine_set_exists(options.package_root)) return 0;
  const fs::path builder = options.package_root / L"sam3_engine_builder.exe";
  if (!fs::is_regular_file(builder)) return 3;
  std::wstring command = quote(builder) + L" --package-root " + quote(options.package_root) + L" --cache-root " +
                         quote(options.package_root / L"cache") + L" --device " + std::to_wstring(options.device);
  std::vector<wchar_t> mutable_command(command.begin(), command.end()); mutable_command.push_back(0);
  STARTUPINFOW startup{}; startup.cb = sizeof(startup); PROCESS_INFORMATION process{};
  if (!CreateProcessW(builder.c_str(), mutable_command.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr,
                      options.package_root.c_str(), &startup, &process)) return 3;
  CloseHandle(process.hThread); sam3::WinHandle handle(process.hProcess);
  if (WaitForSingleObject(handle.value, 2 * 60 * 60 * 1000) != WAIT_OBJECT_0) { TerminateProcess(handle.value, 1); return 4; }
  DWORD code = 0; GetExitCodeProcess(handle.value, &code); return static_cast<int>(code);
}

struct Job {
  int height = 0, width = 0, channels = 0; int64_t stride = 0;
  int tile_size = 0; float overlap = 0.1f;
  std::vector<uint8_t> image; std::string prompt;
  std::promise<sam3::NativePrediction> result;
};

struct Queue {
  std::mutex mutex; std::condition_variable condition;
  std::queue<std::shared_ptr<Job>> jobs; bool stopping = false;
};

bool send_ready(HANDLE pipe, int32_t status, const std::string& detail) {
  sam3::ReadyMessage message{};
  message.header = {sam3::kProtocolMagic, sam3::kProtocolVersion,
                    static_cast<uint32_t>(sam3::MessageType::ready),
                    static_cast<uint32_t>(sizeof(message) + detail.size()), 0};
  message.status = status; message.error_bytes = static_cast<uint32_t>(detail.size());
  std::string error;
  return sam3::write_exact(pipe, &message, sizeof(message), error) &&
         (detail.empty() || sam3::write_exact(pipe, detail.data(), static_cast<uint32_t>(detail.size()), error));
}

bool send_result(HANDLE pipe, uint64_t request_id, int32_t status, const std::wstring& mapping_name,
                 uint64_t mapping_bytes, const std::string& detail) {
  sam3::ResultMessage message{};
  message.header = {sam3::kProtocolMagic, sam3::kProtocolVersion,
                    static_cast<uint32_t>(sam3::MessageType::result),
                    static_cast<uint32_t>(sizeof(message) + mapping_name.size() * sizeof(wchar_t) + detail.size()),
                    request_id};
  message.status = status; message.mapping_name_chars = static_cast<uint32_t>(mapping_name.size());
  message.mapping_bytes = mapping_bytes; message.error_bytes = static_cast<uint32_t>(detail.size());
  std::string error;
  return sam3::write_exact(pipe, &message, sizeof(message), error) &&
      (mapping_name.empty() || sam3::write_exact(pipe, mapping_name.data(), message.mapping_name_chars * sizeof(wchar_t), error)) &&
      (detail.empty() || sam3::write_exact(pipe, detail.data(), message.error_bytes, error));
}

uint64_t align8(uint64_t value) { return (value + 7) & ~uint64_t(7); }

std::vector<uint8_t> pack_result(const sam3::NativePrediction& prediction) {
  sam3::PackedResultHeader header{};
  header.magic = sam3::kProtocolMagic; header.version = sam3::kProtocolVersion;
  header.height = prediction.height; header.width = prediction.width; header.mask_stride = prediction.width;
  header.instance_count = static_cast<uint32_t>(prediction.instances.size());
  header.contour_count = static_cast<uint32_t>(prediction.contours.size());
  header.point_count = static_cast<uint32_t>(prediction.points.size());
  header.mask_offset = align8(sizeof(header));
  header.instances_offset = align8(header.mask_offset + prediction.union_mask.size());
  header.contours_offset = align8(header.instances_offset + prediction.instances.size() * sizeof(sam3_instance_v1));
  header.points_offset = align8(header.contours_offset + prediction.contours.size() * sizeof(sam3_contour_v1));
  header.total_bytes = align8(header.points_offset + prediction.points.size() * sizeof(sam3_point_i32));
  std::vector<uint8_t> output(static_cast<size_t>(header.total_bytes), 0);
  std::memcpy(output.data(), &header, sizeof(header));
  std::memcpy(output.data() + header.mask_offset, prediction.union_mask.data(), prediction.union_mask.size());
  std::memcpy(output.data() + header.instances_offset, prediction.instances.data(), prediction.instances.size() * sizeof(sam3_instance_v1));
  std::memcpy(output.data() + header.contours_offset, prediction.contours.data(), prediction.contours.size() * sizeof(sam3_contour_v1));
  std::memcpy(output.data() + header.points_offset, prediction.points.data(), prediction.points.size() * sizeof(sam3_point_i32));
  return output;
}

} // namespace

int wmain(int argc, wchar_t** argv) {
  Options options;
  if (!parse_options(argc, argv, options)) return 2;
  fs::create_directories(options.package_root / L"logs");
  const fs::path log_path = options.package_root / L"logs" /
      (L"sam3_worker_" + std::to_wstring(GetCurrentProcessId()) + L".log");
  FILE* log_file = nullptr; _wfreopen_s(&log_file, log_path.c_str(), L"a", stderr);
  std::cerr << "sam3_worker pid=" << GetCurrentProcessId() << " device=" << options.device << '\n';
  SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_SEARCH_USER_DIRS);
  const fs::path worker_dir = fs::absolute(fs::path(argv[0])).parent_path();
  DLL_DIRECTORY_COOKIE cookie = AddDllDirectory(worker_dir.c_str());
  sam3::WinHandle pipe(CreateNamedPipeW(options.pipe.c_str(), PIPE_ACCESS_DUPLEX,
      PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS, 1, 1 << 20, 1 << 20, 0, nullptr));
  if (!pipe) return 3;
  const BOOL connected = ConnectNamedPipe(pipe.value, nullptr);
  if (!connected && GetLastError() != ERROR_PIPE_CONNECTED) return 3;
  sam3::WinHandle gpu_lock(CreateMutexW(nullptr, TRUE, (L"Local\\SAM3_FP32_GPU_" + std::to_wstring(options.device)).c_str()));
  const bool gpu_busy = !gpu_lock || GetLastError() == ERROR_ALREADY_EXISTS;
  sam3::HelloMessage hello{}; std::string io_error;
  if (!sam3::read_exact(pipe.value, &hello, sizeof(hello), io_error) || hello.header.magic != sam3::kProtocolMagic ||
      hello.header.version != sam3::kProtocolVersion || hello.header.type != static_cast<uint32_t>(sam3::MessageType::hello) ||
      hello.header.size != sizeof(hello) || hello.abi_version != SAM3_ABI_VERSION) {
    send_ready(pipe.value, SAM3_E_PROTOCOL, "invalid client hello"); return 7;
  }
  if (gpu_busy) { send_ready(pipe.value, SAM3_E_GPU_BUSY, "one active SAM3 model handle is already using this GPU"); return 8; }
  const int builder_status = run_builder(options);
  if (builder_status != 0) { send_ready(pipe.value, SAM3_E_MODEL, "engine builder failed with status " + std::to_string(builder_status)); return 9; }

  Queue queue;
  std::promise<std::string> initialized_promise; auto initialized = initialized_promise.get_future();
  std::thread inference([&] {
    try {
      CoInitializeEx(nullptr, COINIT_MULTITHREADED);
      sam3::InferenceRuntime runtime(options.package_root, hello.device_id, hello.score_threshold, hello.mask_threshold);
      const fs::path self_test_path = options.package_root / L"data" / L"41_0.jpg";
      if (fs::is_regular_file(self_test_path)) {
        const auto image = decode_bgr_wic(self_test_path);
        auto test = runtime.predict(image.bgr.data(), image.height, image.width, 3, image.stride, "gold wire");
        if (test.instances.size() != 13 || std::none_of(test.union_mask.begin(), test.union_mask.end(), [](uint8_t v) { return v != 0; }))
          throw std::runtime_error("automatic 41_0.jpg + gold wire self-test failed (expected 13 instances)");
        double golden_iou = 1.0;
        const fs::path golden_path = options.package_root / L"data" / L"41_0_golden_mask.png";
        if (!fs::is_regular_file(golden_path)) throw std::runtime_error("automatic self-test golden mask is missing");
        const auto golden = decode_gray_wic(golden_path);
        if (golden.width != test.width || golden.height != test.height)
          throw std::runtime_error("automatic self-test golden mask has the wrong dimensions");
        uint64_t intersection = 0, union_pixels = 0;
        for (size_t index = 0; index < test.union_mask.size(); ++index) {
          const bool predicted = test.union_mask[index] != 0;
          const bool expected = golden.pixels[index] != 0;
          intersection += predicted && expected; union_pixels += predicted || expected;
        }
        golden_iou = union_pixels ? static_cast<double>(intersection) / static_cast<double>(union_pixels) : 1.0;
        if (golden_iou < 0.99) throw std::runtime_error("automatic self-test Golden Mask IoU is below 0.99");
        std::cerr << "self_test instances=" << test.instances.size() << " golden_mask_iou=" << golden_iou << '\n';
        mark_cache_ready(options.package_root, options.device, test.instances.size(), golden_iou);
      }
      initialized_promise.set_value({});
      for (;;) {
        std::shared_ptr<Job> job;
        { std::unique_lock lock(queue.mutex); queue.condition.wait(lock, [&] { return queue.stopping || !queue.jobs.empty(); });
          if (queue.stopping && queue.jobs.empty()) break; job = queue.jobs.front(); queue.jobs.pop(); }
        try {
          if (job->tile_size > 0) {
            const auto tiled_started = std::chrono::steady_clock::now();
            sam3::TiledInferenceStats stats;
            auto prediction = sam3::predict_tiled(
                job->image.data(), job->height, job->width, job->channels, job->stride,
                job->tile_size, job->overlap,
                [&](const uint8_t* image, int height, int width, int channels, int64_t stride) {
                  return runtime.predict(image, height, width, channels, stride, job->prompt);
                }, &stats);
            std::cerr << "tiled_predict tile_size=" << job->tile_size << " overlap=" << job->overlap
                      << " tiles=" << stats.tile_count << " raw_instances=" << stats.raw_instances
                      << " merged_instances=" << stats.merged_instances << " total_seconds="
                      << std::chrono::duration<double>(std::chrono::steady_clock::now() - tiled_started).count()
                      << '\n';
            job->result.set_value(std::move(prediction));
          } else {
            job->result.set_value(runtime.predict(job->image.data(), job->height, job->width, job->channels,
                                                  job->stride, job->prompt));
          }
        }
        catch (...) { job->result.set_exception(std::current_exception()); }
      }
      CoUninitialize();
    } catch (const std::exception& exception) {
      try { initialized_promise.set_value(exception.what()); } catch (...) {}
    }
  });
  const std::string init_error = initialized.get();
  if (!init_error.empty()) {
    { std::lock_guard lock(queue.mutex); queue.stopping = true; } queue.condition.notify_all(); inference.join();
    send_ready(pipe.value, SAM3_E_MODEL, init_error); return 9;
  }
  if (!send_ready(pipe.value, SAM3_OK, {})) return 7;

  bool running = true;
  while (running) {
    sam3::MessageHeader header{};
    if (!sam3::read_exact(pipe.value, &header, sizeof(header), io_error)) break;
    if (header.magic != sam3::kProtocolMagic || header.version != sam3::kProtocolVersion || header.size < sizeof(header)) break;
    if (header.type == static_cast<uint32_t>(sam3::MessageType::shutdown)) { running = false; continue; }
    if (header.type != static_cast<uint32_t>(sam3::MessageType::predict) || header.size < sizeof(sam3::PredictMessage)) break;
    sam3::PredictMessage request{}; request.header = header;
    if (!sam3::read_exact(pipe.value, reinterpret_cast<uint8_t*>(&request) + sizeof(header),
                          sizeof(request) - sizeof(header), io_error)) break;
    const uint64_t expected_size = sizeof(request) + uint64_t(request.mapping_name_chars) * sizeof(wchar_t) + request.prompt_bytes;
    if (request.header.size != expected_size || request.mapping_name_chars > 256 || request.prompt_bytes == 0 ||
        request.prompt_bytes > sam3::kMaxPromptBytes || request.height <= 0 || request.width <= 0 ||
        (request.channels != 1 && request.channels != 3 && request.channels != 4) ||
        request.row_stride < int64_t(request.width) * request.channels ||
        request.image_bytes != uint64_t(request.row_stride) * request.height || request.image_bytes > sam3::kMaxMappingBytes) {
      send_result(pipe.value, header.request_id, SAM3_E_INVALID_ARGUMENT, {}, 0, "invalid predict message"); continue;
    }
    std::wstring input_name(request.mapping_name_chars, 0); std::string prompt(request.prompt_bytes, 0);
    if (!sam3::read_exact(pipe.value, input_name.data(), request.mapping_name_chars * sizeof(wchar_t), io_error) ||
        !sam3::read_exact(pipe.value, prompt.data(), request.prompt_bytes, io_error)) break;
    try { (void)sam3::utf8_to_wide(prompt); } catch (...) {
      send_result(pipe.value, header.request_id, SAM3_E_INVALID_ARGUMENT, {}, 0, "prompt is not valid UTF-8"); continue;
    }
    if (request.tile_size < 0) {
      send_result(pipe.value, header.request_id, SAM3_E_INVALID_ARGUMENT, {}, 0, "tile_size must not be negative"); continue;
    }
    if (request.tile_size > 0) {
      try { (void)sam3::make_tile_grid(request.height, request.width, request.tile_size, request.overlap); }
      catch (const std::exception& exception) {
        send_result(pipe.value, header.request_id, SAM3_E_INVALID_ARGUMENT, {}, 0, exception.what()); continue;
      }
    }
    sam3::WinHandle input_mapping(OpenFileMappingW(FILE_MAP_READ, FALSE, input_name.c_str()));
    if (!input_mapping) { send_result(pipe.value, header.request_id, SAM3_E_IO, {}, 0, "OpenFileMapping(input) failed"); continue; }
    const void* view = MapViewOfFile(input_mapping.value, FILE_MAP_READ, 0, 0, static_cast<SIZE_T>(request.image_bytes));
    if (!view) { send_result(pipe.value, header.request_id, SAM3_E_IO, {}, 0, "MapViewOfFile(input) failed"); continue; }
    auto job = std::make_shared<Job>(); job->height = request.height; job->width = request.width;
    job->channels = request.channels; job->stride = request.row_stride; job->prompt = std::move(prompt);
    job->tile_size = request.tile_size; job->overlap = request.overlap;
    job->image.resize(static_cast<size_t>(request.image_bytes)); std::memcpy(job->image.data(), view, job->image.size());
    UnmapViewOfFile(view); auto future = job->result.get_future();
    { std::lock_guard lock(queue.mutex); queue.jobs.push(job); } queue.condition.notify_one();
    try {
      auto packed = pack_result(future.get());
      const std::wstring result_name = sam3::random_object_name(L"SAM3_OUT_");
      sam3::WinHandle mapping(CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
          static_cast<DWORD>(uint64_t(packed.size()) >> 32), static_cast<DWORD>(packed.size()), result_name.c_str()));
      if (!mapping) throw std::runtime_error("CreateFileMapping(result): " + sam3::win_error());
      void* output_view = MapViewOfFile(mapping.value, FILE_MAP_WRITE, 0, 0, packed.size());
      if (!output_view) throw std::runtime_error("MapViewOfFile(result): " + sam3::win_error());
      std::memcpy(output_view, packed.data(), packed.size()); UnmapViewOfFile(output_view);
      if (!send_result(pipe.value, header.request_id, SAM3_OK, result_name, packed.size(), {})) break;
      sam3::MessageHeader ack{};
      if (!sam3::read_exact(pipe.value, &ack, sizeof(ack), io_error) || ack.magic != sam3::kProtocolMagic ||
          ack.type != static_cast<uint32_t>(sam3::MessageType::ack) || ack.request_id != header.request_id) break;
    } catch (const std::bad_alloc&) { send_result(pipe.value, header.request_id, SAM3_E_OUT_OF_MEMORY, {}, 0, "host allocation failed"); }
    catch (const std::exception& exception) { send_result(pipe.value, header.request_id, SAM3_E_INTERNAL, {}, 0, exception.what()); }
  }
  { std::lock_guard lock(queue.mutex); queue.stopping = true; } queue.condition.notify_all(); inference.join();
  if (cookie) RemoveDllDirectory(cookie);
  return 0;
}
