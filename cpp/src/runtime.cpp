#include "runtime.h"
#include "common.h"
#include "preprocess.h"

#include <NvInferPlugin.h>
#include <Windows.h>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <stdexcept>

namespace fs = std::filesystem;

namespace sam3 {
namespace {

class Logger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kWARNING) std::cerr << "[TensorRT] " << message << '\n';
  }
};

template <class T> struct TrtDelete { void operator()(T* value) const { delete value; } };
template <class T> using TrtPtr = std::unique_ptr<T, TrtDelete<T>>;

void cuda_check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

size_t dtype_size(nvinfer1::DataType dtype) {
  switch (dtype) {
    case nvinfer1::DataType::kFLOAT: return 4;
    case nvinfer1::DataType::kHALF: return 2;
    case nvinfer1::DataType::kINT8: return 1;
    case nvinfer1::DataType::kINT32: return 4;
    case nvinfer1::DataType::kBOOL: return 1;
    case nvinfer1::DataType::kUINT8: return 1;
    case nvinfer1::DataType::kFP8: return 1;
    case nvinfer1::DataType::kBF16: return 2;
    case nvinfer1::DataType::kINT64: return 8;
    case nvinfer1::DataType::kINT4: return 1;
    case nvinfer1::DataType::kFP4: return 1;
    default: throw std::runtime_error("unsupported TensorRT tensor dtype");
  }
}

size_t volume(const nvinfer1::Dims& dims) {
  size_t result = 1;
  for (int i = 0; i < dims.nbDims; ++i) {
    if (dims.d[i] <= 0) throw std::runtime_error("dynamic/unresolved TensorRT shape is not supported");
    result *= static_cast<size_t>(dims.d[i]);
  }
  return result;
}

struct DeviceBuffer {
  void* pointer = nullptr; size_t bytes = 0;
  DeviceBuffer() = default;
  explicit DeviceBuffer(size_t size) : bytes(size) { if (bytes) cuda_check(cudaMalloc(&pointer, bytes), "cudaMalloc"); }
  ~DeviceBuffer() { if (pointer) cudaFree(pointer); }
  DeviceBuffer(const DeviceBuffer&) = delete; DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept : pointer(other.pointer), bytes(other.bytes) { other.pointer = nullptr; other.bytes = 0; }
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) { if (pointer) cudaFree(pointer); pointer = other.pointer; bytes = other.bytes; other.pointer = nullptr; other.bytes = 0; }
    return *this;
  }
};

struct Tensor {
  std::string name; nvinfer1::Dims dims{}; nvinfer1::DataType dtype{};
  nvinfer1::TensorIOMode mode{}; DeviceBuffer buffer;
  size_t bytes() const { return volume(dims) * dtype_size(dtype); }
};

struct Engine {
  TrtPtr<nvinfer1::ICudaEngine> engine;
  TrtPtr<nvinfer1::IExecutionContext> context;
  std::map<std::string, Tensor> tensors;

  Tensor& at(const std::string& name) {
    auto found = tensors.find(name); if (found == tensors.end()) throw std::runtime_error("missing tensor " + name); return found->second;
  }
};

TrtPtr<nvinfer1::ICudaEngine> load_engine(nvinfer1::IRuntime& runtime, const fs::path& path) {
  WinHandle file(CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr));
  if (!file) throw std::runtime_error("open engine " + path.string() + ": " + win_error());
  LARGE_INTEGER length{}; if (!GetFileSizeEx(file.value, &length) || length.QuadPart <= 0) throw std::runtime_error("invalid engine size");
  WinHandle mapping(CreateFileMappingW(file.value, nullptr, PAGE_READONLY, 0, 0, nullptr));
  if (!mapping) throw std::runtime_error("CreateFileMapping(engine): " + win_error());
  const void* view = MapViewOfFile(mapping.value, FILE_MAP_READ, 0, 0, 0);
  if (!view) throw std::runtime_error("MapViewOfFile(engine): " + win_error());
  TrtPtr<nvinfer1::ICudaEngine> engine(runtime.deserializeCudaEngine(view, static_cast<size_t>(length.QuadPart)));
  UnmapViewOfFile(view);
  if (!engine) throw std::runtime_error("TensorRT could not deserialize " + path.string());
  return engine;
}

bool complete_engine_dir(const fs::path& dir) {
  return fs::is_regular_file(dir / L"build_complete.json") &&
      fs::is_regular_file(dir / L"vision-encoder.engine") &&
      fs::is_regular_file(dir / L"text-encoder.engine") && fs::is_regular_file(dir / L"decoder.engine");
}

fs::path resolve_engine_dir(const fs::path& root, int device_id) {
  const fs::path models = root / L"models";
  const fs::path cache = root / L"cache";
  const fs::path active = cache / (L"active_device_" + std::to_wstring(device_id) + L".txt");
  if (fs::is_regular_file(active)) {
    std::ifstream stream(active, std::ios::binary);
    std::string key; std::getline(stream, key);
    if (key.empty() || key.find_first_of("\\/:") != std::string::npos)
      throw std::runtime_error("invalid active engine-cache pointer");
    const fs::path selected = cache / utf8_to_wide(key);
    if (!complete_engine_dir(selected))
      throw std::runtime_error("active engine cache is incomplete; rerun sam3_engine_builder.exe");
    return selected;
  }
  if (fs::is_regular_file(models / L"vision-encoder.engine") &&
      fs::is_regular_file(models / L"text-encoder.engine") && fs::is_regular_file(models / L"decoder.engine")) return models;
  throw std::runtime_error("no compatible engine set found; run sam3_engine_builder.exe first");
}

void inspect_and_allocate(Engine& target, bool allocate_inputs, bool allocate_outputs, uint64_t& total) {
  for (int index = 0; index < target.engine->getNbIOTensors(); ++index) {
    Tensor tensor; tensor.name = target.engine->getIOTensorName(index);
    tensor.dims = target.engine->getTensorShape(tensor.name.c_str());
    tensor.dtype = target.engine->getTensorDataType(tensor.name.c_str());
    tensor.mode = target.engine->getTensorIOMode(tensor.name.c_str());
    const bool allocate = tensor.mode == nvinfer1::TensorIOMode::kINPUT ? allocate_inputs : allocate_outputs;
    if (allocate) { tensor.buffer = DeviceBuffer(tensor.bytes()); total += tensor.buffer.bytes; }
    target.tensors.emplace(tensor.name, std::move(tensor));
  }
}

void bind_allocated(Engine& target) {
  for (auto& [name, tensor] : target.tensors) if (tensor.buffer.pointer) {
    if (tensor.mode == nvinfer1::TensorIOMode::kINPUT) target.context->setInputShape(name.c_str(), tensor.dims);
    if (!target.context->setTensorAddress(name.c_str(), tensor.buffer.pointer))
      throw std::runtime_error("setTensorAddress failed for " + name);
  }
}

struct PromptCache {
  DeviceBuffer features; DeviceBuffer mask;
};

} // namespace

struct InferenceRuntime::Impl {
  Logger logger;
  TrtPtr<nvinfer1::IRuntime> runtime;
  Engine vision, text, decoder;
  DeviceBuffer shared_context;
  cudaStream_t stream = nullptr;
  ClipTokenizer tokenizer;
  std::unordered_map<std::string, PromptCache> prompt_cache;

  explicit Impl(const fs::path& package_root)
      : runtime(nvinfer1::createInferRuntime(logger)),
        tokenizer(package_root / L"models" / L"tokenizer.json", 32) {}
  ~Impl() { if (stream) cudaStreamDestroy(stream); }
};

InferenceRuntime::InferenceRuntime(const fs::path& package_root, int device_id,
                                   float score_threshold, float mask_threshold)
    : score_threshold_(score_threshold), mask_threshold_(mask_threshold) {
  cuda_check(cudaSetDevice(device_id), "cudaSetDevice");
  size_t initial_free = 0, initial_total = 0;
  cuda_check(cudaMemGetInfo(&initial_free, &initial_total), "cudaMemGetInfo(before init)");
  baseline_device_used_bytes_ = initial_total - initial_free;
  if (!initLibNvInferPlugins(nullptr, "")) throw std::runtime_error("initLibNvInferPlugins failed");
  impl_ = std::make_unique<Impl>(package_root);
  if (!impl_->runtime) throw std::runtime_error("createInferRuntime failed");
  const fs::path engine_dir = resolve_engine_dir(package_root, device_id);
  impl_->vision.engine = load_engine(*impl_->runtime, engine_dir / L"vision-encoder.engine");
  impl_->text.engine = load_engine(*impl_->runtime, engine_dir / L"text-encoder.engine");
  impl_->decoder.engine = load_engine(*impl_->runtime, engine_dir / L"decoder.engine");
  inspect_and_allocate(impl_->vision, true, true, persistent_device_bytes_);
  inspect_and_allocate(impl_->text, true, true, persistent_device_bytes_);
  inspect_and_allocate(impl_->decoder, false, true, persistent_device_bytes_);
  shared_context_bytes_ = static_cast<uint64_t>(std::max({impl_->vision.engine->getDeviceMemorySizeV2(),
      impl_->text.engine->getDeviceMemorySizeV2(), impl_->decoder.engine->getDeviceMemorySizeV2()}));
  impl_->shared_context = DeviceBuffer(static_cast<size_t>(shared_context_bytes_));
  persistent_device_bytes_ += shared_context_bytes_;
  for (Engine* engine : {&impl_->vision, &impl_->text, &impl_->decoder}) {
    engine->context.reset(engine->engine->createExecutionContext(nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED));
    if (!engine->context) throw std::runtime_error("create USER_MANAGED execution context failed");
    engine->context->setDeviceMemoryV2(impl_->shared_context.pointer, static_cast<int64_t>(impl_->shared_context.bytes));
  }
  bind_allocated(impl_->vision); bind_allocated(impl_->text); bind_allocated(impl_->decoder);
  cuda_check(cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
  size_t ready_free = 0, ready_total = 0; cuda_check(cudaMemGetInfo(&ready_free, &ready_total), "cudaMemGetInfo(after init)");
  std::cerr << "SAM3 shared_context_bytes=" << shared_context_bytes_
            << " persistent_device_bytes=" << persistent_device_bytes_
            << " device_used_before_bytes=" << baseline_device_used_bytes_
            << " device_used_after_init_bytes=" << (ready_total - ready_free)
            << " sdk_device_delta_bytes=" << ((ready_total - ready_free) - baseline_device_used_bytes_) << '\n';
}

InferenceRuntime::~InferenceRuntime() = default;

NativePrediction InferenceRuntime::predict(const uint8_t* image, int height, int width, int channels,
                                           int64_t stride, const std::string& prompt_utf8) {
  const auto started = std::chrono::steady_clock::now();
  auto pixels = preprocess_image(image, height, width, channels, stride, 1008);
  Tensor& image_tensor = impl_->vision.at("images");
  if (image_tensor.bytes() != pixels.size() * sizeof(float)) throw std::runtime_error("vision image tensor size mismatch");
  cuda_check(cudaMemcpyAsync(image_tensor.buffer.pointer, pixels.data(), image_tensor.bytes(), cudaMemcpyHostToDevice,
                             impl_->stream), "copy preprocessed image");
  if (!impl_->vision.context->enqueueV3(impl_->stream)) throw std::runtime_error("vision enqueueV3 failed");

  PromptCache* prompt = nullptr;
  bool text_cache_hit = false;
  if (auto found = impl_->prompt_cache.find(prompt_utf8); found != impl_->prompt_cache.end()) {
    prompt = &found->second; text_cache_hit = true;
  }
  else {
    const auto ids = impl_->tokenizer.encode(prompt_utf8);
    Tensor& input_ids = impl_->text.at("input_ids");
    if (input_ids.bytes() != sizeof(ids)) throw std::runtime_error("text input_ids size mismatch");
    cuda_check(cudaMemcpyAsync(input_ids.buffer.pointer, ids.data(), sizeof(ids), cudaMemcpyHostToDevice, impl_->stream),
               "copy input_ids");
    if (!impl_->text.context->enqueueV3(impl_->stream)) throw std::runtime_error("text enqueueV3 failed");
    PromptCache value;
    value.features = DeviceBuffer(impl_->text.at("language_features").bytes());
    value.mask = DeviceBuffer(impl_->text.at("language_mask").bytes());
    cuda_check(cudaMemcpyAsync(value.features.pointer, impl_->text.at("language_features").buffer.pointer,
        value.features.bytes, cudaMemcpyDeviceToDevice, impl_->stream), "cache language_features");
    cuda_check(cudaMemcpyAsync(value.mask.pointer, impl_->text.at("language_mask").buffer.pointer,
        value.mask.bytes, cudaMemcpyDeviceToDevice, impl_->stream), "cache language_mask");
    persistent_device_bytes_ += value.features.bytes + value.mask.bytes;
    prompt = &impl_->prompt_cache.emplace(prompt_utf8, std::move(value)).first->second;
    ++text_execution_count_;
  }

  for (auto& [name, tensor] : impl_->decoder.tensors) if (tensor.mode == nvinfer1::TensorIOMode::kINPUT) {
    void* address = nullptr;
    if (name == "language_features") address = prompt->features.pointer;
    else if (name == "language_mask") address = prompt->mask.pointer;
    else if (auto found = impl_->vision.tensors.find(name); found != impl_->vision.tensors.end()) address = found->second.buffer.pointer;
    if (!address) throw std::runtime_error("cannot bind decoder input " + name);
    impl_->decoder.context->setInputShape(name.c_str(), tensor.dims);
    if (!impl_->decoder.context->setTensorAddress(name.c_str(), address)) throw std::runtime_error("bind decoder input failed");
  }
  if (!impl_->decoder.context->enqueueV3(impl_->stream)) throw std::runtime_error("decoder enqueueV3 failed");

  const Tensor& boxes_tensor = impl_->decoder.at("pred_boxes");
  const Tensor& logits_tensor = impl_->decoder.at("pred_logits");
  const Tensor& presence_tensor = impl_->decoder.at("presence_logits");
  const Tensor& masks_tensor = impl_->decoder.at("pred_masks");
  std::vector<float> boxes(boxes_tensor.bytes() / sizeof(float));
  std::vector<float> logits(logits_tensor.bytes() / sizeof(float));
  std::vector<float> presence(presence_tensor.bytes() / sizeof(float));
  std::vector<float> masks(masks_tensor.bytes() / sizeof(float));
  for (const auto& item : std::array<std::pair<const Tensor*, std::vector<float>*>, 4>{{
      {&boxes_tensor, &boxes}, {&logits_tensor, &logits}, {&presence_tensor, &presence}, {&masks_tensor, &masks}}})
    cuda_check(cudaMemcpyAsync(item.second->data(), item.first->buffer.pointer, item.first->bytes(),
                               cudaMemcpyDeviceToHost, impl_->stream), "copy decoder output");
  cuda_check(cudaStreamSynchronize(impl_->stream), "cudaStreamSynchronize");
  const int queries = static_cast<int>(logits.size());
  const int mask_height = static_cast<int>(masks_tensor.dims.d[masks_tensor.dims.nbDims - 2]);
  const int mask_width = static_cast<int>(masks_tensor.dims.d[masks_tensor.dims.nbDims - 1]);
  auto result = postprocess_streaming(boxes.data(), logits.data(), presence.at(0), masks.data(), queries,
                                      mask_height, mask_width, height, width, score_threshold_, mask_threshold_);
  size_t free_bytes = 0, total_bytes = 0; cuda_check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo(predict)");
  std::cerr << "predict width=" << width << " height=" << height << " instances=" << result.instances.size()
            << " text_cache_hit=" << (text_cache_hit ? 1 : 0) << " total_seconds="
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()
            << " device_used_bytes=" << (total_bytes - free_bytes)
            << " sdk_device_delta_bytes=" << ((total_bytes - free_bytes) - baseline_device_used_bytes_) << '\n';
  return result;
}

} // namespace sam3
