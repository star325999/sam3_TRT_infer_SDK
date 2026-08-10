#include "common.h"
#include "sam3_c_api.h"

#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <cuda.h>
#include <Windows.h>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

class Logger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kWARNING) std::cerr << "[TensorRT] " << message << '\n';
  }
};

template <class T> struct TrtDelete { void operator()(T* value) const { delete value; } };
template <class T> using TrtPtr = std::unique_ptr<T, TrtDelete<T>>;

std::wstring quoted(const fs::path& path) { return L"\"" + path.wstring() + L"\""; }

std::string json_escape(const std::string& text) {
  std::string result;
  for (unsigned char ch : text) {
    if (ch == '\\' || ch == '"') { result.push_back('\\'); result.push_back(char(ch)); }
    else if (ch == '\n') result += "\\n";
    else if (ch >= 0x20) result.push_back(char(ch));
  }
  return result;
}

bool run_process(const fs::path& executable, const std::wstring& arguments, const fs::path& log_path,
                 DWORD& exit_code, std::string& error) {
  SECURITY_ATTRIBUTES security{sizeof(security), nullptr, TRUE};
  sam3::WinHandle log(CreateFileW(log_path.c_str(), GENERIC_WRITE, FILE_SHARE_READ, &security, CREATE_ALWAYS,
                                  FILE_ATTRIBUTE_NORMAL, nullptr));
  if (!log) { error = "create log: " + sam3::win_error(); return false; }
  std::wstring command = quoted(executable) + L" " + arguments;
  std::vector<wchar_t> mutable_command(command.begin(), command.end()); mutable_command.push_back(0);
  STARTUPINFOW startup{}; startup.cb = sizeof(startup); startup.dwFlags = STARTF_USESTDHANDLES;
  startup.hStdOutput = log.value; startup.hStdError = log.value; startup.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
  PROCESS_INFORMATION process{};
  if (!CreateProcessW(executable.c_str(), mutable_command.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                      nullptr, executable.parent_path().c_str(), &startup, &process)) {
    error = "CreateProcess(trtexec): " + sam3::win_error(); return false;
  }
  CloseHandle(process.hThread); sam3::WinHandle process_handle(process.hProcess);
  const DWORD wait = WaitForSingleObject(process_handle.value, 2 * 60 * 60 * 1000);
  if (wait != WAIT_OBJECT_0) {
    TerminateProcess(process_handle.value, 2); error = "trtexec timed out after two hours"; return false;
  }
  if (!GetExitCodeProcess(process_handle.value, &exit_code)) { error = sam3::win_error(); return false; }
  return true;
}

bool deserialize_check(const fs::path& engine_path, std::string& error) {
  std::ifstream stream(engine_path, std::ios::binary | std::ios::ate);
  if (!stream) { error = "cannot open built engine"; return false; }
  const auto length = stream.tellg();
  if (length <= 0) { error = "built engine is empty"; return false; }
  std::vector<char> bytes(static_cast<size_t>(length)); stream.seekg(0); stream.read(bytes.data(), length);
  Logger logger;
  TrtPtr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
  if (!runtime) { error = "createInferRuntime failed"; return false; }
  TrtPtr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
  if (!engine) { error = "TensorRT could not deserialize built engine"; return false; }
  return true;
}

bool write_active_cache(const fs::path& cache_root, int device, const std::string& cache_key) {
  fs::create_directories(cache_root);
  const fs::path active = cache_root / (L"active_device_" + std::to_wstring(device) + L".txt");
  const fs::path temporary = cache_root /
      (L"active_device_" + std::to_wstring(device) + L".tmp-" + std::to_wstring(GetCurrentProcessId()));
  std::ofstream stream(temporary, std::ios::binary);
  stream << cache_key << '\n';
  stream.close();
  return stream && MoveFileExW(temporary.c_str(), active.c_str(),
                               MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
}

struct Options {
  fs::path package_root;
  fs::path cache_root;
  int device = 0;
  bool dry_run = false;
};

bool parse_options(int argc, wchar_t** argv, Options& options) {
  for (int i = 1; i < argc; ++i) {
    const std::wstring arg = argv[i];
    if (arg == L"--package-root" && i + 1 < argc) options.package_root = argv[++i];
    else if (arg == L"--cache-root" && i + 1 < argc) options.cache_root = argv[++i];
    else if (arg == L"--device" && i + 1 < argc) options.device = std::stoi(argv[++i]);
    else if (arg == L"--dry-run") options.dry_run = true;
    else return false;
  }
  if (options.package_root.empty()) options.package_root = fs::absolute(fs::path(argv[0])).parent_path();
  if (options.cache_root.empty()) options.cache_root = options.package_root / L"cache";
  options.package_root = fs::absolute(options.package_root);
  options.cache_root = fs::absolute(options.cache_root);
  return true;
}

} // namespace

int wmain(int argc, wchar_t** argv) {
  Options options;
  if (!parse_options(argc, argv, options)) {
    std::cerr << "usage: sam3_engine_builder --package-root DIR [--cache-root DIR] [--device N] [--dry-run]\n";
    return 2;
  }
  SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_SEARCH_USER_DIRS);
  const fs::path private_runtime = options.package_root / L"worker";
  DLL_DIRECTORY_COOKIE runtime_cookie = AddDllDirectory(private_runtime.c_str());
  if (cudaSetDevice(options.device) != cudaSuccess) { std::cerr << "cudaSetDevice failed\n"; return 10; }
  cudaDeviceProp properties{};
  if (cudaGetDeviceProperties(&properties, options.device) != cudaSuccess) {
    std::cerr << "cudaGetDeviceProperties failed\n"; return 10;
  }
  int cuda_runtime_version = 0;
  if (cudaRuntimeGetVersion(&cuda_runtime_version) != cudaSuccess) {
    std::cerr << "cudaRuntimeGetVersion failed\n"; return 10;
  }
  CUuuid uuid{}; CUdevice driver_device{}; cuInit(0); cuDeviceGet(&driver_device, options.device);
  cuDeviceGetUuid(&uuid, driver_device);
  std::ostringstream uuid_stream;
  for (unsigned char value : uuid.bytes) uuid_stream << std::hex << std::setw(2) << std::setfill('0') << unsigned(value);

  const std::array<std::string, 3> stems{"vision-encoder", "text-encoder", "decoder"};
  std::array<fs::path, 3> onnx{};
  std::array<std::string, 3> hashes{};
  for (size_t i = 0; i < stems.size(); ++i) {
    onnx[i] = options.package_root / L"models" / sam3::utf8_to_wide(stems[i] + ".onnx");
    if (!fs::is_regular_file(onnx[i])) { std::cerr << "missing ONNX: " << onnx[i] << '\n'; return 3; }
    hashes[i] = sam3::sha256_file(onnx[i]);
    if (hashes[i].empty()) { std::cerr << "SHA-256 failed: " << onnx[i] << '\n'; return 3; }
  }
  const std::string trt_full_version = std::to_string(getInferLibMajorVersion()) + "." +
      std::to_string(getInferLibMinorVersion()) + "." + std::to_string(getInferLibPatchVersion()) + "." +
      std::to_string(getInferLibBuildVersion());
  std::ostringstream key_source;
  key_source << "abi" << SAM3_ABI_VERSION << "-gpu" << uuid_stream.str() << "-sm" << properties.major << properties.minor
             << "-trt" << trt_full_version;
  for (const auto& hash : hashes) key_source << '-' << hash.substr(0, 16);
  const std::string cache_key = key_source.str();
  const fs::path final_dir = options.cache_root / sam3::utf8_to_wide(cache_key);
  const fs::path ready = final_dir / L"ready.json";

  std::cout << "GPU=" << properties.name << "\nCC=" << properties.major << '.' << properties.minor
            << "\nCUDA_Runtime=" << cuda_runtime_version / 1000 << '.' << (cuda_runtime_version % 1000) / 10
            << "\nUUID=" << uuid_stream.str() << "\nTensorRT=" << trt_full_version << "\ncache_key=" << cache_key << '\n';
  for (size_t i = 0; i < stems.size(); ++i) std::cout << stems[i] << "_sha256=" << hashes[i] << '\n';
  if (fs::is_regular_file(ready)) {
    if (!write_active_cache(options.cache_root, options.device, cache_key)) {
      std::cerr << "could not update active cache pointer\n"; return 6;
    }
    std::cout << "cache_hit=1\n"; return 0;
  }
  std::cout << "cache_hit=0\n";
  if (options.dry_run) return 0;

  const fs::path trtexec = options.package_root / L"worker" / L"trtexec.exe";
  if (!fs::is_regular_file(trtexec)) { std::cerr << "missing worker/trtexec.exe\n"; return 3; }
  fs::create_directories(options.cache_root);
  const fs::path temp_dir = options.cache_root / sam3::utf8_to_wide(cache_key + ".tmp-" + std::to_string(GetCurrentProcessId()));
  std::error_code ec; fs::remove_all(temp_dir, ec); fs::create_directories(temp_dir);
  std::vector<double> seconds;
  for (size_t i = 0; i < stems.size(); ++i) {
    const fs::path engine = temp_dir / sam3::utf8_to_wide(stems[i] + ".engine");
    const fs::path log = temp_dir / sam3::utf8_to_wide(stems[i] + ".build.log");
    std::wstring args = L"--onnx=" + quoted(onnx[i]) + L" --saveEngine=" + quoted(engine) +
                        L" --memPoolSize=workspace:8G --skipInference";
    const auto start = std::chrono::steady_clock::now();
    DWORD exit_code = 0; std::string error;
    if (!run_process(trtexec, args, log, exit_code, error) || exit_code != 0) {
      std::cerr << "build failed for " << stems[i] << ": " << error << " exit=" << exit_code << '\n'; return 4;
    }
    seconds.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    if (!deserialize_check(engine, error)) { std::cerr << stems[i] << " validation: " << error << '\n'; return 5; }
  }
  std::ofstream manifest(temp_dir / L"build_complete.json", std::ios::binary);
  manifest << "{\n  \"abi_version\": " << SAM3_ABI_VERSION << ",\n  \"gpu\": \"" << json_escape(properties.name)
           << "\",\n  \"compute_capability\": [" << properties.major << ',' << properties.minor << "],\n"
           << "  \"gpu_uuid\": \"" << uuid_stream.str() << "\",\n  \"tensorrt\": \"" << trt_full_version << "\",\n"
           << "  \"self_test_pending\": true,\n  \"models\": [\n";
  for (size_t i = 0; i < stems.size(); ++i) {
    manifest << "    {\"name\": \"" << stems[i] << "\", \"sha256\": \"" << hashes[i]
             << "\", \"build_seconds\": " << seconds[i] << "}" << (i + 1 == stems.size() ? "\n" : ",\n");
  }
  manifest << "  ]\n}\n"; manifest.close();
  fs::remove_all(final_dir, ec);
  fs::rename(temp_dir, final_dir, ec);
  if (ec) { std::cerr << "atomic cache rename failed: " << ec.message() << '\n'; return 6; }
  if (!write_active_cache(options.cache_root, options.device, cache_key)) {
    std::cerr << "could not update active cache pointer\n"; return 6;
  }
  std::cout << "built_cache=" << final_dir << '\n';
  std::cout << "note=Worker must complete 41_0.jpg self-test before writing ready.json\n";
  if (runtime_cookie) RemoveDllDirectory(runtime_cookie);
  return 0;
}
