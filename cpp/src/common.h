#pragma once

#include <Windows.h>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace sam3 {

struct WinHandle {
  HANDLE value = nullptr;
  WinHandle() = default;
  explicit WinHandle(HANDLE handle) : value(handle) {}
  ~WinHandle();
  WinHandle(const WinHandle&) = delete;
  WinHandle& operator=(const WinHandle&) = delete;
  WinHandle(WinHandle&& other) noexcept;
  WinHandle& operator=(WinHandle&& other) noexcept;
  HANDLE release();
  explicit operator bool() const { return value && value != INVALID_HANDLE_VALUE; }
};

std::string win_error(DWORD code = GetLastError());
std::wstring random_object_name(const wchar_t* prefix);
bool read_exact(HANDLE handle, void* data, uint32_t size, std::string& error);
bool write_exact(HANDLE handle, const void* data, uint32_t size, std::string& error);
std::string sha256_file(const std::filesystem::path& path);
std::wstring utf8_to_wide(const std::string& text);
std::string wide_to_utf8(const std::wstring& text);

template <class T>
bool checked_span(uint64_t total, uint64_t offset, uint64_t count, const T** output) {
  if (offset > total || count > (total - offset) / sizeof(T)) return false;
  *output = reinterpret_cast<const T*>(static_cast<const uint8_t*>(nullptr) + offset);
  return true;
}

} // namespace sam3
