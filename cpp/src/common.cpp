#include "common.h"

#include <bcrypt.h>
#include <objbase.h>
#include <array>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace sam3 {

WinHandle::~WinHandle() { if (*this) CloseHandle(value); }
WinHandle::WinHandle(WinHandle&& other) noexcept : value(other.release()) {}
WinHandle& WinHandle::operator=(WinHandle&& other) noexcept {
  if (this != &other) { if (*this) CloseHandle(value); value = other.release(); }
  return *this;
}
HANDLE WinHandle::release() { HANDLE result = value; value = nullptr; return result; }

std::string win_error(DWORD code) {
  wchar_t* message = nullptr;
  FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                 nullptr, code, 0, reinterpret_cast<wchar_t*>(&message), 0, nullptr);
  std::wstring wide = message ? message : L"unknown Windows error";
  if (message) LocalFree(message);
  while (!wide.empty() && (wide.back() == L'\r' || wide.back() == L'\n')) wide.pop_back();
  return wide_to_utf8(wide) + " (" + std::to_string(code) + ")";
}

std::wstring random_object_name(const wchar_t* prefix) {
  GUID id{};
  if (CoCreateGuid(&id) != S_OK) throw std::runtime_error("CoCreateGuid failed");
  wchar_t guid[40]{};
  StringFromGUID2(id, guid, static_cast<int>(std::size(guid)));
  return std::wstring(L"Local\\") + prefix + guid;
}

bool read_exact(HANDLE handle, void* data, uint32_t size, std::string& error) {
  auto* target = static_cast<uint8_t*>(data);
  uint32_t done = 0;
  while (done < size) {
    DWORD got = 0;
    if (!ReadFile(handle, target + done, size - done, &got, nullptr) || got == 0) {
      error = "ReadFile: " + win_error(); return false;
    }
    done += got;
  }
  return true;
}

bool write_exact(HANDLE handle, const void* data, uint32_t size, std::string& error) {
  const auto* source = static_cast<const uint8_t*>(data);
  uint32_t done = 0;
  while (done < size) {
    DWORD sent = 0;
    if (!WriteFile(handle, source + done, size - done, &sent, nullptr) || sent == 0) {
      error = "WriteFile: " + win_error(); return false;
    }
    done += sent;
  }
  return true;
}

std::string sha256_file(const std::filesystem::path& path) {
  BCRYPT_ALG_HANDLE algorithm = nullptr;
  BCRYPT_HASH_HANDLE hash = nullptr;
  DWORD object_size = 0, result_size = 0;
  if (BCryptOpenAlgorithmProvider(&algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0) return {};
  BCryptGetProperty(algorithm, BCRYPT_OBJECT_LENGTH, reinterpret_cast<PUCHAR>(&object_size), sizeof(object_size), &result_size, 0);
  std::vector<uint8_t> object(object_size), digest(32);
  if (BCryptCreateHash(algorithm, &hash, object.data(), object_size, nullptr, 0, 0) < 0) {
    BCryptCloseAlgorithmProvider(algorithm, 0); return {};
  }
  WinHandle file(CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr));
  if (!file) { BCryptDestroyHash(hash); BCryptCloseAlgorithmProvider(algorithm, 0); return {}; }
  std::vector<uint8_t> buffer(1 << 20);
  for (;;) {
    DWORD got = 0;
    if (!ReadFile(file.value, buffer.data(), static_cast<DWORD>(buffer.size()), &got, nullptr)) break;
    if (!got) break;
    BCryptHashData(hash, buffer.data(), got, 0);
  }
  BCryptFinishHash(hash, digest.data(), static_cast<ULONG>(digest.size()), 0);
  BCryptDestroyHash(hash); BCryptCloseAlgorithmProvider(algorithm, 0);
  std::ostringstream stream;
  for (uint8_t value : digest) stream << std::hex << std::setw(2) << std::setfill('0') << unsigned(value);
  return stream.str();
}

std::wstring utf8_to_wide(const std::string& text) {
  if (text.empty()) return {};
  int count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), static_cast<int>(text.size()), nullptr, 0);
  if (count <= 0) throw std::runtime_error("invalid UTF-8");
  std::wstring result(count, L'\0');
  MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), static_cast<int>(text.size()), result.data(), count);
  return result;
}

std::string wide_to_utf8(const std::wstring& text) {
  if (text.empty()) return {};
  int count = WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0, nullptr, nullptr);
  std::string result(count, '\0');
  WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), result.data(), count, nullptr, nullptr);
  return result;
}

} // namespace sam3
