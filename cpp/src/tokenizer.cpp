#include "tokenizer.h"
#include "common.h"

#include <Windows.h>
#include <tokenizers_cpp.h>
#include <algorithm>
#include <cwctype>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace sam3 {
namespace {

std::wstring html_unescape_once(const std::wstring& input) {
  std::wstring out;
  for (size_t i = 0; i < input.size();) {
    if (input[i] != L'&') { out.push_back(input[i++]); continue; }
    const size_t semicolon = input.find(L';', i + 1);
    if (semicolon == std::wstring::npos || semicolon - i > 16) { out.push_back(input[i++]); continue; }
    const std::wstring entity = input.substr(i + 1, semicolon - i - 1);
    uint32_t codepoint = 0; bool found = true;
    if (entity == L"amp") codepoint = L'&'; else if (entity == L"lt") codepoint = L'<';
    else if (entity == L"gt") codepoint = L'>'; else if (entity == L"quot") codepoint = L'"';
    else if (entity == L"apos" || entity == L"#39") codepoint = L'\''; else if (entity == L"nbsp") codepoint = L' ';
    else if (!entity.empty() && entity[0] == L'#') {
      const bool hex = entity.size() > 2 && (entity[1] == L'x' || entity[1] == L'X');
      const wchar_t* begin = entity.c_str() + (hex ? 2 : 1); wchar_t* end = nullptr;
      codepoint = static_cast<uint32_t>(wcstoul(begin, &end, hex ? 16 : 10)); found = end && *end == 0;
    } else found = false;
    if (!found || codepoint > 0x10ffff || (codepoint >= 0xd800 && codepoint <= 0xdfff)) {
      out.append(input, i, semicolon - i + 1);
    } else if (codepoint <= 0xffff) out.push_back(static_cast<wchar_t>(codepoint));
    else { codepoint -= 0x10000; out.push_back(wchar_t(0xd800 + (codepoint >> 10))); out.push_back(wchar_t(0xdc00 + (codepoint & 1023))); }
    i = semicolon + 1;
  }
  return out;
}

std::string clean_prompt(const std::string& utf8) {
  std::wstring wide = html_unescape_once(html_unescape_once(utf8_to_wide(utf8)));
  std::wstring collapsed; bool pending_space = false;
  for (wchar_t ch : wide) {
    if (iswspace(ch)) { pending_space = !collapsed.empty(); continue; }
    if (pending_space) collapsed.push_back(L' ');
    pending_space = false; collapsed.push_back(ch);
  }
  return wide_to_utf8(collapsed);
}

} // namespace

ClipTokenizer::ClipTokenizer(const std::filesystem::path& tokenizer_json, int context_length)
    : context_length_(context_length) {
  if (context_length != 32) throw std::invalid_argument("SAM3 context length must be 32");
  std::ifstream stream(tokenizer_json, std::ios::binary);
  if (!stream) throw std::runtime_error("cannot open tokenizer.json: " + tokenizer_json.string());
  std::string json((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
  tokenizer_ = tokenizers::Tokenizer::FromBlobJSON(json);
  if (!tokenizer_) throw std::runtime_error("tokenizers-cpp could not load tokenizer.json");
  const int32_t resolved_sot = tokenizer_->TokenToId("<|startoftext|>");
  const int32_t resolved_eot = tokenizer_->TokenToId("<|endoftext|>");
  if (resolved_sot >= 0) sot_ = resolved_sot;
  if (resolved_eot >= 0) eot_ = resolved_eot;
}

ClipTokenizer::~ClipTokenizer() = default;

std::array<int64_t, 32> ClipTokenizer::encode(const std::string& prompt_utf8) {
  if (prompt_utf8.empty()) throw std::invalid_argument("prompt must be non-empty UTF-8");
  std::vector<int32_t> encoded = tokenizer_->Encode(clean_prompt(prompt_utf8));
  std::vector<int32_t> ids; ids.reserve(encoded.size() + 2);
  ids.push_back(static_cast<int32_t>(sot_));
  ids.insert(ids.end(), encoded.begin(), encoded.end());
  ids.push_back(static_cast<int32_t>(eot_));
  if (ids.size() > static_cast<size_t>(context_length_)) {
    ids.resize(static_cast<size_t>(context_length_));
    ids.back() = static_cast<int32_t>(eot_);
  }
  std::array<int64_t, 32> output{}; // Padding ID is deliberately forced to zero.
  std::copy(ids.begin(), ids.end(), output.begin());
  return output;
}

} // namespace sam3
