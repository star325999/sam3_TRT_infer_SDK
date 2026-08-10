#pragma once

#include <array>
#include <filesystem>
#include <memory>
#include <string>

namespace tokenizers { class Tokenizer; }

namespace sam3 {

class ClipTokenizer {
 public:
  explicit ClipTokenizer(const std::filesystem::path& tokenizer_json, int context_length = 32);
  ~ClipTokenizer();
  ClipTokenizer(const ClipTokenizer&) = delete;
  ClipTokenizer& operator=(const ClipTokenizer&) = delete;
  std::array<int64_t, 32> encode(const std::string& prompt_utf8);

 private:
  std::unique_ptr<tokenizers::Tokenizer> tokenizer_;
  int context_length_ = 32;
  int64_t sot_ = 49406;
  int64_t eot_ = 49407;
};

} // namespace sam3
