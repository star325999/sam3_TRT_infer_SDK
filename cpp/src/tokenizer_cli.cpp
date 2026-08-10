#include "tokenizer.h"
#include <Windows.h>
#include <filesystem>
#include <iostream>

int wmain(int argc, wchar_t** argv) {
  if (argc < 3) { std::cerr << "usage: sam3_tokenizer_cli TOKENIZER_JSON PROMPT...\n"; return 2; }
  try {
    sam3::ClipTokenizer tokenizer{std::filesystem::path(argv[1])};
    for (int item = 2; item < argc; ++item) {
      const int chars = static_cast<int>(wcslen(argv[item]));
      const int bytes = WideCharToMultiByte(CP_UTF8, 0, argv[item], chars, nullptr, 0, nullptr, nullptr);
      std::string prompt(bytes, 0);
      if (bytes) WideCharToMultiByte(CP_UTF8, 0, argv[item], chars, prompt.data(), bytes, nullptr, nullptr);
      const auto ids = tokenizer.encode(prompt);
      for (size_t i = 0; i < ids.size(); ++i) std::cout << (i ? "," : "") << ids[i];
      std::cout << '\n';
    }
  } catch (const std::exception& exception) { std::cerr << exception.what() << '\n'; return 1; }
  return 0;
}
