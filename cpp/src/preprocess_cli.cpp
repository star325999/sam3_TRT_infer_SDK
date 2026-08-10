#include "preprocess.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

int wmain(int argc, wchar_t** argv) {
  if (argc != 7) {
    std::cerr << "usage: sam3_preprocess_cli INPUT_RAW H W C STRIDE OUTPUT_F32\n"; return 2;
  }
  try {
    const int height = std::stoi(argv[2]), width = std::stoi(argv[3]), channels = std::stoi(argv[4]);
    const int64_t stride = std::stoll(argv[5]);
    std::ifstream input(std::filesystem::path(argv[1]), std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("cannot open input");
    const auto bytes = input.tellg(); input.seekg(0); std::vector<uint8_t> image(static_cast<size_t>(bytes));
    input.read(reinterpret_cast<char*>(image.data()), bytes);
    if (image.size() != static_cast<size_t>(stride) * height) throw std::runtime_error("raw image size mismatch");
    const auto output = sam3::preprocess_image(image.data(), height, width, channels, stride);
    std::ofstream stream(std::filesystem::path(argv[6]), std::ios::binary);
    stream.write(reinterpret_cast<const char*>(output.data()), static_cast<std::streamsize>(output.size() * sizeof(float)));
  } catch (const std::exception& exception) { std::cerr << exception.what() << '\n'; return 1; }
  return 0;
}
