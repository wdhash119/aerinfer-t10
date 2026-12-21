// SPDX-License-Identifier: Apache-2.0
// src/model/vision_image_decode.hpp — 轻量 Base64 解码 + RGB 图像解码（JPEG / BMP / PPM / PNG）。
// JPEG 使用内置单头文件 stb_image.h (STBI_ONLY_JPEG)；PNG 使用系统自带 zlib 解压并完整支持 5 种 scanline filter。
#pragma once

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#if defined(__has_include)
#if __has_include(<zlib.h>)
#include <zlib.h>
#define PT10_VISION_HAS_ZLIB 1
#endif
#if __has_include("third_party/stb_image.h")
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#include "third_party/stb_image.h"
#define PT10_VISION_HAS_STB_JPEG 1
#endif
#endif

namespace pt10::vision {

inline bool base64_decode(std::string_view input, std::vector<std::uint8_t>& out) {
  static constexpr std::int8_t kLut[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
      52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
      15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
      41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  };
  out.clear();
  out.reserve((input.size() * 3u) / 4u + 4u);
  int val = 0;
  int valb = -8;
  for (unsigned char c : input) {
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
    if (c == '=') break;
    const int d = kLut[c];
    if (d < 0) return false;
    val = (val << 6) + d;
    valb += 6;
    if (valb >= 0) {
      out.push_back(static_cast<std::uint8_t>((val >> valb) & 0xFF));
      valb -= 8;
    }
  }
  return !out.empty();
}

namespace detail_img {

inline std::uint32_t read_le32(const std::uint8_t* p) {
  return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}
inline std::uint16_t read_le16(const std::uint8_t* p) {
  return static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8);
}
inline std::uint32_t read_be32(const std::uint8_t* p) {
  return (static_cast<std::uint32_t>(p[0]) << 24) | (static_cast<std::uint32_t>(p[1]) << 16) |
         (static_cast<std::uint32_t>(p[2]) << 8) | static_cast<std::uint32_t>(p[3]);
}

inline int paeth(int a, int b, int c) {
  const int p = a + b - c;
  const int pa = std::abs(p - a);
  const int pb = std::abs(p - b);
  const int pc = std::abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

inline bool decode_bmp(const std::uint8_t* data, std::size_t size,
                       std::vector<std::uint8_t>& rgb, int& w, int& h) {
  if (size < 54 || data[0] != 'B' || data[1] != 'M') return false;
  const std::uint32_t off = read_le32(data + 10);
  const int width = static_cast<int>(read_le32(data + 18));
  const int height_raw = static_cast<int>(read_le32(data + 22));
  const bool top_down = height_raw < 0;
  const int height = top_down ? -height_raw : height_raw;
  const std::uint16_t bpp = read_le16(data + 28);
  const std::uint32_t comp = read_le32(data + 30);
  if (width <= 0 || height <= 0 || width > 8192 || height > 8192) return false;
  if ((bpp != 24 && bpp != 32) || comp != 0) return false;
  const std::size_t bytes_pp = bpp / 8;
  const std::size_t row_stride = ((static_cast<std::size_t>(width) * bytes_pp + 3u) / 4u) * 4u;
  if (off + row_stride * static_cast<std::size_t>(height) > size) return false;
  rgb.resize(static_cast<std::size_t>(width) * height * 3u);
  for (int y = 0; y < height; ++y) {
    const int sy = top_down ? y : (height - 1 - y);
    const std::uint8_t* sr = data + off + static_cast<std::size_t>(sy) * row_stride;
    std::uint8_t* dr = rgb.data() + static_cast<std::size_t>(y) * width * 3u;
    for (int x = 0; x < width; ++x) {
      dr[x * 3 + 0] = sr[x * bytes_pp + 2];
      dr[x * 3 + 1] = sr[x * bytes_pp + 1];
      dr[x * 3 + 2] = sr[x * bytes_pp + 0];
    }
  }
  w = width;
  h = height;
  return true;
}

inline bool decode_ppm(const std::uint8_t* data, std::size_t size,
                       std::vector<std::uint8_t>& rgb, int& w, int& h) {
  if (size < 7 || data[0] != 'P' || data[1] != '6') return false;
  std::size_t i = 2;
  auto next_tok = [&](int& val) -> bool {
    while (i < size) {
      if (data[i] == '#') {
        while (i < size && data[i] != '\n') ++i;
      } else if (std::isspace(data[i])) {
        ++i;
      } else {
        break;
      }
    }
    if (i >= size || !std::isdigit(data[i])) return false;
    val = 0;
    while (i < size && std::isdigit(data[i])) {
      val = val * 10 + (data[i++] - '0');
    }
    return true;
  };
  int width = 0, height = 0, maxv = 0;
  if (!next_tok(width) || !next_tok(height) || !next_tok(maxv)) return false;
  if (i >= size || !std::isspace(data[i])) return false;
  ++i;
  if (width <= 0 || height <= 0 || maxv != 255 || width > 8192 || height > 8192) return false;
  const std::size_t need = static_cast<std::size_t>(width) * height * 3u;
  if (i + need > size) return false;
  rgb.assign(data + i, data + i + need);
  w = width;
  h = height;
  return true;
}

#ifdef PT10_VISION_HAS_ZLIB
inline bool decode_png(const std::uint8_t* data, std::size_t size,
                       std::vector<std::uint8_t>& rgb, int& w, int& h) {
  static constexpr std::uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  if (size < 24 || std::memcmp(data, kSig, 8) != 0) return false;
  std::size_t pos = 8;
  int width = 0, height = 0;
  std::uint8_t bit_depth = 0, color_type = 0, interlace = 0;
  std::vector<std::uint8_t> idat;
  bool got_ihdr = false;

  while (pos + 12 <= size) {
    const std::uint32_t len = read_be32(data + pos);
    if (pos + 12 + len > size) return false;
    const char* type = reinterpret_cast<const char*>(data + pos + 4);
    const std::uint8_t* body = data + pos + 8;
    if (std::memcmp(type, "IHDR", 4) == 0 && len >= 13) {
      width = static_cast<int>(read_be32(body));
      height = static_cast<int>(read_be32(body + 4));
      bit_depth = body[8];
      color_type = body[9];
      interlace = body[12];
      got_ihdr = true;
    } else if (std::memcmp(type, "IDAT", 4) == 0) {
      idat.insert(idat.end(), body, body + len);
    } else if (std::memcmp(type, "IEND", 4) == 0) {
      break;
    }
    pos += 12 + len;
  }
  if (!got_ihdr || idat.empty() || width <= 0 || height <= 0 || width > 8192 || height > 8192) {
    return false;
  }
  if (bit_depth != 8 || interlace != 0) return false;
  int ch = 0;
  if (color_type == 0) ch = 1;       // Gray
  else if (color_type == 2) ch = 3;  // RGB
  else if (color_type == 4) ch = 2;  // GrayA
  else if (color_type == 6) ch = 4;  // RGBA
  else return false;

  const std::size_t row_bytes = static_cast<std::size_t>(width) * ch;
  const std::size_t raw_size = static_cast<std::size_t>(height) * (1u + row_bytes);
  std::vector<std::uint8_t> raw(raw_size);
  uLongf dest_len = static_cast<uLongf>(raw_size);
  if (uncompress(raw.data(), &dest_len, idat.data(), static_cast<uLong>(idat.size())) != Z_OK) {
    return false;
  }
  if (dest_len < raw_size) return false;

  std::vector<std::uint8_t> recon(static_cast<std::size_t>(height) * row_bytes);
  for (int y = 0; y < height; ++y) {
    const std::uint8_t filter = raw[static_cast<std::size_t>(y) * (1u + row_bytes)];
    const std::uint8_t* src = raw.data() + static_cast<std::size_t>(y) * (1u + row_bytes) + 1u;
    std::uint8_t* dst = recon.data() + static_cast<std::size_t>(y) * row_bytes;
    const std::uint8_t* prev = (y > 0) ? (recon.data() + static_cast<std::size_t>(y - 1) * row_bytes) : nullptr;
    for (std::size_t x = 0; x < row_bytes; ++x) {
      const int a = (x >= static_cast<std::size_t>(ch)) ? dst[x - ch] : 0;
      const int b = prev ? prev[x] : 0;
      const int c = (prev && x >= static_cast<std::size_t>(ch)) ? prev[x - ch] : 0;
      std::uint8_t v = src[x];
      switch (filter) {
        case 0: break;
        case 1: v = static_cast<std::uint8_t>(v + a); break;
        case 2: v = static_cast<std::uint8_t>(v + b); break;
        case 3: v = static_cast<std::uint8_t>(v + ((a + b) >> 1)); break;
        case 4: v = static_cast<std::uint8_t>(v + paeth(a, b, c)); break;
        default: return false;
      }
      dst[x] = v;
    }
  }

  rgb.resize(static_cast<std::size_t>(width) * height * 3u);
  for (int y = 0; y < height; ++y) {
    const std::uint8_t* sr = recon.data() + static_cast<std::size_t>(y) * row_bytes;
    std::uint8_t* dr = rgb.data() + static_cast<std::size_t>(y) * width * 3u;
    for (int x = 0; x < width; ++x) {
      if (ch == 1) {
        dr[x * 3 + 0] = dr[x * 3 + 1] = dr[x * 3 + 2] = sr[x];
      } else if (ch == 2) {
        dr[x * 3 + 0] = dr[x * 3 + 1] = dr[x * 3 + 2] = sr[x * 2];
      } else {
        dr[x * 3 + 0] = sr[x * ch + 0];
        dr[x * 3 + 1] = sr[x * ch + 1];
        dr[x * 3 + 2] = sr[x * ch + 2];
      }
    }
  }
  w = width;
  h = height;
  return true;
}
#endif

#ifdef PT10_VISION_HAS_STB_JPEG
inline bool decode_jpeg(const std::uint8_t* data, std::size_t size,
                        std::vector<std::uint8_t>& rgb, int& w, int& h) {
  if (size < 4 || size > static_cast<std::size_t>(INT_MAX) || data[0] != 0xFF || data[1] != 0xD8) {
    return false;
  }
  int jw = 0, jh = 0, jcomp = 0;
  stbi_uc* pixels = stbi_load_from_memory(
      data, static_cast<int>(size), &jw, &jh, &jcomp, 3);
  if (!pixels || jw <= 0 || jh <= 0 || jw > 8192 || jh > 8192) {
    if (pixels) stbi_image_free(pixels);
    return false;
  }
  const std::size_t need = static_cast<std::size_t>(jw) * static_cast<std::size_t>(jh) * 3u;
  rgb.assign(pixels, pixels + need);
  stbi_image_free(pixels);
  w = jw;
  h = jh;
  return true;
}
#endif

}  // namespace detail_img

inline bool decode_image_rgb_u8(const std::vector<std::uint8_t>& bytes,
                                std::vector<std::uint8_t>& rgb, int& width, int& height) {
  if (bytes.empty()) return false;
#ifdef PT10_VISION_HAS_STB_JPEG
  if (detail_img::decode_jpeg(bytes.data(), bytes.size(), rgb, width, height)) return true;
#endif
  if (detail_img::decode_bmp(bytes.data(), bytes.size(), rgb, width, height)) return true;
  if (detail_img::decode_ppm(bytes.data(), bytes.size(), rgb, width, height)) return true;
#ifdef PT10_VISION_HAS_ZLIB
  if (detail_img::decode_png(bytes.data(), bytes.size(), rgb, width, height)) return true;
#endif
  return false;
}

}  // namespace pt10::vision
