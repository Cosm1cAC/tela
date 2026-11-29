// Safetensors on the real checkpoint: the header, the bytes against Python's sha256, the errors, and a write/read round trip.
#include "check.h"
#include "core/safetensors.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

using namespace h3;

namespace {


std::string sha256(const std::byte* data, std::size_t size) {
  static constexpr std::array<std::uint32_t, 64> k = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
      0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
      0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
      0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
      0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
      0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
      0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
  std::array<std::uint32_t, 8> h = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  auto rotr = [](std::uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
  auto block = [&](const unsigned char* p) {
    std::array<std::uint32_t, 64> w;
    for (int i = 0; i < 16; ++i)
      w[i] = std::uint32_t(p[4 * i]) << 24 | std::uint32_t(p[4 * i + 1]) << 16 | std::uint32_t(p[4 * i + 2]) << 8 | p[4 * i + 3];
    for (int i = 16; i < 64; ++i) {
      const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    auto v = h;
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t t1 = v[7] + (rotr(v[4], 6) ^ rotr(v[4], 11) ^ rotr(v[4], 25)) + ((v[4] & v[5]) ^ (~v[4] & v[6])) + k[i] + w[i];
      const std::uint32_t t2 = (rotr(v[0], 2) ^ rotr(v[0], 13) ^ rotr(v[0], 22)) + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
      v = {t1 + t2, v[0], v[1], v[2], v[3] + t1, v[4], v[5], v[6]};
    }
    for (int i = 0; i < 8; ++i) h[i] += v[i];
  };
  const auto* bytes = reinterpret_cast<const unsigned char*>(data);
  std::size_t whole = size / 64 * 64;
  for (std::size_t i = 0; i < whole; i += 64) block(bytes + i);
  std::array<unsigned char, 128> tail{};
  std::memcpy(tail.data(), bytes + whole, size - whole);
  tail[size - whole] = 0x80;
  const std::size_t tail_bytes = size - whole < 56 ? 64 : 128;
  for (int i = 0; i < 8; ++i) tail[tail_bytes - 1 - i] = static_cast<unsigned char>((std::uint64_t(size) * 8) >> (8 * i));
  for (std::size_t i = 0; i < tail_bytes; i += 64) block(tail.data() + i);
  char hex[65];
  for (int i = 0; i < 8; ++i) std::snprintf(hex + 8 * i, 9, "%08x", h[i]);
  return hex;
}

}  // namespace

int main() {
  return check::run("core_safetensors", [] {
    const std::filesystem::path checkpoint = check::checkpoint();
    Safetensors file(checkpoint);

    check::require(file.names().size() == 932, "932 tensors, got " + std::to_string(file.names().size()));
    const std::string block0 = "model.diffusion_model.blocks.0.";
    const auto& qkv = file.at(block0 + "attn.qkv_proj.weight");
    check::require(qkv.dtype == Dtype::i8 && qkv.shape == std::vector<std::int64_t>{21504, 5376} && qkv.bytes == 21504ull * 5376, "qkv weight is I8 [21504, 5376]");
    const auto& bias = file.at(block0 + "adaln_proj.linear.bias");
    check::require(bias.dtype == Dtype::f16 && bias.shape == std::vector<std::int64_t>{96768}, "AdaLN bias is F16 [96768]");

    // Hashes from Python's hashlib over the same byte ranges of the file.
    struct Hash {
      std::string name, sha;
    };
    for (const Hash& h : {Hash{block0 + "attn.qkv_proj.weight", "b5d2e88aac35dcf46fd0cd60d3bfe03717888cca040900d8335bd8a70d748720"},
                          Hash{block0 + "adaln_proj.linear.bias", "01ac183afd4036d683219f876df8cb15fdb0cb41de50eca73f08d2be38e0d9e9"},
                          Hash{"model.diffusion_model.blocks.49.norm2.weight", "830b5f31ca8ba962cf05844318f1eef4278a6b03258500fa6bcc13f34e62f6df"}}) {
      const auto& t = file.at(h.name);
      check::require(sha256(t.data, t.bytes) == h.sha, "sha256 of " + h.name);
    }

    const std::string missing = check::error_of([&] { file.at("no.such.tensor"); });
    check::require(missing.find(checkpoint.string()) != std::string::npos && missing.find("no.such.tensor") != std::string::npos,
           "a missing name names the file and the tensor, got: " + missing);
    check::require(!check::error_of([] { Safetensors("/no/such/file.safetensors"); }).empty(), "a missing file throws");

    // Round trip: an odd-sized I8 tensor first, so the wider tensors after it only stay aligned if the writer orders them.
    const std::filesystem::path written = check::scratch("roundtrip.safetensors");
    std::byte odd[3] = {std::byte{1}, std::byte{2}, std::byte{3}};
    std::vector<std::pair<std::string, TensorView>> tensors = {
        {"odd", {Dtype::i8, {3}, odd, 3}},
        {"bias", bias},
        {"norm", file.at("model.diffusion_model.blocks.49.norm2.weight")},
        {"scale", file.at(block0 + "attn.qkv_proj.weight_scale")},
        {"quant", file.at(block0 + "attn.qkv_proj.comfy_quant")}};
    write_safetensors(written, tensors);
    {
      Safetensors back(written);
      check::require(back.names().size() == tensors.size(), "round trip keeps every tensor");
      for (const auto& [name, view] : tensors) {
        const auto& got = back.at(name);
        check::require(got.dtype == view.dtype && got.shape == view.shape && got.bytes == view.bytes &&
                   std::memcmp(got.data, view.data, view.bytes) == 0,
               "round trip bytes of " + name);
        const std::size_t size = view.dtype == Dtype::f32 || view.dtype == Dtype::i32 ? 4 : view.dtype == Dtype::f64 ? 8 : view.dtype == Dtype::i8 || view.dtype == Dtype::u8 ? 1 : 2;
        check::require(reinterpret_cast<std::uintptr_t>(got.data) % size == 0, "aligned data of " + name);
      }
    }
    std::filesystem::resize_file(written, std::filesystem::file_size(written) - 1);
    check::require(!check::error_of([&] { Safetensors truncated(written); }).empty(), "a truncated file throws");
    std::filesystem::remove(written);

    // Corrupt header with 64-bit shape product overflow (2^32 * 2^32 == 0 mod 2^64) must be rejected.
    const std::filesystem::path overflow = check::scratch("overflow.safetensors");
    {
      const std::string hdr = R"({"bad":{"dtype":"I8","shape":[4294967296,4294967296],"data_offsets":[0,0]}})";
      const std::uint64_t n = hdr.size();
      std::FILE* fp = std::fopen(overflow.string().c_str(), "wb");
      check::require(fp != nullptr, "open overflow scratch");
      check::require(std::fwrite(&n, 8, 1, fp) == 1 && std::fwrite(hdr.data(), 1, n, fp) == n, "write overflow");
      std::fclose(fp);
      check::require(!check::error_of([&] { Safetensors bad(overflow); }).empty(), "shape overflow throws");
      std::filesystem::remove(overflow);
    }
  });
}
