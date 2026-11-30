// pick is pure: the facts of the three GPUs select default precision/residency, and overrides win where supported.
#include "check.h"
#include "gpu/profile.h"

#include <string>

using namespace h3;

namespace {

gpu::Facts facts(int cc, int sms, std::size_t l2_mib, std::size_t vram_gib) {
  return {.cc = cc, .sms = sms, .l2 = l2_mib << 20, .smem_per_sm = 100 << 10, .smem = 99 << 10, .vram = vram_gib << 30, .has_fp8 = cc >= 89};
}

}  // namespace

int main() {
  return check::run("gpu_pick", [] {
    const gpu::Facts rtx3090 = facts(86, 82, 6, 24), rtx4090 = facts(89, 128, 72, 24), rtx5090 = facts(120, 170, 96, 32);

    struct Row {
      const char* gpu;
      gpu::Facts facts;
      gpu::Support support;
      const char* precision;
    };
    for (const Row& row : {Row{"3090", rtx3090, gpu::Support::tested, "int4.base.mma_int8.mma_int8"},
                           Row{"4090", rtx4090, gpu::Support::tested, "int4.base.mma_fp8.mma_fp8"},
                           Row{"5090", rtx5090, gpu::Support::untested, "int4.base.mma_fp8.mma_fp8"}}) {
      const gpu::Profile profile = gpu::pick(row.facts, {});
      check::require(profile.support == row.support, std::string(row.gpu) + " support");
      check::require(gpu::name(profile.precision) == row.precision, std::string(row.gpu) + " precision, got " + gpu::name(profile.precision));
      check::require(profile.residency == gpu::Residency::keep, std::string(row.gpu) + " residency");
      check::require(profile.facts.sms == row.facts.sms, std::string(row.gpu) + " keeps its facts");
    }

    // Each override wins where supported.
    gpu::Overrides overrides;
    overrides.dense = attn::Path::mma_int8_f16;
    check::require(gpu::pick(rtx4090, overrides).precision.dense == attn::Path::mma_int8_f16, "dense=mma_int8_f16 wins on a 4090");
    overrides = {};
    overrides.dense = attn::Path::mma_fp8;
    check::require(gpu::pick(rtx5090, overrides).precision.dense == attn::Path::mma_fp8, "dense=mma_fp8 wins on a 5090");
    overrides = {};
    overrides.weights = linear::Format::bf16;
    overrides.sparse = attn::Path::mma_int8_f16;
    overrides.residency = gpu::Residency::park;
    const gpu::Profile forced = gpu::pick(rtx3090, overrides);
    check::require(forced.precision.weights == linear::Format::bf16 && forced.precision.sparse == attn::Path::mma_int8_f16 &&
               forced.residency == gpu::Residency::park && gpu::name(forced.precision) == "bf16.base.mma_int8.mma_int8_f16",
           "weights, sparse and residency overrides win on a 3090, got " + gpu::name(forced.precision));

    // An unsupported override throws and names the choice.
    overrides = {};
    overrides.dense = attn::Path::mma_fp8;
    const std::string message = check::error_of([&] { gpu::pick(rtx3090, overrides); });
    check::require(message.find("dense=mma_fp8") != std::string::npos, "dense=mma_fp8 on 3090 facts throws naming it, got: " + message);

    check::require(!gpu::supported(attn::Path::mma_fp8, rtx3090) && gpu::supported(attn::Path::mma_fp8, rtx4090) &&
               gpu::supported(attn::Path::mma_int8_f16, rtx3090) && gpu::supported(attn::Path::mma_int8, rtx3090),
           "supported(attn::Path) follows has_fp8");
  });
}
