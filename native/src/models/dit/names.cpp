// The checkpoint's names for the model's linears: what LoRA keys are checked against and what the load walks.
#include "core/config.h"
#include "models/dit/model.h"

#include <string>

namespace h3::model {

namespace {

// [Agent] The token refiner's linears have the blocks' shapes: heads * head_dim wide attention, FC1 writing both SwiGLU halves.
void add_block_linears(std::vector<lora::Linear>& out, const std::string& prefix) {
  constexpr int attention = heads * head_dim;
  out.push_back({prefix + "attn.qkv_proj", 3 * attention, hidden});
  out.push_back({prefix + "attn.out_proj", hidden, attention});
  out.push_back({prefix + "mlp.fc1", 2 * ffn, hidden});
  out.push_back({prefix + "mlp.fc2", hidden, ffn});
}

}  // namespace

std::vector<lora::Linear> linears() {
  std::vector<lora::Linear> out;
  for (int block = 0; block < block_count; ++block) add_block_linears(out, "diffusion_model.blocks." + std::to_string(block) + ".");
  for (int block = 0; block < refiner_block_count; ++block)
    add_block_linears(out, "diffusion_model.token_refiner.blocks." + std::to_string(block) + ".");
  out.push_back({"diffusion_model.condition_proj", hidden, text_dim});
  return out;
}

}  // namespace h3::model
