 from unsloth import FastLanguageModel
import torch
import os

BASE_MODEL = "unsloth/gpt-oss-20b"
LORA_PATH  = "outputs/checkpoint-30"
EXPORT_DIR = "outputs/vllm_model"

os.makedirs(EXPORT_DIR, exist_ok=True)

# Load base
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = BASE_MODEL,
    max_seq_length = 4096,
    load_in_4bit = False,   # IMPORTANT: full precision for vLLM
    dtype = torch.float16,
)

# Load LoRA
model = FastLanguageModel.get_peft_model(
    model,
    peft_model_path = LORA_PATH,
)

# Merge LoRA → base weights
model = model.merge_and_unload()

# Save in HF format (THIS creates config.json)
model.save_pretrained(EXPORT_DIR)
tokenizer.save_pretrained(EXPORT_DIR)

print("✅ vLLM-compatible model saved to:", EXPORT_DIR)
