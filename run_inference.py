from unsloth import FastLanguageModel
import torch

# ---------------- CONFIG ----------------
BASE_MODEL = "unsloth/gpt-oss-20b"
LORA_PATH  = "outputs/checkpoint-30"
MAX_SEQ_LENGTH = 4096
DTYPE = None   # auto-detect
# ----------------------------------------

# Load base model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = BASE_MODEL,
    dtype = DTYPE,
    max_seq_length = MAX_SEQ_LENGTH,
    load_in_4bit = True,
    full_finetuning = False,
)

# Load LoRA adapter
model = FastLanguageModel.get_peft_model(
    model,
    peft_model_path = LORA_PATH,
)

# Enable fast inference
FastLanguageModel.for_inference(model)

# --------- TEST PROMPT ----------
prompt = "what is the gold price of 24ct in india as of today?"

inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

outputs = model.generate(
    **inputs,
    max_new_tokens = 256,
    temperature = 0.7,
    do_sample = True,
)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
