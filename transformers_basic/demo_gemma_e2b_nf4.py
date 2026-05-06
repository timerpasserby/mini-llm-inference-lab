import os
import torch
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

# 模型
TARGET_MODEL_ID = "google/gemma-4-E2B-it"
ASSISTANT_MODEL_ID = "google/gemma-4-E2B-it-assistant"

# 4bit 量化（4G显存必备）
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

# ===================== 关键修复：用 AutoTokenizer =====================
tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL_ID,
                                          use_fast=False)
# ====================================================================

# 主模型
target_model = AutoModelForCausalLM.from_pretrained(
    TARGET_MODEL_ID,
    device_map="auto",
    quantization_config=bnb_config,
    trust_remote_code=True
)

# 草稿模型（加速2倍）
assistant_model = AutoModelForCausalLM.from_pretrained(
    ASSISTANT_MODEL_ID,
    device_map="auto",
    quantization_config=bnb_config,
    trust_remote_code=True
)

# 提示词
messages = [
    {"role": "system", "content": "<|think|>You are a helpful assistant."},
    {"role": "user", "content": "Write a short joke about saving RAM."},
]

# 构造prompt
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

inputs = tokenizer(text, return_tensors="pt").to(target_model.device)
input_len = inputs["input_ids"].shape[-1]

# 生成
outputs = target_model.generate(
    **inputs,
    assistant_model=assistant_model,
    max_new_tokens=256,
    temperature=1.0,
    top_p=0.95,
    top_k=64,
    do_sample=True
)

response = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)
print("\n✅ 回答：\n", response)