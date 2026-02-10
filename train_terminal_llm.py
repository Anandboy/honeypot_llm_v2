# =====================================================
# DISABLE ACCELERATE DISPATCH (CRITICAL)
# =====================================================
import os
os.environ["TRANSFORMERS_NO_ACCELERATE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import shutil

from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoConfig,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer

# =====================================================
# CHECK GPU
# =====================================================
assert torch.cuda.is_available(), "CUDA not available"
print("GPU:", torch.cuda.get_device_name(0))

# =====================================================
# CONFIG
# =====================================================
MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"
DATASET_FILE = "generated_dataset_30k_clean.jsonl"
OUTPUT_DIR = "phi3_terminal_adapter"

MAX_SEQ_LEN = 1024
BATCH_SIZE = 1
GRAD_ACC = 8
EPOCHS = 1
LR = 2e-4

# =====================================================
# DATASET
# =====================================================
dataset = load_dataset("json", data_files=DATASET_FILE, split="train")
print("Dataset size:", len(dataset))

# =====================================================
# PROMPT FORMAT (MUST RETURN LIST)
# =====================================================
def format_prompt(sample):
    return [
        "<|user|>\n"
        f"{sample['input']}\n"
        "<|end|>\n"
        "<|assistant|>\n"
        f"{sample['output']}\n"
        "<|end|>"
    ]

# =====================================================
# TOKENIZER
# =====================================================
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"          # 🔧 FIX WARNING
tokenizer.model_max_length = MAX_SEQ_LEN

# =====================================================
# BITSANDBYTES (4-BIT QLoRA)
# =====================================================
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
)

# =====================================================
# MODEL CONFIG FIXES (PHI-3)
# =====================================================
config = AutoConfig.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
)
config.attn_implementation = "eager"
config.rope_scaling = None

# =====================================================
# LOAD MODEL (NO device_map, NO .to)
# =====================================================
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    config=config,
    quantization_config=bnb_config,
    trust_remote_code=True,
)

# =====================================================
# REQUIRED FOR QLORA TRAINING
# =====================================================
model.gradient_checkpointing_enable()
model.config.use_cache = False
model = prepare_model_for_kbit_training(model)

print("Model loaded on:", next(model.parameters()).device)

# =====================================================
# LORA
# =====================================================
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules="all-linear",
)

# =====================================================
# TRAINING ARGS
# =====================================================
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACC,
    num_train_epochs=EPOCHS,
    learning_rate=LR,
    fp16=True,
    logging_steps=50,
    save_strategy="no",
    report_to="none",
)

# =====================================================
# TRAINER
# =====================================================
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=peft_config,
    formatting_func=format_prompt,
    tokenizer=tokenizer,
    args=training_args,
    max_seq_length=MAX_SEQ_LEN,   # 🔧 FIX WARNING
)

# =====================================================
# TRAIN
# =====================================================
trainer.train()

# =====================================================
# SAVE
# =====================================================
trainer.model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
shutil.make_archive(OUTPUT_DIR, "zip", OUTPUT_DIR)

print(f"[✓] Training complete. Saved {OUTPUT_DIR}.zip")
