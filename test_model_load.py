import os
os.environ["TRANSFORMERS_NO_ACCELERATE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, BitsAndBytesConfig

MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"

# BitsAndBytes (4-bit QLoRA)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
)

# Config
config = AutoConfig.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
)
config.attn_implementation = "eager"
config.rope_scaling = None

print("Loading model...")
try:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        config=config,
        quantization_config=bnb_config,
        trust_remote_code=True,
        # Intentionally NO device_map to match train_terminal_llm.py
    )
    print("Success! Model loaded.")
    print("Device:", next(model.parameters()).device)
except Exception as e:
    print("Reference loading failed!")
    print(e)

print("-" * 20)
print("Trying with device_map={'': 'cuda'}...")
try:
    model2 = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        config=config,
        quantization_config=bnb_config,
        trust_remote_code=True,
        device_map={"": "cuda"}
    )
    print("Success with device_map!")
except Exception as e:
    print("device_map loading failed!")
    print(e)
