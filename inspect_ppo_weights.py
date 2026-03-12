
import torch
from transformers import AutoTokenizer, BitsAndBytesConfig, AutoConfig, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import AutoModelForCausalLMWithValueHead

# Configuration
MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"

# 1. Load Base Model (simulating the training setup)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

model_config = AutoConfig.from_pretrained(MODEL_NAME, trust_remote_code=True)
model_config.rope_scaling = None 

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    config=model_config,
    quantization_config=bnb_config,
    trust_remote_code=True,
)
base_model = prepare_model_for_kbit_training(base_model)

# 2. Add LoRA
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules="all-linear",
)
# We need to apply PEFT to the base model before wrapping with ValueHead usually, 
# or wrap then apply. train_ppo.py does: base -> prepare -> ValueHead -> get_peft_model(model.pretrained_model)
# Let's mimic train_ppo.py exactly.

# train_ppo.py lines 97-109:
# model = AutoModelForCausalLMWithValueHead(base_model)
# model.pretrained_model = get_peft_model(model.pretrained_model, ...)

model = AutoModelForCausalLMWithValueHead(base_model)
model.pretrained_model = get_peft_model(model.pretrained_model, peft_config)

# 3. Print Trainable Parameters
print("Trainable Parameters:")
for name, param in model.named_parameters():
    if param.requires_grad:
        print(f"- {name} ({param.shape})")
