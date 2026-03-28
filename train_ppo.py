import os
os.environ["TRANSFORMERS_NO_ACCELERATE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from tqdm import tqdm
from transformers import AutoTokenizer, BitsAndBytesConfig, AutoConfig
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead
from peft import LoraConfig
from datasets import load_dataset
from reward_modeling import RewardModel

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
# We must use the same base model
MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"
# Path to the SFT adapter we trained previously
SFT_ADAPTER_PATH = "./phi3_terminal_adapter" 
OUTPUT_DIR = "./phi3_terminal_ppo_final"

# PPO Config (Hyperparameters from user request)
# Based on inspection, we use valid args only.
config = PPOConfig(
    learning_rate=1.41e-5,
    batch_size=8,           # Aggressively reduced for OOM
    mini_batch_size=1,      # Process one by one to save memory
    gradient_accumulation_steps=8, # Accumulate to simulate larger batch
    seed=42,
    ppo_epochs=2,
    gradient_checkpointing=True,
)

# -----------------------------------------------------------------------------
# 1. Load Data
# -----------------------------------------------------------------------------
def build_dataset(config):
    # Load your existing dataset
    ds = load_dataset("json", data_files="generated_dataset_30k_clean.jsonl", split="train")
    
    # Rename 'input' to 'query' for trl
    ds = ds.rename_column("input", "query")
    
    # We only need queries (prompts) for PPO
    # Filter out very long queries to save memory
    ds = ds.filter(lambda x: len(x["query"]) < 200)
    
    # Select a small subset for testing/training to start (e.g., 1000 samples)
    # In full run, remove the selection
    ds = ds.select(range(min(len(ds), 1000))) 

    def tokenize(sample):
        sample["input_ids"] = tokenizer.encode(sample["query"])
        return sample

    ds = ds.map(tokenize, batched=False)
    ds.set_format(type="torch")
    return ds

# -----------------------------------------------------------------------------
# 2. Initialize Models & Tokenizer
# -----------------------------------------------------------------------------
# 4-bit Quantization Config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

# Load Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

# Load Config and Patch
model_config = AutoConfig.from_pretrained(MODEL_NAME, trust_remote_code=True)
model_config.rope_scaling = None # Fix for Phi-3 KeyError

# Load Model with Value Head (TRL wrapper)
# We load the base model in 4-bit
from transformers import AutoModelForCausalLM

# Load Base Model first to avoid trl's dispatch error with 4-bit
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    config=model_config,
    quantization_config=bnb_config,
    trust_remote_code=True,
)

# Enable Gradient Checkpointing for 4-bit training if needed
base_model.gradient_checkpointing_enable()
base_model.config.use_cache = False

from peft import prepare_model_for_kbit_training
base_model = prepare_model_for_kbit_training(base_model)

# Wrap with TRL Value Head
model = AutoModelForCausalLMWithValueHead(base_model)

# Apply LoRA Config
from peft import get_peft_model
model.pretrained_model = get_peft_model(model.pretrained_model, LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules="all-linear",
))

# Manually set attributes that TRL expects
model.is_peft_model = True


# Load the SFT adapter weights (if they exist)
if os.path.exists(SFT_ADAPTER_PATH):
    print(f"Loading SFT Adapter from {SFT_ADAPTER_PATH}")
    if hasattr(model, "pretrained_model"):
        model.pretrained_model.load_adapter(SFT_ADAPTER_PATH, adapter_name="default")
    else:
        model.load_adapter(SFT_ADAPTER_PATH, adapter_name="default")
else:
    print("Warning: SFT Adapter not found, starting fresh LoRA.")

# Initialize Helper for Rewards
reward_model = RewardModel()

# -----------------------------------------------------------------------------
# 3. Initialize Trainer
# -----------------------------------------------------------------------------
# Collate function
def collator(data):
    return dict((key, [d[key] for d in data]) for key in data[0])

dataset = build_dataset(config)

ppo_trainer = PPOTrainer(
    config,
    model,
    ref_model=None, # TRL can share weights if ref_model is None (saves memory)
    tokenizer=tokenizer,
    dataset=dataset,
    data_collator=collator,
)

# -----------------------------------------------------------------------------
# 4. Training Loop
# -----------------------------------------------------------------------------
print("Starting PPO Training...")

generation_kwargs = {
    "min_length": -1,
    "top_k": 0.0,
    "top_p": 1.0,
    "do_sample": True,
    "pad_token_id": tokenizer.eos_token_id,
    "max_new_tokens": 128, # Keep valid actions short
}

# Early Stopping State
best_reward = -float('inf')
patience = 5
patience_counter = 0

for step, batch in tqdm(enumerate(ppo_trainer.dataloader)):
    query_tensors = batch["input_ids"]
    
    # 1. Generate Responses
    response_tensors = ppo_trainer.generate(
        query_tensors, 
        return_prompt=False, 
        **generation_kwargs
    )
    
    batch["response"] = tokenizer.batch_decode(response_tensors)
    batch["query"] = tokenizer.batch_decode(query_tensors)

    # 2. Compute Rewards
    rewards = []
    for q, r in zip(batch["query"], batch["response"]):
        # Clean up response (sometimes contains prompt if not careful, but return_prompt=False helps)
        # Using our RLAIF logic
        score = reward_model.calculate_reward(q, r)
        rewards.append(torch.tensor(score))

    # 3. PPO Step
    # Ensure rewards are a list of tensors on the correct device
    device = next(model.parameters()).device
    reward_tensors = [r.to(device) for r in rewards]
    stats = ppo_trainer.step(query_tensors, response_tensors, reward_tensors)
    
    # 4. Logging
    ppo_trainer.log_stats(stats, batch, rewards)

    # Early Stopping Logic
    mean_reward = torch.stack(rewards).mean().item()
    print(f"Step {step}: Mean Reward = {mean_reward:.4f}")
    
    if mean_reward > best_reward:
        best_reward = mean_reward
        patience_counter = 0
        ppo_trainer.save_pretrained(OUTPUT_DIR + "_best")
    else:
        patience_counter += 1
        
    if patience_counter >= patience:
        print(f"Early stopping triggered! Reward hasn't improved for {patience} steps.")
        break
    
    # Save occasionally
    if step % 10 == 0 and step > 0:
        ppo_trainer.save_pretrained(OUTPUT_DIR)

# Final Save
ppo_trainer.save_pretrained(OUTPUT_DIR)
print(f"Training Complete! Saved to {OUTPUT_DIR}")
