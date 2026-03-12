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
# Configuration — Second PPO Iteration
# -----------------------------------------------------------------------------
MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"

# Start from the FIRST PPO best model (not the SFT adapter)
PPO_V1_ADAPTER_PATH = "./phi3_terminal_ppo_best"

# Output directory for the second iteration
OUTPUT_DIR = "./phi3_terminal_ppo_v2"

DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "..", "dataset", "generated_dataset_30k_clean.jsonl")

# PPO Config — lower learning rate for fine-tuning an already-trained model
config = PPOConfig(
    learning_rate=5e-6,            # Lower LR (was 1.41e-5) for second iteration
    batch_size=8,
    mini_batch_size=1,
    gradient_accumulation_steps=8,
    seed=42,
    ppo_epochs=3,                  # More PPO epochs per batch (was 2)
    gradient_checkpointing=True,
)

# -----------------------------------------------------------------------------
# 1. Load Data — use more samples for second iteration
# -----------------------------------------------------------------------------
def build_dataset(config, tokenizer):
    ds = load_dataset("json", data_files=DATASET_PATH, split="train")
    ds = ds.rename_column("input", "query")
    ds = ds.filter(lambda x: len(x["query"]) < 200)

    # Use 2000 samples for second iteration (was 1000)
    ds = ds.select(range(min(len(ds), 2000)))

    def tokenize(sample):
        sample["input_ids"] = tokenizer.encode(sample["query"])
        return sample

    ds = ds.map(tokenize, batched=False)
    ds.set_format(type="torch")
    return ds

# -----------------------------------------------------------------------------
# 2. Initialize Models & Tokenizer
# -----------------------------------------------------------------------------
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

model_config = AutoConfig.from_pretrained(MODEL_NAME, trust_remote_code=True)
model_config.rope_scaling = None

from transformers import AutoModelForCausalLM

print(f"[+] Loading base model: {MODEL_NAME}")
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    config=model_config,
    quantization_config=bnb_config,
    trust_remote_code=True,
)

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

model.is_peft_model = True

# Load the PPO v1 BEST adapter weights (key difference from train_ppo.py!)
if os.path.exists(PPO_V1_ADAPTER_PATH):
    print(f"[+] Loading PPO v1 Best Adapter from {PPO_V1_ADAPTER_PATH}")
    if hasattr(model, "pretrained_model"):
        model.pretrained_model.load_adapter(PPO_V1_ADAPTER_PATH, adapter_name="default")
    else:
        model.load_adapter(PPO_V1_ADAPTER_PATH, adapter_name="default")
    print("[✓] PPO v1 adapter loaded — starting second RL iteration from here")
else:
    print(f"[!] WARNING: PPO v1 adapter not found at {PPO_V1_ADAPTER_PATH}")
    print("    Falling back to fresh LoRA — this is NOT a second iteration!")

reward_model = RewardModel()

# -----------------------------------------------------------------------------
# 3. Initialize Trainer
# -----------------------------------------------------------------------------
def collator(data):
    return dict((key, [d[key] for d in data]) for key in data[0])

dataset = build_dataset(config, tokenizer)

ppo_trainer = PPOTrainer(
    config,
    model,
    ref_model=None,
    tokenizer=tokenizer,
    dataset=dataset,
    data_collator=collator,
)

# -----------------------------------------------------------------------------
# 4. Training Loop
# -----------------------------------------------------------------------------
print("\n" + "="*60)
print(" PPO v2 Training — Second RL Iteration")
print(f" Starting from: {PPO_V1_ADAPTER_PATH}")
print(f" Learning rate:  {config.learning_rate}")
print(f" Samples:        {len(dataset)}")
print(f" PPO epochs:     {config.ppo_epochs}")
print("="*60 + "\n")

generation_kwargs = {
    "min_length": -1,
    "top_k": 0.0,
    "top_p": 1.0,
    "do_sample": True,
    "pad_token_id": tokenizer.eos_token_id,
    "max_new_tokens": 128,
}

# Early Stopping
best_reward = -float('inf')
patience = 8         # Higher patience (was 5)
patience_counter = 0
all_rewards = []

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
        score = reward_model.calculate_reward(q, r)
        rewards.append(torch.tensor(score))

    # 3. PPO Step
    device = next(model.parameters()).device
    reward_tensors = [r.to(device) for r in rewards]
    stats = ppo_trainer.step(query_tensors, response_tensors, reward_tensors)

    # 4. Logging
    ppo_trainer.log_stats(stats, batch, rewards)

    mean_reward = torch.stack(rewards).mean().item()
    all_rewards.append(mean_reward)
    print(f"Step {step}: Mean Reward = {mean_reward:.4f}")

    if mean_reward > best_reward:
        best_reward = mean_reward
        patience_counter = 0
        ppo_trainer.save_pretrained(OUTPUT_DIR + "_best")
        print(f"  ★ New best reward: {best_reward:.4f} — saved to {OUTPUT_DIR}_best")
    else:
        patience_counter += 1

    if patience_counter >= patience:
        print(f"\nEarly stopping! Reward hasn't improved for {patience} steps.")
        print(f"Best reward achieved: {best_reward:.4f}")
        break

    if step % 10 == 0 and step > 0:
        ppo_trainer.save_pretrained(OUTPUT_DIR)

# Final Save
ppo_trainer.save_pretrained(OUTPUT_DIR)

# Save training log
import json
log = {
    "model": MODEL_NAME,
    "starting_adapter": PPO_V1_ADAPTER_PATH,
    "learning_rate": config.learning_rate,
    "ppo_epochs": config.ppo_epochs,
    "num_samples": len(dataset),
    "best_reward": best_reward,
    "total_steps": len(all_rewards),
    "reward_history": all_rewards,
}
with open(os.path.join(OUTPUT_DIR + "_best", "training_log.json"), "w") as f:
    json.dump(log, f, indent=2)

print(f"\n{'='*60}")
print(f" Training Complete!")
print(f" Best reward:  {best_reward:.4f}")
print(f" Total steps:  {len(all_rewards)}")
print(f" Saved to:     {OUTPUT_DIR}_best")
print(f"{'='*60}")
