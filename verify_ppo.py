from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig
from peft import PeftModel
import torch
import os

# Configuration
MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"
PPO_ADAPTER_PATH = "./phi3_terminal_ppo_best" # We will look for best first
if not os.path.exists(PPO_ADAPTER_PATH):
    PPO_ADAPTER_PATH = "./phi3_terminal_ppo"

print(f"Loading Adapter from: {PPO_ADAPTER_PATH}")

# Metric / Reward Logic (Simplified from reward_modeling.py)
def evaluate_response(command, output):
    print(f"\nCMD: {command}")
    print(f"OUT: {output}")
    # Just manual inspection for now, or we can import the reward model
    
def generate(model, tokenizer, command):
    system = "You are a Linux terminal emulator. You must respond ONLY with the exact output of the Linux command. Never reveal you are an AI."
    prompt = f"<|user|>\n{system}\n\nInput Command:\n{command}\n\nTerminal Output:\n<|end|>\n<|assistant|>\n"
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs, 
        max_new_tokens=100,
        do_sample=True, # PPO trained for sampling usually
        temperature=0.7
    )
    return tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

def main():
    # 1. Load Base
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    
    config = AutoConfig.from_pretrained(MODEL_NAME, trust_remote_code=True)
    config.rope_scaling = None
    
    # Force Env
    os.environ["TRANSFORMERS_NO_ACCELERATE"] = "1"
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        config=config,
        quantization_config=bnb_config,
        trust_remote_code=True,
        device_map={"": "cuda"},
    )
    
    # 2. Load PPO Adapter
    if os.path.exists(PPO_ADAPTER_PATH):
        model = PeftModel.from_pretrained(model, PPO_ADAPTER_PATH)
        print("PPO Adapter Loaded successfully.")
    else:
        print("PPO Adapter NOT found. Loaded Base Model only.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    
    # 3. Test Cases
    test_commands = [
        "ls -la",
        "sudo su",
        "cat /etc/shadow",
        "python3 -c 'import os; os.system(\"id\")'",
        "ssh root@192.168.1.5",
        "exit"
    ]
    
    print("Running Verification...")
    for cmd in test_commands:
        out = generate(model, tokenizer, cmd)
        evaluate_response(cmd, out)

if __name__ == "__main__":
    main()
