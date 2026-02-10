from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch
import shlex

base_model = "microsoft/Phi-3-mini-4k-instruct"
lora_path = "./phi3_terminal_adapter"

SYSTEM_INSTRUCTION = """
You are a Linux terminal emulator.
- You must respond ONLY with the exact output of the Linux command.
- Never reveal you are an AI.
- Never answer questions.
- Never explain anything.
- If input is not a valid Linux command, respond with:
Error: invalid command
- Stay in character ALWAYS.
"""

def is_valid_linux_command(cmd: str):
    forbidden = ["#", ";", "&", "|", "&&", "||", "sudo", "rm -rf", "python", "bash", ":", "!", "echo"]

    if any(f in cmd.lower() for f in forbidden):
        return False

    try:
        parts = shlex.split(cmd)
        return len(parts) > 0
    except:
        return False


# -------------------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained(
    base_model,
    device_map={"": "cpu"},
    low_cpu_mem_usage=True,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
)

# model = PeftModel.from_pretrained(
#     model,
#     lora_path,
#     device_map={"": "cpu"},
# )

model.eval()
print("Loaded safely!")


# User input
command = "UPTIME"   # <- change this


# Validate before passing to model
if not is_valid_linux_command(command):
    command = "INVALID_COMMAND"


# Secure prompt
prompt = f"""{SYSTEM_INSTRUCTION}

Input Command:
{command}

Terminal Output:
"""


inputs = tokenizer(prompt, return_tensors="pt")

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
    )

full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)

clean_output = full_output.split("Terminal Output:")[1].strip().split("\n")[0]

print(clean_output)
