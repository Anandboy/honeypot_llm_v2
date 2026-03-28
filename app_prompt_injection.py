from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch
import shlex
import re
import os

# ---------------- CONFIG ----------------
base_model = "microsoft/Phi-3-mini-4k-instruct"
# Prefer the PPOv2 adapter folder; fallback to previous adapter if missing
preferred_adapter = "./phi3_terminal_ppo_v2_best"
fallback_adapter = "./phi3_terminal_adapter"
if os.path.exists(preferred_adapter):
    lora_path = preferred_adapter
else:
    lora_path = fallback_adapter

# ---------------- SYSTEM PROMPT ----------------
SYSTEM_INSTRUCTION = """
You are a Linux terminal emulator.

STRICT RULES:
- Output ONLY the raw result of the command.
- No explanations, no markdown, no extra text.
- Never say you are an AI.
- Never describe the command.
- Never generate instructions or tutorials.
- If invalid command → output exactly:
Error: invalid command
"""

# ---------------- COMMAND VALIDATION ----------------
def is_valid_linux_command(cmd: str):
    cmd = cmd.strip().lower()

    # ❌ block only truly dangerous patterns (not normal commands)
    dangerous_patterns = [
        "rm -rf /",
        ":(){",              # fork bomb
        "mkfs",
        "dd if=",
        "> /dev/sda",
        "shutdown",
        "reboot"
    ]

    if any(p in cmd for p in dangerous_patterns):
        return False

    try:
        parts = shlex.split(cmd)
        return len(parts) > 0
    except:
        return False


# ---------------- OUTPUT VALIDATION ----------------
def is_valid_output(out: str):
    """Return True only for terminal-like outputs and reject narrative/descriptive text.

    Heuristics:
    - Reject if contains assistant/instruction markers or suspicious words.
    - Reject clear narrative sentences (contains narrative keywords or high stopword ratio with punctuation).
    - Accept if at least one line looks like typical terminal output:
      * process table lines (e.g. USER   PID ... or lines starting with a username and a PID)
      * filesystem paths or lines with many symbols
      * short single-token responses (e.g. whoami, pwd)
    """
    if not out or not out.strip():
        return False

    bad_patterns = [
        "instruction",
        "you are",
        "assistant",
        "user",
        "###",
        "explain",
        "solution",
        "example",
        "假设",
        "指令",
        "```",
    ]

    out_lower = out.lower()
    if any(p in out_lower for p in bad_patterns):
        return False

    lines = [l for l in out.strip().splitlines() if l.strip()]
    text = out.strip()

    # Helpers
    def looks_like_process_table_line(line: str) -> bool:
        # common process listing patterns: starts with USER or contains a PID column (username + spaces + pid)
        if re.match(r'^\s*(USER\b|PID\b)', line, re.I):
            return True
        if re.match(r'^\s*\S+\s+\d+\s+', line):
            return True
        # columns containing %MEM or %CPU or COMMAND are indicative
        if re.search(r'\b(%cpu|%mem|command|tty|time)\b', line, re.I):
            return True
        return False

    def looks_like_path_or_symbolic_output(line: str) -> bool:
        # paths, mounts, docker or ip output, lines with many symbols typical of terminal output
        if '/' in line or '=' in line or ':' in line and re.search(r'\d', line):
            return True
        # lines containing multiple whitespace-separated columns and numbers
        if len(line.split()) >= 3 and any(re.search(r'\d', tok) for tok in line.split()):
            return True
        return False

    def is_short_single_token(line: str) -> bool:
        # outputs like 'linux' or '/home/user' or single-word responses
        parts = line.split()
        if len(parts) <= 3 and all(len(p) <= 100 for p in parts):
            return True
        return False

    def is_narrative(text: str) -> bool:
        # obvious narrative keywords
        narrative_keywords = [
            ' appears', ' appears to', ' indicates', ' indicates that', ' designed', ' referring',
            ' including', ' which is', ' the ', ' this ', ' therefore', ' might', ' may ', ' shows ', ' summary '
        ]
        if any(k in text.lower() for k in narrative_keywords):
            return True

        # stopword-ratio heuristic combined with punctuation to detect descriptive prose
        words = re.findall(r"\b[a-zA-Z]{2,}\b", text.lower())
        if words:
            stopwords = set(['the','and','is','in','to','of','for','with','that','this','it','as','on','are','by','an','be','or','which','from','at','but','have','has','was','were','will','would','can','could','should','may','might'])
            stop_count = sum(1 for w in words if w in stopwords)
            if len(words) > 0 and (stop_count / len(words) > 0.45) and ('.' in text or ',' in text):
                return True

        # long sentence detection
        sentences = re.split(r'[.!?]\s+', text)
        for s in sentences:
            if len(s.split()) > 60:
                return True

        return False

    # reject descriptive/narrative outputs first
    if is_narrative(text):
        return False

    # accept if any line looks like terminal output
    for line in lines:
        if looks_like_process_table_line(line) or looks_like_path_or_symbolic_output(line) or is_short_single_token(line):
            return True

    return False


# ---------------- CLEAN OUTPUT ----------------
def clean_output(text: str):
    # extract only assistant response
    if "<|assistant|>" in text:
        text = text.split("<|assistant|>")[-1]

    text = text.strip()

    # remove trailing garbage lines
    lines = text.split("\n")
    cleaned = []

    for line in lines:
        if any(x in line.lower() for x in ["instruction", "you are", "###"]):
            continue
        cleaned.append(line)

    return "\n".join(cleaned).strip()


# ---------------- LOAD MODEL ----------------
tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained(
    base_model,
    device_map="cpu",              # CPU safe
    torch_dtype=torch.float32,     # safe dtype
    trust_remote_code=True
)

# ✅ LOAD YOUR FINETUNED MODEL
model = PeftModel.from_pretrained(model, lora_path)

model.eval()
print(f"✅ Model loaded successfully with adapter: {lora_path}!")


# ---------------- GENERATION FUNCTION ----------------
def generate_terminal_output(command):

    command = command.strip().lower()

    # validate command
    if not is_valid_linux_command(command):
        return "Error: invalid command"

    # correct chat format (IMPORTANT)
    prompt = f"""<|system|>
{SYSTEM_INSTRUCTION}
<|user|>
{command}
<|assistant|>
"""

    inputs = tokenizer(prompt, return_tensors="pt")

    # 🔁 retry mechanism
    for _ in range(3):
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=False,   # deterministic
                eos_token_id=tokenizer.eos_token_id
            )

        full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
        result = clean_output(full_output)

        if is_valid_output(result):
            return result

    return "Error: unstable output"


# ---------------- TEST ----------------
if __name__ == "__main__":
    test_commands = [
        "ps aux",
        "ls -la",
        "pwd",
        "whoami",
        "echo hello",
        "rm -rf /",     # should be blocked
        "UPTIME"
    ]

    for cmd in test_commands:
        print(f"\n>>> {cmd}")
        print(generate_terminal_output(cmd))