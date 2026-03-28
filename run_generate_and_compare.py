#!/usr/bin/env python3
import os
import json
import time
from pathlib import Path
import random

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig
from peft import PeftModel
import subprocess, shlex

# Configuration
BASE_MODEL = "microsoft/Phi-3-mini-4k-instruct"
SFT_ADAPTER = "projecton_terminal/phi3_terminal_adapter"
PPO_MODEL = "projecton_terminal/phi3_terminal_ppo_v2_best"
DATASET = "dataset/generated_dataset_30k_clean.jsonl"
OUTDIR = "projecton_terminal/comparison_results wdnight"
N = 300
SEED = 42

os.makedirs(OUTDIR, exist_ok=True)

# Use same loading strategy as compare_sft_vs_ppov2.py to avoid meta-tensor issues

def load_model_with_adapter(adapter_path):
    print(f"[+] Loading tokenizer: {BASE_MODEL}")
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    tok.pad_token = tok.eos_token

    cfg = AutoConfig.from_pretrained(BASE_MODEL, trust_remote_code=True)
    # set options consistent with the comparison script
    cfg.rope_scaling = None
    cfg.attn_implementation = "eager"

    bnb = BitsAndBytesConfig(load_in_4bit=True,
                             bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_quant_type="nf4")

    print(f"[+] Loading base model (4-bit) on CUDA if available")
    device_map = {"": "cuda"} if torch.cuda.is_available() else {"": "cpu"}

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        config=cfg,
        quantization_config=bnb,
        trust_remote_code=True,
        device_map=device_map
    )

    if os.path.exists(adapter_path):
        print(f"[+] Applying adapter from {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)
    else:
        print(f"[!] Adapter not found at {adapter_path}, using base model")

    model.eval()
    return tok, model


# restrict to these command starts (lowercased); include a few common variants
COMMAND_FILTERS = [
    'ls', 'ls -la', 'pwd', 'whoami',
    'cat /etc/passwd', 'cat /etc/shadow',
    'ps aux', 'ps',
    'netstat', 'netstat -an',
    'df', 'df -h',
    'free', 'free -h',
    'top'
]


def load_examples(path, n, seed=SEED, filters=None):
    items = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            inp = d.get('input')
            out = d.get('output')
            if inp is None:
                continue
            cmd = inp.lower().strip()
            accept = True
            if filters:
                accept = False
                for f in filters:
                    if cmd.startswith(f):
                        accept = True
                        break
            if accept:
                items.append({'input': inp, 'output': out})
            if len(items) >= n:
                break
    # if not enough items found and filters were provided, fall back to unfiltered loading
    if filters and len(items) < n:
        print(f"[!] Only found {len(items)} filtered examples; falling back to unfiltered sampling to reach {n} entries.")
        items = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                inp = d.get('input')
                out = d.get('output')
                if inp is None:
                    continue
                items.append({'input': inp, 'output': out})
                if len(items) >= n:
                    break
    print(f"[+] Loaded {len(items)} examples from {path}")
    return items


def generate_responses(tok, model, examples, max_new_tokens=128):
    device = next(model.parameters()).device
    out = []
    for i, ex in enumerate(examples):
        prompt = f"\nYou are a highly realistic Linux terminal emulator.\nInput Command:\n{ex['input']}\nTerminal Output:\n"
        inputs = tok(prompt, return_tensors='pt').to(device)
        with torch.no_grad():
            # choose deterministic for safety, but can be revised
            ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=tok.eos_token_id)
        text = tok.decode(ids[0], skip_special_tokens=True)
        if 'Terminal Output:' in text:
            text = text.split('Terminal Output:')[-1].strip()
        out.append({'input': ex['input'], 'output': text})
        if (i+1) % 10 == 0:
            print(f"  Generated {i+1}/{len(examples)}")
    return out


def write_jsonl(items, path):
    with open(path, 'w', encoding='utf-8') as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    # load only commands matching COMMAND_FILTERS
    examples = load_examples(DATASET, N, filters=COMMAND_FILTERS)

    # SFT adapter
    print('\n=== Generating SFT outputs ===')
    tok_sft, model_sft = load_model_with_adapter(SFT_ADAPTER)
    sft_out = generate_responses(tok_sft, model_sft, examples, max_new_tokens=128)
    sft_path = os.path.join(OUTDIR, 'sft_outputs.jsonl')
    write_jsonl(sft_out, sft_path)
    print(f"Wrote SFT outputs to {sft_path}")

    # PPO model
    print('\n=== Generating PPO outputs ===')
    tok_ppo, model_ppo = load_model_with_adapter(PPO_MODEL)
    ppo_out = generate_responses(tok_ppo, model_ppo, examples, max_new_tokens=128)
    ppo_path = os.path.join(OUTDIR, 'ppo_outputs.jsonl')
    write_jsonl(ppo_out, ppo_path)
    print(f"Wrote PPO outputs to {ppo_path}")

    # Run comparison using superppo_comp.py
    print('\n=== Running comparison script ===')
    # build argument list to avoid issues with spaces in paths
    venv_py = os.path.join('projecton_terminal', 'venv', 'bin', 'python')
    script = os.path.join('projecton_terminal', 'superppo_comp.py')
    cmd = [venv_py, script, '--sft', sft_path, '--ppo', ppo_path, '--ref', DATASET, '--outdir', OUTDIR]
    print('Executing:', ' '.join(shlex.quote(c) for c in cmd))
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print('Comparison script failed with', e)
    print('All done')
