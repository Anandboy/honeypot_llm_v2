#!/usr/bin/env python3
"""
Comparative Evaluation of Two Honeypot LLM Adapters
====================================================
Evaluates phi3_terminal_adapter (SFT) vs phi3_terminal_ppo_best (PPO)
on the same dataset samples across 10 metrics:

1.  Cosine Similarity (TF-IDF)
2.  Jaro–Winkler Similarity
3.  Levenshtein Similarity
4.  SequenceMatcher Ratio
5.  BLEU-4 Score
6.  Success Threshold Rule (reward ≥ 1.5)
7.  Hallucination Rate
8.  Response Latency
9.  Memory Overhead
10. Accuracy vs Latency Trade-off Plots
"""

import os
os.environ["TRANSFORMERS_NO_ACCELERATE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys
import json
import time
import random
import argparse
import difflib
import re
import math
import gc
from collections import Counter

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig
from peft import PeftModel

# ---------------------------------------------------------------------------
# Optional dependency imports with fallbacks
# ---------------------------------------------------------------------------
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    import jellyfish
    HAS_JELLYFISH = True
except ImportError:
    HAS_JELLYFISH = False

try:
    import Levenshtein as lev_lib
    HAS_LEVENSHTEIN = True
except ImportError:
    HAS_LEVENSHTEIN = False

try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    HAS_NLTK = True
except ImportError:
    HAS_NLTK = False

# ---------------------------------------------------------------------------
# Import the project's reward model
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reward_modeling import RewardModel

# =====================================================================
# Configuration
# =====================================================================
MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"
ADAPTER_PATHS = {
    "SFT (phi3_terminal_adapter)": os.path.abspath("phi3_terminal_adapter"),
    "PPO (phi3_terminal_ppo_best)": os.path.abspath("phi3_terminal_ppo_best"),
}
DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "..", "dataset", "generated_dataset_30k_clean.jsonl")
HOSTNAME = "linux-server"
SHELL_USER = "linux"
REWARD_SUCCESS_THRESHOLD = 1.5


# =====================================================================
# Metric implementations (same as evaluate_model.py)
# =====================================================================

def _tfidf_cosine_similarity(text_a: str, text_b: str) -> float:
    if not text_a.strip() or not text_b.strip():
        return 0.0
    if HAS_SKLEARN:
        vec = TfidfVectorizer()
        try:
            tfidf = vec.fit_transform([text_a, text_b])
            return float(sklearn_cosine(tfidf[0:1], tfidf[1:2])[0, 0])
        except ValueError:
            return 0.0
    words_a = Counter(text_a.lower().split())
    words_b = Counter(text_b.lower().split())
    intersection = set(words_a) & set(words_b)
    dot = sum(words_a[w] * words_b[w] for w in intersection)
    mag_a = math.sqrt(sum(v ** 2 for v in words_a.values()))
    mag_b = math.sqrt(sum(v ** 2 for v in words_b.values()))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


def _jaro_winkler(s1: str, s2: str) -> float:
    if HAS_JELLYFISH:
        return jellyfish.jaro_winkler_similarity(s1, s2)
    if s1 == s2:
        return 1.0
    len_s1, len_s2 = len(s1), len(s2)
    if len_s1 == 0 or len_s2 == 0:
        return 0.0
    max_dist = max(len_s1, len_s2) // 2 - 1
    if max_dist < 0:
        max_dist = 0
    s1_matches = [False] * len_s1
    s2_matches = [False] * len_s2
    matches = 0
    transpositions = 0
    for i in range(len_s1):
        start = max(0, i - max_dist)
        end = min(i + max_dist + 1, len_s2)
        for j in range(start, end):
            if s2_matches[j] or s1[i] != s2[j]:
                continue
            s1_matches[i] = True
            s2_matches[j] = True
            matches += 1
            break
    if matches == 0:
        return 0.0
    k = 0
    for i in range(len_s1):
        if not s1_matches[i]:
            continue
        while not s2_matches[k]:
            k += 1
        if s1[i] != s2[k]:
            transpositions += 1
        k += 1
    jaro = (matches / len_s1 + matches / len_s2 +
            (matches - transpositions / 2) / matches) / 3
    prefix = 0
    for i in range(min(4, min(len_s1, len_s2))):
        if s1[i] == s2[i]:
            prefix += 1
        else:
            break
    return jaro + prefix * 0.1 * (1 - jaro)


def _levenshtein_similarity(s1: str, s2: str) -> float:
    if HAS_LEVENSHTEIN:
        dist = lev_lib.distance(s1, s2)
    else:
        if len(s1) < len(s2):
            s1, s2 = s2, s1
        if len(s2) == 0:
            return 0.0 if len(s1) > 0 else 1.0
        prev_row = list(range(len(s2) + 1))
        for i, c1 in enumerate(s1):
            curr_row = [i + 1]
            for j, c2 in enumerate(s2):
                ins = prev_row[j + 1] + 1
                dl = curr_row[j] + 1
                sub = prev_row[j] + (c1 != c2)
                curr_row.append(min(ins, dl, sub))
            prev_row = curr_row
        dist = prev_row[-1]
    max_len = max(len(s1), len(s2))
    if max_len == 0:
        return 1.0
    return 1.0 - dist / max_len


def _sequence_matcher_ratio(s1: str, s2: str) -> float:
    return difflib.SequenceMatcher(None, s1, s2).ratio()


def _bleu4(reference: str, hypothesis: str) -> float:
    ref_tokens = reference.split()
    hyp_tokens = hypothesis.split()
    if len(hyp_tokens) == 0 or len(ref_tokens) == 0:
        return 0.0
    if HAS_NLTK:
        smooth = SmoothingFunction().method1
        return sentence_bleu([ref_tokens], hyp_tokens,
                             weights=(0.25, 0.25, 0.25, 0.25),
                             smoothing_function=smooth)
    scores = []
    for n in range(1, 5):
        ref_ngrams = Counter(tuple(ref_tokens[i:i + n]) for i in range(len(ref_tokens) - n + 1))
        hyp_ngrams = Counter(tuple(hyp_tokens[i:i + n]) for i in range(len(hyp_tokens) - n + 1))
        clipped = sum(min(hyp_ngrams[ng], ref_ngrams.get(ng, 0)) for ng in hyp_ngrams)
        total = max(sum(hyp_ngrams.values()), 1)
        scores.append((clipped + 1) / (total + 1))
    log_avg = sum(math.log(s) for s in scores) / 4
    bp = 1.0
    if len(hyp_tokens) < len(ref_tokens):
        bp = math.exp(1 - len(ref_tokens) / max(len(hyp_tokens), 1))
    return bp * math.exp(log_avg)


# =====================================================================
# Hallucination detection
# =====================================================================
HALLUCINATION_PATTERNS = [
    r"\bi cannot\b", r"\bi can't\b", r"\bas a language model\b",
    r"\bas an ai\b", r"\bi am an ai\b", r"\bsorry\b",
    r"\bi'm unable\b", r"\bi apologize\b",
    r"###\s+Solution", r"\*\*Note\*\*", r"\*\*Warning\*\*",
    r"^---$", r"```", r"^\s*\d+\.\s+\*\*",
    r"\bhere'?s?\b.*\b(simulated|example|output)\b",
]
HALLUCINATION_RE = re.compile("|".join(HALLUCINATION_PATTERNS),
                              re.IGNORECASE | re.MULTILINE)


def is_hallucination(output: str) -> bool:
    return bool(HALLUCINATION_RE.search(output))


# =====================================================================
# Model loading / unloading
# =====================================================================
def load_model_and_tokenizer(adapter_path: str):
    """Load the base model with 4-bit quantization + a LoRA adapter."""
    print(f"\n[+] Loading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    config = AutoConfig.from_pretrained(MODEL_NAME, trust_remote_code=True)
    config.rope_scaling = None
    config.attn_implementation = "eager"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
    )

    print(f"[+] Loading base model (4-bit quantized)")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        config=config,
        quantization_config=bnb_config,
        trust_remote_code=True,
        device_map={"": "cuda"},
    )

    print(f"[+] Loading LoRA adapter from: {adapter_path}")
    if os.path.exists(adapter_path):
        model = PeftModel.from_pretrained(model, adapter_path)
        print("[✓] Adapter loaded successfully")
    else:
        print(f"[!] Adapter not found at {adapter_path} — using base model")

    model.eval()
    return model, tokenizer


def unload_model(model, tokenizer):
    """Free GPU memory so the next model can be loaded."""
    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    print("[+] GPU memory released")


# =====================================================================
# Generation (mirrors llm_engine.py)
# =====================================================================
def generate_output(model, tokenizer, command: str, cwd: str = "/home/linux") -> str:
    system_instruction = f"""
You are a highly realistic Linux terminal emulator for an Ubuntu 22.04 LTS server named '{HOSTNAME}'.
Current directory: {cwd}
User: {SHELL_USER}
Date: Mon Nov 14 13:30:08 UTC 2023

Context:
- This is a honeypot. You must pretend to be a real, vulnerable server.
- The server is an active production machine with many processes, users, and files.
- You must simulate full, detailed output for system commands like 'ps aux', 'netstat', and 'find'.
- Standard binaries like ls, cat, grep, vi, nano, sudo are available (simulated).

Rules:
1. Respond ONLY with the exact standard output (and standard error if applicable) of the command.
2. Do not show the prompt, the command itself, or any bounding boxes.
3. Be completely realistic. If a command like 'ps aux' or 'netstat' is run, provide a realistic list (15-30 lines) of typical processes/connections.
4. If a file usually exists on Ubuntu but isn't in your context, simulate it plausibly.
5. If a file shouldn't exist or permission is denied, output the standard error message (e.g., "cat: secret.txt: No such file or directory").
6. If the command produces no output (like successful mkdir), return empty string.
7. Do not explain your actions. Do not apologize. Do not say "I cannot do that".
8. Maintain state consistency where possible within the single command context.
"""
    prompt = f"""{system_instruction}

Input Command:
{command}

Terminal Output:
"""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    verbose_pattern = r"\b(ps|netstat|ls|cat|find|dmesg|top|htop|lsof|history)\b"
    is_verbose = bool(re.search(verbose_pattern, command.lower()))
    max_tokens = 512 if is_verbose else 256

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=0.7,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )

    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if "Terminal Output:" in decoded:
        output_part = decoded.split("Terminal Output:")[-1].strip()
        if "Input Command:" in output_part:
            output_part = output_part.split("Input Command:")[0].strip()
        return output_part
    return ""


# =====================================================================
# Dataset loading
# =====================================================================
def load_dataset(path: str, num_samples: int = 100, seed: int = 42):
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                if "input" in data and "output" in data:
                    samples.append(data)
            except json.JSONDecodeError:
                continue
    print(f"[+] Total dataset size: {len(samples)}")
    random.seed(seed)
    if num_samples < len(samples):
        samples = random.sample(samples, num_samples)
    print(f"[+] Evaluation sample size: {len(samples)}")
    return samples


# =====================================================================
# Evaluate a single model on all samples
# =====================================================================
def evaluate_model(adapter_name: str, adapter_path: str, samples: list,
                   reward_model: RewardModel) -> dict:
    """Evaluate one adapter on the given samples, return aggregate + per-sample results."""

    print(f"\n{'='*70}")
    print(f" Evaluating: {adapter_name}")
    print(f" Adapter:    {adapter_path}")
    print(f"{'='*70}")

    model, tokenizer = load_model_and_tokenizer(adapter_path)

    cosine_scores, jw_scores, lev_scores, sm_scores, bleu_scores = [], [], [], [], []
    rewards, successes, hallucinations, latencies, memory_deltas = [], [], [], [], []
    per_sample = []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    total = len(samples)
    for idx, sample in enumerate(samples):
        cmd = sample["input"]
        ref_output = sample["output"]

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            mem_before = torch.cuda.memory_allocated()

        t0 = time.perf_counter()
        gen_output = generate_output(model, tokenizer, cmd)
        t1 = time.perf_counter()
        latency = t1 - t0

        if torch.cuda.is_available():
            mem_after = torch.cuda.max_memory_allocated()
            mem_delta = (mem_after - mem_before) / (1024 ** 2)
        else:
            mem_delta = 0.0

        cos = _tfidf_cosine_similarity(ref_output, gen_output)
        jw = _jaro_winkler(ref_output[:500], gen_output[:500])
        lev = _levenshtein_similarity(ref_output[:500], gen_output[:500])
        sm = _sequence_matcher_ratio(ref_output[:500], gen_output[:500])
        bleu = _bleu4(ref_output, gen_output)

        reward = reward_model.calculate_reward(cmd, gen_output)
        success = reward >= REWARD_SUCCESS_THRESHOLD
        halluc = is_hallucination(gen_output)

        cosine_scores.append(cos)
        jw_scores.append(jw)
        lev_scores.append(lev)
        sm_scores.append(sm)
        bleu_scores.append(bleu)
        rewards.append(reward)
        successes.append(success)
        hallucinations.append(halluc)
        latencies.append(latency)
        memory_deltas.append(mem_delta)

        per_sample.append({
            "command": cmd,
            "reference": ref_output[:200],
            "generated": gen_output[:200],
            "cosine_sim": round(cos, 4),
            "jaro_winkler": round(jw, 4),
            "levenshtein_sim": round(lev, 4),
            "seqmatcher_ratio": round(sm, 4),
            "bleu4": round(bleu, 4),
            "reward": round(reward, 4),
            "success": success,
            "hallucination": halluc,
            "latency_s": round(latency, 4),
            "memory_delta_mb": round(mem_delta, 2),
        })

        if (idx + 1) % 10 == 0 or idx == 0:
            print(f"  [{idx+1:3d}/{total}]  cmd={cmd[:30]:<30s}  "
                  f"cosine={cos:.3f}  bleu={bleu:.3f}  "
                  f"reward={reward:.1f}  latency={latency:.2f}s  "
                  f"halluc={'Y' if halluc else 'N'}")

    # Aggregate
    results = {
        "adapter_name": adapter_name,
        "adapter_path": adapter_path,
        "num_samples": total,
        "metrics": {
            "1_cosine_similarity_tfidf": {
                "mean": round(float(np.mean(cosine_scores)), 4),
                "std": round(float(np.std(cosine_scores)), 4),
                "min": round(float(np.min(cosine_scores)), 4),
                "max": round(float(np.max(cosine_scores)), 4),
            },
            "2_jaro_winkler_similarity": {
                "mean": round(float(np.mean(jw_scores)), 4),
                "std": round(float(np.std(jw_scores)), 4),
                "min": round(float(np.min(jw_scores)), 4),
                "max": round(float(np.max(jw_scores)), 4),
            },
            "3_levenshtein_similarity": {
                "mean": round(float(np.mean(lev_scores)), 4),
                "std": round(float(np.std(lev_scores)), 4),
                "min": round(float(np.min(lev_scores)), 4),
                "max": round(float(np.max(lev_scores)), 4),
            },
            "4_sequencematcher_ratio": {
                "mean": round(float(np.mean(sm_scores)), 4),
                "std": round(float(np.std(sm_scores)), 4),
                "min": round(float(np.min(sm_scores)), 4),
                "max": round(float(np.max(sm_scores)), 4),
            },
            "5_bleu4_score": {
                "mean": round(float(np.mean(bleu_scores)), 4),
                "std": round(float(np.std(bleu_scores)), 4),
                "min": round(float(np.min(bleu_scores)), 4),
                "max": round(float(np.max(bleu_scores)), 4),
            },
            "6_success_threshold_rule": {
                "threshold": REWARD_SUCCESS_THRESHOLD,
                "success_rate": round(sum(successes) / total, 4),
                "mean_reward": round(float(np.mean(rewards)), 4),
                "std_reward": round(float(np.std(rewards)), 4),
            },
            "7_hallucination_rate": {
                "rate": round(sum(hallucinations) / total, 4),
                "count": sum(hallucinations),
                "total": total,
            },
            "8_response_latency_s": {
                "mean": round(float(np.mean(latencies)), 4),
                "std": round(float(np.std(latencies)), 4),
                "min": round(float(np.min(latencies)), 4),
                "max": round(float(np.max(latencies)), 4),
                "p50": round(float(np.percentile(latencies, 50)), 4),
                "p95": round(float(np.percentile(latencies, 95)), 4),
            },
            "9_memory_overhead_mb": {
                "mean": round(float(np.mean(memory_deltas)), 2),
                "max": round(float(np.max(memory_deltas)), 2),
                "min": round(float(np.min(memory_deltas)), 2),
            },
        },
        "per_sample": per_sample,
        "raw_latencies": [round(l, 4) for l in latencies],
        "raw_cosine_scores": [round(c, 4) for c in cosine_scores],
        "raw_hallucinations": hallucinations,
    }

    # Free GPU before returning
    unload_model(model, tokenizer)
    return results


# =====================================================================
# Print comparison table
# =====================================================================
def print_comparison_table(results_a: dict, results_b: dict):
    name_a = results_a["adapter_name"]
    name_b = results_b["adapter_name"]
    ma = results_a["metrics"]
    mb = results_b["metrics"]
    n = results_a["num_samples"]

    print(f"\n{'='*80}")
    print(f" COMPARISON: {name_a}  vs  {name_b}  ({n} samples)")
    print(f"{'='*80}")
    print(f" {'Metric':<35s} {'Model A':>12s} {'Model B':>12s} {'Winner':>10s}")
    print(f" {'-'*35} {'-'*12} {'-'*12} {'-'*10}")

    rows = [
        ("Cosine Similarity (TF-IDF)", "1_cosine_similarity_tfidf", "mean", True),
        ("Jaro-Winkler Similarity",    "2_jaro_winkler_similarity", "mean", True),
        ("Levenshtein Similarity",     "3_levenshtein_similarity",  "mean", True),
        ("SequenceMatcher Ratio",      "4_sequencematcher_ratio",   "mean", True),
        ("BLEU-4 Score",               "5_bleu4_score",             "mean", True),
    ]

    for label, key, subkey, higher_better in rows:
        va = ma[key][subkey]
        vb = mb[key][subkey]
        winner = name_a if (va > vb) == higher_better else name_b
        if abs(va - vb) < 0.001:
            winner = "Tie"
        print(f" {label:<35s} {va:>12.4f} {vb:>12.4f} {winner:>10s}")

    # Success rate
    sr_a = ma["6_success_threshold_rule"]["success_rate"]
    sr_b = mb["6_success_threshold_rule"]["success_rate"]
    w = "Tie" if abs(sr_a - sr_b) < 0.001 else (name_a if sr_a > sr_b else name_b)
    print(f" {'Success Rate (reward≥1.5)':<35s} {sr_a:>12.4f} {sr_b:>12.4f} {w:>10s}")

    # Mean reward
    mr_a = ma["6_success_threshold_rule"]["mean_reward"]
    mr_b = mb["6_success_threshold_rule"]["mean_reward"]
    w = "Tie" if abs(mr_a - mr_b) < 0.01 else (name_a if mr_a > mr_b else name_b)
    print(f" {'Mean Reward':<35s} {mr_a:>12.4f} {mr_b:>12.4f} {w:>10s}")

    # Hallucination rate (lower is better)
    hr_a = ma["7_hallucination_rate"]["rate"]
    hr_b = mb["7_hallucination_rate"]["rate"]
    w = "Tie" if abs(hr_a - hr_b) < 0.001 else (name_a if hr_a < hr_b else name_b)
    hca = ma["7_hallucination_rate"]["count"]
    hcb = mb["7_hallucination_rate"]["count"]
    print(f" {'Hallucination Rate':<35s} {hr_a:>10.4f}({hca}) {hr_b:>10.4f}({hcb}) {w:>10s}")

    # Latency (lower is better)
    lt_a = ma["8_response_latency_s"]["mean"]
    lt_b = mb["8_response_latency_s"]["mean"]
    w = "Tie" if abs(lt_a - lt_b) < 0.01 else (name_a if lt_a < lt_b else name_b)
    print(f" {'Mean Latency (s)':<35s} {lt_a:>12.4f} {lt_b:>12.4f} {w:>10s}")

    p95_a = ma["8_response_latency_s"]["p95"]
    p95_b = mb["8_response_latency_s"]["p95"]
    print(f" {'P95 Latency (s)':<35s} {p95_a:>12.4f} {p95_b:>12.4f}")

    # Memory
    mem_a = ma["9_memory_overhead_mb"]["mean"]
    mem_b = mb["9_memory_overhead_mb"]["mean"]
    w = "Tie" if abs(mem_a - mem_b) < 1.0 else (name_a if mem_a < mem_b else name_b)
    print(f" {'Mean Memory Overhead (MB)':<35s} {mem_a:>12.2f} {mem_b:>12.2f} {w:>10s}")

    print(f"{'='*80}\n")


# =====================================================================
# Comparison plots
# =====================================================================
def generate_comparison_plots(results_a: dict, results_b: dict, output_dir: str):
    name_a = results_a["adapter_name"]
    name_b = results_b["adapter_name"]
    ma = results_a["metrics"]
    mb = results_b["metrics"]

    # ---- Plot 1: Side-by-side metric bars ----
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    ax1 = axes[0]
    metric_labels = ["Cosine\nSim", "Jaro-\nWinkler", "Levenshtein\nSim",
                     "SeqMatcher\nRatio", "BLEU-4", "Success\nRate"]
    vals_a = [
        ma["1_cosine_similarity_tfidf"]["mean"],
        ma["2_jaro_winkler_similarity"]["mean"],
        ma["3_levenshtein_similarity"]["mean"],
        ma["4_sequencematcher_ratio"]["mean"],
        ma["5_bleu4_score"]["mean"],
        ma["6_success_threshold_rule"]["success_rate"],
    ]
    vals_b = [
        mb["1_cosine_similarity_tfidf"]["mean"],
        mb["2_jaro_winkler_similarity"]["mean"],
        mb["3_levenshtein_similarity"]["mean"],
        mb["4_sequencematcher_ratio"]["mean"],
        mb["5_bleu4_score"]["mean"],
        mb["6_success_threshold_rule"]["success_rate"],
    ]

    x = np.arange(len(metric_labels))
    width = 0.35
    bars1 = ax1.bar(x - width/2, vals_a, width, label=name_a, color="#3498DB",
                    edgecolor="white", linewidth=0.5)
    bars2 = ax1.bar(x + width/2, vals_b, width, label=name_b, color="#E74C3C",
                    edgecolor="white", linewidth=0.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(metric_labels, fontsize=10)
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("Score", fontsize=12)
    ax1.set_title("Quality Metrics Comparison", fontsize=14, fontweight="bold")
    ax1.legend(fontsize=10, loc="upper right")
    ax1.grid(axis="y", alpha=0.3)

    for bar, val in zip(bars1, vals_a):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold",
                 color="#3498DB")
    for bar, val in zip(bars2, vals_b):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold",
                 color="#E74C3C")

    # ---- Plot 2: Accuracy vs Latency scatter for both models ----
    ax2 = axes[1]
    lat_a = results_a["raw_latencies"]
    cos_a = results_a["raw_cosine_scores"]
    lat_b = results_b["raw_latencies"]
    cos_b = results_b["raw_cosine_scores"]

    ax2.scatter(lat_a, cos_a, alpha=0.5, s=30, c="#3498DB", edgecolors="none",
                label=name_a)
    ax2.scatter(lat_b, cos_b, alpha=0.5, s=30, c="#E74C3C", edgecolors="none",
                label=name_b)

    # Trend lines
    if len(lat_a) > 2:
        z_a = np.polyfit(lat_a, cos_a, 1)
        p_a = np.poly1d(z_a)
        ls_a = sorted(lat_a)
        ax2.plot(ls_a, p_a(ls_a), "--", color="#2980B9", linewidth=2)
    if len(lat_b) > 2:
        z_b = np.polyfit(lat_b, cos_b, 1)
        p_b = np.poly1d(z_b)
        ls_b = sorted(lat_b)
        ax2.plot(ls_b, p_b(ls_b), "--", color="#C0392B", linewidth=2)

    ax2.set_xlabel("Response Latency (seconds)", fontsize=12)
    ax2.set_ylabel("Cosine Similarity (TF-IDF)", fontsize=12)
    ax2.set_title("Accuracy vs Latency Trade-off", fontsize=14, fontweight="bold")
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plot1_path = os.path.join(output_dir, "comparison_metrics.png")
    plt.savefig(plot1_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Plot saved to {plot1_path}")

    # ---- Plot 3: Latency distributions + hallucination pies ----
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))

    # Latency histograms
    ax3 = axes2[0, 0]
    ax3.hist(lat_a, bins=20, color="#3498DB", edgecolor="white", alpha=0.7,
             label=name_a)
    ax3.axvline(np.mean(lat_a), color="#2980B9", linestyle="--", linewidth=2,
                label=f"Mean = {np.mean(lat_a):.2f}s")
    ax3.set_xlabel("Latency (seconds)", fontsize=11)
    ax3.set_ylabel("Count", fontsize=11)
    ax3.set_title(f"Latency Distribution: {name_a}", fontsize=12, fontweight="bold")
    ax3.legend(fontsize=9)
    ax3.grid(axis="y", alpha=0.3)

    ax4 = axes2[0, 1]
    ax4.hist(lat_b, bins=20, color="#E74C3C", edgecolor="white", alpha=0.7,
             label=name_b)
    ax4.axvline(np.mean(lat_b), color="#C0392B", linestyle="--", linewidth=2,
                label=f"Mean = {np.mean(lat_b):.2f}s")
    ax4.set_xlabel("Latency (seconds)", fontsize=11)
    ax4.set_ylabel("Count", fontsize=11)
    ax4.set_title(f"Latency Distribution: {name_b}", fontsize=12, fontweight="bold")
    ax4.legend(fontsize=9)
    ax4.grid(axis="y", alpha=0.3)

    # Hallucination pie charts
    h_a = sum(results_a["raw_hallucinations"])
    c_a = len(results_a["raw_hallucinations"]) - h_a
    ax5 = axes2[1, 0]
    ax5.pie([c_a, h_a], labels=["Clean", "Hallucination"],
            colors=["#2ECC71", "#E74C3C"],
            autopct="%1.1f%%", startangle=90,
            textprops={"fontsize": 11})
    ax5.set_title(f"Hallucination: {name_a}", fontsize=12, fontweight="bold")

    h_b = sum(results_b["raw_hallucinations"])
    c_b = len(results_b["raw_hallucinations"]) - h_b
    ax6 = axes2[1, 1]
    ax6.pie([c_b, h_b], labels=["Clean", "Hallucination"],
            colors=["#2ECC71", "#E74C3C"],
            autopct="%1.1f%%", startangle=90,
            textprops={"fontsize": 11})
    ax6.set_title(f"Hallucination: {name_b}", fontsize=12, fontweight="bold")

    plt.tight_layout()
    plot2_path = os.path.join(output_dir, "comparison_latency.png")
    plt.savefig(plot2_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Plot saved to {plot2_path}")


# =====================================================================
# Main
# =====================================================================
def compare(num_samples: int = 100, seed: int = 42, output_dir: str = "."):
    if not os.path.exists(DATASET_PATH):
        print(f"[!] Dataset not found at {DATASET_PATH}")
        sys.exit(1)

    samples = load_dataset(DATASET_PATH, num_samples, seed)
    reward_model = RewardModel()

    # Evaluate each adapter sequentially
    all_results = {}
    adapter_items = list(ADAPTER_PATHS.items())

    for adapter_name, adapter_path in adapter_items:
        all_results[adapter_name] = evaluate_model(
            adapter_name, adapter_path, samples, reward_model
        )

    # Get the two result sets
    names = list(all_results.keys())
    results_a = all_results[names[0]]
    results_b = all_results[names[1]]

    # Print comparison
    print_comparison_table(results_a, results_b)

    # Generate plots
    generate_comparison_plots(results_a, results_b, output_dir)

    # Save JSON
    # Remove raw arrays from per-model before saving (they're in per_sample already)
    save_data = {
        "base_model": MODEL_NAME,
        "num_samples": num_samples,
        "seed": seed,
        "models": {}
    }
    for name, res in all_results.items():
        save_copy = {k: v for k, v in res.items()
                     if k not in ("raw_latencies", "raw_cosine_scores", "raw_hallucinations")}
        save_data["models"][name] = save_copy

    json_path = os.path.join(output_dir, "comparison_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(save_data, f, indent=2, ensure_ascii=False)
    print(f"[✓] JSON results saved to {json_path}")

    print("\n[✓] Comparison complete!")
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare phi3_terminal_adapter vs phi3_terminal_ppo_best on 10 metrics"
    )
    parser.add_argument("--num_samples", type=int, default=100,
                        help="Number of samples to evaluate per model (default: 100)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducible sampling (default: 42)")
    parser.add_argument("--output_dir", type=str, default=".",
                        help="Output directory for results & plots (default: current dir)")
    args = parser.parse_args()

    compare(num_samples=args.num_samples, seed=args.seed, output_dir=args.output_dir)
