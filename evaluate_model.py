#!/usr/bin/env python3
"""
Comprehensive Evaluation of RL-Trained Honeypot LLM
====================================================
Computes 10 metrics comparing model-generated outputs vs ground-truth:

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
ADAPTER_PATH = os.path.abspath("phi3_terminal_ppo_best")
if not os.path.exists(ADAPTER_PATH):
    ADAPTER_PATH = os.path.abspath("phi3_terminal_ppo")
DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "..", "dataset", "generated_dataset_30k_clean.jsonl")
HOSTNAME = "linux-server"
SHELL_USER = "linux"
REWARD_SUCCESS_THRESHOLD = 1.5

# =====================================================================
# Fallback metric implementations (when libraries are missing)
# =====================================================================

def _tfidf_cosine_similarity(text_a: str, text_b: str) -> float:
    """TF-IDF cosine similarity using sklearn or a pure-Python fallback."""
    if not text_a.strip() or not text_b.strip():
        return 0.0
    if HAS_SKLEARN:
        vec = TfidfVectorizer()
        try:
            tfidf = vec.fit_transform([text_a, text_b])
            return float(sklearn_cosine(tfidf[0:1], tfidf[1:2])[0, 0])
        except ValueError:
            return 0.0
    # Pure-Python fallback: simple word-overlap cosine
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
    """Jaro-Winkler similarity."""
    if HAS_JELLYFISH:
        return jellyfish.jaro_winkler_similarity(s1, s2)
    # Pure-Python Jaro similarity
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
    # Winkler modification
    prefix = 0
    for i in range(min(4, min(len_s1, len_s2))):
        if s1[i] == s2[i]:
            prefix += 1
        else:
            break
    return jaro + prefix * 0.1 * (1 - jaro)


def _levenshtein_similarity(s1: str, s2: str) -> float:
    """Levenshtein similarity: 1 - (distance / max_len)."""
    if HAS_LEVENSHTEIN:
        dist = lev_lib.distance(s1, s2)
    else:
        # Pure-Python Levenshtein (optimized 2-row)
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
    """difflib SequenceMatcher ratio."""
    return difflib.SequenceMatcher(None, s1, s2).ratio()


def _bleu4(reference: str, hypothesis: str) -> float:
    """BLEU-4 score."""
    ref_tokens = reference.split()
    hyp_tokens = hypothesis.split()
    if len(hyp_tokens) == 0 or len(ref_tokens) == 0:
        return 0.0
    if HAS_NLTK:
        smooth = SmoothingFunction().method1
        return sentence_bleu([ref_tokens], hyp_tokens,
                             weights=(0.25, 0.25, 0.25, 0.25),
                             smoothing_function=smooth)
    # Pure-Python BLEU-4 with +1 smoothing
    scores = []
    for n in range(1, 5):
        ref_ngrams = Counter(tuple(ref_tokens[i:i + n]) for i in range(len(ref_tokens) - n + 1))
        hyp_ngrams = Counter(tuple(hyp_tokens[i:i + n]) for i in range(len(hyp_tokens) - n + 1))
        clipped = sum(min(hyp_ngrams[ng], ref_ngrams.get(ng, 0)) for ng in hyp_ngrams)
        total = max(sum(hyp_ngrams.values()), 1)
        scores.append((clipped + 1) / (total + 1))  # +1 smoothing
    log_avg = sum(math.log(s) for s in scores) / 4
    # Brevity penalty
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
    """Return True if the output shows signs of LLM hallucination / breaking character."""
    return bool(HALLUCINATION_RE.search(output))


# =====================================================================
# Model loading
# =====================================================================
def load_model_and_tokenizer():
    """Load the RL-trained (PPO) model with 4-bit quantization + LoRA adapter."""
    print(f"[+] Loading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    print(f"[+] Loading model config")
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

    print(f"[+] Loading LoRA adapter from: {ADAPTER_PATH}")
    if os.path.exists(ADAPTER_PATH):
        model = PeftModel.from_pretrained(model, ADAPTER_PATH)
        print("[✓] Adapter loaded successfully")
    else:
        print(f"[!] Adapter not found at {ADAPTER_PATH} — using base model")

    model.eval()
    return model, tokenizer


# =====================================================================
# Generation (mirrors llm_engine.py)
# =====================================================================
def generate_output(model, tokenizer, command: str, cwd: str = "/home/linux") -> str:
    """Generate terminal output for a command, matching the production prompt format."""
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
3. Be completely realistic. If a command like 'ps aux' or 'netstat' is run, provide a LARGE, EXHAUSTIVE list (50-100 lines) of typical processes/connections.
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

    # Determine verbosity
    verbose_pattern = r"\b(ps|netstat|ls|cat|find|dmesg|top|htop|lsof|history)\b"
    is_verbose = bool(re.search(verbose_pattern, command.lower()))
    max_tokens = 256 if is_verbose else 128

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
    """Load and sample from the JSONL dataset."""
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
# Main evaluation
# =====================================================================
def evaluate(num_samples: int = 100, seed: int = 42, output_dir: str = "."):
    """Run the full evaluation pipeline."""

    # --- Load dataset ---
    if not os.path.exists(DATASET_PATH):
        print(f"[!] Dataset not found at {DATASET_PATH}")
        sys.exit(1)
    samples = load_dataset(DATASET_PATH, num_samples, seed)

    # --- Load model ---
    model, tokenizer = load_model_and_tokenizer()

    # --- Initialize reward model ---
    reward_model = RewardModel()

    # --- Prepare storage ---
    cosine_scores = []
    jw_scores = []
    lev_scores = []
    sm_scores = []
    bleu_scores = []
    rewards = []
    successes = []
    hallucinations = []
    latencies = []
    memory_deltas = []
    per_sample = []  # Per-sample details for the plot

    # Record baseline memory
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        baseline_mem = torch.cuda.memory_allocated()
    else:
        baseline_mem = 0

    total = len(samples)
    print(f"\n{'='*70}")
    print(f" Running Evaluation on {total} samples")
    print(f"{'='*70}\n")

    for idx, sample in enumerate(samples):
        cmd = sample["input"]
        ref_output = sample["output"]

        # --- Measure latency ---
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            mem_before = torch.cuda.memory_allocated()

        t0 = time.perf_counter()
        gen_output = generate_output(model, tokenizer, cmd)
        t1 = time.perf_counter()
        latency = t1 - t0

        # --- Memory ---
        if torch.cuda.is_available():
            mem_after = torch.cuda.max_memory_allocated()
            mem_delta = (mem_after - mem_before) / (1024 ** 2)  # MB
        else:
            mem_delta = 0.0

        # --- Text similarity metrics ---
        cos = _tfidf_cosine_similarity(ref_output, gen_output)
        jw = _jaro_winkler(ref_output[:500], gen_output[:500])  # Truncate for speed
        lev = _levenshtein_similarity(ref_output[:500], gen_output[:500])
        sm = _sequence_matcher_ratio(ref_output[:500], gen_output[:500])
        bleu = _bleu4(ref_output, gen_output)

        # --- Reward & success ---
        reward = reward_model.calculate_reward(cmd, gen_output)
        success = reward >= REWARD_SUCCESS_THRESHOLD

        # --- Hallucination ---
        halluc = is_hallucination(gen_output)

        # --- Store ---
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

        # Progress
        if (idx + 1) % 10 == 0 or idx == 0:
            print(f"  [{idx+1:3d}/{total}]  cmd={cmd[:30]:<30s}  "
                  f"cosine={cos:.3f}  bleu={bleu:.3f}  "
                  f"reward={reward:.1f}  latency={latency:.2f}s  "
                  f"halluc={'Y' if halluc else 'N'}")

    # =================================================================
    # Aggregate results
    # =================================================================
    results = {
        "num_samples": total,
        "model": MODEL_NAME,
        "adapter": ADAPTER_PATH,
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
    }

    # =================================================================
    # Save JSON results
    # =================================================================
    json_path = os.path.join(output_dir, "evaluation_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[✓] Results saved to {json_path}")

    # =================================================================
    # Print summary table
    # =================================================================
    print(f"\n{'='*70}")
    print(f" EVALUATION RESULTS SUMMARY ({total} samples)")
    print(f"{'='*70}")
    print(f" {'Metric':<35s} {'Mean':>10s} {'Std':>10s}")
    print(f" {'-'*35} {'-'*10} {'-'*10}")
    m = results["metrics"]
    for key in ["1_cosine_similarity_tfidf", "2_jaro_winkler_similarity",
                "3_levenshtein_similarity", "4_sequencematcher_ratio",
                "5_bleu4_score"]:
        label = key.split("_", 1)[1].replace("_", " ").title()
        print(f" {label:<35s} {m[key]['mean']:>10.4f} {m[key]['std']:>10.4f}")

    sr = m["6_success_threshold_rule"]
    print(f" {'Success Rate (reward≥'+str(sr['threshold'])+')':<35s} {sr['success_rate']:>10.4f} {'':>10s}")
    print(f" {'Mean Reward':<35s} {sr['mean_reward']:>10.4f} {sr['std_reward']:>10.4f}")

    hr = m["7_hallucination_rate"]
    halluc_info = "({}/{})".format(hr["count"], hr["total"])
    print(f" {'Hallucination Rate':<35s} {hr['rate']:>10.4f} {halluc_info:>10s}")

    lt = m["8_response_latency_s"]
    print(f" {'Response Latency (s)':<35s} {lt['mean']:>10.4f} {lt['std']:>10.4f}")
    print(f" {'  p50 / p95 Latency (s)':<35s} {lt['p50']:>10.4f} {lt['p95']:>10.4f}")

    mo = m["9_memory_overhead_mb"]
    print(f" {'Memory Overhead (MB)':<35s} {mo['mean']:>10.2f} {'':>10s}")
    print(f"{'='*70}")

    # =================================================================
    # 10. Accuracy vs Latency Trade-off Plot
    # =================================================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Plot 1: Per-sample scatter
    ax1 = axes[0]
    ax1.scatter(latencies, cosine_scores, alpha=0.6, s=30, c="#4A90D9", edgecolors="none")
    ax1.set_xlabel("Response Latency (seconds)", fontsize=12)
    ax1.set_ylabel("Cosine Similarity (TF-IDF)", fontsize=12)
    ax1.set_title("Accuracy vs Latency (Per Sample)", fontsize=13, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    # Add trend line
    if len(latencies) > 2:
        z = np.polyfit(latencies, cosine_scores, 1)
        p = np.poly1d(z)
        lat_sorted = sorted(latencies)
        ax1.plot(lat_sorted, p(lat_sorted), "--", color="#E74C3C",
                 linewidth=2, label=f"Trend (slope={z[0]:.4f})")
        ax1.legend(fontsize=10)

    # Plot 2: Multi-metric bar chart (mean values)
    ax2 = axes[1]
    metric_names = ["Cosine\nSim", "Jaro-\nWinkler", "Levenshtein\nSim",
                    "SeqMatcher\nRatio", "BLEU-4", "Success\nRate"]
    metric_vals = [
        m["1_cosine_similarity_tfidf"]["mean"],
        m["2_jaro_winkler_similarity"]["mean"],
        m["3_levenshtein_similarity"]["mean"],
        m["4_sequencematcher_ratio"]["mean"],
        m["5_bleu4_score"]["mean"],
        sr["success_rate"],
    ]
    colors = ["#3498DB", "#2ECC71", "#E67E22", "#9B59B6", "#E74C3C", "#1ABC9C"]
    bars = ax2.bar(metric_names, metric_vals, color=colors, edgecolor="white", linewidth=0.5)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Score", fontsize=12)
    ax2.set_title("Model Quality Metrics Overview", fontsize=13, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    # Add value labels
    for bar, val in zip(bars, metric_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plot_path = os.path.join(output_dir, "accuracy_vs_latency.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Plot saved to {plot_path}")

    # =================================================================
    # Additional plot: Hallucination & Latency distribution
    # =================================================================
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))

    # Latency histogram
    ax3 = axes2[0]
    ax3.hist(latencies, bins=20, color="#3498DB", edgecolor="white", alpha=0.8)
    ax3.axvline(np.mean(latencies), color="#E74C3C", linestyle="--",
                linewidth=2, label=f"Mean = {np.mean(latencies):.2f}s")
    ax3.set_xlabel("Latency (seconds)", fontsize=12)
    ax3.set_ylabel("Count", fontsize=12)
    ax3.set_title("Response Latency Distribution", fontsize=13, fontweight="bold")
    ax3.legend(fontsize=10)
    ax3.grid(axis="y", alpha=0.3)

    # Hallucination pie
    ax4 = axes2[1]
    halluc_count = sum(hallucinations)
    clean_count = total - halluc_count
    ax4.pie([clean_count, halluc_count],
            labels=["Clean", "Hallucination"],
            colors=["#2ECC71", "#E74C3C"],
            autopct="%1.1f%%", startangle=90,
            textprops={"fontsize": 12})
    ax4.set_title("Hallucination Rate", fontsize=13, fontweight="bold")

    plt.tight_layout()
    plot2_path = os.path.join(output_dir, "latency_hallucination.png")
    plt.savefig(plot2_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Plot saved to {plot2_path}")

    print(f"\n[✓] Evaluation complete!")
    return results


# =====================================================================
# Entry point
# =====================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RL-trained Honeypot LLM")
    parser.add_argument("--num_samples", type=int, default=100,
                        help="Number of samples to evaluate (default: 100)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--output_dir", type=str, default=".",
                        help="Output directory for results (default: current dir)")
    args = parser.parse_args()

    evaluate(num_samples=args.num_samples, seed=args.seed, output_dir=args.output_dir)
