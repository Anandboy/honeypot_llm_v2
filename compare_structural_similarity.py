#!/usr/bin/env python3
"""
Comparative Structural Similarity: SFT Adapter vs PPO Best
===========================================================
Evaluates both phi3_terminal_adapter (SFT) and phi3_terminal_ppo_best (PPO)
on the same dataset samples using:

1.  Cosine Similarity  — TF-IDF + structural SSH terminal features
2.  BERTScore          — Semantic similarity (Precision, Recall, F1)
3.  Exact Match        — Strict, line-level, and per-command-type

Produces a side-by-side comparison table, comparison JSON, and plots.
"""

import os
os.environ["TRANSFORMERS_NO_ACCELERATE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys
import json
import time
import random
import argparse
import re
import math
import gc
from collections import Counter, defaultdict

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig
from peft import PeftModel

# ---------------------------------------------------------------------------
# Optional dependency imports
# ---------------------------------------------------------------------------
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    from bert_score import score as bert_score_fn
    HAS_BERTSCORE = True
except ImportError:
    HAS_BERTSCORE = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reward_modeling import RewardModel

# =====================================================================
# Configuration
# =====================================================================
MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"
ADAPTER_SFT = os.path.abspath("phi3_terminal_adapter")
ADAPTER_PPO = os.path.abspath("phi3_terminal_ppo_best")
if not os.path.exists(ADAPTER_PPO):
    ADAPTER_PPO = os.path.abspath("phi3_terminal_ppo")
DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "..", "dataset", "generated_dataset_30k_clean.jsonl")
HOSTNAME = "linux-server"
SHELL_USER = "linux"

# =====================================================================
# Metrics (same as evaluate_structural_similarity.py)
# =====================================================================

def _tfidf_cosine_similarity(text_a: str, text_b: str) -> float:
    if not text_a.strip() or not text_b.strip():
        return 1.0 if text_a.strip() == text_b.strip() else 0.0
    if HAS_SKLEARN:
        try:
            vec = TfidfVectorizer().fit_transform([text_a, text_b])
            return float(sklearn_cosine(vec[0:1], vec[1:2])[0][0])
        except ValueError:
            return 0.0
    words_a, words_b = text_a.lower().split(), text_b.lower().split()
    vocab = set(words_a) | set(words_b)
    if not vocab:
        return 0.0
    ca, cb = Counter(words_a), Counter(words_b)
    dot = sum(ca.get(w, 0) * cb.get(w, 0) for w in vocab)
    mag_a = math.sqrt(sum(v ** 2 for v in ca.values()))
    mag_b = math.sqrt(sum(v ** 2 for v in cb.values()))
    return dot / (mag_a * mag_b) if mag_a and mag_b else 0.0


# --- Structural feature extraction ---
PERMISSION_PATTERN = re.compile(r"^[d\-lbcps][rwx\-]{9}")
TIMESTAMP_PATTERN = re.compile(r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d+\s+\d{2}:\d{2}")
PATH_PATTERN = re.compile(r"(/[\w.\-]+){2,}")
IP_PATTERN = re.compile(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}")
ERROR_PATTERN = re.compile(
    r"^[\w\-]+:\s.*:\s(No such file|Permission denied|not found|Is a directory|"
    r"cannot|Operation not permitted|command not found)", re.MULTILINE)
PROCESS_PATTERN = re.compile(r"^\s*\S+\s+\d+\s+\d+\.\d+\s+\d+\.\d+", re.MULTILINE)
TABLE_HEADER_PATTERN = re.compile(
    r"(USER|PID|TTY|STAT|START|TIME|COMMAND|PROTO|RECV|SEND|STATE|UID|"
    r"SIZE|BLOCKS|NAME|FROM|LOGIN|IDLE|JCPU|PCPU|WHAT)", re.IGNORECASE)


def _extract_structural_features(text: str) -> dict:
    lines = text.split("\n")
    non_empty = [l for l in lines if l.strip()]
    f = {}
    f["line_count"] = math.log1p(len(non_empty))
    if non_empty:
        f["avg_line_len"] = np.mean([len(l) for l in non_empty])
        f["std_line_len"] = np.std([len(l) for l in non_empty])
    else:
        f["avg_line_len"] = 0.0
        f["std_line_len"] = 0.0
    f["permission_density"] = sum(1 for l in non_empty if PERMISSION_PATTERN.match(l)) / max(len(non_empty), 1)
    f["timestamp_density"] = len(TIMESTAMP_PATTERN.findall(text)) / max(len(non_empty), 1)
    f["path_density"] = len(PATH_PATTERN.findall(text)) / max(len(non_empty), 1)
    f["ip_density"] = len(IP_PATTERN.findall(text)) / max(len(non_empty), 1)
    f["error_presence"] = min(len(ERROR_PATTERN.findall(text)), 1.0)
    f["process_density"] = len(PROCESS_PATTERN.findall(text)) / max(len(non_empty), 1)
    f["table_header_density"] = len(TABLE_HEADER_PATTERN.findall(text)) / max(len(non_empty), 1)
    if len(non_empty) >= 2:
        space_positions = [set(i for i, c in enumerate(l) if c == ' ' and i > 0) for l in non_empty]
        overlaps = []
        for i in range(len(space_positions) - 1):
            a, b = space_positions[i], space_positions[i + 1]
            if a or b:
                overlaps.append(len(a & b) / max(len(a | b), 1))
        f["column_alignment"] = np.mean(overlaps) if overlaps else 0.0
    else:
        f["column_alignment"] = 0.0
    f["is_empty"] = 1.0 if not text.strip() else 0.0
    return f


def _structural_cosine_similarity(ref: str, gen: str) -> float:
    rf = _extract_structural_features(ref)
    gf = _extract_structural_features(gen)
    keys = sorted(rf.keys())
    rv = np.array([rf[k] for k in keys], dtype=float)
    gv = np.array([gf[k] for k in keys], dtype=float)
    dot = np.dot(rv, gv)
    mr, mg = np.linalg.norm(rv), np.linalg.norm(gv)
    if mr == 0 and mg == 0:
        return 1.0
    if mr == 0 or mg == 0:
        return 0.0
    return float(dot / (mr * mg))


def _combined_cosine(ref: str, gen: str) -> float:
    return 0.5 * _tfidf_cosine_similarity(ref, gen) + 0.5 * _structural_cosine_similarity(ref, gen)


def _compute_bertscore_batch(refs, hyps, device="cuda"):
    if not HAS_BERTSCORE:
        n = len(refs)
        return {"precision": [0.0]*n, "recall": [0.0]*n, "f1": [0.0]*n}
    safe_r = [r if r.strip() else "EMPTY" for r in refs]
    safe_h = [h if h.strip() else "EMPTY" for h in hyps]
    for model_type in ["microsoft/deberta-xlarge-mnli", "roberta-large"]:
        try:
            P, R, F1 = bert_score_fn(safe_h, safe_r, model_type=model_type,
                                      device=device, verbose=False, batch_size=8)
            return {"precision": P.tolist(), "recall": R.tolist(), "f1": F1.tolist()}
        except Exception as e:
            print(f"[!] BERTScore with {model_type} failed: {e}")
    n = len(refs)
    return {"precision": [0.0]*n, "recall": [0.0]*n, "f1": [0.0]*n}


def _normalize_ws(t: str) -> str:
    return re.sub(r'\s+', ' ', t.strip())

def _exact_match_strict(ref: str, gen: str) -> bool:
    return _normalize_ws(ref) == _normalize_ws(gen)

def _exact_match_line_level(ref: str, gen: str) -> float:
    rl = [l.strip() for l in ref.split("\n") if l.strip()]
    gl = [l.strip() for l in gen.split("\n") if l.strip()]
    if not rl and not gl:
        return 1.0
    if not rl or not gl:
        return 0.0
    matches = sum(1 for i in range(min(len(rl), len(gl))) if rl[i] == gl[i])
    return matches / max(len(rl), len(gl))

def _get_command_type(cmd: str) -> str:
    c = cmd.strip().split()[0] if cmd.strip() else "unknown"
    return c.split("/")[-1]


# =====================================================================
# Model loading / unloading
# =====================================================================

def load_model(adapter_path: str):
    """Load model with a LoRA adapter."""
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
        MODEL_NAME, config=config, quantization_config=bnb_config,
        trust_remote_code=True, device_map={"": "cuda"},
    )

    print(f"[+] Loading LoRA adapter from: {adapter_path}")
    if os.path.exists(adapter_path):
        model = PeftModel.from_pretrained(model, adapter_path)
        print("[✓] Adapter loaded")
    else:
        print(f"[!] Adapter not found at {adapter_path}")

    model.eval()
    return model, tokenizer


def unload_model(model, tokenizer):
    """Free GPU memory."""
    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("[✓] Model unloaded, GPU memory freed")


# =====================================================================
# Generation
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
    verbose_pattern = r"\b(ps|netstat|ls|cat|find|dmesg|top|htop|lsof|history)\b"
    max_tokens = 256 if re.search(verbose_pattern, command.lower()) else 128

    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=max_tokens, do_sample=True,
            temperature=0.7, eos_token_id=tokenizer.eos_token_id,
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
# Evaluate a single model
# =====================================================================

def evaluate_one_model(adapter_name: str, adapter_path: str, samples: list):
    """Evaluate one adapter, return (aggregate_metrics, per_sample, references, hypotheses)."""

    model, tokenizer = load_model(adapter_path)

    total = len(samples)
    references = []
    hypotheses = []
    latencies = []

    print(f"\n[{adapter_name}] Phase 1/3: Generating outputs for {total} samples...")
    for idx, s in enumerate(samples):
        cmd, ref = s["input"], s["output"]
        t0 = time.perf_counter()
        gen = generate_output(model, tokenizer, cmd)
        t1 = time.perf_counter()
        references.append(ref)
        hypotheses.append(gen)
        latencies.append(t1 - t0)
        if (idx + 1) % 10 == 0 or idx == 0:
            print(f"  [{idx+1:3d}/{total}]  cmd={cmd[:40]:<40s}  lat={t1-t0:.2f}s")

    # Unload model before BERTScore to save GPU memory
    unload_model(model, tokenizer)

    # BERTScore
    print(f"\n[{adapter_name}] Phase 2/3: BERTScore...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bert = _compute_bertscore_batch(references, hypotheses, device=device)

    # Cosine + Exact match
    print(f"\n[{adapter_name}] Phase 3/3: Cosine & Exact Match...")
    cos_t, cos_s, cos_c = [], [], []
    em_strict, em_line = [], []
    cmd_type_data = defaultdict(lambda: {"strict": 0, "line": [], "count": 0})
    all_ref_feats, all_gen_feats = [], []
    per_sample = []

    for idx in range(total):
        ref, gen, cmd = references[idx], hypotheses[idx], samples[idx]["input"]
        ct = _get_command_type(cmd)

        ct_val = _tfidf_cosine_similarity(ref, gen)
        cs_val = _structural_cosine_similarity(ref, gen)
        cc_val = _combined_cosine(ref, gen)
        cos_t.append(ct_val); cos_s.append(cs_val); cos_c.append(cc_val)

        all_ref_feats.append(_extract_structural_features(ref))
        all_gen_feats.append(_extract_structural_features(gen))

        es = _exact_match_strict(ref, gen)
        el = _exact_match_line_level(ref, gen)
        em_strict.append(es); em_line.append(el)

        cmd_type_data[ct]["count"] += 1
        cmd_type_data[ct]["strict"] += int(es)
        cmd_type_data[ct]["line"].append(el)

        per_sample.append({
            "command": cmd, "command_type": ct,
            "reference": ref[:200], "generated": gen[:200],
            "cosine_tfidf": round(ct_val, 4),
            "cosine_structural": round(cs_val, 4),
            "cosine_combined": round(cc_val, 4),
            "bertscore_precision": round(bert["precision"][idx], 4),
            "bertscore_recall": round(bert["recall"][idx], 4),
            "bertscore_f1": round(bert["f1"][idx], 4),
            "exact_match_strict": es,
            "exact_match_line_level": round(el, 4),
            "latency_s": round(latencies[idx], 4),
        })

    # Aggregate structural features
    feat_keys = sorted(all_ref_feats[0].keys())
    ref_means = {k: round(float(np.mean([f[k] for f in all_ref_feats])), 4) for k in feat_keys}
    gen_means = {k: round(float(np.mean([f[k] for f in all_gen_feats])), 4) for k in feat_keys}

    # Per-command aggregation
    per_cmd_agg = {}
    for ct, d in cmd_type_data.items():
        per_cmd_agg[ct] = {
            "count": d["count"],
            "strict_match_rate": round(d["strict"] / max(d["count"], 1), 4),
            "line_level_mean": round(float(np.mean(d["line"])), 4),
        }

    metrics = {
        "cosine_similarity": {
            "tfidf": {"mean": round(float(np.mean(cos_t)), 4), "std": round(float(np.std(cos_t)), 4)},
            "structural": {"mean": round(float(np.mean(cos_s)), 4), "std": round(float(np.std(cos_s)), 4)},
            "combined": {"mean": round(float(np.mean(cos_c)), 4), "std": round(float(np.std(cos_c)), 4)},
        },
        "bertscore": {
            "precision": {"mean": round(float(np.mean(bert["precision"])), 4), "std": round(float(np.std(bert["precision"])), 4)},
            "recall": {"mean": round(float(np.mean(bert["recall"])), 4), "std": round(float(np.std(bert["recall"])), 4)},
            "f1": {"mean": round(float(np.mean(bert["f1"])), 4), "std": round(float(np.std(bert["f1"])), 4)},
        },
        "exact_match": {
            "strict_rate": round(float(np.mean(em_strict)), 4),
            "line_level_mean": round(float(np.mean(em_line)), 4),
            "line_level_std": round(float(np.std(em_line)), 4),
            "per_command_type": per_cmd_agg,
        },
        "structural_features": {"reference_mean": ref_means, "generated_mean": gen_means},
        "avg_latency_s": round(float(np.mean(latencies)), 4),
    }

    return metrics, per_sample


# =====================================================================
# Comparison table
# =====================================================================

def print_comparison(sft_metrics: dict, ppo_metrics: dict):
    print(f"\n{'='*85}")
    print(f" STRUCTURAL SIMILARITY COMPARISON:  SFT Adapter  vs  PPO Best")
    print(f"{'='*85}")
    print(f"\n{'Metric':<35s}  {'SFT Mean':>10s}  {'PPO Mean':>10s}  {'Δ (PPO-SFT)':>12s}  {'Winner':>8s}")
    print("-" * 85)

    rows = [
        ("Cosine (TF-IDF)", "cosine_similarity", "tfidf"),
        ("Cosine (Structural)", "cosine_similarity", "structural"),
        ("Cosine (Combined)", "cosine_similarity", "combined"),
        ("BERTScore Precision", "bertscore", "precision"),
        ("BERTScore Recall", "bertscore", "recall"),
        ("BERTScore F1", "bertscore", "f1"),
    ]

    for label, cat, sub in rows:
        s = sft_metrics[cat][sub]["mean"]
        p = ppo_metrics[cat][sub]["mean"]
        delta = p - s
        winner = "PPO" if delta > 0.001 else ("SFT" if delta < -0.001 else "TIE")
        sign = "+" if delta >= 0 else ""
        print(f"  {label:<33s}  {s:>10.4f}  {p:>10.4f}  {sign}{delta:>11.4f}  {winner:>8s}")

    print("-" * 85)

    # Exact match
    s_strict = sft_metrics["exact_match"]["strict_rate"]
    p_strict = ppo_metrics["exact_match"]["strict_rate"]
    d_strict = p_strict - s_strict
    w_strict = "PPO" if d_strict > 0.001 else ("SFT" if d_strict < -0.001 else "TIE")
    print(f"  {'Exact Match (Strict)':<33s}  {s_strict:>10.4f}  {p_strict:>10.4f}  "
          f"{'+' if d_strict >= 0 else ''}{d_strict:>11.4f}  {w_strict:>8s}")

    s_line = sft_metrics["exact_match"]["line_level_mean"]
    p_line = ppo_metrics["exact_match"]["line_level_mean"]
    d_line = p_line - s_line
    w_line = "PPO" if d_line > 0.001 else ("SFT" if d_line < -0.001 else "TIE")
    print(f"  {'Exact Match (Line-Level)':<33s}  {s_line:>10.4f}  {p_line:>10.4f}  "
          f"{'+' if d_line >= 0 else ''}{d_line:>11.4f}  {w_line:>8s}")

    print("-" * 85)

    s_lat = sft_metrics["avg_latency_s"]
    p_lat = ppo_metrics["avg_latency_s"]
    d_lat = p_lat - s_lat
    w_lat = "SFT" if d_lat > 0.01 else ("PPO" if d_lat < -0.01 else "TIE")
    print(f"  {'Avg Latency (s)':<33s}  {s_lat:>10.4f}  {p_lat:>10.4f}  "
          f"{'+' if d_lat >= 0 else ''}{d_lat:>11.4f}  {w_lat:>8s}")

    print(f"\n{'='*85}\n")


# =====================================================================
# Comparison plots
# =====================================================================

def generate_comparison_plots(sft_m: dict, ppo_m: dict,
                               sft_ps: list, ppo_ps: list, output_dir: str):
    fig, axes = plt.subplots(2, 3, figsize=(22, 13))
    fig.suptitle("Structural Similarity Comparison: SFT Adapter vs PPO Best",
                 fontsize=16, fontweight="bold")

    # Colors
    SFT_COLOR = "#2196F3"
    PPO_COLOR = "#FF5722"

    # --- 1. Grouped bar: all main metrics ---
    ax = axes[0, 0]
    metric_labels = [
        "Cos\n(TF-IDF)", "Cos\n(Struct)", "Cos\n(Comb)",
        "BERT\nPrec", "BERT\nRecall", "BERT\nF1",
        "EM\nStrict", "EM\nLine"
    ]
    sft_vals = [
        sft_m["cosine_similarity"]["tfidf"]["mean"],
        sft_m["cosine_similarity"]["structural"]["mean"],
        sft_m["cosine_similarity"]["combined"]["mean"],
        sft_m["bertscore"]["precision"]["mean"],
        sft_m["bertscore"]["recall"]["mean"],
        sft_m["bertscore"]["f1"]["mean"],
        sft_m["exact_match"]["strict_rate"],
        sft_m["exact_match"]["line_level_mean"],
    ]
    ppo_vals = [
        ppo_m["cosine_similarity"]["tfidf"]["mean"],
        ppo_m["cosine_similarity"]["structural"]["mean"],
        ppo_m["cosine_similarity"]["combined"]["mean"],
        ppo_m["bertscore"]["precision"]["mean"],
        ppo_m["bertscore"]["recall"]["mean"],
        ppo_m["bertscore"]["f1"]["mean"],
        ppo_m["exact_match"]["strict_rate"],
        ppo_m["exact_match"]["line_level_mean"],
    ]
    x = np.arange(len(metric_labels))
    w = 0.35
    ax.bar(x - w/2, sft_vals, w, label="SFT", color=SFT_COLOR, alpha=0.8)
    ax.bar(x + w/2, ppo_vals, w, label="PPO", color=PPO_COLOR, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=8)
    ax.set_title("All Metrics Comparison")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # --- 2. Cosine similarity boxplots side-by-side ---
    ax = axes[0, 1]
    sft_cos_t = [s["cosine_tfidf"] for s in sft_ps]
    ppo_cos_t = [s["cosine_tfidf"] for s in ppo_ps]
    sft_cos_s = [s["cosine_structural"] for s in sft_ps]
    ppo_cos_s = [s["cosine_structural"] for s in ppo_ps]
    sft_cos_c = [s["cosine_combined"] for s in sft_ps]
    ppo_cos_c = [s["cosine_combined"] for s in ppo_ps]

    data = [sft_cos_t, ppo_cos_t, sft_cos_s, ppo_cos_s, sft_cos_c, ppo_cos_c]
    positions = [1, 2, 4, 5, 7, 8]
    bp = ax.boxplot(data, positions=positions, widths=0.6, patch_artist=True)
    colors_box = [SFT_COLOR, PPO_COLOR] * 3
    for patch, c in zip(bp["boxes"], colors_box):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)
    ax.set_xticks([1.5, 4.5, 7.5])
    ax.set_xticklabels(["TF-IDF", "Structural", "Combined"])
    ax.set_title("Cosine Similarity Distribution")
    ax.set_ylabel("Score")
    ax.set_ylim(-0.05, 1.05)
    # Legend
    import matplotlib.patches as mpatches
    ax.legend(handles=[mpatches.Patch(color=SFT_COLOR, alpha=0.6, label="SFT"),
                       mpatches.Patch(color=PPO_COLOR, alpha=0.6, label="PPO")], fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # --- 3. BERTScore boxplots ---
    ax = axes[0, 2]
    sft_bp = [s["bertscore_precision"] for s in sft_ps]
    ppo_bp = [s["bertscore_precision"] for s in ppo_ps]
    sft_br = [s["bertscore_recall"] for s in sft_ps]
    ppo_br = [s["bertscore_recall"] for s in ppo_ps]
    sft_bf = [s["bertscore_f1"] for s in sft_ps]
    ppo_bf = [s["bertscore_f1"] for s in ppo_ps]

    data = [sft_bp, ppo_bp, sft_br, ppo_br, sft_bf, ppo_bf]
    bp = ax.boxplot(data, positions=[1,2,4,5,7,8], widths=0.6, patch_artist=True)
    for patch, c in zip(bp["boxes"], [SFT_COLOR, PPO_COLOR]*3):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)
    ax.set_xticks([1.5, 4.5, 7.5])
    ax.set_xticklabels(["Precision", "Recall", "F1"])
    ax.set_title("BERTScore Distribution")
    ax.set_ylabel("Score")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(handles=[mpatches.Patch(color=SFT_COLOR, alpha=0.6, label="SFT"),
                       mpatches.Patch(color=PPO_COLOR, alpha=0.6, label="PPO")], fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # --- 4. Scatter: SFT vs PPO cosine combined ---
    ax = axes[1, 0]
    ax.scatter(sft_cos_c, ppo_cos_c, alpha=0.6, s=30, c="#9C27B0", edgecolors="none")
    ax.plot([0, 1], [0, 1], "r--", alpha=0.4, label="y=x")
    ax.set_xlabel("SFT Combined Cosine")
    ax.set_ylabel("PPO Combined Cosine")
    ax.set_title("Per-Sample: SFT vs PPO (Combined Cosine)")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # --- 5. Scatter: SFT vs PPO BERTScore F1 ---
    ax = axes[1, 1]
    ax.scatter(sft_bf, ppo_bf, alpha=0.6, s=30, c="#4CAF50", edgecolors="none")
    ax.plot([0, 1], [0, 1], "r--", alpha=0.4, label="y=x")
    ax.set_xlabel("SFT BERTScore F1")
    ax.set_ylabel("PPO BERTScore F1")
    ax.set_title("Per-Sample: SFT vs PPO (BERTScore F1)")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # --- 6. Structural features comparison ---
    ax = axes[1, 2]
    feat_keys = sorted(sft_m["structural_features"]["generated_mean"].keys())
    sft_gen_feats = [sft_m["structural_features"]["generated_mean"][k] for k in feat_keys]
    ppo_gen_feats = [ppo_m["structural_features"]["generated_mean"][k] for k in feat_keys]
    ref_feats = [sft_m["structural_features"]["reference_mean"][k] for k in feat_keys]

    x = np.arange(len(feat_keys))
    w = 0.25
    ax.bar(x - w, ref_feats, w, label="Reference", color="#4CAF50", alpha=0.7)
    ax.bar(x, sft_gen_feats, w, label="SFT Generated", color=SFT_COLOR, alpha=0.7)
    ax.bar(x + w, ppo_gen_feats, w, label="PPO Generated", color=PPO_COLOR, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(feat_keys, rotation=45, ha="right", fontsize=7)
    ax.set_title("Structural Features: Ref vs SFT vs PPO")
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(output_dir, "structural_comparison_plots.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Comparison plots saved to {path}")


# =====================================================================
# Main
# =====================================================================

def compare(num_samples: int = 100, seed: int = 42, output_dir: str = "."):
    if not os.path.exists(DATASET_PATH):
        print(f"[!] Dataset not found: {DATASET_PATH}")
        sys.exit(1)

    samples = load_dataset(DATASET_PATH, num_samples, seed)

    # --- Evaluate SFT ---
    print(f"\n{'#'*70}")
    print(f"# Evaluating: SFT Adapter ({ADAPTER_SFT})")
    print(f"{'#'*70}")
    sft_metrics, sft_ps = evaluate_one_model("SFT", ADAPTER_SFT, samples)

    # --- Evaluate PPO ---
    print(f"\n{'#'*70}")
    print(f"# Evaluating: PPO Best ({ADAPTER_PPO})")
    print(f"{'#'*70}")
    ppo_metrics, ppo_ps = evaluate_one_model("PPO", ADAPTER_PPO, samples)

    # --- Comparison ---
    print_comparison(sft_metrics, ppo_metrics)

    # --- Save ---
    results = {
        "num_samples": len(samples),
        "model": MODEL_NAME,
        "sft_adapter": ADAPTER_SFT,
        "ppo_adapter": ADAPTER_PPO,
        "sft_metrics": sft_metrics,
        "ppo_metrics": ppo_metrics,
        "sft_per_sample": sft_ps,
        "ppo_per_sample": ppo_ps,
    }
    json_path = os.path.join(output_dir, "structural_comparison_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[✓] Comparison results saved to {json_path}")

    # --- Plots ---
    generate_comparison_plots(sft_metrics, ppo_metrics, sft_ps, ppo_ps, output_dir)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare SFT vs PPO on structural similarity metrics"
    )
    parser.add_argument("--num_samples", type=int, default=100,
                        help="Number of dataset samples (default: 100)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--output_dir", type=str, default=".",
                        help="Output directory (default: current dir)")
    args = parser.parse_args()

    compare(num_samples=args.num_samples, seed=args.seed, output_dir=args.output_dir)
