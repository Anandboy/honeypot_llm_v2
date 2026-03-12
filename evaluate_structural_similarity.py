#!/usr/bin/env python3
"""
Structural Similarity Evaluation of PPO Best Honeypot Model
============================================================
Evaluates the phi3_terminal_ppo_best model on how well it mimics
real SSH terminal output structure, using three metric families:

1.  Cosine Similarity  — TF-IDF text-level + structural feature vectors
2.  BERTScore          — Semantic similarity via contextual embeddings
3.  Exact Match        — Strict, line-level, and per-command-type match

Uses the dataset from ../dataset/generated_dataset_30k_clean.jsonl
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
from collections import Counter, defaultdict
import difflib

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
    from bert_score import score as bert_score_fn
    HAS_BERTSCORE = True
except ImportError:
    HAS_BERTSCORE = False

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


# =====================================================================
# 1. COSINE SIMILARITY METRICS
# =====================================================================

def _tfidf_cosine_similarity(text_a: str, text_b: str) -> float:
    """TF-IDF cosine similarity using sklearn or a pure-Python fallback."""
    if not text_a.strip() or not text_b.strip():
        return 1.0 if text_a.strip() == text_b.strip() else 0.0
    if HAS_SKLEARN:
        try:
            vec = TfidfVectorizer().fit_transform([text_a, text_b])
            return float(sklearn_cosine(vec[0:1], vec[1:2])[0][0])
        except ValueError:
            return 0.0
    # Pure-Python fallback
    words_a = text_a.lower().split()
    words_b = text_b.lower().split()
    vocab = set(words_a) | set(words_b)
    if not vocab:
        return 0.0
    ca = Counter(words_a)
    cb = Counter(words_b)
    dot = sum(ca.get(w, 0) * cb.get(w, 0) for w in vocab)
    mag_a = math.sqrt(sum(v ** 2 for v in ca.values()))
    mag_b = math.sqrt(sum(v ** 2 for v in cb.values()))
    return dot / (mag_a * mag_b) if mag_a and mag_b else 0.0


# --- Structural Feature Extraction ---

# Patterns characteristic of SSH terminal output
PERMISSION_PATTERN = re.compile(r"^[d\-lbcps][rwx\-]{9}")
TIMESTAMP_PATTERN = re.compile(
    r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d+\s+\d{2}:\d{2}"
)
PATH_PATTERN = re.compile(r"(/[\w.\-]+){2,}")
IP_PATTERN = re.compile(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}")
ERROR_PATTERN = re.compile(
    r"^[\w\-]+:\s.*:\s(No such file|Permission denied|not found|Is a directory|"
    r"cannot|Operation not permitted|command not found)",
    re.MULTILINE,
)
PROCESS_PATTERN = re.compile(r"^\s*\S+\s+\d+\s+\d+\.\d+\s+\d+\.\d+", re.MULTILINE)
TABLE_HEADER_PATTERN = re.compile(
    r"(USER|PID|TTY|STAT|START|TIME|COMMAND|PROTO|RECV|SEND|STATE|UID|"
    r"SIZE|BLOCKS|NAME|FROM|LOGIN|IDLE|JCPU|PCPU|WHAT)",
    re.IGNORECASE,
)


def _extract_structural_features(text: str) -> dict:
    """
    Extract a feature vector describing the SSH terminal structural properties.
    Returns a dict of float features that can be compared via cosine similarity.
    """
    lines = text.split("\n")
    non_empty_lines = [l for l in lines if l.strip()]

    features = {}

    # 1. Line count (normalized as log)
    features["line_count"] = math.log1p(len(non_empty_lines))

    # 2. Average line length
    if non_empty_lines:
        features["avg_line_len"] = np.mean([len(l) for l in non_empty_lines])
        features["std_line_len"] = np.std([len(l) for l in non_empty_lines])
    else:
        features["avg_line_len"] = 0.0
        features["std_line_len"] = 0.0

    # 3. Permission strings (ls -la style)
    perm_count = sum(1 for l in non_empty_lines if PERMISSION_PATTERN.match(l))
    features["permission_density"] = perm_count / max(len(non_empty_lines), 1)

    # 4. Timestamp presence
    ts_count = len(TIMESTAMP_PATTERN.findall(text))
    features["timestamp_density"] = ts_count / max(len(non_empty_lines), 1)

    # 5. Path presence
    path_count = len(PATH_PATTERN.findall(text))
    features["path_density"] = path_count / max(len(non_empty_lines), 1)

    # 6. IP addresses
    ip_count = len(IP_PATTERN.findall(text))
    features["ip_density"] = ip_count / max(len(non_empty_lines), 1)

    # 7. Error message formatting
    error_count = len(ERROR_PATTERN.findall(text))
    features["error_presence"] = min(error_count, 1.0)

    # 8. Process-style lines (ps aux output)
    proc_count = len(PROCESS_PATTERN.findall(text))
    features["process_density"] = proc_count / max(len(non_empty_lines), 1)

    # 9. Table header presence
    header_count = len(TABLE_HEADER_PATTERN.findall(text))
    features["table_header_density"] = header_count / max(len(non_empty_lines), 1)

    # 10. Column alignment score — measure whitespace regularity
    if len(non_empty_lines) >= 2:
        # Count leading whitespace positions for each line (check for tabular alignment)
        space_positions = []
        for l in non_empty_lines:
            positions = [i for i, c in enumerate(l) if c == ' ' and i > 0]
            space_positions.append(set(positions))
        if space_positions:
            # Jaccard-like overlap between consecutive lines' space positions
            overlaps = []
            for i in range(len(space_positions) - 1):
                a, b = space_positions[i], space_positions[i + 1]
                if a or b:
                    overlaps.append(len(a & b) / max(len(a | b), 1))
            features["column_alignment"] = np.mean(overlaps) if overlaps else 0.0
        else:
            features["column_alignment"] = 0.0
    else:
        features["column_alignment"] = 0.0

    # 11. Empty output indicator (for commands like mkdir, touch)
    features["is_empty"] = 1.0 if not text.strip() else 0.0

    return features


def _structural_cosine_similarity(ref_text: str, gen_text: str) -> float:
    """
    Compute cosine similarity between structural feature vectors
    of reference and generated terminal outputs.
    """
    ref_feats = _extract_structural_features(ref_text)
    gen_feats = _extract_structural_features(gen_text)

    # Ensure same feature order
    keys = sorted(ref_feats.keys())
    ref_vec = np.array([ref_feats[k] for k in keys], dtype=float)
    gen_vec = np.array([gen_feats[k] for k in keys], dtype=float)

    dot = np.dot(ref_vec, gen_vec)
    mag_r = np.linalg.norm(ref_vec)
    mag_g = np.linalg.norm(gen_vec)

    if mag_r == 0 and mag_g == 0:
        return 1.0  # Both empty
    if mag_r == 0 or mag_g == 0:
        return 0.0

    return float(dot / (mag_r * mag_g))


def _combined_cosine_similarity(ref: str, gen: str,
                                 text_weight: float = 0.5,
                                 struct_weight: float = 0.5) -> float:
    """Weighted combination of text-level and structural cosine similarity."""
    text_cos = _tfidf_cosine_similarity(ref, gen)
    struct_cos = _structural_cosine_similarity(ref, gen)
    return text_weight * text_cos + struct_weight * struct_cos


# =====================================================================
# 2. BERTSCORE
# =====================================================================

def _compute_bertscore_batch(references: list, hypotheses: list,
                              model_type: str = "microsoft/deberta-xlarge-mnli",
                              device: str = "cuda") -> dict:
    """
    Compute BERTScore for a batch of reference–hypothesis pairs.
    Returns dict with lists of precision, recall, f1.
    """
    if not HAS_BERTSCORE:
        print("[!] bert-score not installed. Returning zeros.")
        n = len(references)
        return {"precision": [0.0] * n, "recall": [0.0] * n, "f1": [0.0] * n}

    # Handle empty strings — BERTScore can fail on them
    safe_refs = [r if r.strip() else "EMPTY" for r in references]
    safe_hyps = [h if h.strip() else "EMPTY" for h in hypotheses]

    try:
        P, R, F1 = bert_score_fn(
            safe_hyps, safe_refs,
            model_type=model_type,
            device=device,
            verbose=False,
            batch_size=8,
        )
        return {
            "precision": P.tolist(),
            "recall": R.tolist(),
            "f1": F1.tolist(),
        }
    except Exception as e:
        print(f"[!] BERTScore computation failed: {e}")
        # Fallback: try with a smaller model
        try:
            print("[*] Retrying BERTScore with roberta-large...")
            P, R, F1 = bert_score_fn(
                safe_hyps, safe_refs,
                model_type="roberta-large",
                device=device,
                verbose=False,
                batch_size=4,
            )
            return {
                "precision": P.tolist(),
                "recall": R.tolist(),
                "f1": F1.tolist(),
            }
        except Exception as e2:
            print(f"[!] BERTScore fallback also failed: {e2}")
            n = len(references)
            return {"precision": [0.0] * n, "recall": [0.0] * n, "f1": [0.0] * n}


# =====================================================================
# 3. EXACT MATCH METRICS
# =====================================================================

def _normalize_whitespace(text: str) -> str:
    """Normalize whitespace for fair comparison."""
    return re.sub(r'\s+', ' ', text.strip())


def _exact_match_strict(ref: str, gen: str) -> bool:
    """Strict exact match after whitespace normalization."""
    return _normalize_whitespace(ref) == _normalize_whitespace(gen)


def _exact_match_line_level(ref: str, gen: str) -> float:
    """
    Fraction of lines that match exactly between reference and generated.
    Returns 0-1 score.
    """
    ref_lines = [l.strip() for l in ref.split("\n") if l.strip()]
    gen_lines = [l.strip() for l in gen.split("\n") if l.strip()]

    if not ref_lines and not gen_lines:
        return 1.0
    if not ref_lines or not gen_lines:
        return 0.0

    # Count matching lines
    matches = 0
    total = max(len(ref_lines), len(gen_lines))
    for i in range(min(len(ref_lines), len(gen_lines))):
        if ref_lines[i] == gen_lines[i]:
            matches += 1

    return matches / total


def _get_command_type(command: str) -> str:
    """Extract the base command name for grouping."""
    cmd = command.strip().split()[0] if command.strip() else "unknown"
    # Strip any path prefix
    cmd = cmd.split("/")[-1]
    return cmd


# =====================================================================
# Model loading (same as evaluate_model.py)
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
# Plotting
# =====================================================================

def generate_plots(results: dict, per_sample: list, output_dir: str):
    """Generate visualization plots for the evaluation results."""
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle("Structural Similarity Evaluation — PPO Best Model",
                 fontsize=16, fontweight="bold")

    # 1. Cosine similarity distribution (text vs structural vs combined)
    ax = axes[0, 0]
    data_cos = [
        [s["cosine_tfidf"] for s in per_sample],
        [s["cosine_structural"] for s in per_sample],
        [s["cosine_combined"] for s in per_sample],
    ]
    bp = ax.boxplot(data_cos, tick_labels=["TF-IDF", "Structural", "Combined"],
                    patch_artist=True)
    colors = ["#4CAF50", "#2196F3", "#FF9800"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_title("Cosine Similarity Distribution")
    ax.set_ylabel("Score")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(axis="y", alpha=0.3)

    # 2. BERTScore distribution
    ax = axes[0, 1]
    data_bert = [
        [s["bertscore_precision"] for s in per_sample],
        [s["bertscore_recall"] for s in per_sample],
        [s["bertscore_f1"] for s in per_sample],
    ]
    bp = ax.boxplot(data_bert, tick_labels=["Precision", "Recall", "F1"],
                    patch_artist=True)
    colors = ["#E91E63", "#9C27B0", "#673AB7"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_title("BERTScore Distribution")
    ax.set_ylabel("Score")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(axis="y", alpha=0.3)

    # 3. Exact match rates
    ax = axes[0, 2]
    em_data = results["metrics"]["exact_match"]
    bars = ax.bar(
        ["Strict", "Line-Level"],
        [em_data["strict_rate"], em_data["line_level_mean"]],
        color=["#FF5722", "#795548"],
        alpha=0.8,
    )
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                f"{h:.3f}", ha="center", va="bottom", fontweight="bold")
    ax.set_title("Exact Match Rates")
    ax.set_ylabel("Rate / Score")
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.3)

    # 4. Per-command-type exact match
    ax = axes[1, 0]
    cmd_em = results["metrics"]["exact_match"].get("per_command_type", {})
    if cmd_em:
        # Sort by count descending, take top 15
        sorted_cmds = sorted(cmd_em.items(), key=lambda x: x[1]["count"], reverse=True)[:15]
        cmd_names = [c[0] for c in sorted_cmds]
        cmd_rates = [c[1]["line_level_mean"] for c in sorted_cmds]
        cmd_counts = [c[1]["count"] for c in sorted_cmds]

        bar_colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(cmd_names)))
        bars = ax.barh(cmd_names, cmd_rates, color=bar_colors, alpha=0.8)
        # Add count annotations
        for i, (bar, cnt) in enumerate(zip(bars, cmd_counts)):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                    f"n={cnt}", va="center", fontsize=8)
        ax.set_title("Line-Level Match by Command Type (top 15)")
        ax.set_xlabel("Line-Level Exact Match")
        ax.set_xlim(0, 1.15)
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
    ax.grid(axis="x", alpha=0.3)

    # 5. Scatter: TFIDF Cosine vs BERTScore F1
    ax = axes[1, 1]
    cos_vals = [s["cosine_tfidf"] for s in per_sample]
    bert_vals = [s["bertscore_f1"] for s in per_sample]
    ax.scatter(cos_vals, bert_vals, alpha=0.5, s=20, c="#2196F3", edgecolors="none")
    ax.set_xlabel("TF-IDF Cosine Similarity")
    ax.set_ylabel("BERTScore F1")
    ax.set_title("TF-IDF Cosine vs BERTScore F1")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    # Add diagonal reference
    ax.plot([0, 1], [0, 1], "r--", alpha=0.3, label="y=x")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # 6. Structural feature comparison radar-style (as grouped bar)
    ax = axes[1, 2]
    struct_feats = results["metrics"]["structural_features"]
    feat_names = list(struct_feats["reference_mean"].keys())
    ref_vals = [struct_feats["reference_mean"][k] for k in feat_names]
    gen_vals = [struct_feats["generated_mean"][k] for k in feat_names]

    x = np.arange(len(feat_names))
    width = 0.35
    ax.bar(x - width / 2, ref_vals, width, label="Reference", color="#4CAF50", alpha=0.7)
    ax.bar(x + width / 2, gen_vals, width, label="Generated", color="#FF5722", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(feat_names, rotation=45, ha="right", fontsize=7)
    ax.set_title("Structural Features: Reference vs Generated")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plot_path = os.path.join(output_dir, "structural_eval_plots.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Plots saved to {plot_path}")


# =====================================================================
# Main evaluation
# =====================================================================

def evaluate(num_samples: int = 100, seed: int = 42, output_dir: str = "."):
    """Run the full structural similarity evaluation pipeline."""

    # --- Load dataset ---
    if not os.path.exists(DATASET_PATH):
        print(f"[!] Dataset not found at {DATASET_PATH}")
        sys.exit(1)
    samples = load_dataset(DATASET_PATH, num_samples, seed)

    # --- Load model ---
    model, tokenizer = load_model_and_tokenizer()

    # --- Prepare storage ---
    cos_tfidf_scores = []
    cos_struct_scores = []
    cos_combined_scores = []
    bertscore_p = []
    bertscore_r = []
    bertscore_f1 = []
    exact_strict = []
    exact_line = []
    per_sample_results = []

    # Per-command-type tracking
    cmd_type_results = defaultdict(lambda: {
        "strict_matches": 0, "line_scores": [], "count": 0
    })

    # Structural feature tracking
    all_ref_features = []
    all_gen_features = []

    # --- Generate outputs first (to enable batched BERTScore) ---
    total = len(samples)
    print(f"\n{'='*70}")
    print(f" Structural Similarity Evaluation — {total} samples")
    print(f"{'='*70}\n")

    references = []
    hypotheses = []
    commands = []
    latencies = []

    print("[Phase 1/3] Generating model outputs...")
    for idx, sample in enumerate(samples):
        cmd = sample["input"]
        ref_output = sample["output"]

        t0 = time.perf_counter()
        gen_output = generate_output(model, tokenizer, cmd)
        t1 = time.perf_counter()

        references.append(ref_output)
        hypotheses.append(gen_output)
        commands.append(cmd)
        latencies.append(t1 - t0)

        if (idx + 1) % 10 == 0 or idx == 0:
            print(f"  [{idx+1:3d}/{total}]  cmd={cmd[:40]:<40s}  "
                  f"latency={t1-t0:.2f}s  gen_len={len(gen_output)}")

    # --- Compute BERTScore in batch ---
    print("\n[Phase 2/3] Computing BERTScore (batched)...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bert_results = _compute_bertscore_batch(references, hypotheses, device=device)
    bertscore_p = bert_results["precision"]
    bertscore_r = bert_results["recall"]
    bertscore_f1 = bert_results["f1"]

    # --- Compute cosine + exact match per sample ---
    print("\n[Phase 3/3] Computing cosine similarity & exact match metrics...")
    for idx in range(total):
        ref = references[idx]
        gen = hypotheses[idx]
        cmd = commands[idx]
        cmd_type = _get_command_type(cmd)

        # Cosine similarities
        cos_t = _tfidf_cosine_similarity(ref, gen)
        cos_s = _structural_cosine_similarity(ref, gen)
        cos_c = _combined_cosine_similarity(ref, gen)
        cos_tfidf_scores.append(cos_t)
        cos_struct_scores.append(cos_s)
        cos_combined_scores.append(cos_c)

        # Extract structural features
        ref_feats = _extract_structural_features(ref)
        gen_feats = _extract_structural_features(gen)
        all_ref_features.append(ref_feats)
        all_gen_features.append(gen_feats)

        # Exact match
        em_strict = _exact_match_strict(ref, gen)
        em_line = _exact_match_line_level(ref, gen)
        exact_strict.append(em_strict)
        exact_line.append(em_line)

        # Per-command-type tracking
        cmd_type_results[cmd_type]["count"] += 1
        cmd_type_results[cmd_type]["strict_matches"] += int(em_strict)
        cmd_type_results[cmd_type]["line_scores"].append(em_line)

        per_sample_results.append({
            "command": cmd,
            "command_type": cmd_type,
            "reference": ref[:200],
            "generated": gen[:200],
            "cosine_tfidf": round(cos_t, 4),
            "cosine_structural": round(cos_s, 4),
            "cosine_combined": round(cos_c, 4),
            "bertscore_precision": round(bertscore_p[idx], 4),
            "bertscore_recall": round(bertscore_r[idx], 4),
            "bertscore_f1": round(bertscore_f1[idx], 4),
            "exact_match_strict": em_strict,
            "exact_match_line_level": round(em_line, 4),
            "latency_s": round(latencies[idx], 4),
        })

        if (idx + 1) % 25 == 0:
            print(f"  [{idx+1:3d}/{total}]  cos_t={cos_t:.3f}  cos_s={cos_s:.3f}  "
                  f"bert_f1={bertscore_f1[idx]:.3f}  em_strict={'Y' if em_strict else 'N'}  "
                  f"em_line={em_line:.3f}")

    # =================================================================
    # Aggregate structural features
    # =================================================================
    feat_keys = sorted(all_ref_features[0].keys())
    ref_feat_means = {k: float(np.mean([f[k] for f in all_ref_features])) for k in feat_keys}
    gen_feat_means = {k: float(np.mean([f[k] for f in all_gen_features])) for k in feat_keys}

    # =================================================================
    # Per-command-type aggregation
    # =================================================================
    per_cmd_type_agg = {}
    for cmd_type, data in cmd_type_results.items():
        per_cmd_type_agg[cmd_type] = {
            "count": data["count"],
            "strict_match_rate": round(data["strict_matches"] / max(data["count"], 1), 4),
            "line_level_mean": round(float(np.mean(data["line_scores"])), 4),
        }

    # =================================================================
    # Build results
    # =================================================================
    results = {
        "num_samples": total,
        "model": MODEL_NAME,
        "adapter": ADAPTER_PATH,
        "metrics": {
            "cosine_similarity": {
                "tfidf": {
                    "mean": round(float(np.mean(cos_tfidf_scores)), 4),
                    "std": round(float(np.std(cos_tfidf_scores)), 4),
                    "min": round(float(np.min(cos_tfidf_scores)), 4),
                    "max": round(float(np.max(cos_tfidf_scores)), 4),
                },
                "structural": {
                    "mean": round(float(np.mean(cos_struct_scores)), 4),
                    "std": round(float(np.std(cos_struct_scores)), 4),
                    "min": round(float(np.min(cos_struct_scores)), 4),
                    "max": round(float(np.max(cos_struct_scores)), 4),
                },
                "combined": {
                    "mean": round(float(np.mean(cos_combined_scores)), 4),
                    "std": round(float(np.std(cos_combined_scores)), 4),
                    "min": round(float(np.min(cos_combined_scores)), 4),
                    "max": round(float(np.max(cos_combined_scores)), 4),
                },
            },
            "bertscore": {
                "precision": {
                    "mean": round(float(np.mean(bertscore_p)), 4),
                    "std": round(float(np.std(bertscore_p)), 4),
                    "min": round(float(np.min(bertscore_p)), 4),
                    "max": round(float(np.max(bertscore_p)), 4),
                },
                "recall": {
                    "mean": round(float(np.mean(bertscore_r)), 4),
                    "std": round(float(np.std(bertscore_r)), 4),
                    "min": round(float(np.min(bertscore_r)), 4),
                    "max": round(float(np.max(bertscore_r)), 4),
                },
                "f1": {
                    "mean": round(float(np.mean(bertscore_f1)), 4),
                    "std": round(float(np.std(bertscore_f1)), 4),
                    "min": round(float(np.min(bertscore_f1)), 4),
                    "max": round(float(np.max(bertscore_f1)), 4),
                },
            },
            "exact_match": {
                "strict_rate": round(float(np.mean(exact_strict)), 4),
                "line_level_mean": round(float(np.mean(exact_line)), 4),
                "line_level_std": round(float(np.std(exact_line)), 4),
                "per_command_type": per_cmd_type_agg,
            },
            "structural_features": {
                "reference_mean": {k: round(v, 4) for k, v in ref_feat_means.items()},
                "generated_mean": {k: round(v, 4) for k, v in gen_feat_means.items()},
            },
        },
        "per_sample": per_sample_results,
    }

    # =================================================================
    # Print summary table
    # =================================================================
    print(f"\n{'='*70}")
    print(f" STRUCTURAL SIMILARITY EVALUATION RESULTS")
    print(f"{'='*70}")
    print(f" Model:   {MODEL_NAME}")
    print(f" Adapter: {ADAPTER_PATH}")
    print(f" Samples: {total}")
    print(f"{'='*70}\n")

    print(f"{'Metric':<35s}  {'Mean':>8s}  {'Std':>8s}  {'Min':>8s}  {'Max':>8s}")
    print("-" * 75)

    m = results["metrics"]

    # Cosine
    for sub_name, sub_key in [("Cosine (TF-IDF)", "tfidf"),
                               ("Cosine (Structural)", "structural"),
                               ("Cosine (Combined)", "combined")]:
        d = m["cosine_similarity"][sub_key]
        print(f"  {sub_name:<33s}  {d['mean']:>8.4f}  {d['std']:>8.4f}  "
              f"{d['min']:>8.4f}  {d['max']:>8.4f}")

    print("-" * 75)

    # BERTScore
    for sub_name, sub_key in [("BERTScore Precision", "precision"),
                               ("BERTScore Recall", "recall"),
                               ("BERTScore F1", "f1")]:
        d = m["bertscore"][sub_key]
        print(f"  {sub_name:<33s}  {d['mean']:>8.4f}  {d['std']:>8.4f}  "
              f"{d['min']:>8.4f}  {d['max']:>8.4f}")

    print("-" * 75)

    # Exact match
    em = m["exact_match"]
    print(f"  {'Exact Match (Strict)':<33s}  {em['strict_rate']:>8.4f}")
    print(f"  {'Exact Match (Line-Level)':<33s}  {em['line_level_mean']:>8.4f}  "
          f"{em['line_level_std']:>8.4f}")

    print("-" * 75)

    # Per-command top 10
    print(f"\n  Per-Command-Type Exact Match (top 10 by count):")
    sorted_cmds = sorted(per_cmd_type_agg.items(),
                         key=lambda x: x[1]["count"], reverse=True)[:10]
    print(f"    {'Command':<20s}  {'Count':>6s}  {'Strict':>8s}  {'Line-Lvl':>8s}")
    for cmd_name, cmd_data in sorted_cmds:
        print(f"    {cmd_name:<20s}  {cmd_data['count']:>6d}  "
              f"{cmd_data['strict_match_rate']:>8.4f}  {cmd_data['line_level_mean']:>8.4f}")

    print(f"\n{'='*70}\n")

    # =================================================================
    # Save results
    # =================================================================
    json_path = os.path.join(output_dir, "structural_eval_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[✓] Results saved to {json_path}")

    # =================================================================
    # Generate plots
    # =================================================================
    generate_plots(results, per_sample_results, output_dir)

    return results


# =====================================================================
# Entry point
# =====================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Structural similarity evaluation of phi3_terminal_ppo_best"
    )
    parser.add_argument("--num_samples", type=int, default=100,
                        help="Number of dataset samples to evaluate (default: 100)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--output_dir", type=str, default=".",
                        help="Output directory for results & plots (default: current dir)")
    args = parser.parse_args()

    evaluate(num_samples=args.num_samples, seed=args.seed, output_dir=args.output_dir)
