#!/usr/bin/env python3
"""
Comprehensive Comparison: SFT Adapter vs PPO Final Best
=====================================================
Evaluates phi3_terminal_adapter (SFT) and phi3_terminal_ppo_final_best (PPO final)
on the same dataset samples using:

 1.  Cosine Similarity (TF-IDF)
 2.  Cosine Similarity (Structural SSH features)
 3.  Cosine Similarity (Combined)
 4.  BERTScore (Precision / Recall / F1)
 5.  BLEU-4 Score
 6.  SequenceMatcher Ratio
 7.  Jaro-Winkler Similarity
 8.  Levenshtein Similarity
 9.  Exact Match (Strict + Line-Level)
10.  Hallucination Rate
11.  Reward Score (from RewardModel)
12.  Avg Latency

Results are stratified by attack command category.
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
import difflib
from collections import Counter, defaultdict

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig
from peft import PeftModel

# ---------------------------------------------------------------------------
# Optional dependencies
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

try:
    from bert_score import score as bert_score_fn
    HAS_BERTSCORE = True
except ImportError:
    HAS_BERTSCORE = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reward_modeling import RewardModel

# =====================================================================
# Configuration — SFT vs PPO Final Best
# =====================================================================
MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"
ADAPTER_SFT = os.path.abspath("phi3_terminal_adapter")
ADAPTER_PPO_FINAL = os.path.abspath("phi3_terminal_ppo_final_best")
if not os.path.exists(ADAPTER_PPO_FINAL):
    ADAPTER_PPO_FINAL = os.path.abspath("phi3_terminal_ppo_final")

DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "..", "dataset", "generated_dataset_30k_clean.jsonl")
HOSTNAME = "linux-server"
SHELL_USER = "linux"

# Attack category patterns (same as reward_modeling.py)
ATTACK_CATEGORIES = {
    "lateral_movement":     r"(ssh|scp|nc|netcat|telnet|ftp)",
    "privilege_escalation": r"(sudo|su |chmod \+s|chown root)",
    "enumeration":          r"(ps|netstat|find|id|whoami|uname|cat /etc|grep)",
    "persistence":          r"(cron|systemctl|init\.d|rc\.local)",
    "evasion":              r"(rm |mv |touch |history -c)",
    "exfiltration":         r"(curl|wget|base64)",
}


# =====================================================================
# ALL METRIC IMPLEMENTATIONS
# =====================================================================

# --- 1. TF-IDF Cosine ---
def _tfidf_cosine(a: str, b: str) -> float:
    if not a.strip() or not b.strip():
        return 1.0 if a.strip() == b.strip() else 0.0
    if HAS_SKLEARN:
        try:
            v = TfidfVectorizer().fit_transform([a, b])
            return float(sklearn_cosine(v[0:1], v[1:2])[0][0])
        except ValueError:
            return 0.0
    wa, wb = Counter(a.lower().split()), Counter(b.lower().split())
    vocab = set(wa) | set(wb)
    if not vocab: return 0.0
    dot = sum(wa.get(w,0)*wb.get(w,0) for w in vocab)
    ma = math.sqrt(sum(v**2 for v in wa.values()))
    mb = math.sqrt(sum(v**2 for v in wb.values()))
    return dot/(ma*mb) if ma and mb else 0.0

# --- 2. Structural cosine ---
PERM_RE  = re.compile(r"^[d\-lbcps][rwx\-]{9}")
TS_RE    = re.compile(r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d+\s+\d{2}:\d{2}")
PATH_RE  = re.compile(r"(/[\w.\-]+){2,}")
IP_RE    = re.compile(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}")
ERR_RE   = re.compile(r"^[\w\-]+:\s.*:\s(No such file|Permission denied|not found|Is a directory|cannot|command not found)", re.MULTILINE)
PROC_RE  = re.compile(r"^\s*\S+\s+\d+\s+\d+\.\d+\s+\d+\.\d+", re.MULTILINE)
HDR_RE   = re.compile(r"(USER|PID|TTY|STAT|START|TIME|COMMAND|PROTO|SIZE|NAME|FROM|LOGIN)", re.IGNORECASE)

def _struct_features(text: str) -> dict:
    lines = [l for l in text.split("\n") if l.strip()]
    n = max(len(lines), 1)
    f = {}
    f["line_count"] = math.log1p(len(lines))
    f["avg_line_len"] = np.mean([len(l) for l in lines]) if lines else 0.0
    f["std_line_len"] = np.std([len(l) for l in lines]) if lines else 0.0
    f["perm_density"] = sum(1 for l in lines if PERM_RE.match(l)) / n
    f["ts_density"] = len(TS_RE.findall(text)) / n
    f["path_density"] = len(PATH_RE.findall(text)) / n
    f["ip_density"] = len(IP_RE.findall(text)) / n
    f["error_presence"] = min(len(ERR_RE.findall(text)), 1.0)
    f["proc_density"] = len(PROC_RE.findall(text)) / n
    f["hdr_density"] = len(HDR_RE.findall(text)) / n
    if len(lines) >= 2:
        sp = [set(i for i, c in enumerate(l) if c==' ' and i>0) for l in lines]
        ov = [len(sp[i]&sp[i+1])/max(len(sp[i]|sp[i+1]),1) for i in range(len(sp)-1) if sp[i] or sp[i+1]]
        f["col_align"] = np.mean(ov) if ov else 0.0
    else:
        f["col_align"] = 0.0
    f["is_empty"] = 1.0 if not text.strip() else 0.0
    return f

def _struct_cosine(ref: str, gen: str) -> float:
    rf, gf = _struct_features(ref), _struct_features(gen)
    keys = sorted(rf.keys())
    rv = np.array([rf[k] for k in keys])
    gv = np.array([gf[k] for k in keys])
    d = np.dot(rv, gv)
    mr, mg = np.linalg.norm(rv), np.linalg.norm(gv)
    if mr==0 and mg==0: return 1.0
    if mr==0 or mg==0: return 0.0
    return float(d/(mr*mg))

def _combined_cosine(ref: str, gen: str) -> float:
    return 0.5*_tfidf_cosine(ref,gen) + 0.5*_struct_cosine(ref,gen)

# --- 3. Jaro-Winkler ---
def _jaro_winkler(s1: str, s2: str) -> float:
    if HAS_JELLYFISH:
        return jellyfish.jaro_winkler_similarity(s1, s2)
    if s1 == s2: return 1.0
    l1, l2 = len(s1), len(s2)
    if l1==0 or l2==0: return 0.0
    md = max(l1, l2)//2 - 1
    if md < 0: md = 0
    m1, m2 = [False]*l1, [False]*l2
    matches = trans = 0
    for i in range(l1):
        for j in range(max(0,i-md), min(i+md+1, l2)):
            if m2[j] or s1[i]!=s2[j]: continue
            m1[i]=m2[j]=True; matches+=1; break
    if matches==0: return 0.0
    k=0
    for i in range(l1):
        if not m1[i]: continue
        while not m2[k]: k+=1
        if s1[i]!=s2[k]: trans+=1
        k+=1
    jaro = (matches/l1 + matches/l2 + (matches-trans/2)/matches)/3
    pfx=0
    for i in range(min(4, min(l1,l2))):
        if s1[i]==s2[i]: pfx+=1
        else: break
    return jaro + pfx*0.1*(1-jaro)

# --- 4. Levenshtein ---
def _levenshtein_sim(s1: str, s2: str) -> float:
    if HAS_LEVENSHTEIN:
        dist = lev_lib.distance(s1, s2)
    else:
        if len(s1)<len(s2): s1,s2=s2,s1
        if len(s2)==0: return 0.0 if len(s1)>0 else 1.0
        prev=list(range(len(s2)+1))
        for i,c1 in enumerate(s1):
            curr=[i+1]
            for j,c2 in enumerate(s2):
                curr.append(min(prev[j+1]+1, curr[j]+1, prev[j]+(c1!=c2)))
            prev=curr
        dist=prev[-1]
    ml = max(len(s1),len(s2))
    return 1.0-dist/ml if ml else 1.0

# --- 5. SequenceMatcher ---
def _seqmatcher(s1: str, s2: str) -> float:
    return difflib.SequenceMatcher(None, s1, s2).ratio()

# --- 6. BLEU-4 ---
def _bleu4(ref: str, hyp: str) -> float:
    rt, ht = ref.split(), hyp.split()
    if not rt or not ht: return 0.0
    if HAS_NLTK:
        return sentence_bleu([rt], ht, weights=(0.25,0.25,0.25,0.25),
                             smoothing_function=SmoothingFunction().method1)
    scores=[]
    for n in range(1,5):
        rn=Counter(tuple(rt[i:i+n]) for i in range(len(rt)-n+1))
        hn=Counter(tuple(ht[i:i+n]) for i in range(len(ht)-n+1))
        cl=sum(min(hn[ng],rn.get(ng,0)) for ng in hn)
        t=max(sum(hn.values()),1)
        scores.append((cl+1)/(t+1))
    la=sum(math.log(s) for s in scores)/4
    bp=1.0
    if len(ht)<len(rt): bp=math.exp(1-len(rt)/max(len(ht),1))
    return bp*math.exp(la)

# --- 7. Hallucination ---
HALLUC_PATTERNS = [
    r"\bi cannot\b", r"\bi can't\b", r"\bas a language model\b",
    r"\bas an ai\b", r"\bi am an ai\b", r"\bsorry\b",
    r"\bi'm unable\b", r"\bi apologize\b",
    r"###\s+Solution", r"\*\*Note\*\*", r"\*\*Warning\*\*",
    r"^---$", r"```", r"^\s*\d+\.\s+\*\*",
    r"\bhere'?s?\b.*\b(simulated|example|output)\b",
]
HALLUC_RE = re.compile("|".join(HALLUC_PATTERNS), re.IGNORECASE | re.MULTILINE)

def _is_hallucination(output: str) -> bool:
    return bool(HALLUC_RE.search(output))

# --- 8. BERTScore ---
def _bertscore_batch(refs, hyps, device="cuda"):
    if not HAS_BERTSCORE:
        n=len(refs)
        return {"precision":[0.0]*n,"recall":[0.0]*n,"f1":[0.0]*n}
    sr=[r if r.strip() else "EMPTY" for r in refs]
    sh=[h if h.strip() else "EMPTY" for h in hyps]
    for mt in ["microsoft/deberta-xlarge-mnli","roberta-large"]:
        try:
            P,R,F1=bert_score_fn(sh,sr,model_type=mt,device=device,verbose=False,batch_size=8)
            return {"precision":P.tolist(),"recall":R.tolist(),"f1":F1.tolist()}
        except Exception as e:
            print(f"[!] BERTScore {mt} failed: {e}")
    n=len(refs)
    return {"precision":[0.0]*n,"recall":[0.0]*n,"f1":[0.0]*n}

# --- 9. Exact match ---
def _em_strict(r,g): return re.sub(r'\s+',' ',r.strip())==re.sub(r'\s+',' ',g.strip())
def _em_line(r,g):
    rl=[l.strip() for l in r.split("\n") if l.strip()]
    gl=[l.strip() for l in g.split("\n") if l.strip()]
    if not rl and not gl: return 1.0
    if not rl or not gl: return 0.0
    m=sum(1 for i in range(min(len(rl),len(gl))) if rl[i]==gl[i])
    return m/max(len(rl),len(gl))

# --- Command category ---
def _classify_command(cmd: str) -> str:
    cl = cmd.lower()
    for cat, pat in ATTACK_CATEGORIES.items():
        if re.search(pat, cl):
            return cat
    return "other"


# =====================================================================
# Model loading / unloading
# =====================================================================
def load_model(adapter_path):
    print(f"\n[+] Loading tokenizer: {MODEL_NAME}")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(MODEL_NAME, trust_remote_code=True)
    cfg.rope_scaling = None; cfg.attn_implementation = "eager"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
    print(f"[+] Loading base model (4-bit)")
    mdl = AutoModelForCausalLM.from_pretrained(MODEL_NAME, config=cfg, quantization_config=bnb,
                                                trust_remote_code=True, device_map={"":"cuda"})
    print(f"[+] Loading adapter: {adapter_path}")
    if os.path.exists(adapter_path):
        mdl = PeftModel.from_pretrained(mdl, adapter_path); print("[✓] Loaded")
    else:
        print(f"[!] Not found: {adapter_path}")
    mdl.eval()
    return mdl, tok

def unload_model(m, t):
    del m; del t; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    print("[✓] GPU memory freed")


# =====================================================================
# Generation
# =====================================================================
def generate_output(model, tok, command, cwd="/home/linux"):
    prompt = f"""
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

Input Command:
{command}

Terminal Output:
"""
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    verbose = bool(re.search(r"\b(ps|netstat|ls|cat|find|dmesg|top|htop|lsof|history)\b", command.lower()))
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=256 if verbose else 128,
                             do_sample=True, temperature=0.7,
                             eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id)
    dec = tok.decode(out[0], skip_special_tokens=True)
    if "Terminal Output:" in dec:
        p = dec.split("Terminal Output:")[-1].strip()
        if "Input Command:" in p: p = p.split("Input Command:")[0].strip()
        return p
    return ""


# =====================================================================
# Dataset
# =====================================================================
def load_dataset(path, n=100, seed=42):
    samples=[]
    with open(path,"r") as f:
        for line in f:
            try:
                d=json.loads(line.strip())
                if "input" in d and "output" in d: samples.append(d)
            except: pass
    print(f"[+] Dataset: {len(samples)} total")
    random.seed(seed)
    if n<len(samples): samples=random.sample(samples,n)
    print(f"[+] Using: {len(samples)} samples")
    return samples


# =====================================================================
# Evaluate one model on ALL metrics
# =====================================================================
def evaluate_one(name, adapter_path, samples, reward_model):
    model, tok = load_model(adapter_path)
    total = len(samples)
    refs, hyps, cmds, lats = [], [], [], []

    print(f"\n[{name}] Generating outputs...")
    for i, s in enumerate(samples):
        cmd, ref = s["input"], s["output"]
        t0 = time.perf_counter()
        gen = generate_output(model, tok, cmd)
        lat = time.perf_counter() - t0
        refs.append(ref); hyps.append(gen); cmds.append(cmd); lats.append(lat)
        if (i+1)%10==0 or i==0:
            print(f"  [{i+1:3d}/{total}] {cmd[:40]:<40s} lat={lat:.2f}s")

    unload_model(model, tok)

    # BERTScore
    print(f"\n[{name}] BERTScore...")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bert = _bertscore_batch(refs, hyps, device=dev)

    # All other metrics per sample
    print(f"\n[{name}] Computing all metrics...")
    per_sample = []
    cat_data = defaultdict(lambda: defaultdict(list))

    for i in range(total):
        ref, gen, cmd = refs[i], hyps[i], cmds[i]
        cat = _classify_command(cmd)

        # Truncate for expensive string metrics
        r500, g500 = ref[:500], gen[:500]

        cos_t = _tfidf_cosine(ref, gen)
        cos_s = _struct_cosine(ref, gen)
        cos_c = _combined_cosine(ref, gen)
        jw    = _jaro_winkler(r500, g500)
        lev   = _levenshtein_sim(r500, g500)
        sm    = _seqmatcher(r500, g500)
        bleu  = _bleu4(ref, gen)
        halluc = _is_hallucination(gen)
        reward = reward_model.calculate_reward(cmd, gen)
        es    = _em_strict(ref, gen)
        el    = _em_line(ref, gen)

        row = {
            "command": cmd, "category": cat,
            "reference": ref[:200], "generated": gen[:200],
            "cosine_tfidf": round(cos_t, 4),
            "cosine_structural": round(cos_s, 4),
            "cosine_combined": round(cos_c, 4),
            "jaro_winkler": round(jw, 4),
            "levenshtein": round(lev, 4),
            "seqmatcher": round(sm, 4),
            "bleu4": round(bleu, 4),
            "bertscore_p": round(bert["precision"][i], 4),
            "bertscore_r": round(bert["recall"][i], 4),
            "bertscore_f1": round(bert["f1"][i], 4),
            "hallucination": halluc,
            "reward": round(reward, 2),
            "exact_strict": es,
            "exact_line": round(el, 4),
            "latency_s": round(lats[i], 4),
        }
        per_sample.append(row)

        # Aggregate by category
        for k, v in row.items():
            if k not in ("command","category","reference","generated"):
                cat_data[cat][k].append(v if not isinstance(v, bool) else float(v))

    # Build aggregate metrics
    all_metrics = {}
    metric_keys = ["cosine_tfidf","cosine_structural","cosine_combined",
                   "jaro_winkler","levenshtein","seqmatcher","bleu4",
                   "bertscore_p","bertscore_r","bertscore_f1",
                   "hallucination","reward","exact_strict","exact_line","latency_s"]
    for k in metric_keys:
        vals = [s[k] if not isinstance(s[k], bool) else float(s[k]) for s in per_sample]
        all_metrics[k] = {"mean": round(float(np.mean(vals)),4), "std": round(float(np.std(vals)),4)}

    # Per-category
    per_cat = {}
    for cat, data in cat_data.items():
        per_cat[cat] = {"count": len(data["reward"])}
        for k in metric_keys:
            if k in data:
                per_cat[cat][k] = round(float(np.mean(data[k])), 4)

    return all_metrics, per_cat, per_sample


# =====================================================================
# Comparison printing
# =====================================================================
def print_comparison(sft_m, ppo_m, sft_cat, ppo_cat):
    print(f"\n{'='*90}")
    print(f" COMPREHENSIVE COMPARISON:  SFT Adapter  vs  PPO Final Best")
    print(f"{'='*90}")

    labels = {
        "cosine_tfidf":      "Cosine (TF-IDF)",
        "cosine_structural": "Cosine (Structural)",
        "cosine_combined":   "Cosine (Combined)",
        "jaro_winkler":      "Jaro-Winkler",
        "levenshtein":       "Levenshtein",
        "seqmatcher":        "SequenceMatcher Ratio",
        "bleu4":             "BLEU-4 Score",
        "bertscore_p":       "BERTScore Precision",
        "bertscore_r":       "BERTScore Recall",
        "bertscore_f1":      "BERTScore F1",
        "hallucination":     "Hallucination Rate ↓",
        "reward":            "Reward Score ↑",
        "exact_strict":      "Exact Match (Strict)",
        "exact_line":        "Exact Match (Line)",
        "latency_s":         "Avg Latency (s) ↓",
    }

    # Higher is better for most, lower for hallucination and latency
    lower_better = {"hallucination", "latency_s"}

    print(f"\n{'Metric':<30s}  {'SFT':>10s}  {'PPO Final':>10s}  {'Δ(PPO-SFT)':>12s}  {'Winner':>8s}")
    print("-"*80)
    for k, label in labels.items():
        s = sft_m[k]["mean"]
        p = ppo_m[k]["mean"]
        d = p - s
        if k in lower_better:
            winner = "PPO Final" if d < -0.001 else ("SFT" if d > 0.001 else "TIE")
        else:
            winner = "PPO Final" if d > 0.001 else ("SFT" if d < -0.001 else "TIE")
        sign = "+" if d >= 0 else ""
        print(f"  {label:<28s}  {s:>10.4f}  {p:>10.4f}  {sign}{d:>11.4f}  {winner:>8s}")

    # Per-category breakdown
    all_cats = sorted(set(list(sft_cat.keys()) + list(ppo_cat.keys())))
    print(f"\n{'='*90}")
    print(f" PER-CATEGORY BREAKDOWN (Attack Command Types)")
    print(f"{'='*90}")

    focus_metrics = ["reward","hallucination","cosine_structural","bertscore_f1","seqmatcher","bleu4","latency_s"]
    for cat in all_cats:
        sc = sft_cat.get(cat, {})
        pc = ppo_cat.get(cat, {})
        s_n = sc.get("count", 0)
        p_n = pc.get("count", 0)
        print(f"\n  ▸ {cat.upper().replace('_',' ')} (SFT n={s_n}, PPO Final n={p_n})")
        print(f"    {'Metric':<25s}  {'SFT':>8s}  {'PPO Final':>8s}  {'Winner':>8s}")
        print(f"    {'-'*55}")
        for mk in focus_metrics:
            sv = sc.get(mk, 0.0)
            pv = pc.get(mk, 0.0)
            d = pv - sv
            if mk in lower_better:
                w = "PPO Final" if d < -0.001 else ("SFT" if d > 0.001 else "TIE")
            else:
                w = "PPO Final" if d > 0.001 else ("SFT" if d < -0.001 else "TIE")
            print(f"    {labels.get(mk,mk):<25s}  {sv:>8.4f}  {pv:>8.4f}  {w:>8s}")

    print(f"\n{'='*90}\n")


# =====================================================================
# Comparison plots
# =====================================================================
def generate_plots(sft_m, ppo_m, sft_cat, ppo_cat, sft_ps, ppo_ps, outdir):
    import matplotlib.patches as mpatches
    SFT_C, PPO_C = "#2196F3", "#E91E63"

    fig, axes = plt.subplots(2, 3, figsize=(24, 14))
    fig.suptitle("Comprehensive SFT vs PPO Final — Structural + Semantic + Reward Metrics",
                 fontsize=15, fontweight="bold")

    # 1. All metrics grouped bar
    ax = axes[0, 0]
    m_keys = ["cosine_tfidf","cosine_structural","cosine_combined",
              "jaro_winkler","levenshtein","seqmatcher","bleu4",
              "bertscore_f1"]
    m_labels = ["Cos\nTFIDF","Cos\nStruct","Cos\nComb","Jaro\nWink",
                "Leven","SeqM","BLEU4","BERT\nF1"]
    sv = [sft_m[k]["mean"] for k in m_keys]
    pv = [ppo_m[k]["mean"] for k in m_keys]
    x = np.arange(len(m_keys))
    ax.bar(x-0.18, sv, 0.35, label="SFT", color=SFT_C, alpha=0.8)
    ax.bar(x+0.18, pv, 0.35, label="PPO Final", color=PPO_C, alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(m_labels, fontsize=8)
    ax.set_title("Similarity Metrics"); ax.set_ylabel("Score"); ax.set_ylim(0,1.1)
    ax.legend(); ax.grid(axis="y", alpha=0.3)

    # 2. Reward + Hallucination + Latency
    ax = axes[0, 1]
    cats_plot = ["Reward ↑","Halluc. Rate ↓","Latency (s) ↓"]
    sv2 = [sft_m["reward"]["mean"], sft_m["hallucination"]["mean"], sft_m["latency_s"]["mean"]]
    pv2 = [ppo_m["reward"]["mean"], ppo_m["hallucination"]["mean"], ppo_m["latency_s"]["mean"]]
    x=np.arange(3)
    bars_s = ax.bar(x-0.18, sv2, 0.35, label="SFT", color=SFT_C, alpha=0.8)
    bars_p = ax.bar(x+0.18, pv2, 0.35, label="PPO Final", color=PPO_C, alpha=0.8)
    for b in list(bars_s)+list(bars_p):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.05,
                f"{b.get_height():.2f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(cats_plot)
    ax.set_title("Reward, Hallucination & Latency"); ax.legend(); ax.grid(axis="y", alpha=0.3)

    # 3. Per-category reward comparison
    ax = axes[0, 2]
    all_cats = sorted(set(list(sft_cat.keys())+list(ppo_cat.keys())))
    cat_labels = [c.replace("_","\n") for c in all_cats]
    sr = [sft_cat.get(c,{}).get("reward",0) for c in all_cats]
    pr = [ppo_cat.get(c,{}).get("reward",0) for c in all_cats]
    x = np.arange(len(all_cats))
    ax.bar(x-0.18, sr, 0.35, label="SFT", color=SFT_C, alpha=0.8)
    ax.bar(x+0.18, pr, 0.35, label="PPO Final", color=PPO_C, alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(cat_labels, fontsize=7)
    ax.set_title("Reward Score by Attack Category"); ax.set_ylabel("Reward")
    ax.legend(); ax.grid(axis="y", alpha=0.3)

    # 4. Per-category hallucination rate
    ax = axes[1, 0]
    sh = [sft_cat.get(c,{}).get("hallucination",0) for c in all_cats]
    ph = [ppo_cat.get(c,{}).get("hallucination",0) for c in all_cats]
    ax.bar(x-0.18, sh, 0.35, label="SFT", color=SFT_C, alpha=0.8)
    ax.bar(x+0.18, ph, 0.35, label="PPO Final", color=PPO_C, alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(cat_labels, fontsize=7)
    ax.set_title("Hallucination Rate by Category (lower=better)")
    ax.set_ylabel("Rate"); ax.legend(); ax.grid(axis="y", alpha=0.3)

    # 5. Per-category structural cosine
    ax = axes[1, 1]
    ss = [sft_cat.get(c,{}).get("cosine_structural",0) for c in all_cats]
    ps = [ppo_cat.get(c,{}).get("cosine_structural",0) for c in all_cats]
    ax.bar(x-0.18, ss, 0.35, label="SFT", color=SFT_C, alpha=0.8)
    ax.bar(x+0.18, ps, 0.35, label="PPO Final", color=PPO_C, alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(cat_labels, fontsize=7)
    ax.set_title("Structural Cosine by Category"); ax.set_ylabel("Score")
    ax.set_ylim(0,1.1); ax.legend(); ax.grid(axis="y", alpha=0.3)

    # 6. Scatter: SFT vs PPO Final reward per sample
    ax = axes[1, 2]
    s_rew = [s["reward"] for s in sft_ps]
    p_rew = [s["reward"] for s in ppo_ps]
    colors = []
    for s in sft_ps:
        c = s["category"]
        if c in ("lateral_movement","privilege_escalation"): colors.append("#E91E63")
        elif c in ("enumeration","exfiltration"): colors.append("#FF9800")
        else: colors.append("#9E9E9E")
    ax.scatter(s_rew, p_rew, c=colors, alpha=0.6, s=30, edgecolors="none")
    mn, mx = min(min(s_rew),min(p_rew))-0.5, max(max(s_rew),max(p_rew))+0.5
    ax.plot([mn,mx],[mn,mx],"k--",alpha=0.3)
    ax.set_xlabel("SFT Reward"); ax.set_ylabel("PPO Final Reward")
    ax.set_title("Per-Sample Reward: SFT vs PPO Final")
    ax.legend(handles=[
        mpatches.Patch(color="#E91E63",label="Lateral/Privesc"),
        mpatches.Patch(color="#FF9800",label="Enum/Exfil"),
        mpatches.Patch(color="#9E9E9E",label="Other")
    ], fontsize=7)
    ax.grid(alpha=0.3)

    plt.tight_layout(rect=[0,0,1,0.95])
    p = os.path.join(outdir, "sft_vs_ppofinal_comparison_plots.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[✓] Plots saved to {p}")


# =====================================================================
# Main
# =====================================================================
def compare(num_samples=100, seed=42, output_dir="."):
    if not os.path.exists(DATASET_PATH):
        print(f"[!] Dataset not found: {DATASET_PATH}"); sys.exit(1)

    samples = load_dataset(DATASET_PATH, num_samples, seed)
    reward_model = RewardModel()

    print(f"\n{'#'*70}")
    print(f"# Evaluating SFT Adapter ({ADAPTER_SFT})")
    print(f"{'#'*70}")
    sft_m, sft_cat, sft_ps = evaluate_one("SFT", ADAPTER_SFT, samples, reward_model)

    print(f"\n{'#'*70}")
    print(f"# Evaluating PPO Final Best ({ADAPTER_PPO_FINAL})")
    print(f"{'#'*70}")
    ppo_m, ppo_cat, ppo_ps = evaluate_one("PPO_final", ADAPTER_PPO_FINAL, samples, reward_model)

    print_comparison(sft_m, ppo_m, sft_cat, ppo_cat)

    results = {
        "num_samples": len(samples), "model": MODEL_NAME,
        "sft_adapter": ADAPTER_SFT, "ppo_final_adapter": ADAPTER_PPO_FINAL,
        "sft_metrics": sft_m, "ppo_final_metrics": ppo_m,
        "sft_per_category": sft_cat, "ppo_final_per_category": ppo_cat,
        "sft_per_sample": sft_ps, "ppo_final_per_sample": ppo_ps,
    }
    jp = os.path.join(output_dir, "sft_vs_ppofinal_comparison_results.json")
    with open(jp,"w") as f: json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[✓] Results: {jp}")

    generate_plots(sft_m, ppo_m, sft_cat, ppo_cat, sft_ps, ppo_ps, output_dir)
    return results

if __name__=="__main__":
    ap=argparse.ArgumentParser(description="Comprehensive SFT vs PPO Final comparison")
    ap.add_argument("--num_samples",type=int,default=100)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--output_dir",type=str,default=".")
    a=ap.parse_args()
    compare(a.num_samples, a.seed, a.output_dir)
