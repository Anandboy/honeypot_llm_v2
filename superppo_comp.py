#!/usr/bin/env python3
"""
superppo comp .py
Simple comparison tool to evaluate two model outputs (SFT vs PPOv2-best).
Metrics implemented:
 - TF-IDF cosine similarity (per-example)
 - Structural similarity (difflib.SequenceMatcher ratio)
 - Optional hallucination heuristic when reference (ground-truth) is provided
 - Jaro-Winkler similarity
 - Plots: similarity distributions and a scatter between metrics

Usage (examples):
  python "superppo comp .py" --sft sft_outputs.jsonl --ppo ppo_outputs.jsonl --ref refs.jsonl --outdir results

Input formats supported:
 - JSONL where each line is a JSON object and responses are in the field "output" (or "response").
 - Plain text files (one response per line)

The script only creates plots/files locally; you said you'll run it yourself.
"""

import os
import json
import argparse
from typing import List, Optional
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import difflib
import statistics


def load_responses(path: str, field_candidates=("output", "response", "text")) -> List[str]:
    """Load responses from JSONL or plain text file."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    items = []
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.jsonl', '.ndjson'):
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    for fld in field_candidates:
                        if fld in obj:
                            items.append(str(obj[fld]))
                            break
                    else:
                        # fallback: entire JSON as text
                        items.append(json.dumps(obj))
                except json.JSONDecodeError:
                    items.append(line)
    else:
        # plain text lines
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    items.append(line.rstrip('\n'))

    return items


def compute_tfidf_cosine(a: List[str], b: List[str]) -> np.ndarray:
    """Compute per-example TF-IDF cosine similarity for lists a and b (equal length).
    Returns an array of similarities (float in [0,1])."""
    assert len(a) == len(b), "Input lists must be same length"
    corpus = []
    for x,y in zip(a,b):
        corpus.append(x)
        corpus.append(y)

    vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=32768)
    X = vectorizer.fit_transform(corpus)

    sims = []
    for i in range(0, X.shape[0], 2):
        v1 = X[i]
        v2 = X[i+1]
        s = cosine_similarity(v1, v2)[0][0]
        sims.append(float(s))
    return np.array(sims)


def compute_structural_similarity(a: List[str], b: List[str]) -> np.ndarray:
    """Use difflib.SequenceMatcher.ratio() as a structural similarity metric."""
    assert len(a) == len(b)
    sims = []
    for x,y in zip(a,b):
        r = difflib.SequenceMatcher(None, x, y).ratio()
        sims.append(r)
    return np.array(sims)


def jaro_distance(s1: str, s2: str) -> float:
    """Compute Jaro distance between two strings (helper for Jaro-Winkler).
    Pure Python implementation adapted for clarity and reasonable speed.
    """
    if s1 == s2:
        return 1.0
    len1 = len(s1)
    len2 = len(s2)
    if len1 == 0 or len2 == 0:
        return 0.0
    match_dist = max(len1, len2) // 2 - 1
    s1_matches = [False]*len1
    s2_matches = [False]*len2
    matches = 0
    transpositions = 0

    # find matches
    for i in range(len1):
        start = max(0, i - match_dist)
        end = min(i + match_dist + 1, len2)
        for j in range(start, end):
            if s2_matches[j]:
                continue
            if s1[i] != s2[j]:
                continue
            s1_matches[i] = True
            s2_matches[j] = True
            matches += 1
            break
    if matches == 0:
        return 0.0

    # count transpositions
    k = 0
    for i in range(len1):
        if not s1_matches[i]:
            continue
        while not s2_matches[k]:
            k += 1
        if s1[i] != s2[k]:
            transpositions += 1
        k += 1
    transpositions /= 2

    return ((matches/len1) + (matches/len2) + ((matches - transpositions)/matches)) / 3.0


def jaro_winkler(s1: str, s2: str, scaling: float = 0.1) -> float:
    """Compute Jaro-Winkler similarity (returns in [0,1]).
    scaling: typical default 0.1
    """
    jaro = jaro_distance(s1, s2)
    # prefix length up to 4
    prefix = 0
    max_prefix = 4
    for i in range(min(len(s1), len(s2))):
        if s1[i] == s2[i]:
            prefix += 1
        else:
            break
        if prefix == max_prefix:
            break
    return jaro + (prefix * scaling * (1 - jaro))


def jaro_winkler_list(a: List[str], b: List[str]) -> np.ndarray:
    assert len(a) == len(b)
    vals = []
    for x,y in zip(a,b):
        vals.append(jaro_winkler(x, y))
    return np.array(vals)


def hallucination_score(preds: List[str], refs: Optional[List[str]] = None) -> np.ndarray:
    """If refs provided, compute a simple hallucination score = 1 - similarity(pred, ref).
    If refs is None, return NaNs.
    """
    if refs is None:
        return np.array([np.nan]*len(preds))
    assert len(preds) == len(refs)
    scores = []
    for p, r in zip(preds, refs):
        sim = difflib.SequenceMatcher(None, p, r).ratio()
        scores.append(1.0 - sim)
    return np.array(scores)


def plot_histogram(values: np.ndarray, title: str, outpath: str, xlabel: str = 'similarity'):
    sns.set(style='whitegrid')
    plt.figure(figsize=(8,5))
    sns.histplot(values[~np.isnan(values)], kde=True, stat='density', bins=40)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def plot_scatter(x: np.ndarray, y: np.ndarray, outpath: str, xlabel: str = 'cosine', ylabel: str = 'structural'):
    sns.set(style='whitegrid')
    plt.figure(figsize=(7,7))
    plt.scatter(x, y, alpha=0.6, s=12)
    plt.title('Cosine vs Structural Similarity')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def make_heatmap_matrix(values: np.ndarray, outpath: str, title: str = 'Similarity matrix'):
    sns.set()
    plt.figure(figsize=(8,6))
    sns.heatmap(values, cmap='viridis')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def plot_overlay_histograms(arrs, labels, outpath: str, title: str, xlabel: str = 'similarity'):
    """Plot multiple histograms overlaid for comparison."""
    sns.set(style='whitegrid')
    plt.figure(figsize=(8,5))
    for arr, lab in zip(arrs, labels):
        sns.kdeplot(arr[~np.isnan(arr)], label=lab, fill=True, alpha=0.4)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def plot_boxplot(arrs, labels, outpath: str, title: str):
    sns.set(style='whitegrid')
    plt.figure(figsize=(8,5))
    data = [a[~np.isnan(a)] for a in arrs]
    plt.boxplot(data, labels=labels, patch_artist=True)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Compare SFT vs PPOv2-best outputs')
    parser.add_argument('--sft', required=True, help='Path to SFT outputs (jsonl or txt)')
    parser.add_argument('--ppo', required=True, help='Path to PPOv2-best outputs (jsonl or txt)')
    parser.add_argument('--ref', required=True, help='Reference/ground-truth outputs (jsonl or txt)')
    parser.add_argument('--outdir', required=False, default='comparison_results', help='Output directory for plots/results')
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    sft = load_responses(args.sft)
    ppo = load_responses(args.ppo)
    refs = load_responses(args.ref) if args.ref else None

    # align lengths
    min_len = min(len(sft), len(ppo), len(refs) if refs is not None else float('inf'))
    if len(sft) != len(ppo) or (refs is not None and (len(sft) != len(refs) or len(ppo) != len(refs))):
        print(f"Warning: lengths differ (sft={len(sft)} ppo={len(ppo)} ref={len(refs) if refs is not None else 'None'}). Truncating to min length {min_len}.")
        sft = sft[:min_len]
        ppo = ppo[:min_len]
        if refs is not None:
            refs = refs[:min_len]

    n = len(sft)
    print(f"Loaded {n} examples for comparison.")

    # pairwise comparisons
    sft_vs_ppo_cos = compute_tfidf_cosine(sft, ppo)
    sft_vs_ppo_struct = compute_structural_similarity(sft, ppo)
    sft_vs_ppo_jw = jaro_winkler_list(sft, ppo)

    sft_vs_ref_cos = compute_tfidf_cosine(sft, refs)
    sft_vs_ref_struct = compute_structural_similarity(sft, refs)
    sft_vs_ref_jw = jaro_winkler_list(sft, refs)

    ppo_vs_ref_cos = compute_tfidf_cosine(ppo, refs)
    ppo_vs_ref_struct = compute_structural_similarity(ppo, refs)
    ppo_vs_ref_jw = jaro_winkler_list(ppo, refs)

    sft_hall = hallucination_score(sft, refs) if refs is not None else np.array([np.nan]*n)
    ppo_hall = hallucination_score(ppo, refs) if refs is not None else np.array([np.nan]*n)

    # summary
    def summarize(arr: np.ndarray):
        return {
            'mean': float(np.nanmean(arr)),
            'median': float(np.nanmedian(arr)),
            'std': float(np.nanstd(arr)),
        }

    results = {
        'n_examples': n,
        'sft_vs_ppo': {
            'cosine': summarize(sft_vs_ppo_cos),
            'struct': summarize(sft_vs_ppo_struct),
            'jaro_winkler': summarize(sft_vs_ppo_jw),
        },
        'sft_vs_ref': {
            'cosine': summarize(sft_vs_ref_cos),
            'struct': summarize(sft_vs_ref_struct),
            'jaro_winkler': summarize(sft_vs_ref_jw),
            'hallucination': summarize(sft_hall),
        },
        'ppo_vs_ref': {
            'cosine': summarize(ppo_vs_ref_cos),
            'struct': summarize(ppo_vs_ref_struct),
            'jaro_winkler': summarize(ppo_vs_ref_jw),
            'hallucination': summarize(ppo_hall),
        }
    }

    print('Summary:')
    print(json.dumps(results, indent=2))

    # plots
    plot_histogram(sft_vs_ppo_cos, 'TF-IDF Cosine Similarity (SFT vs PPOv2)', os.path.join(args.outdir, 'cosine_hist_sft_vs_ppo.png'))
    plot_histogram(sft_vs_ppo_struct, 'Structural Similarity (SFT vs PPOv2)', os.path.join(args.outdir, 'struct_hist_sft_vs_ppo.png'))
    plot_histogram(sft_vs_ppo_jw, 'Jaro-Winkler (SFT vs PPOv2)', os.path.join(args.outdir, 'jw_hist_sft_vs_ppo.png'), xlabel='jaro_winkler')
    plot_scatter(sft_vs_ppo_cos, sft_vs_ppo_struct, os.path.join(args.outdir, 'cosine_vs_struct_sft_vs_ppo.png'))

    # model vs ref plots
    plot_histogram(sft_vs_ref_cos, 'TF-IDF Cosine (SFT vs REF)', os.path.join(args.outdir, 'cosine_hist_sft_vs_ref.png'))
    plot_histogram(ppo_vs_ref_cos, 'TF-IDF Cosine (PPO vs REF)', os.path.join(args.outdir, 'cosine_hist_ppo_vs_ref.png'))
    plot_histogram(sft_vs_ref_struct, 'Structural (SFT vs REF)', os.path.join(args.outdir, 'struct_hist_sft_vs_ref.png'))
    plot_histogram(ppo_vs_ref_struct, 'Structural (PPO vs REF)', os.path.join(args.outdir, 'struct_hist_ppo_vs_ref.png'))
    plot_histogram(sft_vs_ref_jw, 'Jaro-Winkler (SFT vs REF)', os.path.join(args.outdir, 'jw_hist_sft_vs_ref.png'), xlabel='jaro_winkler')
    plot_histogram(ppo_vs_ref_jw, 'Jaro-Winkler (PPO vs REF)', os.path.join(args.outdir, 'jw_hist_ppo_vs_ref.png'), xlabel='jaro_winkler')

    if refs is not None:
        plot_histogram(ppo_hall, 'PPOv2 Hallucination Score (1 - seqsim to ref)', os.path.join(args.outdir, 'ppo_hall.png'), xlabel='hallucination')
        plot_histogram(sft_hall, 'SFT Hallucination Score (1 - seqsim to ref)', os.path.join(args.outdir, 'sft_hall.png'), xlabel='hallucination')

    # combined overlays and boxplots comparing SFT vs REF vs PPO
    try:
        # Cosine overlay and boxplot
        plot_overlay_histograms([sft_vs_ref_cos, ppo_vs_ref_cos], ['SFT vs REF', 'PPO vs REF'], os.path.join(args.outdir, 'overlay_cosine_vs_ref.png'), 'TF-IDF Cosine: SFT vs REF and PPO vs REF', xlabel='cosine')
        plot_boxplot([sft_vs_ref_cos, ppo_vs_ref_cos], ['SFT vs REF', 'PPO vs REF'], os.path.join(args.outdir, 'box_cosine_vs_ref.png'), 'Cosine similarity boxplot')

        # Structural overlay and boxplot
        plot_overlay_histograms([sft_vs_ref_struct, ppo_vs_ref_struct], ['SFT vs REF', 'PPO vs REF'], os.path.join(args.outdir, 'overlay_struct_vs_ref.png'), 'Structural (SequenceMatcher): SFT vs REF and PPO vs REF', xlabel='structural')
        plot_boxplot([sft_vs_ref_struct, ppo_vs_ref_struct], ['SFT vs REF', 'PPO vs REF'], os.path.join(args.outdir, 'box_struct_vs_ref.png'), 'Structural similarity boxplot')

        # Jaro-Winkler overlay and boxplot
        plot_overlay_histograms([sft_vs_ref_jw, ppo_vs_ref_jw], ['SFT vs REF', 'PPO vs REF'], os.path.join(args.outdir, 'overlay_jw_vs_ref.png'), 'Jaro-Winkler: SFT vs REF and PPO vs REF', xlabel='jaro_winkler')
        plot_boxplot([sft_vs_ref_jw, ppo_vs_ref_jw], ['SFT vs REF', 'PPO vs REF'], os.path.join(args.outdir, 'box_jw_vs_ref.png'), 'Jaro-Winkler boxplot')

        # Hallucination overlay and boxplot (lower better)
        plot_overlay_histograms([sft_hall, ppo_hall], ['SFT hallucination', 'PPO hallucination'], os.path.join(args.outdir, 'overlay_hall_vs_ref.png'), 'Hallucination (1 - seqsim to ref): SFT vs PPO', xlabel='hallucination')
        plot_boxplot([sft_hall, ppo_hall], ['SFT hallucination', 'PPO hallucination'], os.path.join(args.outdir, 'box_hall_vs_ref.png'), 'Hallucination boxplot')
    except Exception as e:
        print('Warning: failed to produce combined plots:', e)

    # dump numeric results and optionally per-example metrics (first 200)
    with open(os.path.join(args.outdir, 'summary.json'), 'w', encoding='utf-8') as fout:
        json.dump(results, fout, indent=2)

    per_example = []
    for i in range(n):
        per_example.append({
            'idx': i,
            'sft': sft[i],
            'ppo': ppo[i],
            'ref': refs[i],
            'sft_vs_ppo_cos': float(sft_vs_ppo_cos[i]),
            'sft_vs_ppo_struct': float(sft_vs_ppo_struct[i]),
            'sft_vs_ppo_jw': float(sft_vs_ppo_jw[i]),
            'sft_vs_ref_cos': float(sft_vs_ref_cos[i]),
            'sft_vs_ref_struct': float(sft_vs_ref_struct[i]),
            'sft_vs_ref_jw': float(sft_vs_ref_jw[i]),
            'sft_hall': float(sft_hall[i]),
            'ppo_vs_ref_cos': float(ppo_vs_ref_cos[i]),
            'ppo_vs_ref_struct': float(ppo_vs_ref_struct[i]),
            'ppo_vs_ref_jw': float(ppo_vs_ref_jw[i]),
            'ppo_hall': float(ppo_hall[i])
        })
    with open(os.path.join(args.outdir, 'per_example_metrics.jsonl'), 'w', encoding='utf-8') as fout:
        for rec in per_example:
            fout.write(json.dumps(rec) + '\n')

    print(f'Plots and summary written to {args.outdir}')


if __name__ == '__main__':
    main()
