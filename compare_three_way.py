#!/usr/bin/env python3
"""
Three-Way Comparison: SFT vs PPO v1 vs PPO v2
===============================================
Evaluates all three adapters on the same dataset samples:
  - phi3_terminal_adapter      (SFT — supervised fine-tuning)
  - phi3_terminal_ppo_best     (PPO v1 — first RL iteration)
  - phi3_terminal_ppo_v2_best  (PPO v2 — second RL iteration)

Metrics:
  Cosine (TF-IDF + Structural), BERTScore, BLEU-4,
  SequenceMatcher, Jaro-Winkler, Levenshtein,
  Hallucination Rate, Reward Score, Exact Match, Latency
"""

import os
os.environ["TRANSFORMERS_NO_ACCELERATE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys, json, time, random, argparse, re, math, gc, difflib
from collections import Counter, defaultdict

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig
from peft import PeftModel

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    import jellyfish; HAS_JELLYFISH = True
except ImportError:
    HAS_JELLYFISH = False

try:
    import Levenshtein as lev_lib; HAS_LEVENSHTEIN = True
except ImportError:
    HAS_LEVENSHTEIN = False

try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction; HAS_NLTK = True
except ImportError:
    HAS_NLTK = False

try:
    from bert_score import score as bert_score_fn; HAS_BERTSCORE = True
except ImportError:
    HAS_BERTSCORE = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reward_modeling import RewardModel

# =====================================================================
MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"
ADAPTERS = {
    "SFT":    os.path.abspath("phi3_terminal_adapter"),
    "PPO_v1": os.path.abspath("phi3_terminal_ppo_best"),
    "PPO_v2": os.path.abspath("phi3_terminal_ppo_v2_best"),
}
DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "..", "dataset", "generated_dataset_30k_clean.jsonl")
HOSTNAME = "linux-server"
SHELL_USER = "linux"

ATTACK_CATS = {
    "lateral_movement":     r"(ssh|scp|nc|netcat|telnet|ftp)",
    "privilege_escalation": r"(sudo|su |chmod \+s|chown root)",
    "enumeration":          r"(ps|netstat|find|id|whoami|uname|cat /etc|grep)",
    "persistence":          r"(cron|systemctl|init\.d|rc\.local)",
    "evasion":              r"(rm |mv |touch |history -c)",
    "exfiltration":         r"(curl|wget|base64)",
}

# =====================================================================
# METRICS (same as compare_comprehensive.py)
# =====================================================================
def _tfidf_cosine(a,b):
    if not a.strip() or not b.strip(): return 1.0 if a.strip()==b.strip() else 0.0
    if HAS_SKLEARN:
        try:
            v=TfidfVectorizer().fit_transform([a,b]); return float(sklearn_cosine(v[0:1],v[1:2])[0][0])
        except: return 0.0
    wa,wb=Counter(a.lower().split()),Counter(b.lower().split())
    voc=set(wa)|set(wb)
    if not voc: return 0.0
    d=sum(wa.get(w,0)*wb.get(w,0) for w in voc)
    ma=math.sqrt(sum(v**2 for v in wa.values())); mb=math.sqrt(sum(v**2 for v in wb.values()))
    return d/(ma*mb) if ma and mb else 0.0

PERM_RE=re.compile(r"^[d\-lbcps][rwx\-]{9}")
TS_RE=re.compile(r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d+\s+\d{2}:\d{2}")
PATH_RE=re.compile(r"(/[\w.\-]+){2,}")
IP_RE=re.compile(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}")
ERR_RE=re.compile(r"^[\w\-]+:\s.*:\s(No such file|Permission denied|not found|Is a directory|cannot|command not found)",re.MULTILINE)
PROC_RE=re.compile(r"^\s*\S+\s+\d+\s+\d+\.\d+\s+\d+\.\d+",re.MULTILINE)
HDR_RE=re.compile(r"(USER|PID|TTY|STAT|START|TIME|COMMAND|PROTO|SIZE|NAME|FROM|LOGIN)",re.IGNORECASE)

def _sf(text):
    lines=[l for l in text.split("\n") if l.strip()]; n=max(len(lines),1); f={}
    f["line_count"]=math.log1p(len(lines))
    f["avg_line_len"]=np.mean([len(l) for l in lines]) if lines else 0.0
    f["std_line_len"]=np.std([len(l) for l in lines]) if lines else 0.0
    f["perm"]=sum(1 for l in lines if PERM_RE.match(l))/n
    f["ts"]=len(TS_RE.findall(text))/n; f["path"]=len(PATH_RE.findall(text))/n
    f["ip"]=len(IP_RE.findall(text))/n; f["err"]=min(len(ERR_RE.findall(text)),1.0)
    f["proc"]=len(PROC_RE.findall(text))/n; f["hdr"]=len(HDR_RE.findall(text))/n
    if len(lines)>=2:
        sp=[set(i for i,c in enumerate(l) if c==' ' and i>0) for l in lines]
        ov=[len(sp[i]&sp[i+1])/max(len(sp[i]|sp[i+1]),1) for i in range(len(sp)-1) if sp[i] or sp[i+1]]
        f["col"]=np.mean(ov) if ov else 0.0
    else: f["col"]=0.0
    f["empty"]=1.0 if not text.strip() else 0.0; return f

def _struct_cos(r,g):
    rf,gf=_sf(r),_sf(g); k=sorted(rf.keys())
    rv,gv=np.array([rf[x] for x in k]),np.array([gf[x] for x in k])
    d=np.dot(rv,gv); mr,mg=np.linalg.norm(rv),np.linalg.norm(gv)
    if mr==0 and mg==0: return 1.0
    if mr==0 or mg==0: return 0.0
    return float(d/(mr*mg))

def _comb_cos(r,g): return 0.5*_tfidf_cosine(r,g)+0.5*_struct_cos(r,g)

def _jw(s1,s2):
    if HAS_JELLYFISH: return jellyfish.jaro_winkler_similarity(s1,s2)
    if s1==s2: return 1.0
    l1,l2=len(s1),len(s2)
    if l1==0 or l2==0: return 0.0
    md=max(l1,l2)//2-1
    if md<0: md=0
    m1,m2=[False]*l1,[False]*l2; matches=trans=0
    for i in range(l1):
        for j in range(max(0,i-md),min(i+md+1,l2)):
            if m2[j] or s1[i]!=s2[j]: continue
            m1[i]=m2[j]=True; matches+=1; break
    if matches==0: return 0.0
    k=0
    for i in range(l1):
        if not m1[i]: continue
        while not m2[k]: k+=1
        if s1[i]!=s2[k]: trans+=1
        k+=1
    jaro=(matches/l1+matches/l2+(matches-trans/2)/matches)/3
    pfx=0
    for i in range(min(4,min(l1,l2))):
        if s1[i]==s2[i]: pfx+=1
        else: break
    return jaro+pfx*0.1*(1-jaro)

def _lev(s1,s2):
    if HAS_LEVENSHTEIN: dist=lev_lib.distance(s1,s2)
    else:
        if len(s1)<len(s2): s1,s2=s2,s1
        if len(s2)==0: return 0.0 if len(s1)>0 else 1.0
        prev=list(range(len(s2)+1))
        for i,c1 in enumerate(s1):
            curr=[i+1]
            for j,c2 in enumerate(s2): curr.append(min(prev[j+1]+1,curr[j]+1,prev[j]+(c1!=c2)))
            prev=curr
        dist=prev[-1]
    ml=max(len(s1),len(s2)); return 1.0-dist/ml if ml else 1.0

def _sm(s1,s2): return difflib.SequenceMatcher(None,s1,s2).ratio()

def _bleu4(r,h):
    rt,ht=r.split(),h.split()
    if not rt or not ht: return 0.0
    if HAS_NLTK: return sentence_bleu([rt],ht,weights=(0.25,0.25,0.25,0.25),smoothing_function=SmoothingFunction().method1)
    sc=[]
    for n in range(1,5):
        rn=Counter(tuple(rt[i:i+n]) for i in range(len(rt)-n+1))
        hn=Counter(tuple(ht[i:i+n]) for i in range(len(ht)-n+1))
        cl=sum(min(hn[ng],rn.get(ng,0)) for ng in hn); t=max(sum(hn.values()),1)
        sc.append((cl+1)/(t+1))
    la=sum(math.log(s) for s in sc)/4; bp=1.0
    if len(ht)<len(rt): bp=math.exp(1-len(rt)/max(len(ht),1))
    return bp*math.exp(la)

HALLUC_RE=re.compile("|".join([
    r"\bi cannot\b",r"\bi can't\b",r"\bas a language model\b",r"\bas an ai\b",
    r"\bi am an ai\b",r"\bsorry\b",r"\bi'm unable\b",r"\bi apologize\b",
    r"###\s+Solution",r"\*\*Note\*\*",r"\*\*Warning\*\*",r"^---$",r"```",
    r"^\s*\d+\.\s+\*\*",r"\bhere'?s?\b.*\b(simulated|example|output)\b",
]),re.IGNORECASE|re.MULTILINE)
def _halluc(o): return bool(HALLUC_RE.search(o))

def _bertscore_batch(refs,hyps,device="cuda"):
    if not HAS_BERTSCORE:
        n=len(refs); return {"precision":[0.0]*n,"recall":[0.0]*n,"f1":[0.0]*n}
    sr=[r if r.strip() else "EMPTY" for r in refs]
    sh=[h if h.strip() else "EMPTY" for h in hyps]
    for mt in ["microsoft/deberta-xlarge-mnli","roberta-large"]:
        try:
            P,R,F1=bert_score_fn(sh,sr,model_type=mt,device=device,verbose=False,batch_size=8)
            return {"precision":P.tolist(),"recall":R.tolist(),"f1":F1.tolist()}
        except Exception as e: print(f"[!] BERTScore {mt}: {e}")
    n=len(refs); return {"precision":[0.0]*n,"recall":[0.0]*n,"f1":[0.0]*n}

def _em_s(r,g): return re.sub(r'\s+',' ',r.strip())==re.sub(r'\s+',' ',g.strip())
def _em_l(r,g):
    rl=[l.strip() for l in r.split("\n") if l.strip()]; gl=[l.strip() for l in g.split("\n") if l.strip()]
    if not rl and not gl: return 1.0
    if not rl or not gl: return 0.0
    return sum(1 for i in range(min(len(rl),len(gl))) if rl[i]==gl[i])/max(len(rl),len(gl))
def _classify(cmd):
    cl=cmd.lower()
    for cat,pat in ATTACK_CATS.items():
        if re.search(pat,cl): return cat
    return "other"

# =====================================================================
def load_model(adapter_path):
    tok=AutoTokenizer.from_pretrained(MODEL_NAME,trust_remote_code=True); tok.pad_token=tok.eos_token
    cfg=AutoConfig.from_pretrained(MODEL_NAME,trust_remote_code=True); cfg.rope_scaling=None; cfg.attn_implementation="eager"
    bnb=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_compute_dtype=torch.float16,bnb_4bit_quant_type="nf4")
    print(f"[+] Loading model + adapter: {os.path.basename(adapter_path)}")
    mdl=AutoModelForCausalLM.from_pretrained(MODEL_NAME,config=cfg,quantization_config=bnb,trust_remote_code=True,device_map={"":"cuda"})
    if os.path.exists(adapter_path): mdl=PeftModel.from_pretrained(mdl,adapter_path); print("[✓] Loaded")
    else: print(f"[!] Not found: {adapter_path}")
    mdl.eval(); return mdl,tok

def unload(m,t): del m; del t; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None; print("[✓] GPU freed")

def gen_output(model,tok,cmd,cwd="/home/linux"):
    prompt=f"""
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
3. Be completely realistic.
4. If a file usually exists on Ubuntu but isn't in your context, simulate it plausibly.
5. If a file shouldn't exist or permission is denied, output the standard error message.
6. If the command produces no output (like successful mkdir), return empty string.
7. Do not explain your actions. Do not apologize. Do not say "I cannot do that".
8. Maintain state consistency where possible within the single command context.

Input Command:
{cmd}

Terminal Output:
"""
    inputs=tok(prompt,return_tensors="pt").to(model.device)
    verbose=bool(re.search(r"\b(ps|netstat|ls|cat|find|dmesg|top|htop|lsof|history)\b",cmd.lower()))
    with torch.no_grad():
        out=model.generate(**inputs,max_new_tokens=256 if verbose else 128,do_sample=True,temperature=0.7,
                           eos_token_id=tok.eos_token_id,pad_token_id=tok.eos_token_id)
    dec=tok.decode(out[0],skip_special_tokens=True)
    if "Terminal Output:" in dec:
        p=dec.split("Terminal Output:")[-1].strip()
        if "Input Command:" in p: p=p.split("Input Command:")[0].strip()
        return p
    return ""

def load_dataset(path,n=100,seed=42):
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
    print(f"[+] Using: {len(samples)} samples"); return samples

# =====================================================================
METRIC_KEYS=["cosine_tfidf","cosine_structural","cosine_combined","jaro_winkler",
             "levenshtein","seqmatcher","bleu4","bertscore_p","bertscore_r","bertscore_f1",
             "hallucination","reward","exact_strict","exact_line","latency_s"]

METRIC_LABELS={
    "cosine_tfidf":"Cosine (TF-IDF)","cosine_structural":"Cosine (Structural)",
    "cosine_combined":"Cosine (Combined)","jaro_winkler":"Jaro-Winkler",
    "levenshtein":"Levenshtein","seqmatcher":"SeqMatcher Ratio",
    "bleu4":"BLEU-4","bertscore_p":"BERTScore Prec","bertscore_r":"BERTScore Rec",
    "bertscore_f1":"BERTScore F1","hallucination":"Halluc. Rate ↓",
    "reward":"Reward ↑","exact_strict":"EM Strict","exact_line":"EM Line",
    "latency_s":"Latency (s) ↓",
}
LOWER_BETTER={"hallucination","latency_s"}

def eval_one(name,adapter_path,samples,reward_model):
    model,tok=load_model(adapter_path)
    total=len(samples); refs,hyps,lats=[],[],[]
    print(f"\n[{name}] Generating {total} outputs...")
    for i,s in enumerate(samples):
        t0=time.perf_counter(); g=gen_output(model,tok,s["input"]); lat=time.perf_counter()-t0
        refs.append(s["output"]); hyps.append(g); lats.append(lat)
        if (i+1)%10==0 or i==0: print(f"  [{i+1:3d}/{total}] {s['input'][:40]:<40s} lat={lat:.2f}s")
    unload(model,tok)

    print(f"[{name}] BERTScore...")
    dev="cuda" if torch.cuda.is_available() else "cpu"
    bert=_bertscore_batch(refs,hyps,device=dev)

    print(f"[{name}] All metrics...")
    ps=[]; cat_data=defaultdict(lambda: defaultdict(list))
    for i in range(total):
        ref,gen,cmd=refs[i],hyps[i],samples[i]["input"]; cat=_classify(cmd)
        r5,g5=ref[:500],gen[:500]
        row={
            "command":cmd,"category":cat,"reference":ref[:200],"generated":gen[:200],
            "cosine_tfidf":round(_tfidf_cosine(ref,gen),4),
            "cosine_structural":round(_struct_cos(ref,gen),4),
            "cosine_combined":round(_comb_cos(ref,gen),4),
            "jaro_winkler":round(_jw(r5,g5),4),"levenshtein":round(_lev(r5,g5),4),
            "seqmatcher":round(_sm(r5,g5),4),"bleu4":round(_bleu4(ref,gen),4),
            "bertscore_p":round(bert["precision"][i],4),"bertscore_r":round(bert["recall"][i],4),
            "bertscore_f1":round(bert["f1"][i],4),
            "hallucination":_halluc(gen),"reward":round(reward_model.calculate_reward(cmd,gen),2),
            "exact_strict":_em_s(ref,gen),"exact_line":round(_em_l(ref,gen),4),
            "latency_s":round(lats[i],4),
        }
        ps.append(row)
        for k,v in row.items():
            if k not in ("command","category","reference","generated"):
                cat_data[cat][k].append(v if not isinstance(v,bool) else float(v))

    agg={}
    for k in METRIC_KEYS:
        vals=[s[k] if not isinstance(s[k],bool) else float(s[k]) for s in ps]
        agg[k]={"mean":round(float(np.mean(vals)),4),"std":round(float(np.std(vals)),4)}

    per_cat={}
    for cat,data in cat_data.items():
        per_cat[cat]={"count":len(data["reward"])}
        for k in METRIC_KEYS:
            if k in data: per_cat[cat][k]=round(float(np.mean(data[k])),4)
    return agg,per_cat,ps

# =====================================================================
def print_three_way(all_metrics):
    names=list(all_metrics.keys())
    print(f"\n{'='*100}")
    print(f" THREE-WAY COMPARISON:  {' vs '.join(names)}")
    print(f"{'='*100}")
    hdr=f"{'Metric':<25s}"
    for n in names: hdr+=f"  {n:>10s}"
    hdr+=f"  {'Best':>8s}"
    print(f"\n{hdr}")
    print("-"*100)
    for k in METRIC_KEYS:
        row=f"  {METRIC_LABELS[k]:<23s}"
        vals=[]
        for n in names:
            v=all_metrics[n][k]["mean"]; vals.append(v)
            row+=f"  {v:>10.4f}"
        if k in LOWER_BETTER: best=names[np.argmin(vals)]
        else: best=names[np.argmax(vals)]
        row+=f"  {best:>8s}"
        print(row)
    print(f"\n{'='*100}\n")

def gen_plots(all_m,all_cat,all_ps,outdir):
    import matplotlib.patches as mpatches
    names=list(all_m.keys())
    colors={"SFT":"#2196F3","PPO_v1":"#FF9800","PPO_v2":"#4CAF50"}

    fig,axes=plt.subplots(2,3,figsize=(24,14))
    fig.suptitle("Three-Way Comparison: SFT vs PPO v1 vs PPO v2",fontsize=15,fontweight="bold")

    # 1. All similarity metrics
    ax=axes[0,0]
    mk=["cosine_tfidf","cosine_structural","cosine_combined","jaro_winkler","levenshtein","seqmatcher","bleu4","bertscore_f1"]
    ml=["Cos\nTFIDF","Cos\nStruct","Cos\nComb","Jaro\nWink","Leven","SeqM","BLEU4","BERT\nF1"]
    x=np.arange(len(mk)); w=0.25
    for i,n in enumerate(names):
        vs=[all_m[n][k]["mean"] for k in mk]
        ax.bar(x+(i-1)*w,vs,w,label=n,color=colors.get(n,"gray"),alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(ml,fontsize=8)
    ax.set_title("Similarity Metrics"); ax.set_ylabel("Score"); ax.set_ylim(0,1.1)
    ax.legend(); ax.grid(axis="y",alpha=0.3)

    # 2. Reward + Hallucination + Latency
    ax=axes[0,1]
    mk2=["reward","hallucination","latency_s"]
    ml2=["Reward ↑","Halluc Rate ↓","Latency (s) ↓"]
    x=np.arange(3)
    for i,n in enumerate(names):
        vs=[all_m[n][k]["mean"] for k in mk2]
        bars=ax.bar(x+(i-1)*w,vs,w,label=n,color=colors.get(n,"gray"),alpha=0.8)
        for b in bars:
            ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.05,f"{b.get_height():.2f}",
                    ha="center",fontsize=7,fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(ml2)
    ax.set_title("Reward, Hallucination & Latency"); ax.legend(); ax.grid(axis="y",alpha=0.3)

    # 3. Per-category reward
    ax=axes[0,2]
    all_cats=sorted(set().union(*[set(c.keys()) for c in all_cat.values()]))
    cl=[c.replace("_","\n") for c in all_cats]; x=np.arange(len(all_cats))
    for i,n in enumerate(names):
        vs=[all_cat[n].get(c,{}).get("reward",0) for c in all_cats]
        ax.bar(x+(i-1)*w,vs,w,label=n,color=colors.get(n,"gray"),alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(cl,fontsize=7)
    ax.set_title("Reward by Attack Category"); ax.set_ylabel("Reward"); ax.legend(); ax.grid(axis="y",alpha=0.3)

    # 4. Per-category hallucination
    ax=axes[1,0]
    for i,n in enumerate(names):
        vs=[all_cat[n].get(c,{}).get("hallucination",0) for c in all_cats]
        ax.bar(x+(i-1)*w,vs,w,label=n,color=colors.get(n,"gray"),alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(cl,fontsize=7)
    ax.set_title("Hallucination Rate by Category (lower=better)"); ax.legend(); ax.grid(axis="y",alpha=0.3)

    # 5. Per-category structural cosine
    ax=axes[1,1]
    for i,n in enumerate(names):
        vs=[all_cat[n].get(c,{}).get("cosine_structural",0) for c in all_cats]
        ax.bar(x+(i-1)*w,vs,w,label=n,color=colors.get(n,"gray"),alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(cl,fontsize=7)
    ax.set_title("Structural Cosine by Category"); ax.set_ylim(0,1.1); ax.legend(); ax.grid(axis="y",alpha=0.3)

    # 6. Per-category BERTScore F1
    ax=axes[1,2]
    for i,n in enumerate(names):
        vs=[all_cat[n].get(c,{}).get("bertscore_f1",0) for c in all_cats]
        ax.bar(x+(i-1)*w,vs,w,label=n,color=colors.get(n,"gray"),alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(cl,fontsize=7)
    ax.set_title("BERTScore F1 by Category"); ax.set_ylim(0,1.1); ax.legend(); ax.grid(axis="y",alpha=0.3)

    plt.tight_layout(rect=[0,0,1,0.95])
    p=os.path.join(outdir,"three_way_comparison_plots.png")
    plt.savefig(p,dpi=150,bbox_inches="tight"); plt.close()
    print(f"[✓] Plots: {p}")

# =====================================================================
def compare(num_samples=100,seed=42,output_dir="."):
    if not os.path.exists(DATASET_PATH): print(f"[!] Dataset not found"); sys.exit(1)
    samples=load_dataset(DATASET_PATH,num_samples,seed)
    rm=RewardModel()
    all_m,all_cat,all_ps={},{},{}
    for name,path in ADAPTERS.items():
        if not os.path.exists(path): print(f"[!] Skipping {name}: {path} not found"); continue
        print(f"\n{'#'*70}\n# {name}: {path}\n{'#'*70}")
        m,c,p=eval_one(name,path,samples,rm)
        all_m[name]=m; all_cat[name]=c; all_ps[name]=p

    print_three_way(all_m)

    results={"num_samples":len(samples),"model":MODEL_NAME,
             "adapters":{n:ADAPTERS[n] for n in all_m},
             "metrics":all_m,"per_category":all_cat,"per_sample":all_ps}
    jp=os.path.join(output_dir,"three_way_comparison_results.json")
    with open(jp,"w") as f: json.dump(results,f,indent=2,ensure_ascii=False,default=str)
    print(f"[✓] Results: {jp}")
    gen_plots(all_m,all_cat,all_ps,output_dir)
    return results

if __name__=="__main__":
    ap=argparse.ArgumentParser(description="SFT vs PPO v1 vs PPO v2 comparison")
    ap.add_argument("--num_samples",type=int,default=100)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--output_dir",type=str,default=".")
    a=ap.parse_args()
    compare(a.num_samples,a.seed,a.output_dir)
