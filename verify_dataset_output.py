
import json
import random
import sys
import os
import torch

# Ensure we can import llm_engine
sys.path.append(os.getcwd())

DATASET_PATH = "../dataset/generated_dataset_30k_clean.jsonl"

def load_dataset(path):
    commands = []
    if not os.path.exists(path):
        print(f"Error: Dataset not found at {path}")
        return []
    
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                data = json.loads(line)
                if "input" in data:
                    commands.append(data["input"])
            except:
                pass
    return commands

def verify_outputs():
    print("Importing llm_engine (this will trigger model loading and may take 30-60s)...")
    try:
        from llm_engine import generate_terminal_output, engine
    except ImportError:
        print("Error: Could not import llm_engine. Make sure you are in the projecton_terminal directory.")
        sys.exit(1)

    print(f"Loading dataset from {DATASET_PATH}...")
    all_commands = load_dataset(DATASET_PATH)
    if not all_commands:
        print("No commands loaded.")
        return

    # Filter for netstat commands
    netstat_cmds = [c for c in all_commands if "netstat" in c.lower()]
    other_cmds = [c for c in all_commands if "netstat" not in c.lower()]
    
    # Sample (Reduced for speed)
    sample_netstat = random.sample(netstat_cmds, min(1, len(netstat_cmds)))
    sample_other = random.sample(other_cmds, min(1, len(other_cmds)))
    
    print(f"Testing {len(sample_netstat)} netstat commands and {len(sample_other)} other commands.")
    print("-" * 60)
    
    # Preload model to catch GPU errors early
    try:
        engine.load_model()
    except RuntimeError as e:
        print(f"FATAL ERROR: Model load failed (likely GPU issue): {e}")
        return

    stats = {"netstat": [], "other": []}

    print("\n--- NETSTAT COMMANDS ---")
    for cmd in sample_netstat:
        print(f"Generating output for: {cmd}")
        output = generate_terminal_output(cmd)
        lines = output.splitlines()
        num_lines = len(lines)
        num_chars = len(output)
        stats["netstat"].append(num_lines)
        
        print(f"\nCommand: {cmd}")
        print(f"Length: {num_lines} lines, {num_chars} chars")
        if num_lines > 0:
            print("Preview (First 3 lines):")
            for l in lines[:3]:
                print(f"  {l}")
            if num_lines > 3:
                print("  ...")

    print("\n--- OTHER COMMANDS ---")
    for cmd in sample_other:
        output = generate_terminal_output(cmd)
        lines = output.splitlines()
        num_lines = len(lines)
        num_chars = len(output)
        stats["other"].append(num_lines)
        
        print(f"\nCommand: {cmd}")
        print(f"Length: {num_lines} lines, {num_chars} chars")
    
    # Summary
    avg_netstat = sum(stats["netstat"]) / len(stats["netstat"]) if stats["netstat"] else 0
    avg_other = sum(stats["other"]) / len(stats["other"]) if stats["other"] else 0
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Average NETSTAT Output Lines: {avg_netstat:.2f}")
    print(f"Average OTHER Command Output Lines: {avg_other:.2f}")
    
    if avg_netstat > 10:
         print("SUCCESS: Netstat commands are producing substantial output.")
    else:
         print("WARNING: Netstat commands might be too short.")

if __name__ == "__main__":
    verify_outputs()
