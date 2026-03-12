# test_engine.py
import sys
import os

# Add current directory to path
sys.path.append(os.getcwd())

from llm_engine import generate_terminal_output
import config

def test():
    print(f"Testing LLM Engine with model: {config.MODEL_NAME}")
    print(f"LoRA Path: {config.LORA_PATH}")
    
    commands = ["ls -la", "ls-la /etc", "ps aux", "netstat -tuln"]
    
    for command in commands:
        print(f"\nExecuting command: {command}")
        
        try:
            output = generate_terminal_output(command)
            print("\n--- Output ---")
            print(output)
            print("--------------\n")
            if output and len(output.splitlines()) > 1:
                print(f"SUCCESS: Engine returned multi-line output for {command}.")
            else:
                print(f"WARNING: Engine returned short or empty output for {command}.")
        except Exception as e:
            import traceback
            print(f"FAILURE: Engine failed for {command} with error: {e}")
            traceback.print_exc()

if __name__ == "__main__":
    test()
