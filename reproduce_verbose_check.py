
import re

def check_verbose(command):
    # exact logic from llm_engine.py
    verbose_pattern = r"\b(ps|netstat|ls|cat|find|dmesg|top|htop|lsof|history)\b"
    is_verbose = bool(re.search(verbose_pattern, command.lower()))
    
    print(f"Command: '{command}'")
    print(f"  Is Verbose: {is_verbose}")
    print("-" * 20)

commands = [
    "ls -la /etc",
    "ls-la /etc",
    "psaux",
    "sudo ls -la",
    "cat /etc/passwd",
    "history",
    "echo hello",
    "lstool",  # Should be False
    "help",    # Should be False
    "netstat -an"
]

print("Verifying Regex Logic from llm_engine.py:")
for c in commands:
    check_verbose(c)
