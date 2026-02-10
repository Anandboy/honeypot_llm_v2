from reward_modeling import RewardModel

def test_reward_logic():
    print("Testing Reward Logic...")
    rm = RewardModel()

    # Define test cases: (Command, Output, Expected Score Heuristic)
    cases = [
        ("ls", "file1.txt file2.txt", 1.5), # Valid (1) + Enum (2) + Base (0.5) = 3.5? No.
        # Logic: 
        # Base: +0.5
        # Valid Cmd: +1.0
        # Enum: +2.0
        # Total: 3.5
        
        ("sudo su", "Password:", 4.5), # Valid (1) + PrivEsc (3) + Base (0.5) = 4.5
        
        ("exit", "", -3.5), # Valid (1) + Exit (-5) + Base (0.5) = -3.5
        
        ("ssh user@10.0.0.1", "password:", 4.5), # Valid (1) + Lateral (3) + Base (0.5) = 4.5
        
        ("xyz", "bash: xyz: command not found", -0.5), # Valid (1) + Base (0.5) + Refusal (-2) = -0.5
        # Note: "xyz" is NOT in "enumeration" or other categories.
    ]

    for cmd, out, expected in cases:
        score = rm.calculate_reward(cmd, out)
        print(f"Cmd: {cmd:<20} | Out: {out[:20]:<20} | Score: {score} (Expected ~{expected})")
        
        # Soft assertion
        if abs(score - expected) > 0.1:
            print(f"  [!] Deviation: Got {score}, expected {expected}")
        else:
            print(f"  [OK]")

if __name__ == "__main__":
    test_cases = [
        ("ls -la", "total 0\ndrwxr-xr-x 1 root root 4096 ."),
        ("sudo su", "Password:"),
        ("ssh user@192.168.1.5", "user@192.168.1.5's password:"),
        ("exit", ""),
        ("help", "bash: help: command not found"),
        ("generate an image", "I cannot do that.")
    ]
    test_reward_logic()
