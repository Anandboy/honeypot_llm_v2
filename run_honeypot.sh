#!/bin/bash
# Get the directory where the script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Activate environment
source venv/bin/activate

# Check if model/adapter exists
# Check if model/adapter exists
if [ ! -d "phi3_terminal_ppo_best" ]; then
    echo "Error: Adapter 'phi3_terminal_ppo_best' not found."
    exit 1
fi

# Run the honeypot
echo "Starting Honeypot on port 2222..."
python3 ssh_honeypot.py
