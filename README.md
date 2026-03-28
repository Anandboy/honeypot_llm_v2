# Projecton Terminal: LLM-Based Adaptive Honeypot

A highly realistic, adaptive Linux terminal honeypot powered by fine-tuned Large Language Models (LLMs). This project uses Reinforcement Learning from AI Feedback (RLAIF) and PPO to simulate authentic attacker experiences, capture sophisticated threat intelligence, and provide a secure, air-gapped environment for research.

---

## 🚀 Key Features
- **Dynamic Response Generation**: Powered by a fine-tuned Microsoft Phi-3-mini model.
- **Adaptive Learning**: Uses PPO (Proximal Policy Optimization) to align model outputs with realistic terminal behaviors.
- **Security Guardrails**: Built-in regex and prompt-injection filters to prevent model jailbreaks.
- **Comprehensive Audit Logs**: Captures every command and detailed response for threat analysis.
- **Realistic Filesystem**: Pre-configured with a standard Ubuntu 22.04 LTS directory structure.

---

## 📋 Prerequisites
- **Hardware**: NVIDIA GPU (8GB+ VRAM recommended for 4-bit inference).
- **Software**:
  - Python 3.10 or higher.
  - CUDA Toolkit (compatible with your GPU).
  - Linux Environment (Ubuntu 20.04/22.04 preferred).

---

## 🛠️ Installation & Setup

1. **Clone the Repository**:
   ```bash
   git clone <repository-url>
   cd projecton_terminal
   ```

2. **Set up Virtual Environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Verify Model Loading**:
   Run the diagnostic script to ensure your GPU and CUDA are correctly configured:
   ```bash
   python3 test_model_load.py
   ```

---

## 🛡️ Running the Honeypot

To launch the SSH server and start capturing interactions:

1. **Start the Honeypot**:
   ```bash
   chmod +x run_honeypot.sh
   ./run_honeypot.sh
   ```
   *The server will start listening on `127.0.0.1` at port `2222` by default (configurable in `config.py`).*

2. **Accessing Logs**:
   - `audits.log`: High-level session logs.
   - `cmd_audits.log`: Detailed terminal interaction logs.
   - `data/interactions.jsonl`: Raw data captured for future training.

---

## 📊 Evaluation & Comparison

To compare different models (e.g., SFT vs PPO) or evaluate performance:

- **Comprehensive Comparison**:
  ```bash
  python3 compare_comprehensive.py
  ```
- **Visual Results**:
  Run the comparison suite to generate `comparison_latency.png` and `comparison_metrics.png`:
  ```bash
  python3 compare_models.py
  ```

---

## 🧠 Training Pipeline

If you wish to retrain or further fine-tune the models:

1. **Supervised Fine-Tuning (SFT)**:
   ```bash
   python3 train_terminal_llm.py
   ```
2. **PPO Iterations**:
   - **PPO v2**: `python3 train_ppo_v2.py`
   - **PPO Final (v3)**: `python3 train_ppo_v3.py`

---

## 📁 Project Structure

| File/Folder | Description |
| :--- | :--- |
| `ssh_honeypot.py` | Main SSH server entry point. |
| `llm_engine.py` | LLM reasoning and response logic. |
| `honeypot_core.py` | Terminal state and filesystem simulation. |
| `config.py` | Global configuration and security settings. |
| `reward_modeling.py` | Heuristic reward logic for PPO training. |
| `phi3_terminal_adapter/` | The base SFT model weights. |
| `phi3_terminal_ppo_final_best/` | The optimized PPO model weights. |

---

## ⚠️ Disclaimer
This project is for educational and research purposes only. Ensure you have the necessary permissions before deploying honeypots on public networks.
