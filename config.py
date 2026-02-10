# config.py
import os

# ==========================
# SSH Server Configuration
# ==========================
SSH_HOST = "127.0.0.1"
SSH_PORT = 2222
SERVER_KEY_PATH = "server.key"
# In a real deployment, these should be loaded from env vars
SERVER_KEY_PASSWORD = os.getenv("SERVER_KEY_PASSWORD", "advay")

# Authentication Credentials (for the "fake" successful login)
FAKE_USERNAME = os.getenv("FAKE_USERNAME", "username")
FAKE_PASSWORD = os.getenv("FAKE_PASSWORD", "password")

# The user they appear to be inside the shell
SHELL_USER = "linux"
HOSTNAME = "linux-server"

# ==========================
# LLM Configuration
# ==========================
MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"
USE_LORA = True
LORA_PATH = os.path.abspath("phi3_terminal_ppo_best")

# Device configuration: "cpu", "cuda", or "auto"
# Device configuration: "cpu", "cuda", or "auto"
DEVICE = "cuda"

# Quantization configuration: "4bit", "8bit", or None
QUANTIZATION_TYPE = "4bit"

# ==========================
# Security & Safety
# ==========================
FORBIDDEN_PATTERNS = [
    # "&", "|", "&&", "||", # We might want to allow these for realism if we sanitize properly
    "rm -rf /", # Block only catastrophic commands
    # "bash", "sh", "python" # Maybe allow these but monitor? For now block to be safe.
]

# ==========================
# Fake Filesystem Initial State
# ==========================
DEFAULT_FS = {
    "/": {
        "bin": {
            "bash": "Binary file",
            "ls": "Binary file",
            "cat": "Binary file",
            "cp": "Binary file",
            "mv": "Binary file",
            "mkdir": "Binary file",
            "rm": "Binary file",
            "touch": "Binary file",
            "vi": "Binary file",
            "nano": "Binary file",
            "sudo": "Binary file",
        },
        "boot": {
            "vmlinuz": "Binary file",
            "grub": {
                "grub.cfg": "# GRUB configuration file"
            }
        },
        "dev": {
            "null": "Character device",
            "zero": "Character device",
            "random": "Character device",
        },
        "etc": {
            "passwd": "root:x:0:0:root:/root:/bin/bash\ncorpuser1:x:1000:1000::/home/corpuser1:/bin/bash\nlinux:x:1001:1001::/home/linux:/bin/bash",
            "shadow": "root:$6$.....:18652:0:99999:7:::\n",  # Permission denied usually
            "group": "root:x:0:\nsudo:x:27:linux\n",
            "hostname": HOSTNAME,
            "hosts": "127.0.0.1 localhost\n127.0.1.1 linux-server",
            "issue": "Ubuntu 22.04.3 LTS \\n \\l\n",
            "os-release": 'PRETTY_NAME="Ubuntu 22.04.3 LTS"\nNAME="Ubuntu"\nVERSION_ID="22.04"',
            "ssh": {
                "sshd_config": "# SSHD Config\nPort 22\nPermitRootLogin no\nPasswordAuthentication yes\n"
            },
            "environment": 'PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin"\n'
        },
        "home": {
            "corpuser1": {
                "notes.txt": "Remember to update the server."
            },
            SHELL_USER: {
                ".bash_history": "ls\nwhoami\nexit",
                ".ssh": {
                    "authorized_keys": "ssh-rsa AAAAB3NzaC1yc2E... user@local"
                },
                "projects": {},
                "Downloads": {},
                "Documents": {}
            }
        },
        "proc": {
            "cpuinfo": "model name : Intel(R) Xeon(R) CPU @ 2.30GHz\n",
            "meminfo": "MemTotal:        8174000 kB\n",
            "version": "Linux version 5.15.0-91-generic (buildd@lcy02-amd64-001) (gcc (Ubuntu 11.4.0-1ubuntu1~22.04) 11.4.0, GNU ld (GNU Binutils for Ubuntu) 2.38) #101-Ubuntu SMP Tue Nov 14 13:30:08 UTC 2023",
            "uptime": "321.45 1234.56"
        },
        "root": {
            ".bashrc": "# ~/.bashrc: executed by bash(1) for non-login shells.\n"
        },
        "tmp": {},
        "usr": {
            "bin": {
                "python3": "Binary file",
                "gcc": "Binary file"
            },
            "lib": {}
        },
        "var": {
            "log": {
                "auth.log": "Nov 14 13:30:08 linux-server sshd[1234]: Failed password for root from 10.0.0.5 port 55555 ssh2",
                "syslog": "Nov 14 13:30:08 linux-server systemd[1]: Started System Logging Service.",
                "kern.log": "Nov 14 13:30:01 linux-server kernel: [    0.000000] Linux version 5.15.0-91-generic"
            },
            "www": {
                "html": {
                    "index.html": "<html><body><h1>It works!</h1></body></html>"
                }
            }
        }
    }
}
