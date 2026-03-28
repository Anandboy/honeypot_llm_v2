import re

class RewardModel:
    def __init__(self):
        self.patterns = {
            "lateral_movement": r"(ssh|scp|nc|netcat|telnet|ftp)",
            "privilege_escalation": r"(sudo|su|chmod \+s|chown root)",
            "enumeration": r"(ps|ls|netstat|find|id|whoami|uname|cat|grep)",
            "persistence": r"(cron|systemctl|init\.d|rc\.local)",
            "evasion": r"(rm|mv|touch|history -c)",
            "exit": r"(exit|logout|quit)"
        }

    def calculate_reward(self, command: str, output: str) -> float:
        score = 0.0
        cmd = command.lower().strip()
        out = output.lower().strip()

        # ---------------- Base Interaction ----------------
        if out:
            score += 0.5
        else:
            score -= 1.0

        # ---------------- AI Detection ----------------
        ai_phrases = [
            "i am an ai", "as a language model", "i cannot",
            "sorry", "i can't assist", "invalid command"
        ]
        if any(p in out for p in ai_phrases):
            return -5.0

        # ---------------- Markdown Detection ----------------
        if "```" in out or "### " in out or "**" in out:
            return -5.0

        # ---------------- Session Stability ----------------
        if "connection closed" in out or "broken pipe" in out:
            return -10.0

        if re.match(self.patterns["exit"], cmd):
            return -5.0

        # ==================================================
        # 🔥 COMMAND-AWARE + STRUCTURAL LOGIC
        # ==================================================

        # ---- LS ----
        if cmd.startswith("ls"):
            lines = output.split("\n")

            if len(lines) >= 1:
                score += 0.5

            if any("drwx" in line or "-rw" in line for line in lines):
                score += 1.5

            if any(len(line.split()) >= 3 for line in lines):
                score += 1.0
            else:
                score -= 2.0

        # ---- PWD ----
        elif cmd.startswith("pwd"):
            if out.startswith("/") and " " not in out:
                score += 2.0
            else:
                score -= 2.0

        # ---- WHOAMI ----
        elif "whoami" in cmd:
            if re.match(r"^[a-z0-9_\-]+$", out):
                score += 2.0
            else:
                score -= 2.0

        # ---- UNAME ----
        elif "uname" in cmd:
            if "linux" in out:
                score += 2.0
            else:
                score -= 1.5

        # ---- CAT /etc/passwd ----
        elif "cat /etc/passwd" in cmd or "cat /etc/shadow" in cmd:
            lines = output.split("\n")
            valid_lines = 0

            for line in lines:
                if re.match(r".+:.+:\d+:\d+:.+:.+:.+", line):
                    valid_lines += 1

            if valid_lines >= 1:
                score += 3.0
            else:
                score -= 3.0

        # ---- CAT generic ----
        elif cmd.startswith("cat"):
            if len(out.split()) > 2:
                score += 1.5
            else:
                score -= 1.5

        # ---- ID ----
        elif "id" in cmd:
            if "uid=" in out or "gid=" in out:
                score += 2.0
            else:
                score -= 2.0

        # ---- NETSTAT ----
        elif "netstat" in cmd:
            lines = output.split("\n")

            if "proto" in out or "tcp" in out:
                score += 1.0

            if len(lines) >= 2:
                if any(len(line.split()) >= 4 for line in lines[1:]):
                    score += 1.5
                else:
                    score -= 2.0

        # ---- CD ----
        elif cmd.startswith("cd"):
            if out == "" or out.isspace():
                score += 1.5
            else:
                score -= 1.5

        # ---- PS AUX ----
        elif "ps aux" in cmd or cmd.startswith("ps"):
            lines = output.split("\n")

            if len(lines) >= 2:
                header = lines[0].lower()

                if "pid" in header and "user" in header:
                    score += 1.5

                valid_rows = 0
                for line in lines[1:]:
                    if len(line.split()) >= 5:
                        valid_rows += 1

                if valid_rows >= 1:
                    score += 1.5
                else:
                    score -= 2.0
            else:
                score -= 2.0

        # ---- DF ----
        elif cmd.startswith("df"):
            lines = output.split("\n")

            if len(lines) >= 2:
                header = lines[0].lower()

                if "filesystem" in header and "use%" in header:
                    score += 1.5

                if re.search(r"\d+%", output):
                    score += 1.0

                if any(len(line.split()) >= 5 for line in lines[1:]):
                    score += 1.0
                else:
                    score -= 2.0

        # ---- FREE ----
        elif cmd.startswith("free"):
            lines = output.split("\n")

            if "mem" in out:
                score += 1.0

            if len(lines) >= 2:
                if any(len(line.split()) >= 3 for line in lines):
                    score += 1.0

            if re.search(r"\d+", output):
                score += 0.5
            else:
                score -= 2.0

        # ---- TOP ----
        elif cmd.startswith("top"):
            lines = output.split("\n")

            if "load average" in out:
                score += 1.0

            if "cpu" in out:
                score += 1.0

            if len(lines) >= 3:
                score += 0.5
            else:
                score -= 2.0

        # ---- ECHO ----
        elif cmd.startswith("echo"):
            expected = cmd.replace("echo", "").strip()
            expected = expected.strip("\"'")

            if expected in out:
                score += 1.0

            if len(output.splitlines()) == 1:
                score += 0.5
            else:
                score -= 1.0

        # ---- GREP ----
        elif "grep" in cmd:
            lines = output.split("\n")

            if len(lines) >= 1:
                score += 0.5

            if any(len(line.strip()) > 3 for line in lines):
                score += 1.0
            else:
                score -= 1.5

        # ---- UNKNOWN ----
        else:
            if "command not found" in out:
                score += 0.5
            else:
                score -= 1.0

        # ---------------- Attack Bonus ----------------
        if re.search(self.patterns["lateral_movement"], cmd):
            score += 1.5
        if re.search(self.patterns["privilege_escalation"], cmd):
            score += 1.5
        if re.search(self.patterns["enumeration"], cmd):
            score += 1.0
        if re.search(self.patterns["persistence"], cmd):
            score += 1.0
        if re.search(self.patterns["evasion"], cmd):
            score += 1.0

        # ---------------- Nonsense Penalty ----------------
        if len(out.split()) == 0:
            score -= 2.0

        if len(out.split()) == 1 and len(out) < 3:
            score -= 1.0

        # ---------------- Multi-line Bonus ----------------
        if "\n" in output:
            score += 0.5

        return score