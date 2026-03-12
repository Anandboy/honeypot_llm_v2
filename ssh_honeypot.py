# ssh_honeypot.py
import logging
from logging.handlers import RotatingFileHandler
import socket
import paramiko
import threading
import config
from honeypot_core import FakeFilesystem, ShellEmulator
from llm_engine import generate_terminal_output

# ==========================
# LOGGING SETUP
# ==========================
logging_format = logging.Formatter('%(message)s')

funnel_logger = logging.getLogger('FunnelLogger')
funnel_logger.setLevel(logging.INFO)
funnel_handler = RotatingFileHandler('audits.log', maxBytes=2000, backupCount=5)
funnel_handler.setFormatter(logging_format)
funnel_logger.addHandler(funnel_handler)

creds_logger = logging.getLogger('CredsLogger')
creds_logger.setLevel(logging.INFO)
creds_handler = RotatingFileHandler('cmd_audits.log', maxBytes=2000, backupCount=5)
creds_handler.setFormatter(logging_format)
creds_logger.addHandler(creds_handler)

import json
import datetime
import uuid
import os

class InteractionLogger:
    def __init__(self, filepath="data/interactions.jsonl"):
        if not os.path.exists("data"):
            os.makedirs("data")
        self.filepath = filepath
    
    def log(self, session_id, cwd, command, output):
        entry = {
            "session_id": session_id,
            "timestamp": str(datetime.datetime.now()),
            "cwd": cwd,
            "command": command,
            "output": output
        }
        try:
            with open(self.filepath, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception as e:
            print(f"Logging failed: {e}")

interaction_logger = InteractionLogger()

# ==========================
# SSH CONSTANTS
# ==========================
SSH_BANNER = 'SSH-2.0-MySSHServer_1.0'

try:
    host_key = paramiko.RSAKey(filename=config.SERVER_KEY_PATH, password=config.SERVER_KEY_PASSWORD)
except Exception as e:
    print(f"Error loading server key: {e}")
    print("Generating temporary key...")
    host_key = paramiko.RSAKey.generate(2048)


# ==========================
# SHELL EMULATION
# ==========================

def emulated_shell(channel, client_ip):
    # Instantiate isolated FS and Shell per session
    fs = FakeFilesystem()
    shell = ShellEmulator(fs)
    session_id = str(uuid.uuid4())
    
    def get_prompt():
        return f'{config.SHELL_USER}@{config.HOSTNAME}:{fs.cwd}$ '
    
    channel.send(get_prompt().encode())

    buffer = bytearray()
    cursor_pos = 0
    history = []
    history_index = 0
    esc_buffer = bytearray()
    suspended_jobs = []

    def refresh_line():
        prompt = get_prompt()
        # Move to start, write prompt + buffer, clear to end of line
        out = b'\r' + prompt.encode() + buffer + b'\x1b[K'
        # Move cursor back to the correct position
        back_steps = len(buffer) - cursor_pos
        if back_steps > 0:
            out += f'\x1b[{back_steps}D'.encode()
        channel.send(out)

    while True:
        try:
            char = channel.recv(1)
            if not char:
                break
        except:
            break

        # ======================
        # ESCAPE SEQUENCES
        # ======================
        if char == b'\x1b':  # ESC
            esc_buffer = bytearray(char)
            continue

        if esc_buffer:
            esc_buffer += char
            # History navigation
            if esc_buffer == b'\x1b[A': # Up
                if history:
                    history_index = max(0, history_index - 1)
                    buffer = bytearray(history[history_index].encode())
                    cursor_pos = len(buffer)
                    refresh_line()
                esc_buffer.clear()
                continue
            elif esc_buffer == b'\x1b[B': # Down
                if history:
                    history_index = min(len(history), history_index + 1)
                    if history_index < len(history):
                        buffer = bytearray(history[history_index].encode())
                    else:
                        buffer = bytearray()
                    cursor_pos = len(buffer)
                    refresh_line()
                esc_buffer.clear()
                continue
            # Cursor movement
            elif esc_buffer == b'\x1b[C': # Right
                if cursor_pos < len(buffer):
                    cursor_pos += 1
                    channel.send(b'\x1b[C')
                esc_buffer.clear()
                continue
            elif esc_buffer == b'\x1b[D': # Left
                if cursor_pos > 0:
                    cursor_pos -= 1
                    channel.send(b'\x1b[D')
                esc_buffer.clear()
                continue
            elif esc_buffer == b'\x1b[H' or esc_buffer == b'\x1b[1~': # Home
                cursor_pos = 0
                refresh_line()
                esc_buffer.clear()
                continue
            elif esc_buffer == b'\x1b[F' or esc_buffer == b'\x1b[4~': # End
                cursor_pos = len(buffer)
                refresh_line()
                esc_buffer.clear()
                continue
            elif esc_buffer == b'\x1b[3~': # Delete
                if cursor_pos < len(buffer):
                    buffer.pop(cursor_pos)
                    refresh_line()
                esc_buffer.clear()
                continue
            elif len(esc_buffer) > 3:
                esc_buffer.clear()
            continue

        # ======================
        # ENTER
        # ======================
        if char in (b'\r', b'\n'):
            channel.send(b'\r\n')
            command = buffer.decode(errors="ignore").strip()
            buffer.clear()
            cursor_pos = 0

            if command:
                history.append(command)
                history_index = len(history)

            if command == "exit":
                channel.send(b"logout\r\n")
                break

            # Logging
            creds_logger.info(f"{client_ip} | {command}")

            # Special handling for 'jobs'
            if command == "jobs":
                if suspended_jobs:
                    for idx, job in enumerate(suspended_jobs, 1):
                        channel.send(f"[{idx}]+  Stopped                 {job}\r\n".encode())
                refresh_line()
                continue

            # Process Command
            output, handled = shell.handle_command(command)
            if not handled:
                output = generate_terminal_output(command, cwd=fs.get_cwd())

            interaction_logger.log(
                session_id=session_id,
                cwd=fs.get_cwd(),
                command=command,
                output=output
            )

            if output:
                out_str = output.replace("\n", "\r\n")
                channel.send(out_str.encode() + b'\r\n')
            
            channel.send(get_prompt().encode())
            continue

        # ======================
        # TAB COMPLETION
        # ======================
        if char == b'\t':
            line_to_cursor = buffer.decode(errors="ignore")[:cursor_pos]
            parts = line_to_cursor.split()
            if not parts or line_to_cursor.endswith(" "):
                partial = ""
            else:
                partial = parts[-1]
            
            completions = fs.get_completions(partial)
            if len(completions) == 1:
                to_add = completions[0][len(partial):]
                buffer[cursor_pos:cursor_pos] = to_add.encode()
                cursor_pos += len(to_add)
                refresh_line()
            elif len(completions) > 1:
                channel.send(b'\r\n' + "  ".join(completions).encode() + b'\r\n')
                refresh_line()
            continue

        # ======================
        # BACKSPACE
        # ======================
        if char in (b'\x7f', b'\x08'):
            if cursor_pos > 0:
                buffer.pop(cursor_pos - 1)
                cursor_pos -= 1
                refresh_line()
            continue

        # ======================
        # CTRL+C (Interrupt)
        # ======================
        if char == b'\x03': # Ctrl+C
            channel.send(b'^C\r\n')
            buffer.clear()
            cursor_pos = 0
            channel.send(get_prompt().encode())
            continue

        # ======================
        # CTRL+Z (Suspend)
        # ======================
        if char == b'\x1a': # Ctrl+Z
            command = buffer.decode(errors="ignore").strip()
            if command:
                suspended_jobs.append(command)
                channel.send(f"\r\n[1]+  Stopped                 {command}\r\n".encode())
                buffer.clear()
                cursor_pos = 0
                channel.send(get_prompt().encode())
            continue

        # ======================
        # NORMAL CHAR
        # ======================
        if len(buffer) < 512:
            buffer[cursor_pos:cursor_pos] = char
            cursor_pos += 1
            if cursor_pos == len(buffer):
                channel.send(char) # Direct echo for end-of-line
            else:
                refresh_line() # Full refresh for middle-of-line insert


# ==========================
# SSH SERVER INTERFACE
# ==========================
class Server(paramiko.ServerInterface):
    def __init__(self, client_ip):
        self.event = threading.Event()
        self.client_ip = client_ip

    def check_channel_request(self, kind, chanid):
        if kind == 'session':
            return paramiko.OPEN_SUCCEEDED
        return paramiko.OPEN_FAILED_ADMINISTRATIVELY_PROHIBITED

    def get_allowed_auth(self):
        return "password"

    def check_auth_password(self, username, password):
        funnel_logger.info(f'Client {self.client_ip} attempted connection with username:{username}, password:{password}')
        creds_logger.info(f'{self.client_ip},{username},{password}')
        
        # Check against config credentials
        if username == config.FAKE_USERNAME and password == config.FAKE_PASSWORD:
            return paramiko.AUTH_SUCCESSFUL
        else:
            return paramiko.AUTH_FAILED

    def check_channel_shell_request(self, channel):
        self.event.set()
        return True

    def check_channel_pty_request(self, channel, term, width, height, pixelwidth, pixelheight, modes):
        return True

    def check_channel_exec_request(self, channel, command):
        return True

def client_handle(client, addr):
    client_ip = addr[0]
    print(f"{client_ip} has connected to the server")
    try:
        transport = paramiko.Transport(client)
        transport.local_version = SSH_BANNER
        server = Server(client_ip=client_ip)

        transport.add_server_key(host_key)
        transport.start_server(server=server)

        channel = transport.accept(100)
        if channel is None:
            print("No channel was opened.")
            return

        standard_banner = "Welcome to Ubuntu 22.04 LTS (GNU/Linux 5.15.0-91-generic x86_64)\r\n\r\n"
        channel.send(standard_banner)
        emulated_shell(channel, client_ip=client_ip)

    except Exception as error:
        print(f"Error handling client {client_ip}: {error}")
    finally:
        try:
            transport.close()
        except:
            pass

import signal
import sys

def ensure_port_free(port):
    import psutil
    import os
    for conn in psutil.net_connections(kind='inet'):
        if conn.laddr.port == port:
            pid = conn.pid
            if pid:
                try:
                    proc = psutil.Process(pid)
                    print(f"[*] Found existing process {pid} ({proc.name()}) on port {port}. Terminating...")
                    proc.terminate()
                    proc.wait(timeout=3)
                    print(f"[+] Process {pid} terminated.")
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.TimeoutExpired):
                    pass

def honeypot_server():
    # Attempt to free port if occupied
    try:
        ensure_port_free(config.SSH_PORT)
    except Exception as e:
        print(f"[!] Warning during port cleanup: {e}")

    socks = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    socks.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    
    try:
        socks.bind((config.SSH_HOST, config.SSH_PORT))
    except Exception as e:
        print(f"Bind failed: {e}")
        print("[!] Tip: If the address is still in use, wait a few seconds or use 'lsof -i :2222' to find the PID manually.")
        return

    socks.listen(100)
    print(f'SSH server is listening on {config.SSH_HOST}:{config.SSH_PORT}.')

    # Preload LLM Engine to reduce latency for first command
    print("[*] Preloading LLM Engine... (this may take a moment)")
    from llm_engine import engine
    engine.load_model()
    print("[+] LLM Engine loaded and ready.")

    def signal_handler(sig, frame):
        print("\n[!] Exiting gracefully...")
        socks.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)

    while True:
        try:
            client, addr = socks.accept()
            ssh_honeypot_thread = threading.Thread(target=client_handle, args=(client, addr))
            ssh_honeypot_thread.start()
        except Exception as error:
            print(f"Accept error: {error}")

if __name__ == "__main__":
    honeypot_server()