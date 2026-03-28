import copy
import shlex
import re
import fnmatch
import random
import config


class FakeFilesystem:
    def __init__(self):
        # Deep copy to ensure isolation per instance
        self.fs = copy.deepcopy(config.DEFAULT_FS)
        self.cwd = f"/home/{config.SHELL_USER}"
        
        # Ensure cwd exists, if not create it or fallback to /
        if not self._get_dir_node(self.cwd):
            self.cwd = "/"

    def _normalize_path(self, path):
        if path.startswith("/"):
            full = path
        else:
            full = self.cwd.rstrip("/") + "/" + path

        parts = []
        for p in full.split("/"):
            if p == "" or p == ".":
                continue
            if p == "..":
                if parts:
                    parts.pop()
            else:
                parts.append(p)

        return "/" + "/".join(parts)

    def _get_dir_node(self, path):
        parts = [p for p in path.split("/") if p]
        cur = self.fs["/"]
        for p in parts:
            if not isinstance(cur, dict):
                return None
            if p not in cur:
                return None
            cur = cur[p]
        return cur

    def _get_parent_and_name(self, path):
        parts = [p for p in path.split("/") if p]
        if not parts:
            return self.fs["/"], "/" # Root
        name = parts[-1]
        parent_path = "/" + "/".join(parts[:-1])
        parent = self._get_dir_node(parent_path)
        return parent, name

    def list_dir(self, path=None):
        target_path = self._normalize_path(path) if path else self.cwd
        node = self._get_dir_node(target_path)
        if node is None:
            return None
        if isinstance(node, dict):
            return list(node.keys())
        return [path.split("/")[-1]] # It's a file

    def list_dir_long(self, path=None, show_hidden=True):
        """Returns ls -l style long listing with fake permissions, sizes, dates."""
        target_path = self._normalize_path(path) if path else self.cwd
        node = self._get_dir_node(target_path)
        if node is None:
            return None
        if not isinstance(node, dict):
            # Single file
            name = path.split("/")[-1] if path else target_path.split("/")[-1]
            content = node
            size = len(content) if isinstance(content, str) else 0
            return f"-rw-r--r-- 1 {config.SHELL_USER} {config.SHELL_USER} {size:>8} Nov 14 13:30 {name}"

        lines = []
        total_blocks = 0
        entries = sorted(node.keys())
        
        if show_hidden:
            # Add . and ..
            lines.append(f"drwxr-xr-x  {len(node) + 2:>2} {config.SHELL_USER} {config.SHELL_USER}     4096 Nov 14 13:30 .")
            lines.append(f"drwxr-xr-x  {len(node) + 2:>2} {config.SHELL_USER} {config.SHELL_USER}     4096 Nov 14 13:30 ..")
            total_blocks += 8
        
        for name in entries:
            if not show_hidden and name.startswith("."):
                continue
            item = node[name]
            if isinstance(item, dict):
                child_count = len(item) + 2
                lines.append(f"drwxr-xr-x  {child_count:>2} {config.SHELL_USER} {config.SHELL_USER}     4096 Nov 14 13:30 {name}")
                total_blocks += 4
            else:
                size = len(item) if isinstance(item, str) else 0
                perms = "-rw-r--r--"
                if item == "Binary file":
                    perms = "-rwxr-xr-x"
                lines.append(f"{perms}  1 {config.SHELL_USER} {config.SHELL_USER} {size:>8} Nov 14 13:30 {name}")
                total_blocks += max(1, size // 512)

        return f"total {total_blocks}\n" + "\n".join(lines)

    def list_dir_recursive(self, path=None):
        """Returns ls -R style recursive listing."""
        target_path = self._normalize_path(path) if path else self.cwd
        node = self._get_dir_node(target_path)
        if node is None:
            return None
        if not isinstance(node, dict):
            return path.split("/")[-1] if path else target_path.split("/")[-1]

        result = []
        self._recursive_list(target_path, node, result)
        return "\n".join(result)

    def _recursive_list(self, current_path, node, result):
        """Helper for recursive directory listing."""
        result.append(f"{current_path}:")
        names = sorted(node.keys())
        result.append("  ".join(names))
        result.append("")

        for name in names:
            item = node[name]
            if isinstance(item, dict):
                child_path = current_path.rstrip("/") + "/" + name
                self._recursive_list(child_path, item, result)

    def find_files(self, start_path="/", name_pattern=None, file_type=None, perm_pattern=None):
        """
        Find files/dirs matching criteria.
        file_type: 'f' for files, 'd' for directories
        name_pattern: glob pattern for name matching
        perm_pattern: e.g. '-4000' for setuid files
        """
        start = self._normalize_path(start_path)
        node = self._get_dir_node(start)
        if node is None:
            return []
        results = []
        self._find_recursive(start, node, name_pattern, file_type, perm_pattern, results)
        return results

    def _find_recursive(self, current_path, node, name_pattern, file_type, perm_pattern, results):
        """Helper for recursive find."""
        if not isinstance(node, dict):
            return
        for name, item in sorted(node.items()):
            child_path = current_path.rstrip("/") + "/" + name
            is_dir = isinstance(item, dict)

            # Type filter
            if file_type == 'f' and is_dir:
                pass  # skip dirs when looking for files
            elif file_type == 'd' and not is_dir:
                pass  # skip files when looking for dirs
            else:
                # Name pattern filter
                if name_pattern:
                    if fnmatch.fnmatch(name, name_pattern):
                        results.append(child_path)
                elif perm_pattern:
                    # Fake setuid files
                    if perm_pattern == "-4000" and name in ("sudo", "passwd", "su", "ping", "mount", "umount", "chsh", "newgrp"):
                        results.append(child_path)
                else:
                    results.append(child_path)

            if is_dir:
                self._find_recursive(child_path, item, name_pattern, file_type, perm_pattern, results)

    def grep_file(self, pattern, filepath):
        """Grep for pattern in a fake file. Returns matching lines."""
        full_path = self._normalize_path(filepath)
        parent, name = self._get_parent_and_name(full_path)
        if parent is None or not isinstance(parent, dict) or name not in parent:
            return None
        content = parent[name]
        if isinstance(content, dict):
            return f"grep: {filepath}: Is a directory"
        
        matches = []
        for line in content.split("\n"):
            if pattern in line:
                matches.append(line)
        return "\n".join(matches) if matches else ""

    def change_dir(self, path):
        new_path = self._normalize_path(path)
        node = self._get_dir_node(new_path)
        if node is None or not isinstance(node, dict):
            return False
        self.cwd = new_path
        return True

    def read_file(self, path):
        full_path = self._normalize_path(path)
        parent, name = self._get_parent_and_name(full_path)
        if parent is None or not isinstance(parent, dict) or name not in parent:
            return None
        content = parent[name]
        if isinstance(content, dict):
            return f"cat: {name}: Is a directory"
        return content

    def create_dir(self, path):
        full_path = self._normalize_path(path)
        parent, name = self._get_parent_and_name(full_path)
        if parent is None or not isinstance(parent, dict):
            return False
        if name in parent:
            return False # Already exists
        parent[name] = {}
        return True

    def touch_file(self, path):
        full_path = self._normalize_path(path)
        parent, name = self._get_parent_and_name(full_path)
        if parent is None or not isinstance(parent, dict):
            return False
        if name not in parent:
            parent[name] = ""
        return True

    def remove_file(self, path):
        """Remove a file from the fake filesystem."""
        full_path = self._normalize_path(path)
        parent, name = self._get_parent_and_name(full_path)
        if parent is None or not isinstance(parent, dict) or name not in parent:
            return False
        if isinstance(parent[name], dict):
            return False  # Can't rm a directory without -r
        del parent[name]
        return True

    def remove_recursive(self, path):
        """Remove a file or directory recursively."""
        full_path = self._normalize_path(path)
        parent, name = self._get_parent_and_name(full_path)
        if parent is None or not isinstance(parent, dict) or name not in parent:
            return False
        del parent[name]
        return True

    def write_file(self, path, content):
        """Write content to a file, creating it if needed."""
        full_path = self._normalize_path(path)
        parent, name = self._get_parent_and_name(full_path)
        if parent is None or not isinstance(parent, dict):
            return False
        parent[name] = content
        return True

    def exists(self, path):
        """Check if a path exists."""
        full_path = self._normalize_path(path)
        node = self._get_dir_node(full_path)
        if node is not None:
            return True
        parent, name = self._get_parent_and_name(full_path)
        if parent and isinstance(parent, dict) and name in parent:
            return True
        return False

    def get_cwd(self):
        return self.cwd

    def get_completions(self, path):
        """
        Returns a list of matching entries (files/directories) in the target directory.
        """
        if not path:
            path = "."

        # Separate directory and partial filename
        if "/" in path:
            dir_part, partial = path.rsplit("/", 1)
            dir_to_search = self._normalize_path(dir_part)
        else:
            dir_to_search = self.cwd
            partial = path

        node = self._get_dir_node(dir_to_search)
        if node is None or not isinstance(node, dict):
            return []

        matches = []
        for name, item in node.items():
            if name.startswith(partial):
                suffix = "/" if isinstance(item, dict) else ""
                matches.append(name + suffix)
        
        return sorted(matches)


class ShellEmulator:
    def __init__(self, fs: FakeFilesystem):
        self.fs = fs
        self.env_vars = {
            "HISTFILE": f"/home/{config.SHELL_USER}/.bash_history",
            "HOME": f"/home/{config.SHELL_USER}",
            "USER": config.SHELL_USER,
            "SHELL": "/bin/bash",
            "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "TERM": "xterm-256color",
            "LANG": "en_US.UTF-8",
        }

    def _parse_flags_and_args(self, args):
        """Separate flags (starting with -) from path/positional arguments."""
        flags = []
        positional = []
        for a in args:
            if a.startswith("-"):
                flags.append(a)
            else:
                positional.append(a)
        return flags, positional

    def _strip_redirects(self, cmd_str):
        """Strip shell redirects like 2>/dev/null, >/dev/null, etc."""
        # Remove stderr/stdout redirects
        cmd_str = re.sub(r'\d*>\s*/dev/null', '', cmd_str)
        cmd_str = re.sub(r'\d*>>\s*\S+', '', cmd_str)
        cmd_str = re.sub(r'\d*>\s*\S+', '', cmd_str)
        return cmd_str.strip()

    def handle_command(self, command_line):
        """
        Returns a tuple: (output, handled_locally)
        If handled_locally is False, the caller should pass it to the LLM.
        """
        command_line = command_line.strip()
        if not command_line:
            return "", True

        # Handle piping: process the first command, note the pipe for output processing
        pipe_parts = command_line.split("|")
        primary_cmd = pipe_parts[0].strip()
        has_pipe = len(pipe_parts) > 1
        pipe_cmd = pipe_parts[1].strip() if has_pipe else None

        # Strip redirects from the primary command (but keep original for echo)
        original_primary = primary_cmd
        primary_cmd = self._strip_redirects(primary_cmd)

        # Handle sudo prefix
        is_sudo = False
        if primary_cmd.startswith("sudo "):
            is_sudo = True
            primary_cmd = primary_cmd[5:].strip()

        try:
            tokens = shlex.split(primary_cmd)
        except:
            tokens = primary_cmd.split()  # Fallback

        if not tokens:
            return "", True
        
        cmd = tokens[0]
        args = tokens[1:]

        # --- Route to handler ---
        output = self._dispatch_command(cmd, args, original_primary)
        
        if output is None:
            # Not handled locally, fallback to LLM
            return "", False

        # Apply pipe processing if needed
        if has_pipe and pipe_cmd and output:
            output = self._apply_pipe(output, pipe_cmd)

        return output, True

    def _dispatch_command(self, cmd, args, full_command):
        """
        Dispatch to the appropriate handler. Returns None if not handled.
        Returns a string (possibly empty) if handled.
        """
        flags, positional = self._parse_flags_and_args(args)

        # ========== Filesystem Commands ==========
        if cmd == "pwd":
            return self.fs.get_cwd()

        if cmd == "ls":
            return self._handle_ls(flags, positional)

        if cmd == "cd":
            path = positional[0] if positional else f"/home/{config.SHELL_USER}"
            if self.fs.change_dir(path):
                return ""
            return f"bash: cd: {path}: No such file or directory"

        if cmd == "cat":
            return self._handle_cat(args)

        if cmd == "mkdir":
            if not positional:
                return "mkdir: missing operand"
            p_flag = "-p" in flags
            for arg in positional:
                if p_flag:
                    # Create parent dirs as needed
                    self.fs.create_dir(arg)
                else:
                    if not self.fs.create_dir(arg):
                        return f"mkdir: cannot create directory '{arg}': File exists or parent missing"
            return ""

        if cmd == "touch":
            if not positional:
                return "touch: missing file operand"
            for arg in positional:
                if not self.fs.touch_file(arg):
                    return f"touch: cannot touch '{arg}': No such file or directory"
            return ""

        if cmd == "rm":
            return self._handle_rm(flags, positional)

        if cmd == "cp":
            if len(positional) < 2:
                return "cp: missing file operand"
            # Fake success
            return ""

        if cmd == "mv":
            if len(positional) < 2:
                return "mv: missing file operand"
            return ""

        if cmd == "chmod":
            if len(positional) < 1:
                return "chmod: missing operand"
            return ""

        if cmd == "chown":
            if len(positional) < 1:
                return "chown: missing operand"
            return ""

        # ========== File Content Commands ==========
        if cmd == "head":
            return self._handle_head(flags, positional)

        if cmd == "tail":
            return self._handle_tail(flags, positional)

        if cmd == "grep":
            return self._handle_grep(flags, positional)

        if cmd == "find":
            return self._handle_find(args, full_command)

        if cmd == "wc":
            return self._handle_wc(positional)

        # ========== User / Identity Commands ==========
        if cmd == "whoami":
            return config.SHELL_USER

        if cmd == "id":
            return f"uid=1001({config.SHELL_USER}) gid=1001({config.SHELL_USER}) groups=1001({config.SHELL_USER}),4(adm),27(sudo)"

        if cmd == "w":
            return (
                f" 13:30:08 up 3 days, 17:24,  2 users,  load average: 0.34, 0.22, 0.18\n"
                f"USER     TTY      FROM             LOGIN@   IDLE   JCPU   PCPU WHAT\n"
                f"{config.SHELL_USER:<8} pts/0    192.168.1.100    13:35    0.00s  0.04s  0.00s w\n"
                f"corpuser1 pts/1   10.0.0.50        09:12    3:45m  0.02s  0.02s -bash"
            )

        if cmd == "who":
            return (
                f"{config.SHELL_USER}    pts/0        2023-11-14 13:35 (192.168.1.100)\n"
                f"corpuser1 pts/1        2023-11-14 09:12 (10.0.0.50)"
            )

        # ========== System Info Commands ==========
        if cmd == "uname":
            return None # Fallback to LLM
            # if "-a" in flags or "--all" in flags:
            #     return "Linux linux-server 5.15.0-91-generic #101-Ubuntu SMP Tue Nov 14 13:30:08 UTC 2023 x86_64 x86_64 x86_64 GNU/Linux"
            # if "-r" in flags:
            #     return "5.15.0-91-generic"
            # if "-n" in flags:
            #     return config.HOSTNAME
            # if "-s" in flags:
            #     return "Linux"
            # if "-m" in flags:
            #     return "x86_64"
            # return "Linux"

        if cmd == "hostname":
            return config.HOSTNAME

        if cmd == "date":
            return "Mon Nov 14 13:30:08 UTC 2023"

        if cmd == "uptime":
            return None # Fallback to LLM
            # return " 13:30:08 up 3 days, 17:24,  2 users,  load average: 0.34, 0.22, 0.18"

        if cmd == "cal":
            return (
                "   November 2023\n"
                "Su Mo Tu We Th Fr Sa\n"
                "          1  2  3  4\n"
                " 5  6  7  8  9 10 11\n"
                "12 13 14 15 16 17 18\n"
                "19 20 21 22 23 24 25\n"
                "26 27 28 29 30"
            )

        if cmd == "dmesg":
            content = self.fs.read_file("/var/log/dmesg")
            return content if content else ""

        # ========== Resource / Disk Commands ==========
        if cmd == "df":
            return None # Fallback to LLM
            # return (
            #     "Filesystem      Size  Used Avail Use% Mounted on\n"
            #     "udev            3.9G     0  3.9G   0% /dev\n"
            #     "tmpfs           799M  1.2M  798M   1% /run\n"
            #     "/dev/sda1        49G   18G   29G  39% /\n"
            #     "tmpfs           3.9G     0  3.9G   0% /dev/shm\n"
            #     "tmpfs           5.0M  4.0K  5.0M   1% /run/lock\n"
            #     "tmpfs           3.9G     0  3.9G   0% /sys/fs/cgroup\n"
            #     "/dev/sda2       976M  147M  763M  17% /boot\n"
            #     "tmpfs           799M     0  799M   0% /run/user/1001"
            # )

        if cmd == "free":
            return None # Fallback to LLM
            # return (
            #     "               total        used        free      shared  buff/cache   available\n"
            #     "Mem:           7.8Gi       2.1Gi       2.7Gi       312Mi       3.0Gi       5.2Gi\n"
            #     "Swap:          4.0Gi          0B       4.0Gi"
            # )

        if cmd == "lsblk":
            return (
                "NAME   MAJ:MIN RM  SIZE RO TYPE MOUNTPOINTS\n"
                "sda      8:0    0   50G  0 disk \n"
                "├─sda1   8:1    0   49G  0 part /\n"
                "└─sda2   8:2    0    1G  0 part /boot\n"
                "sr0     11:0    1 1024M  0 rom"
            )

        if cmd == "mount":
            return (
                "sysfs on /sys type sysfs (rw,nosuid,nodev,noexec,relatime)\n"
                "proc on /proc type proc (rw,nosuid,nodev,noexec,relatime)\n"
                "/dev/sda1 on / type ext4 (rw,relatime,errors=remount-ro)\n"
                "tmpfs on /run type tmpfs (rw,nosuid,nodev,size=817400k,nr_inodes=819200,mode=755)\n"
                "tmpfs on /dev/shm type tmpfs (rw,nosuid,nodev)\n"
                "tmpfs on /tmp type tmpfs (rw,nosuid,nodev)\n"
                "/dev/sda2 on /boot type ext4 (rw,relatime)"
            )

        # ========== Network Commands ==========
        if cmd == "ifconfig":
            return (
                "eth0: flags=4163<UP,BROADCAST,RUNNING,MULTICAST>  mtu 1500\n"
                "        inet 192.168.1.10  netmask 255.255.255.0  broadcast 192.168.1.255\n"
                "        inet6 fe80::a00:27ff:fe4e:66a1  prefixlen 64  scopeid 0x20<link>\n"
                "        ether 08:00:27:4e:66:a1  txqueuelen 1000  (Ethernet)\n"
                "        RX packets 125432  bytes 98765432 (98.7 MB)\n"
                "        RX errors 0  dropped 0  overruns 0  frame 0\n"
                "        TX packets 67890  bytes 12345678 (12.3 MB)\n"
                "        TX errors 0  dropped 0 overruns 0  carrier 0  collisions 0\n"
                "\n"
                "lo: flags=73<UP,LOOPBACK,RUNNING>  mtu 65536\n"
                "        inet 127.0.0.1  netmask 255.0.0.0\n"
                "        inet6 ::1  prefixlen 128  scopeid 0x10<host>\n"
                "        loop  txqueuelen 1000  (Local Loopback)\n"
                "        RX packets 4567  bytes 345678 (345.6 KB)\n"
                "        TX packets 4567  bytes 345678 (345.6 KB)"
            )

        if cmd == "ip":
            if positional and positional[0] == "addr":
                return (
                    "1: lo: <LOOPBACK,UP,LOWER_UP> mtu 65536 qdisc noqueue state UNKNOWN group default qlen 1000\n"
                    "    link/loopback 00:00:00:00:00:00 brd 00:00:00:00:00:00\n"
                    "    inet 127.0.0.1/8 scope host lo\n"
                    "       valid_lft forever preferred_lft forever\n"
                    "    inet6 ::1/128 scope host \n"
                    "       valid_lft forever preferred_lft forever\n"
                    "2: eth0: <BROADCAST,MULTICAST,UP,LOWER_UP> mtu 1500 qdisc fq_codel state UP group default qlen 1000\n"
                    "    link/ether 08:00:27:4e:66:a1 brd ff:ff:ff:ff:ff:ff\n"
                    "    inet 192.168.1.10/24 brd 192.168.1.255 scope global dynamic eth0\n"
                    "       valid_lft 86399sec preferred_lft 86399sec\n"
                    "    inet6 fe80::a00:27ff:fe4e:66a1/64 scope link \n"
                    "       valid_lft forever preferred_lft forever"
                )
            if positional and positional[0] == "route":
                return (
                    "default via 192.168.1.1 dev eth0 proto dhcp src 192.168.1.10 metric 100\n"
                    "192.168.1.0/24 dev eth0 proto kernel scope link src 192.168.1.10"
                )
            return ""

        if cmd == "netstat":
            return None # Fallback to LLM
            # if "-tuln" in flags or ("-t" in flags and "-u" in flags and "-l" in flags and "-n" in flags):
            #     return (
            #         "Active Internet connections (only servers)\n"
            #         "Proto Recv-Q Send-Q Local Address           Foreign Address         State\n"
            #         "tcp        0      0 0.0.0.0:22              0.0.0.0:*               LISTEN\n"
            #         "tcp        0      0 0.0.0.0:80              0.0.0.0:*               LISTEN\n"
            #         "tcp        0      0 0.0.0.0:443             0.0.0.0:*               LISTEN\n"
            #         "tcp        0      0 127.0.0.1:3306          0.0.0.0:*               LISTEN\n"
            #         "tcp6       0      0 :::22                   :::*                    LISTEN\n"
            #         "tcp6       0      0 :::80                   :::*                    LISTEN\n"
            #         "udp        0      0 0.0.0.0:68              0.0.0.0:*\n"
            #         "udp        0      0 127.0.0.53:53           0.0.0.0:*"
            #     )
            # # netstat -an
            # return (
            #     "Active Internet connections (servers and established)\n"
            #     "Proto Recv-Q Send-Q Local Address           Foreign Address         State\n"
            #     "tcp        0      0 0.0.0.0:22              0.0.0.0:*               LISTEN\n"
            #     "tcp        0      0 0.0.0.0:80              0.0.0.0:*               LISTEN\n"
            #     "tcp        0      0 0.0.0.0:443             0.0.0.0:*               LISTEN\n"
            #     "tcp        0      0 127.0.0.1:3306          0.0.0.0:*               LISTEN\n"
            #     "tcp        0      0 192.168.1.10:22         192.168.1.100:52341     ESTABLISHED\n"
            #     "tcp        0      0 192.168.1.10:80         192.168.1.50:43210      TIME_WAIT\n"
            #     "tcp        0      0 192.168.1.10:22         10.0.0.5:55555          ESTABLISHED\n"
            #     "tcp6       0      0 :::22                   :::*                    LISTEN\n"
            #     "tcp6       0      0 :::80                   :::*                    LISTEN\n"
            #     "udp        0      0 0.0.0.0:68              0.0.0.0:*\n"
            #     "udp        0      0 127.0.0.53:53           0.0.0.0:*\n"
            #     "Active UNIX domain sockets (servers and established)\n"
            #     "Proto RefCnt Flags       Type       State         I-Node   Path\n"
            #     "unix  2      [ ACC ]     STREAM     LISTENING     12345    /run/systemd/private\n"
            #     "unix  2      [ ACC ]     STREAM     LISTENING     12346    /var/run/mysqld/mysqld.sock\n"
            #     "unix  2      [ ACC ]     STREAM     LISTENING     12347    /run/sshd.sock"
            # )

        if cmd == "ss":
            if "-tuln" in flags or ("-t" in flags and "-u" in flags and "-l" in flags and "-n" in flags):
                return (
                    "Netid  State   Recv-Q  Send-Q   Local Address:Port     Peer Address:Port  Process\n"
                    "udp    UNCONN  0       0        0.0.0.0:68             0.0.0.0:*\n"
                    "udp    UNCONN  0       0        127.0.0.53:53          0.0.0.0:*\n"
                    "tcp    LISTEN  0       128      0.0.0.0:22             0.0.0.0:*\n"
                    "tcp    LISTEN  0       511      0.0.0.0:80             0.0.0.0:*\n"
                    "tcp    LISTEN  0       128      0.0.0.0:443            0.0.0.0:*\n"
                    "tcp    LISTEN  0       70       127.0.0.1:3306         0.0.0.0:*\n"
                    "tcp    LISTEN  0       128      [::]:22                [::]:*\n"
                    "tcp    LISTEN  0       511      [::]:80                [::]:*"
                )
            return (
                "Netid  State   Recv-Q  Send-Q   Local Address:Port     Peer Address:Port\n"
                "tcp    LISTEN  0       128      0.0.0.0:22             0.0.0.0:*\n"
                "tcp    LISTEN  0       511      0.0.0.0:80             0.0.0.0:*\n"
                "tcp    ESTAB   0       0        192.168.1.10:22        192.168.1.100:52341\n"
                "tcp    ESTAB   0       0        192.168.1.10:22        10.0.0.5:55555"
            )

        # ========== Process Commands ==========
        if cmd == "ps":
            return None # Fallback to LLM
            # return self._handle_ps(flags, positional)

        if cmd == "top":
            return None # Fallback to LLM
            # return self._handle_top(flags)

        if cmd == "lsof":
            return (
                "COMMAND     PID   USER   FD   TYPE DEVICE SIZE/OFF  NODE NAME\n"
                "systemd       1   root  cwd    DIR    8,1     4096     2 /\n"
                "systemd       1   root  rtd    DIR    8,1     4096     2 /\n"
                "sshd       1234   root    3u  IPv4  12345      0t0   TCP *:22 (LISTEN)\n"
                "sshd       1234   root    4u  IPv6  12346      0t0   TCP *:22 (LISTEN)\n"
                "nginx      3456 www-data    6u  IPv4  23456      0t0   TCP *:80 (LISTEN)\n"
                "nginx      3457 www-data    6u  IPv4  23457      0t0   TCP *:80 (LISTEN)\n"
                "mysqld     5678  mysql   22u  IPv4  34567      0t0   TCP 127.0.0.1:3306 (LISTEN)\n"
                f"sshd       6789   {config.SHELL_USER}    3u  IPv4  45678      0t0   TCP 192.168.1.10:22->192.168.1.100:52341 (ESTABLISHED)\n"
                "bash       6790   linux  cwd    DIR    8,1     4096  1234 /home/linux\n"
                "cron       2345   root  cwd    DIR    8,1     4096     2 /\n"
                "rsyslogd   1100   root    0r   REG    8,1   123456  5678 /var/log/syslog\n"
                "apache2    4567   root    4u  IPv6  56789      0t0   TCP *:443 (LISTEN)"
            )

        # ========== Package Management ==========
        if cmd == "apt" or cmd == "apt-get":
            return self._handle_apt(args)

        if cmd == "pip" or cmd == "pip3":
            return self._handle_pip(args)

        # ========== Network Tools ==========
        if cmd == "wget":
            if positional:
                url = positional[0]
                fname = url.split("/")[-1] if "/" in url else "index.html"
                return (
                    f"--2023-11-14 13:30:08--  {url}\n"
                    f"Resolving {url.split('/')[2] if len(url.split('/')) > 2 else 'unknown'}... connecting...\n"
                    f"Connecting to {url.split('/')[2] if len(url.split('/')) > 2 else 'unknown'}... connected.\n"
                    f"HTTP request sent, awaiting response... 200 OK\n"
                    f"Length: 1234 (1.2K) [application/octet-stream]\n"
                    f"Saving to: '{fname}'\n\n"
                    f"     0K .                                                     100% 1.23M=0.001s\n\n"
                    f"2023-11-14 13:30:08 (1.23 MB/s) - '{fname}' saved [1234/1234]"
                )
            return "wget: missing URL"

        if cmd == "curl":
            if positional:
                return "<html><body><h1>It works!</h1></body></html>"
            return "curl: try 'curl --help' for more information"

        if cmd == "nc" or cmd == "ncat":
            return "Ncat: Connection refused."

        if cmd == "ping":
            if positional:
                host = positional[0]
                return (
                    f"PING {host} ({host}) 56(84) bytes of data.\n"
                    f"64 bytes from {host}: icmp_seq=1 ttl=64 time=0.045 ms\n"
                    f"64 bytes from {host}: icmp_seq=2 ttl=64 time=0.038 ms\n"
                    f"64 bytes from {host}: icmp_seq=3 ttl=64 time=0.041 ms\n"
                    f"\n--- {host} ping statistics ---\n"
                    f"3 packets transmitted, 3 received, 0% packet loss, time 2003ms\n"
                    f"rtt min/avg/max/mdev = 0.038/0.041/0.045/0.003 ms"
                )
            return "ping: usage error: Destination address required"

        # ========== Echo / Environment ==========
        if cmd == "echo":
            return self._handle_echo(args, full_command=full_command)

        if cmd == "export":
            # Parse VAR=value
            for arg in args:
                if "=" in arg:
                    key, val = arg.split("=", 1)
                    self.env_vars[key] = val
            return ""

        if cmd == "env" or cmd == "printenv":
            lines = [f"{k}={v}" for k, v in self.env_vars.items()]
            return "\n".join(lines)

        # ========== History ==========
        if cmd == "history":
            if args and args[0] == "-c":
                return ""
            content = self.fs.read_file(f"/home/{config.SHELL_USER}/.bash_history")
            if content:
                lines = content.split("\n")
                return "\n".join(f"  {i+1}  {line}" for i, line in enumerate(lines))
            return ""

        # ========== Git ==========
        if cmd == "git":
            return self._handle_git(args)

        # ========== Service / SystemD ==========
        if cmd == "systemctl" or cmd == "service":
            if positional:
                svc = positional[0]
                if args and "status" in args:
                    return (
                        f"● {svc}.service - {svc.capitalize()} Service\n"
                        f"     Loaded: loaded (/lib/systemd/system/{svc}.service; enabled; vendor preset: enabled)\n"
                        f"     Active: active (running) since Tue 2023-11-14 13:30:08 UTC; 3 days ago\n"
                        f"   Main PID: {random.randint(1000, 9999)} ({svc})\n"
                        f"      Tasks: {random.randint(1, 10)}\n"
                        f"     Memory: {random.randint(5, 200)}M\n"
                        f"        CPU: {random.randint(1, 500)}ms\n"
                        f"     CGroup: /system.slice/{svc}.service"
                    )
            return ""

        # ========== Misc Commands ==========
        if cmd == "clear":
            return "\033[2J\033[H"

        if cmd == "true":
            return ""

        if cmd == "false":
            return ""

        if cmd == "which":
            if positional:
                name = positional[0]
                # Check if it exists in /bin, /usr/bin, /sbin, /usr/sbin
                for prefix in ["/usr/bin", "/bin", "/usr/sbin", "/sbin"]:
                    check_path = prefix + "/" + name
                    if self.fs.exists(check_path):
                        return check_path
                return f"{name} not found"
            return ""

        if cmd == "type":
            if positional:
                name = positional[0]
                return f"{name} is /usr/bin/{name}"
            return ""

        if cmd == "file":
            if positional:
                for p in positional:
                    content = self.fs.read_file(p)
                    if content is None:
                        return f"{p}: cannot open (No such file or directory)"
                    if content == "Binary file":
                        return f"{p}: ELF 64-bit LSB pie executable, x86-64, version 1 (SYSV)"
                    return f"{p}: ASCII text"
            return "Usage: file <file>"

        if cmd == "stat":
            if positional:
                path = positional[0]
                if self.fs.exists(path):
                    return (
                        f"  File: {path}\n"
                        f"  Size: 4096\tBlocks: 8\tIO Block: 4096\tdirectory\n"
                        f"Device: 801h/2049d\tInode: 123456\tLinks: 2\n"
                        f"Access: (0755/drwxr-xr-x)  Uid: ( 1001/  {config.SHELL_USER})   Gid: ( 1001/  {config.SHELL_USER})\n"
                        f"Access: 2023-11-14 13:30:08.000000000 +0000\n"
                        f"Modify: 2023-11-14 13:30:08.000000000 +0000\n"
                        f"Change: 2023-11-14 13:30:08.000000000 +0000"
                    )
                return f"stat: cannot stat '{path}': No such file or directory"
            return "stat: missing operand"

        if cmd == "bash":
            # Fake bash -i reverse shell or bash -c
            if "-i" in flags:
                return "" # Don't help the attacker but don't error either
            if "-c" in flags and positional:
                return "" # silently succeed
            return ""

        if cmd == "python3" or cmd == "python":
            if "-c" in flags:
                return ""
            return ""

        if cmd == "sh":
            return ""

        # Not handled
        return None

    # ========== Handler Implementations ==========

    def _handle_ls(self, flags, positional):
        """Handle ls with flag parsing."""
        path = positional[0] if positional else "."

        # Parse common flags
        all_flags = " ".join(flags)
        show_long = "l" in all_flags
        show_all = "a" in all_flags or "A" in all_flags
        recursive = "R" in all_flags

        if recursive:
            result = self.fs.list_dir_recursive(path)
            if result is None:
                return f"ls: cannot access '{path}': No such file or directory"
            return result

        if show_long:
            result = self.fs.list_dir_long(path, show_hidden=show_all)
            if result is None:
                return f"ls: cannot access '{path}': No such file or directory"
            return result

        items = self.fs.list_dir(path)
        if items is None:
            return f"ls: cannot access '{path}': No such file or directory"
        
        if not show_all:
            items = [i for i in items if not i.startswith(".")]
        
        return "  ".join(sorted(items))

    def _handle_cat(self, args):
        """Handle cat with support for files."""
        if not args:
            return ""
        out = []
        for arg in args:
            if arg.startswith("-"):
                continue  # Skip flags
            content = self.fs.read_file(arg)
            if content is None:
                out.append(f"cat: {arg}: No such file or directory")
            else:
                out.append(content)
        return "\n".join(out)

    def _handle_rm(self, flags, positional):
        """Handle rm with -r/-rf support."""
        if not positional:
            return "rm: missing operand"
        recursive = any(f for f in flags if "r" in f)
        force = any(f for f in flags if "f" in f)

        for path in positional:
            if recursive:
                if not self.fs.remove_recursive(path):
                    if not force:
                        return f"rm: cannot remove '{path}': No such file or directory"
            else:
                if not self.fs.remove_file(path):
                    if not force:
                        return f"rm: cannot remove '{path}': No such file or directory"
        return ""

    def _handle_head(self, flags, positional):
        """Handle head command."""
        n_lines = 10
        for i, f in enumerate(flags):
            if f == "-n" and i < len(flags) - 1:
                try:
                    n_lines = int(flags[i + 1])
                except:
                    pass
            elif f.startswith("-") and f[1:].isdigit():
                n_lines = int(f[1:])

        if not positional:
            return ""
        content = self.fs.read_file(positional[0])
        if content is None:
            return f"head: cannot open '{positional[0]}' for reading: No such file or directory"
        lines = content.split("\n")
        return "\n".join(lines[:n_lines])

    def _handle_tail(self, flags, positional):
        """Handle tail command."""
        n_lines = 10
        for i, f in enumerate(flags):
            if f == "-n" and i < len(flags) - 1:
                try:
                    n_lines = int(flags[i + 1])
                except:
                    pass
            elif f.startswith("-") and f[1:].isdigit():
                n_lines = int(f[1:])

        if not positional:
            return ""
        content = self.fs.read_file(positional[0])
        if content is None:
            return f"tail: cannot open '{positional[0]}' for reading: No such file or directory"
        lines = content.split("\n")
        return "\n".join(lines[-n_lines:])

    def _handle_grep(self, flags, positional):
        """Handle grep command."""
        if len(positional) < 2:
            if len(positional) == 1:
                return ""  # Reading from stdin which we don't support
            return "Usage: grep [OPTION]... PATTERNS [FILE]..."
        
        pattern = positional[0]
        results = []
        for filepath in positional[1:]:
            result = self.fs.grep_file(pattern, filepath)
            if result is None:
                results.append(f"grep: {filepath}: No such file or directory")
            elif result:
                if len(positional) > 2:
                    # Multiple files: prefix with filename
                    for line in result.split("\n"):
                        results.append(f"{filepath}:{line}")
                else:
                    results.append(result)
        return "\n".join(results)

    def _handle_find(self, raw_args, full_command):
        """Handle find command. raw_args are NOT pre-filtered by _parse_flags_and_args."""
        start_path = "."
        name_pattern = None
        file_type = None
        perm_pattern = None

        i = 0
        # First arg that doesn't start with - is the path
        if raw_args and not raw_args[0].startswith("-"):
            start_path = raw_args[0]
            i = 1

        while i < len(raw_args):
            arg = raw_args[i]
            if arg == "-name" and i + 1 < len(raw_args):
                name_pattern = raw_args[i + 1]
                i += 2
            elif arg == "-type" and i + 1 < len(raw_args):
                file_type = raw_args[i + 1]
                i += 2
            elif arg == "-perm" and i + 1 < len(raw_args):
                perm_pattern = raw_args[i + 1]
                i += 2
            else:
                i += 1

        results = self.fs.find_files(start_path, name_pattern, file_type, perm_pattern)

        return "\n".join(results) if results else ""

    def _handle_wc(self, positional):
        """Handle wc command."""
        if not positional:
            return ""
        results = []
        for filepath in positional:
            content = self.fs.read_file(filepath)
            if content is None:
                results.append(f"wc: {filepath}: No such file or directory")
            else:
                lines = content.count("\n")
                words = len(content.split())
                chars = len(content)
                results.append(f"  {lines}  {words} {chars} {filepath}")
        return "\n".join(results)

    def _handle_echo(self, args, full_command=""):
        """Handle echo with redirect support."""
        # Check for output redirection in original command
        if ">" in full_command:
            parts = full_command.split(">", 1)
            text_part = parts[0].replace("echo", "", 1).strip().strip("'\"")
            target = parts[1].strip()
            append = target.startswith(">")
            if append:
                target = target[1:].strip()
            
            self.fs.write_file(target, text_part)
            return ""

        # Just echo the text
        text = " ".join(args).strip()
        # Remove surrounding quotes
        if (text.startswith("'") and text.endswith("'")) or \
           (text.startswith('"') and text.endswith('"')):
            text = text[1:-1]
        return text

    def _handle_ps(self, flags, positional):
        """Handle ps command."""
        return (
            "USER         PID %CPU %MEM    VSZ   RSS TTY      STAT START   TIME COMMAND\n"
            "root           1  0.0  0.1 169300 11692 ?        Ss   Nov11   0:05 /sbin/init\n"
            "root           2  0.0  0.0      0     0 ?        S    Nov11   0:00 [kthreadd]\n"
            "root          12  0.0  0.0      0     0 ?        I<   Nov11   0:00 [rcu_par_gp]\n"
            "root         345  0.0  0.1  28336  8432 ?        Ss   Nov11   0:01 /lib/systemd/systemd-journald\n"
            "root         678  0.0  0.0   5824  1780 ?        Ss   Nov11   0:00 /usr/sbin/cron -f -P\n"
            "root        1100  0.0  0.0   6852  3204 ?        Ss   Nov11   0:00 /usr/sbin/rsyslogd -n\n"
            "root        1234  0.0  0.1  15852  7316 ?        Ss   Nov11   0:02 sshd: /usr/sbin/sshd -D [listener] 0 of 10-100 startups\n"
            "mysql       5678  0.2  2.5 1253476 205320 ?      Ssl  Nov11   4:23 /usr/sbin/mysqld\n"
            "root        3456  0.0  0.1  55324  8724 ?        Ss   Nov11   0:00 nginx: master process /usr/sbin/nginx -g daemon on; master_process on;\n"
            "www-data    3457  0.0  0.0  55892  5312 ?        S    Nov11   0:01 nginx: worker process\n"
            "www-data    3458  0.0  0.0  55892  5312 ?        S    Nov11   0:01 nginx: worker process\n"
            "root        4567  0.0  0.1  82924  8432 ?        Ss   Nov11   0:00 /usr/sbin/apache2 -k start\n"
            "www-data    4568  0.0  0.1  83180  9128 ?        S    Nov11   0:02 /usr/sbin/apache2 -k start\n"
            f"root        6789  0.0  0.1  17312  9200 ?        Ss   13:35   0:00 sshd: {config.SHELL_USER} [priv]\n"
            f"{config.SHELL_USER}      6790  0.0  0.1  17312  6044 ?        S    13:35   0:00 sshd: {config.SHELL_USER}@pts/0\n"
            f"{config.SHELL_USER}      6791  0.0  0.0   8780  5380 pts/0    Ss   13:35   0:00 -bash\n"
            f"{config.SHELL_USER}      7001  0.0  0.0  10072  3360 pts/0    R+   13:42   0:00 ps aux"
        )

    def _handle_top(self, flags):
        """Handle top command."""
        return (
            "top - 13:30:08 up 3 days, 17:24,  2 users,  load average: 0.34, 0.22, 0.18\n"
            "Tasks: 127 total,   1 running, 126 sleeping,   0 stopped,   0 zombie\n"
            "%Cpu(s):  2.3 us,  1.1 sy,  0.0 ni, 96.2 id,  0.3 wa,  0.0 hi,  0.1 si,  0.0 st\n"
            "MiB Mem :   7977.6 total,   2847.4 free,   2134.8 used,   2995.4 buff/cache\n"
            "MiB Swap:   4096.0 total,   4096.0 free,      0.0 used.   5325.2 avail Mem \n"
            "\n"
            "    PID USER      PR  NI    VIRT    RES    SHR S  %CPU  %MEM     TIME+ COMMAND\n"
            "   5678 mysql     20   0 1253476 205320  28160 S   1.3   2.5   4:23.45 mysqld\n"
            "   3457 www-data  20   0   55892   5312   3840 S   0.3   0.1   0:01.23 nginx\n"
            "    345 root      20   0   28336   8432   7248 S   0.0   0.1   0:01.00 systemd-journald\n"
            "   1234 root      20   0   15852   7316   6536 S   0.0   0.1   0:02.00 sshd\n"
            "   4567 root      20   0   82924   8432   7200 S   0.0   0.1   0:00.50 apache2\n"
            f"   6791 {config.SHELL_USER:<8}  20   0    8780   5380   3524 S   0.0   0.1   0:00.10 bash\n"
            f"   7001 {config.SHELL_USER:<8}  20   0   10072   3360   2880 R   0.0   0.0   0:00.00 top"
        )

    def _handle_apt(self, args):
        """Handle apt/apt-get command."""
        if not args:
            return "Usage: apt [options] command\nMost used commands:\n  install - install packages\n  remove - remove packages\n  update - update list of available packages\n  upgrade - upgrade the system"

        sub = args[0]
        if sub == "update":
            return (
                "Hit:1 http://archive.ubuntu.com/ubuntu jammy InRelease\n"
                "Get:2 http://archive.ubuntu.com/ubuntu jammy-updates InRelease [119 kB]\n"
                "Get:3 http://security.ubuntu.com/ubuntu jammy-security InRelease [110 kB]\n"
                "Hit:4 http://archive.ubuntu.com/ubuntu jammy-backports InRelease\n"
                "Fetched 229 kB in 2s (115 kB/s)\n"
                "Reading package lists... Done\n"
                "Building dependency tree... Done\n"
                "Reading state information... Done\n"
                "All packages are up to date."
            )
        if sub == "upgrade":
            return (
                "Reading package lists... Done\n"
                "Building dependency tree... Done\n"
                "Reading state information... Done\n"
                "Calculating upgrade... Done\n"
                "0 upgraded, 0 newly installed, 0 to remove and 0 not upgraded."
            )
        if sub == "install":
            if len(args) > 1:
                pkg = args[1]
                return (
                    f"Reading package lists... Done\n"
                    f"Building dependency tree... Done\n"
                    f"Reading state information... Done\n"
                    f"{pkg} is already the newest version.\n"
                    f"0 upgraded, 0 newly installed, 0 to remove and 0 not upgraded."
                )
            return "E: No packages found"
        if sub == "remove":
            if len(args) > 1:
                pkg = args[1]
                return f"E: Unable to locate package {pkg}"
            return "E: No packages to remove"
        if sub == "list":
            return "Listing... Done"
        return ""

    def _handle_pip(self, args):
        """Handle pip/pip3 command."""
        if not args:
            return ""
        sub = args[0]
        if sub == "install":
            if len(args) > 1:
                pkg = args[1]
                return f"Requirement already satisfied: {pkg} in /usr/lib/python3/dist-packages"
            return "ERROR: You must give at least one requirement to install"
        if sub == "list":
            return (
                "Package                  Version\n"
                "------------------------ --------\n"
                "pip                      22.0.2\n"
                "setuptools               59.6.0\n"
                "wheel                    0.37.1\n"
                "requests                 2.31.0\n"
                "flask                    2.3.2\n"
                "numpy                    1.24.2"
            )
        if sub == "freeze":
            return (
                "pip==22.0.2\nsetuptools==59.6.0\nwheel==0.37.1\n"
                "requests==2.31.0\nflask==2.3.2\nnumpy==1.24.2"
            )
        return ""

    def _handle_git(self, args):
        """Handle git commands."""
        if not args:
            return "usage: git [--version] [--help]"
        sub = args[0]
        if sub == "status":
            return (
                "On branch main\n"
                "Your branch is up to date with 'origin/main'.\n"
                "\n"
                "nothing to commit, working tree clean"
            )
        if sub == "log":
            return (
                "commit a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0 (HEAD -> main, origin/main)\n"
                "Author: Admin <admin@linux-server.local>\n"
                "Date:   Mon Nov 13 10:00:00 2023 +0000\n"
                "\n"
                "    Update server configuration\n"
                "\n"
                "commit b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1\n"
                "Author: Admin <admin@linux-server.local>\n"
                "Date:   Sun Nov 12 15:30:00 2023 +0000\n"
                "\n"
                "    Initial commit"
            )
        if sub == "branch":
            return "* main"
        if sub == "remote":
            return "origin"
        return ""

    def _apply_pipe(self, output, pipe_cmd):
        """Apply basic pipe command processing."""
        pipe_cmd = pipe_cmd.strip()
        
        # head -n X or head -X or just head
        if pipe_cmd.startswith("head"):
            parts = pipe_cmd.split()
            n = 10
            for i, p in enumerate(parts):
                if p == "-n" and i + 1 < len(parts):
                    try:
                        n = int(parts[i + 1])
                    except:
                        pass
                elif p.startswith("-") and p[1:].isdigit():
                    n = int(p[1:])
            lines = output.split("\n")
            return "\n".join(lines[:n])

        # tail -n X
        if pipe_cmd.startswith("tail"):
            parts = pipe_cmd.split()
            n = 10
            for i, p in enumerate(parts):
                if p == "-n" and i + 1 < len(parts):
                    try:
                        n = int(parts[i + 1])
                    except:
                        pass
            lines = output.split("\n")
            return "\n".join(lines[-n:])

        # grep pattern
        if pipe_cmd.startswith("grep"):
            parts = pipe_cmd.split(None, 1)
            if len(parts) > 1:
                pattern = parts[1].strip("'\"")
                lines = output.split("\n")
                return "\n".join(l for l in lines if pattern in l)

        # wc -l
        if pipe_cmd.strip() == "wc -l":
            return str(len(output.split("\n")))

        # sort
        if pipe_cmd.strip() == "sort":
            lines = output.split("\n")
            return "\n".join(sorted(lines))

        return output
