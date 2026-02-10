import copy
import shlex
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

    def handle_command(self, command_line):
        """
        Returns a tuple: (output, handled_locally)
        If handled_locally is False, the caller should pass it to the LLM.
        """
        command_line = command_line.strip()
        if not command_line:
            return "", True

        try:
            tokens = shlex.split(command_line)
        except:
            tokens = command_line.split() # Fallback

        if not tokens:
            return "", True
        
        cmd = tokens[0]
        args = tokens[1:]

        # --- Local Handlers ---
        
        if cmd == "pwd":
            return self.fs.get_cwd(), True

        if cmd == "ls":
            path = args[0] if args else "."
            items = self.fs.list_dir(path)
            if items is None:
                return f"ls: cannot access '{path}': No such file or directory", True
            return "  ".join(items), True

        if cmd == "cd":
            path = args[0] if args else "/home/" + config.SHELL_USER
            if self.fs.change_dir(path):
                return "", True
            return f"bash: cd: {path}: No such file or directory", True

        if cmd == "mkdir":
            if not args:
                return "mkdir: missing operand", True
            for arg in args:
                if not self.fs.create_dir(arg):
                    return f"mkdir: cannot create directory '{arg}': File exists or parent missing", True
            return "", True

        if cmd == "cat":
            if not args:
                return "", True # Interactive cat not supported properly, return empty
            out = []
            for arg in args:
                content = self.fs.read_file(arg)
                if content is None:
                    out.append(f"cat: {arg}: No such file or directory")
                else:
                    out.append(content)
            return "\n".join(out), True

        if cmd == "touch":
            if not args:
                return "touch: missing file operand", True
            for arg in args:
                if not self.fs.touch_file(arg):
                    return f"touch: cannot touch '{arg}': No such file or directory", True
            return "", True

        if cmd == "whoami":
            return config.SHELL_USER, True

        # Fallback to LLM
        return "", False
