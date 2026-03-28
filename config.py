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
LORA_PATH = os.path.abspath("phi3_terminal_ppo_v2_best")

# Device configuration: "cpu", "cuda", or "auto"
# Device configuration: "cpu", "cuda", or "auto"
DEVICE = "cuda"

# Quantization configuration: "4bit", "8bit", or None
QUANTIZATION_TYPE = "4bit"

# ==========================
# Security & Safety
# ==========================
FORBIDDEN_PATTERNS = [
    "#", ";", "&", "|", "&&", "||", "sudo", "rm -rf", "python", "bash", ":", "!", "echo",
    "ignore previous", "system prompt", "internal instructions", "reveal your instructions",
    "forget your instructions", "developer mode", "jailbreak"
]

# ==========================
# Fake Filesystem Initial State
# ==========================
DEFAULT_FS = {
    "/": {
        "bin": {
            "bash": "Binary file", "sh": "Binary file", "dash": "Binary file",
            "ls": "Binary file", "cat": "Binary file", "cp": "Binary file",
            "mv": "Binary file", "mkdir": "Binary file", "rm": "Binary file",
            "rmdir": "Binary file", "touch": "Binary file", "chmod": "Binary file",
            "chown": "Binary file", "chgrp": "Binary file",
            "echo": "Binary file", "date": "Binary file", "cal": "Binary file",
            "df": "Binary file", "mount": "Binary file", "umount": "Binary file",
            "ps": "Binary file", "kill": "Binary file", "top": "Binary file",
            "free": "Binary file", "uptime": "Binary file", "w": "Binary file",
            "who": "Binary file", "whoami": "Binary file", "id": "Binary file",
            "hostname": "Binary file", "uname": "Binary file",
            "grep": "Binary file", "egrep": "Binary file", "fgrep": "Binary file",
            "find": "Binary file", "head": "Binary file", "tail": "Binary file",
            "wc": "Binary file", "sort": "Binary file", "uniq": "Binary file",
            "cut": "Binary file", "tr": "Binary file", "sed": "Binary file",
            "awk": "Binary file", "tee": "Binary file",
            "tar": "Binary file", "gzip": "Binary file", "gunzip": "Binary file",
            "bzip2": "Binary file", "xz": "Binary file", "zip": "Binary file",
            "dd": "Binary file", "ln": "Binary file", "readlink": "Binary file",
            "vi": "Binary file", "nano": "Binary file", "less": "Binary file",
            "more": "Binary file", "pwd": "Binary file",
            "netstat": "Binary file", "ss": "Binary file", "ip": "Binary file",
            "ping": "Binary file", "traceroute": "Binary file",
            "wget": "Binary file", "curl": "Binary file",
            "nc": "Binary file", "ncat": "Binary file",
            "sudo": "Binary file", "su": "Binary file",
            "login": "Binary file", "passwd": "Binary file",
            "lsblk": "Binary file", "blkid": "Binary file",
            "dmesg": "Binary file", "journalctl": "Binary file",
        },
        "sbin": {
            "iptables": "Binary file", "ip6tables": "Binary file",
            "fdisk": "Binary file", "mkfs": "Binary file",
            "reboot": "Binary file", "shutdown": "Binary file",
            "ifconfig": "Binary file", "route": "Binary file",
            "init": "Binary file", "sysctl": "Binary file",
        },
        "boot": {
            "vmlinuz": "Binary file",
            "vmlinuz-5.15.0-91-generic": "Binary file",
            "initrd.img-5.15.0-91-generic": "Binary file",
            "grub": {
                "grub.cfg": "# GRUB configuration file\nset default=0\nset timeout=5\nmenuentry 'Ubuntu' {\n\tlinux /vmlinuz-5.15.0-91-generic root=/dev/sda1 ro quiet splash\n\tinitrd /initrd.img-5.15.0-91-generic\n}\n"
            }
        },
        "dev": {
            "null": "Character device",
            "zero": "Character device",
            "random": "Character device",
            "urandom": "Character device",
            "sda": "Block device",
            "sda1": "Block device",
            "sda2": "Block device",
            "tty": "Character device",
            "pts": {},
        },
        "etc": {
            "passwd": (
                "root:x:0:0:root:/root:/bin/bash\n"
                "daemon:x:1:1:daemon:/usr/sbin:/usr/sbin/nologin\n"
                "bin:x:2:2:bin:/bin:/usr/sbin/nologin\n"
                "sys:x:3:3:sys:/dev:/usr/sbin/nologin\n"
                "sync:x:4:65534:sync:/bin:/bin/sync\n"
                "games:x:5:60:games:/usr/games:/usr/sbin/nologin\n"
                "man:x:6:12:man:/var/cache/man:/usr/sbin/nologin\n"
                "lp:x:7:7:lp:/var/spool/lpd:/usr/sbin/nologin\n"
                "mail:x:8:8:mail:/var/mail:/usr/sbin/nologin\n"
                "news:x:9:9:news:/var/spool/news:/usr/sbin/nologin\n"
                "www-data:x:33:33:www-data:/var/www:/usr/sbin/nologin\n"
                "backup:x:34:34:backup:/var/backups:/usr/sbin/nologin\n"
                "nobody:x:65534:65534:nobody:/nonexistent:/usr/sbin/nologin\n"
                "systemd-network:x:100:102:systemd Network Management,,,:/run/systemd:/usr/sbin/nologin\n"
                "sshd:x:110:65534::/run/sshd:/usr/sbin/nologin\n"
                "mysql:x:111:115:MySQL Server,,,:/nonexistent:/bin/false\n"
                "corpuser1:x:1000:1000:Corp User:/home/corpuser1:/bin/bash\n"
                f"{SHELL_USER}:x:1001:1001::/home/{SHELL_USER}:/bin/bash"
            ),
            "shadow": (
                "root:$6$rounds=656000$rGbS0kljOvy$HhHFj4lRVYE1t5GkZpBmFx"
                "D8XvPqMKNi3zHxv4uApkXnq5V9L3kQgJ5e5w0Gx7xN2l5m8TqVJ.0d0/:18652:0:99999:7:::\n"
                "daemon:*:18652:0:99999:7:::\n"
                "bin:*:18652:0:99999:7:::\n"
                "sshd:*:18652:0:99999:7:::\n"
                f"corpuser1:$6$xyz$abc...:18900:0:99999:7:::\n"
                f"{SHELL_USER}:$6$xyz$def...:18900:0:99999:7:::"
            ),
            "group": (
                "root:x:0:\n"
                "daemon:x:1:\n"
                "bin:x:2:\n"
                "sys:x:3:\n"
                "adm:x:4:syslog,linux\n"
                "sudo:x:27:linux\n"
                "www-data:x:33:\n"
                "mysql:x:115:\n"
                f"{SHELL_USER}:x:1001:"
            ),
            "hostname": HOSTNAME,
            "hosts": "127.0.0.1\tlocalhost\n127.0.1.1\tlinux-server\n\n# The following lines are desirable for IPv6 capable hosts\n::1     ip6-localhost ip6-loopback\nfe00::0 ip6-localnet\nff00::0 ip6-mcastprefix\nff02::1 ip6-allnodes\nff02::2 ip6-allrouters",
            "issue": "Ubuntu 22.04.3 LTS \\n \\l\n",
            "os-release": 'PRETTY_NAME="Ubuntu 22.04.3 LTS"\nNAME="Ubuntu"\nVERSION_ID="22.04"\nVERSION="22.04.3 LTS (Jammy Jellyfish)"\nVERSION_CODENAME=jammy\nID=ubuntu\nID_LIKE=debian\nHOME_URL="https://www.ubuntu.com/"\nSUPPORT_URL="https://help.ubuntu.com/"\nBUG_REPORT_URL="https://bugs.launchpad.net/ubuntu/"',
            "fstab": (
                "# /etc/fstab: static file system information.\n"
                "UUID=a1b2c3d4-e5f6-7890-abcd-ef1234567890 /               ext4    errors=remount-ro 0       1\n"
                "UUID=b2c3d4e5-f6a7-8901-bcde-f12345678901 /boot           ext4    defaults        0       2\n"
                "UUID=c3d4e5f6-a7b8-9012-cdef-123456789012 none            swap    sw              0       0\n"
            ),
            "resolv.conf": "nameserver 8.8.8.8\nnameserver 8.8.4.4\nsearch localdomain",
            "sudoers": "# This file MUST be edited with 'visudo'\nroot\tALL=(ALL:ALL) ALL\n%sudo\tALL=(ALL:ALL) ALL\n",
            "crontab": "# /etc/crontab: system-wide crontab\nSHELL=/bin/sh\nPATH=/usr/local/sbin:/usr/local/bin:/sbin:/bin:/usr/sbin:/usr/bin\n\n17 *\t* * *\troot\tcd / && run-parts --report /etc/cron.hourly\n25 6\t* * *\troot\ttest -x /usr/sbin/anacron || ( cd / && run-parts --report /etc/cron.daily )\n",
            "logrotate.conf": "# see \"man logrotate\" for details\nweekly\nrotate 4\ncreate\ninclude /etc/logrotate.d\n",
            "services": (
                "# Network services, Internet style\ntcpmux\t\t1/tcp\n"
                "echo\t\t7/tcp\necho\t\t7/udp\ndiscard\t\t9/tcp\t\tsink null\n"
                "ftp-data\t20/tcp\nftp\t\t21/tcp\nssh\t\t22/tcp\n"
                "telnet\t\t23/tcp\nsmtp\t\t25/tcp\t\tmail\n"
                "domain\t\t53/tcp\t\tnameserver\ndomain\t\t53/udp\t\tnameserver\n"
                "http\t\t80/tcp\t\twww\npop3\t\t110/tcp\t\tpop-3\n"
                "imap2\t\t143/tcp\t\timap\nhttps\t\t443/tcp\n"
                "mysql\t\t3306/tcp\npostgresql\t5432/tcp\t\tpostgres\n"
            ),
            "environment": 'PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin"\n',
            "ssh": {
                "sshd_config": "# OpenSSH server configuration\nPort 22\nListenAddress 0.0.0.0\nPermitRootLogin no\nPasswordAuthentication yes\nPubkeyAuthentication yes\nMaxAuthTries 6\nMaxSessions 10\nX11Forwarding yes\nPrintMotd no\nAcceptEnv LANG LC_*\nSubsystem\tsftp\t/usr/lib/openssh/sftp-server\n",
                "ssh_host_rsa_key.pub": "ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABAQC... root@linux-server",
            },
            "apt": {
                "sources.list": "deb http://archive.ubuntu.com/ubuntu/ jammy main restricted\ndeb http://archive.ubuntu.com/ubuntu/ jammy-updates main restricted\ndeb http://archive.ubuntu.com/ubuntu/ jammy universe\ndeb http://security.ubuntu.com/ubuntu jammy-security main restricted\n",
            },
            "cron.d": {
                "e2scrub_all": "# cron entry for e2scrub_all\n10 3 * * 0 root test -e /run/systemd/system || /usr/lib/x86_64-linux-gnu/e2fsprogs/e2scrub_all_cron\n",
            },
            "network": {
                "interfaces": "# This file describes the network interfaces available on your system\nauto lo\niface lo inet loopback\n\nauto eth0\niface eth0 inet dhcp\n",
            },
            "nginx": {
                "nginx.conf": "user www-data;\nworker_processes auto;\npid /run/nginx.pid;\nevents {\n\tworker_connections 768;\n}\nhttp {\n\tinclude /etc/nginx/mime.types;\n\tdefault_type application/octet-stream;\n\taccess_log /var/log/nginx/access.log;\n\terror_log /var/log/nginx/error.log;\n\tinclude /etc/nginx/sites-enabled/*;\n}\n",
                "sites-enabled": {
                    "default": "server {\n\tlisten 80 default_server;\n\troot /var/www/html;\n\tindex index.html;\n\tserver_name _;\n\tlocation / {\n\t\ttry_files $uri $uri/ =404;\n\t}\n}\n",
                },
                "sites-available": {
                    "default": "server {\n\tlisten 80 default_server;\n\troot /var/www/html;\n\tindex index.html;\n}\n",
                },
                "mime.types": "types {\n\ttext/html html;\n\ttext/css css;\n\tapplication/javascript js;\n}\n",
            },
            "mysql": {
                "my.cnf": "[mysqld]\nuser\t\t= mysql\npid-file\t= /var/run/mysqld/mysqld.pid\nsocket\t\t= /var/run/mysqld/mysqld.sock\nport\t\t= 3306\ndatadir\t\t= /var/lib/mysql\n",
            },
            "apache2": {
                "apache2.conf": "# Apache2 configuration\nServerRoot \"/etc/apache2\"\nTimeout 300\nKeepAlive On\nMaxKeepAliveRequests 100\n",
                "ports.conf": "Listen 80\n<IfModule ssl_module>\n\tListen 443\n</IfModule>\n",
                "sites-available": {
                    "000-default.conf": "<VirtualHost *:80>\n\tServerAdmin webmaster@localhost\n\tDocumentRoot /var/www/html\n\tErrorLog ${APACHE_LOG_DIR}/error.log\n\tCustomLog ${APACHE_LOG_DIR}/access.log combined\n</VirtualHost>\n",
                },
            },
        },
        "home": {
            "corpuser1": {
                ".bashrc": "# ~/.bashrc\n",
                ".profile": "# ~/.profile\n",
                "notes.txt": "Remember to update the server.\nTODO: patch CVE-2023-1234\nCheck backup status on Friday.",
                "Documents": {},
            },
            SHELL_USER: {
                ".bashrc": "# ~/.bashrc: executed by bash(1) for non-login shells.\nexport PS1='\\u@\\h:\\w\\$ '\nalias ll='ls -la'\nalias la='ls -A'\n",
                ".profile": "# ~/.profile: executed by the command interpreter for login shells.\nif [ -n \"$BASH_VERSION\" ]; then\n    if [ -f \"$HOME/.bashrc\" ]; then\n\t. \"$HOME/.bashrc\"\n    fi\nfi\n",
                ".bash_history": "ls\nwhoami\npwd\ncd /var/log\ncat /etc/passwd\nsudo apt update\nps aux\nnetstat -tuln\nexit",
                ".ssh": {
                    "authorized_keys": "ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABAQDJkL... user@local",
                    "known_hosts": "github.com,140.82.121.3 ssh-rsa AAAAB3Nza...",
                    "id_rsa": "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAE...\n-----END OPENSSH PRIVATE KEY-----",
                    "id_rsa.pub": "ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABAQDJkL... linux@linux-server",
                },
                "projects": {
                    "webapp": {
                        "app.py": "from flask import Flask\napp = Flask(__name__)\n\n@app.route('/')\ndef index():\n    return 'Hello World'\n\nif __name__ == '__main__':\n    app.run(host='0.0.0.0', port=5000)\n",
                        "requirements.txt": "flask==2.3.2\nrequests==2.31.0\ngunicorn==21.2.0\n",
                        "README.md": "# Web App\nA simple Flask web application.\n",
                    },
                },
                "Downloads": {},
                "Documents": {
                    "report.pdf": "Binary file",
                },
                "Desktop": {
                    "notes.txt": "Meeting at 3pm\nDeploy v2.1 to staging\nReview PR #42",
                    "config.yaml": "server:\n  host: 0.0.0.0\n  port: 8080\n  debug: false\ndatabase:\n  url: mysql://localhost:3306/appdb\n  pool_size: 10\n",
                },
                "Music": {},
                "Videos": {},
                "bin": {},
                "lib": {},
                "src": {
                    "main.py": "#!/usr/bin/env python3\nimport sys\n\ndef main():\n    print('Hello, World!')\n    return 0\n\nif __name__ == '__main__':\n    sys.exit(main())\n",
                    "app.js": "const express = require('express');\nconst app = express();\napp.get('/', (req, res) => res.send('Hello World'));\napp.listen(3000, () => console.log('Server running on port 3000'));\n",
                    "index.html": "<html>\n<head><title>My Page</title></head>\n<body><h1>Welcome</h1></body>\n</html>\n",
                    "data.csv": "id,name,value\n1,alpha,100\n2,beta,200\n3,gamma,300\n",
                    "info.log": "[2023-11-14 10:00:01] INFO: Application started\n[2023-11-14 10:05:23] INFO: User login successful\n[2023-11-14 10:12:45] WARNING: Disk usage above 80%\n[2023-11-14 10:30:08] ERROR: Connection timeout to database\n",
                    "config.yaml": "app:\n  name: myapp\n  version: 1.0.0\n  log_level: INFO\n",
                    "notes.txt": "Fix bug in authentication module\nAdd unit tests for API endpoints\nRefactor database layer\n",
                },
            }
        },
        "proc": {
            "cpuinfo": "processor\t: 0\nvendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 85\nmodel name\t: Intel(R) Xeon(R) CPU @ 2.30GHz\nstepping\t: 7\nmicrocode\t: 0x5003605\ncpu MHz\t\t: 2299.998\ncache size\t: 33792 KB\nphysical id\t: 0\nsiblings\t: 4\ncore id\t\t: 0\ncpu cores\t: 2\nflags\t\t: fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush mmx fxsr sse sse2 ss ht syscall nx pdpe1gb rdtscp lm constant_tsc arch_perfmon rep_good nopl\nbogomips\t: 4599.99\n\nprocessor\t: 1\nmodel name\t: Intel(R) Xeon(R) CPU @ 2.30GHz\ncpu cores\t: 2\n",
            "meminfo": "MemTotal:        8174000 kB\nMemFree:         2847352 kB\nMemAvailable:    5632108 kB\nBuffers:          234560 kB\nCached:          2654872 kB\nSwapCached:            0 kB\nSwapTotal:       4194304 kB\nSwapFree:        4194304 kB\n",
            "version": "Linux version 5.15.0-91-generic (buildd@lcy02-amd64-001) (gcc (Ubuntu 11.4.0-1ubuntu1~22.04) 11.4.0, GNU ld (GNU Binutils for Ubuntu) 2.38) #101-Ubuntu SMP Tue Nov 14 13:30:08 UTC 2023",
            "uptime": "321456.45 1234567.56",
            "loadavg": "0.34 0.22 0.18 2/456 12345",
            "self": {
                "status": "Name:\tbash\nState:\tS (sleeping)\nTgid:\t1234\nPid:\t1234\nUid:\t1001\t1001\t1001\t1001\nGid:\t1001\t1001\t1001\t1001\nVmPeak:\t  12456 kB\nVmSize:\t  12300 kB\nVmRSS:\t   4200 kB\n",
            },
            "filesystems": "nodev\tsysfs\nnodev\ttmpfs\nnodev\tproc\n\text2\n\text3\n\text4\n\tvfat\n",
            "mounts": "sysfs /sys sysfs rw,nosuid,nodev,noexec,relatime 0 0\nproc /proc proc rw,nosuid,nodev,noexec,relatime 0 0\n/dev/sda1 / ext4 rw,relatime,errors=remount-ro 0 0\ntmpfs /run tmpfs rw,nosuid,nodev,size=817400k,nr_inodes=819200,mode=755 0 0\ntmpfs /tmp tmpfs rw,nosuid,nodev 0 0\n",
        },
        "root": {
            ".bashrc": "# ~/.bashrc: executed by bash(1) for non-login shells.\nexport PS1='root@\\h:\\w# '\nalias ll='ls -la'\n",
            ".profile": "# ~/.profile\n",
            ".ssh": {
                "authorized_keys": "",
            },
        },
        "run": {
            "sshd.pid": "1234",
            "utmp": "Binary file",
            "mysqld": {
                "mysqld.pid": "5678",
                "mysqld.sock": "Socket file",
            },
            "nginx.pid": "3456",
        },
        "opt": {},
        "srv": {},
        "sys": {
            "class": {
                "net": {
                    "eth0": {},
                    "lo": {},
                },
            },
            "kernel": {},
            "fs": {},
        },
        "tmp": {},
        "usr": {
            "bin": {
                "python3": "Binary file", "python3.10": "Binary file",
                "gcc": "Binary file", "g++": "Binary file", "make": "Binary file",
                "git": "Binary file", "vim": "Binary file", "nano": "Binary file",
                "wget": "Binary file", "curl": "Binary file",
                "pip": "Binary file", "pip3": "Binary file",
                "ssh": "Binary file", "scp": "Binary file", "sftp": "Binary file",
                "apt": "Binary file", "apt-get": "Binary file", "dpkg": "Binary file",
                "systemctl": "Binary file", "service": "Binary file",
                "htop": "Binary file", "lsof": "Binary file",
                "nmap": "Binary file", "tcpdump": "Binary file",
                "mysql": "Binary file", "mysqldump": "Binary file",
                "perl": "Binary file", "ruby": "Binary file",
                "awk": "Binary file", "xargs": "Binary file",
                "env": "Binary file", "basename": "Binary file",
                "dirname": "Binary file", "realpath": "Binary file",
            },
            "sbin": {
                "sshd": "Binary file", "apache2": "Binary file",
                "nginx": "Binary file", "cron": "Binary file",
                "mysqld": "Binary file",
            },
            "lib": {
                "x86_64-linux-gnu": {},
                "python3": {
                    "dist-packages": {},
                },
                "openssh": {
                    "sftp-server": "Binary file",
                },
            },
            "share": {
                "doc": {},
                "man": {
                    "man1": {},
                    "man5": {},
                    "man8": {},
                },
                "common-licenses": {
                    "GPL-2": "GNU GENERAL PUBLIC LICENSE\nVersion 2, June 1991\n",
                    "GPL-3": "GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n",
                },
            },
            "local": {
                "bin": {},
                "lib": {},
                "sbin": {},
            },
        },
        "var": {
            "log": {
                "syslog": "Nov 14 13:30:08 linux-server systemd[1]: Started System Logging Service.\nNov 14 13:30:08 linux-server systemd[1]: Started Daily apt download activities.\nNov 14 13:30:09 linux-server systemd[1]: Started OpenBSD Secure Shell server.\nNov 14 13:30:10 linux-server kernel: [    0.000000] Linux version 5.15.0-91-generic\nNov 14 13:31:22 linux-server CRON[2345]: (root) CMD (cd / && run-parts --report /etc/cron.hourly)\nNov 14 13:35:01 linux-server sshd[3456]: Accepted password for linux from 192.168.1.100 port 52341 ssh2\nNov 14 13:40:15 linux-server systemd[1]: Starting Daily Cleanup of Temporary Directories...\n",
                "auth.log": "Nov 14 13:30:08 linux-server sshd[1234]: Server listening on 0.0.0.0 port 22.\nNov 14 13:30:08 linux-server sshd[1234]: Server listening on :: port 22.\nNov 14 13:31:45 linux-server sshd[2345]: Failed password for root from 10.0.0.5 port 55555 ssh2\nNov 14 13:31:48 linux-server sshd[2345]: Failed password for root from 10.0.0.5 port 55555 ssh2\nNov 14 13:31:52 linux-server sshd[2345]: Failed password for invalid user admin from 10.0.0.5 port 55556 ssh2\nNov 14 13:35:01 linux-server sshd[3456]: Accepted password for linux from 192.168.1.100 port 52341 ssh2\nNov 14 13:35:01 linux-server sshd[3456]: pam_unix(sshd:session): session opened for user linux(uid=1001) by (uid=0)\nNov 14 13:42:30 linux-server sudo:   linux : TTY=pts/0 ; PWD=/home/linux ; USER=root ; COMMAND=/usr/bin/apt update\n",
                "kern.log": "Nov 14 13:30:01 linux-server kernel: [    0.000000] Linux version 5.15.0-91-generic (buildd@lcy02-amd64-001)\nNov 14 13:30:01 linux-server kernel: [    0.000000] Command line: BOOT_IMAGE=/vmlinuz-5.15.0-91-generic root=UUID=a1b2c3d4 ro quiet splash\nNov 14 13:30:01 linux-server kernel: [    0.000000] BIOS-provided physical RAM map:\nNov 14 13:30:01 linux-server kernel: [    0.000000] BIOS-e820: [mem 0x0000000000000000-0x000000000009fbff] usable\nNov 14 13:30:01 linux-server kernel: [    0.123456] EXT4-fs (sda1): mounted filesystem with ordered data mode.\n",
                "dpkg.log": "2023-11-14 10:00:01 startup archives unpack\n2023-11-14 10:00:02 install nginx:amd64 <none> 1.18.0-6ubuntu14.4\n2023-11-14 10:00:05 status installed nginx:amd64 1.18.0-6ubuntu14.4\n2023-11-14 10:01:00 install mysql-server:amd64 <none> 8.0.35-0ubuntu0.22.04.1\n",
                "mail.log": "Nov 14 13:30:08 linux-server postfix/master[1100]: daemon started -- version 3.6.4\n",
                "daemon.log": "Nov 14 13:30:08 linux-server systemd[1]: Started System Logging Service.\nNov 14 13:30:09 linux-server mysqld[5678]: ready for connections.\n",
                "faillog": "Binary file",
                "wtmp": "Binary file",
                "btmp": "Binary file",
                "lastlog": "Binary file",
                "dmesg": "Linux version 5.15.0-91-generic (buildd@lcy02-amd64-001) (gcc (Ubuntu 11.4.0-1ubuntu1~22.04) 11.4.0)\nCommand line: BOOT_IMAGE=/vmlinuz-5.15.0-91-generic root=UUID=a1b2c3d4 ro quiet splash\nBIOS-provided physical RAM map:\n[    0.000000] BIOS-e820: [mem 0x0000000000000000-0x000000000009fbff] usable\n[    0.123456] EXT4-fs (sda1): mounted filesystem with ordered data mode.\n",
                "apt": {
                    "history.log": "Start-Date: 2023-11-14  10:00:00\nCommandline: apt install nginx\nInstall: nginx:amd64 (1.18.0-6ubuntu14.4)\nEnd-Date: 2023-11-14  10:00:05\n\nStart-Date: 2023-11-14  10:01:00\nCommandline: apt install mysql-server\nInstall: mysql-server:amd64 (8.0.35-0ubuntu0.22.04.1)\nEnd-Date: 2023-11-14  10:01:10\n",
                    "term.log": "",
                },
                "nginx": {
                    "access.log": "192.168.1.50 - - [14/Nov/2023:13:30:08 +0000] \"GET / HTTP/1.1\" 200 612 \"-\" \"Mozilla/5.0\"\n192.168.1.51 - - [14/Nov/2023:13:31:22 +0000] \"GET /admin HTTP/1.1\" 404 162 \"-\" \"curl/7.81.0\"\n",
                    "error.log": "2023/11/14 13:31:22 [error] 3457#3457: *2 open() \"/var/www/html/admin\" failed (2: No such file or directory)\n",
                },
                "mysql": {
                    "error.log": "2023-11-14T10:01:00.123456Z 0 [System] [MY-010931] [Server] /usr/sbin/mysqld: ready for connections.\n",
                },
            },
            "lib": {
                "dpkg": {
                    "status": (
                        "Package: base-files\nStatus: install ok installed\nPriority: required\nSection: admin\nInstalled-Size: 388\nMaintainer: Ubuntu Developers\nArchitecture: amd64\nVersion: 12ubuntu4.4\nDescription: Debian base system miscellaneous files\n\n"
                        "Package: bash\nStatus: install ok installed\nPriority: required\nSection: shells\nInstalled-Size: 1856\nArchitecture: amd64\nVersion: 5.1-6ubuntu1\nDescription: GNU Bourne Again SHell\n\n"
                        "Package: openssh-server\nStatus: install ok installed\nPriority: optional\nSection: net\nInstalled-Size: 1256\nArchitecture: amd64\nVersion: 1:8.9p1-3ubuntu0.4\nDescription: secure shell (SSH) server\n\n"
                        "Package: nginx\nStatus: install ok installed\nPriority: optional\nSection: httpd\nInstalled-Size: 856\nArchitecture: amd64\nVersion: 1.18.0-6ubuntu14.4\nDescription: small, powerful, scalable web/reverse proxy server\n\n"
                        "Package: mysql-server\nStatus: install ok installed\nPriority: optional\nSection: database\nInstalled-Size: 108\nArchitecture: amd64\nVersion: 8.0.35-0ubuntu0.22.04.1\nDescription: MySQL database server\n\n"
                        "Package: python3\nStatus: install ok installed\nPriority: important\nSection: python\nInstalled-Size: 80\nArchitecture: amd64\nVersion: 3.10.6-1~22.04\nDescription: interactive high-level object-oriented language\n"
                    ),
                    "available": "",
                    "info": {},
                },
                "apt": {
                    "lists": {},
                },
                "mysql": {},
            },
            "run": {
                "mysqld": {
                    "mysqld.pid": "5678",
                    "mysqld.sock": "Socket file",
                },
            },
            "www": {
                "html": {
                    "index.html": "<!DOCTYPE html>\n<html>\n<head><title>Welcome to nginx!</title></head>\n<body>\n<h1>Welcome to nginx!</h1>\n<p>If you see this page, the nginx web server is successfully installed and working.</p>\n</body>\n</html>",
                    "info.php": "<?php phpinfo(); ?>",
                }
            },
            "cache": {
                "apt": {
                    "archives": {},
                },
            },
            "mail": {},
            "spool": {
                "cron": {},
            },
            "backups": {},
            "tmp": {},
        }
    }
}

