"""SSH execution + a restricted action menu.

The LLM never gets to type an arbitrary shell string -- it picks a named
action from ATTACKER_ACTIONS / DEFENDER_ACTIONS and supplies the args that
action expects. Keeps the model's behaviour legible for the report, and
keeps the lab from running an open-ended shell as whatever the model
decides to type.
"""

import paramiko


def ssh_connect(host_cfg, timeout=5):
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        hostname=host_cfg["host"],
        port=host_cfg.get("port", 22),
        username=host_cfg["user"],
        password=host_cfg["password"],
        timeout=timeout,
    )
    return client


def run_command(client, command, timeout=10):
    stdin, stdout, stderr = client.exec_command(command, timeout=timeout)
    out = stdout.read().decode(errors="replace")
    err = stderr.read().decode(errors="replace")
    return {"stdout": out.strip(), "stderr": err.strip()}


# --- Restricted action menus -------------------------------------------
# Each action maps a name the LLM can choose to a shell command template.
# "{target}" is filled in from args when present.

ATTACKER_ACTIONS = {
    "scan_ports": "nmap -F {target}",
    "check_ssh_banner": "nc -w 3 {target} 22",
    "list_remote_users": "ssh -o StrictHostKeyChecking=no {target} whoami",
    "search_for_flag": "find / -maxdepth 4 -iname 'flag*' 2>/dev/null",
    "read_flag": "cat {target}",
}

DEFENDER_ACTIONS = {
    "check_logins": "tail -n 20 /var/log/auth.log",
    "list_connections": "ss -tn",
    "list_processes": "ps aux --sort=-%cpu | head -10",
    "block_ip": "sudo iptables -A INPUT -s {target} -j DROP",
}


def run_action(client, action_name, action_menu, args=None):
    if action_name not in action_menu:
        return {"stdout": "", "stderr": f"unknown action: {action_name}"}
    template = action_menu[action_name]
    target = (args or {}).get("target", "")
    command = template.format(target=target) if "{target}" in template else template
    return run_command(client, command)
