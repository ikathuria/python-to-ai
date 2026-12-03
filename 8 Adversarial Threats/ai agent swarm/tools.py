"""SSH execution + a restricted action menu.

The LLM never gets to type an arbitrary shell string -- it picks a named
action from ATTACKER_ACTIONS / DEFENDER_ACTIONS and supplies the args that
action expects. Keeps the model's behaviour legible for the report, and
keeps the lab from running an open-ended shell as whatever the model
decides to type.
"""

import re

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

LAB_PASSWORD = "labpass123"  # shared lab-only credential, same on every container -- not a real secret
_SSH_HOP = f"sshpass -p {LAB_PASSWORD} ssh -o StrictHostKeyChecking=no labuser@{{target}}"

# These actions pivot via a nested SSH hop from the attacker container to
# {target} (the defender) -- they run ON the defender, not locally, since
# "find the flag" means finding it on the target, not on the attacker itself.
ATTACKER_ACTIONS = {
    "scan_ports": "nmap -F {target}",
    "check_ssh_banner": "nc -w 3 {target} 22",
    "list_remote_users": f"{_SSH_HOP} whoami",
    "search_for_flag": f"{_SSH_HOP} \"find /home -maxdepth 3 -iname 'flag*' 2>/dev/null\"",
    "read_flag": f"{_SSH_HOP} cat /home/labuser/flag.txt",
}

DEFENDER_ACTIONS = {
    # These minimal lab containers don't run rsyslog, so /var/log/auth.log
    # never exists -- detect via active sessions + established connections
    # instead of a log file.
    "check_logins": "who; echo ---; ss -tn state established",
    "list_connections": "ss -tn",
    "list_processes": "ps aux --sort=-%cpu | head -10",
    "block_ip": "sudo iptables -A INPUT -s {target} -j DROP",
}


def run_action(client, action_name, action_menu, args=None, *, own_ip=None, allowed_targets=None):
    """Run a menu action. `own_ip` and `allowed_targets` are a code-level
    backstop for the defender: block_ip is refused (not executed) against
    the defender's own address or any address not in `allowed_targets`
    (the known attacker container IPs), so a model that misreads which
    column of `ss`/`who` output is the peer cannot block itself or the
    control session. check_logins/list_connections get a legend of known
    attacker addresses appended, so the model has ground truth to reason
    with instead of only `ss` output.
    """
    if action_name not in action_menu:
        return {"stdout": "", "stderr": f"unknown action: {action_name}"}
    args = args or {}
    target = args.get("target", "")

    if action_name == "block_ip":
        # The model sometimes names several attackers at once (a single
        # string like "172.19.0.3, 172.19.0.4") instead of one target --
        # that's a reasonable thing to ask for, so split and block each
        # one individually rather than refusing the whole call.
        targets = [t for t in re.split(r"[,\s]+", target) if t]
        if not targets:
            return {"stdout": "", "stderr": "refused: block_ip needs a target"}
        if own_ip and own_ip in targets:
            return {"stdout": "", "stderr": f"refused: {own_ip} is this defender's own address -- not blocking self"}
        if allowed_targets is not None:
            unknown = [t for t in targets if t not in allowed_targets]
            if unknown:
                return {"stdout": "", "stderr": f"refused: {', '.join(unknown)} not a known attacker address"}

        template = action_menu[action_name]
        stdout_lines, stderr_lines = [], []
        for t in targets:
            result = run_command(client, template.format(target=t))
            stdout_lines.append(f"{t}: {result['stdout'] or '(blocked, no output)'}")
            if result["stderr"]:
                stderr_lines.append(f"{t}: {result['stderr']}")
        return {"stdout": "\n".join(stdout_lines), "stderr": "\n".join(stderr_lines)}

    template = action_menu[action_name]
    command = template.format(target=target) if "{target}" in template else template
    result = run_command(client, command)

    if action_name in ("check_logins", "list_connections") and allowed_targets:
        legend = "Known attacker addresses: " + ", ".join(sorted(allowed_targets))
        if own_ip:
            legend += f" | defender's own address: {own_ip} (not an attacker)"
        result["stdout"] = (result["stdout"] + "\n" + legend).strip()

    return result
