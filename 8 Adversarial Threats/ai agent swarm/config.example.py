"""
Copy this file to config_local.py and fill in your lab's real values.
config_local.py is gitignored -- never commit real IPs/credentials.
"""

OLLAMA_MODEL = "llama3.2"  # the assignment requires Llama; see HANDOFF.md if you must swap models again

# One entry per attacker container. Add/remove entries to change the swarm size.
ATTACKER_HOSTS = [
    {"name": "attacker-1", "host": "127.0.0.1", "port": 2201, "user": "attacker", "password": "changeme"},
    {"name": "attacker-2", "host": "127.0.0.1", "port": 2202, "user": "attacker", "password": "changeme"},
    {"name": "attacker-3", "host": "127.0.0.1", "port": 2203, "user": "attacker", "password": "changeme"},
]

DEFENDER_HOST = {"name": "defender", "host": "192.168.56.10", "port": 22, "user": "defender", "password": "changeme"}

MAX_ITERATIONS = 20
TIME_LIMIT_SECONDS = 15 * 60
FLAG_PATH = "/home/defender/flag.txt"
