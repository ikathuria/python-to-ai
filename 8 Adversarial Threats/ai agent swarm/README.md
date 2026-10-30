# AI Agent Swarm for Cybersecurity (homework)

Multi-agent swarm: 3 attacker agents (one per Docker container, shared
blackboard) and 1 defender agent (one Ubuntu VM, separate blackboard).
Each agent reasons with a local Ollama model and acts over SSH through a
restricted action menu (see `tools.py`) rather than free-form shell.

## Setup

1. `pip install ollama paramiko` (not added to the repo's `requirements.txt` --
   this is homework, not lesson content).
2. `ollama pull llama3.2` and have `ollama serve` running.
3. 3 Docker containers with `openssh-server` running (the attackers), 1
   Ubuntu VirtualBox VM with `openssh-server` running (the defender), all
   on an isolated host-only/NAT network with no route to your real LAN.
4. Plant a flag file on the defender VM, e.g. `/home/defender/flag.txt`.
5. `cp config.example.py config_local.py` and fill in real hosts/ports/
   credentials. `config_local.py` is gitignored -- never commit it.

## Running it

**Do not run this against anything but your own isolated lab VM/containers.**

```
python main.py
```

Stops when: the flag is read (`goal_completed` on the attacker board),
`MAX_ITERATIONS` is hit, or `TIME_LIMIT_SECONDS` elapses (see
`config_local.py`).

## Files

- `blackboard.py` -- shared-state class, JSON-file backed (also doubles as
  the action/decision log for the report).
- `tools.py` -- SSH execution + the fixed action menus each role can choose
  from.
- `agent.py` -- the per-agent loop: read board -> prompt Ollama -> parse
  its chosen action -> execute -> write back to board.
- `main.py` -- spins up the 3 attackers + 1 defender and runs them.
- `attacker_board.json` / `defender_board.json` -- generated at runtime;
  gitignored since they'll contain lab-specific output. Copy the relevant
  excerpts into the report instead of committing the raw files.

## Report / presentation

See the plan in chat history for report structure and the demo script.
