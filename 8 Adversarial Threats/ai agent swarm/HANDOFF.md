# Handoff: AI Agent Swarm homework

Solo assignment (from `CyberSecurityAndMachineLearning/FirstEdition/CyberAIagents` README):
multi-agent swarm — 3 attacker agents (Docker containers, shared blackboard) + 1 defender
agent (Ubuntu VM, separate blackboard), coordinating via LLM (Ollama/llama3.2) over SSH.
Report + in-class presentation are also deliverables.

## Done

- Code scaffold written in this folder, not yet run against anything:
  - `blackboard.py` — JSON-backed shared-state class (goals/subgoals/messages/action_log).
  - `tools.py` — SSH exec (Paramiko) + fixed action menus (`ATTACKER_ACTIONS`, `DEFENDER_ACTIONS`)
    so the LLM picks a named action instead of free-form shell.
  - `agent.py` — per-agent loop: read board → prompt Ollama → parse JSON action choice → execute → write back.
  - `main.py` — spins up 3 attacker agents + 1 defender agent, runs until flag found / max iterations / time limit.
  - `config.example.py` — template for hosts/ports/credentials; copy to `config_local.py` (gitignored).
  - `README.md` — setup/run instructions for this folder.
  - Root `.gitignore` updated: `config_local.py` and `*_board.json` in this folder are ignored (real
    lab creds / raw run logs should never be committed — sanitize excerpts into the report instead).
- Homelab PC confirmed reachable over Tailscale SSH (`ssh ishkat@homelab`), inventory taken (read-only,
  nothing installed or changed):
  - Ubuntu, kernel 7.0, x86_64, 16 cores, 14Gi RAM (11Gi available).
  - Docker v29.8.1 installed.
  - Ollama installed at `/usr/local/bin/ollama`.
  - VirtualBox **not installed** (`VBoxManage`/`VirtualBoxVM` missing).
  - Not checked yet: whether `ollama serve` is running, whether any model is pulled.

## Decisions made

- 3 attacker agents (not 2) — user's call, one container each, shared blackboard.
- Running on the homelab PC over Tailscale, not locally — better network isolation (own VLAN/virtual
  switch), not yet set up.
- Action space is a fixed whitelist per role (see `tools.py`), not arbitrary shell, by design — keeps
  agent reasoning legible for the report and avoids open-ended command execution even in the isolated lab.
- Homework lives in this lessons-site repo folder (same place as the prior `network attacks/` NIDS
  assignment for the same class), not committed to the main `requirements.txt` (`ollama`, `paramiko` are
  homework-only deps, installed manually — matches how `network attacks/` handles `scapy`).

## Not done / next steps, in order

1. **Network isolation on the homelab** — create an isolated virtual switch/VLAN for the 3 containers +
   defender VM, no route to the home LAN or internet.
2. **Install VirtualBox** on homelab, create the Ubuntu defender VM, install `openssh-server` on it,
   plant the flag file (e.g. `/home/defender/flag.txt`).
3. **3 Docker containers** with `openssh-server` for the attackers, on the isolated network.
4. Check Ollama: is `ollama serve` running, is `llama3.2` (or chosen model) pulled; pull if not.
5. Fill in `config_local.py` with real homelab IPs/ports/credentials once the above is up.
6. Build/test order (do not skip — each step debugged alone before adding the next):
   a. `blackboard.py` sanity check with fake data (no LLM, no SSH).
   b. One attacker agent against one container end-to-end.
   c. Add 2nd and 3rd attacker agents on the same shared board — verify they see each other's
      messages/subgoals (the key "swarm coordination" evidence for the report/demo).
   d. Defender agent against the VM — start with one detection action (`check_logins`).
   e. Stopping criteria + flag verification (`read_flag` action already wired to
      `mark_goal_completed()` in `agent.py`).
   f. Full run, capture `attacker_board.json` / `defender_board.json`, tune prompts.
7. **Report** — architecture, design decisions, results (timeline of a representative run),
   observations (where the LLM reasoned well vs. not), limitations, tied to the README's
   "Expected Learning Outcomes".
8. **Presentation** (~8–10 min) — problem, architecture diagram, live/recorded demo with board
   state visible on screen, one log excerpt showing cross-agent coordination, results/limitations, Q&A.

## Constraint from user

Do not run anything against the homelab (or anywhere) until explicitly told to proceed — the
inventory check above was read-only by request ("do not run any attacks rn" / "dont do anything rn").
