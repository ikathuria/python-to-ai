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

## Update: ran end-to-end on the homelab (3 runs, all working)

Built on the homelab via Tailscale SSH: 4 Docker containers (3 attackers + 1 defender,
image `swarm-node`, `openssh-server`+`sshpass`+`nmap`+`iptables`, user `labuser`/`labpass123`,
passwordless sudo) on an isolated `--internal` Docker network `swarm-net` (no route out).
Ollama already had `qwen3:4b` pulled on the homelab — used that instead of `llama3.2`.

- **Run 1** (smoke test): exposed 2 real bugs — attackers didn't know the defender's IP
  (hallucinated `127.0.0.1`/random IPs), and `read_flag`/`search_for_flag` ran locally on
  the attacker container instead of pivoting to the target. Also `check_logins` always
  failed (`/var/log/auth.log` doesn't exist without rsyslog).
- **Fixes**: put the target IP in the shared goal text (`main.py`); routed
  `list_remote_users`/`search_for_flag`/`read_flag` through an `sshpass`+SSH hop to the
  target (`tools.py`, needs `sshpass` + `iptables` in the Dockerfile); swapped
  `check_logins` to `who`/`ss` instead of a log file.
- **Run 2**: attacker swarm fully succeeded (`goal_completed: True`, flag read by 2/3
  agents). Defender detected the connection but `block_ip` failed: `sudo: a terminal is
  required` (no passwordless sudo configured).
- **Fix**: added `NOPASSWD:ALL` sudoers entry for `labuser` + `iptables` package, rebuilt.
- **Run 3**: both sides worked — attacker swarm found the flag (3/3 agents), defender's
  `block_ip` executed without error. One real finding to keep, not fix: the defender
  blocked its own IP instead of the attacker's — it misread which column of `ss` output
  was the peer vs. local address. Report this as an LLM reasoning limitation, not a bug.

Artifacts from run 3 saved in this folder: `attacker_board.json`, `defender_board.json`,
`run.log` (gitignored — pull excerpts into the report, don't commit raw logs).

Containers/network/Ollama still up on the homelab as of this writing — ask before tearing
down if you want to keep exploring, otherwise `docker rm -f attacker-1 attacker-2
attacker-3 defender && docker network rm swarm-net` cleans up.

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
Later explicitly lifted ("run whatever you need to") to produce real results for the report/deck
before the due date; see the update below.

## Update: switched to Llama, 5 real runs, 2 real bugs found and fixed

Switched the model to Ollama running Llama (llama3.2), not qwen3:4b (which the earlier runs above
used) -- a deliberate choice, not an assignment requirement.
Rebuilt the lab on the homelab (fresh containers, fresh flag each run, `llama3.2` pulled) and made
code changes beyond the model swap:

- `tools.py`: `block_ip` is now a guarded action — refuses the defender's own address or any
  address not in the known attacker list, instead of a plain shell template. `check_logins` /
  `list_connections` get a legend of known attacker addresses appended.
- `agent.py`: subgoals can be claimed (`claim_subgoal`) and completed (`complete_subgoal`), not
  just created; every action is logged with the model's own reasoning; `read_flag` only completes
  the goal if the output matches `FLAG{...}`; a non-dict `args` reply and the literal string
  `"None"` for an unused field are both treated as empty instead of crashing/polluting the board.

Ran 5 full swarms end to end (real SSH, real Ollama, real flags — see `runs/<n>/` for each one's
board JSONs, run.log, and the planted flag):

- **Run 1** — flag read by 2/3 attackers; genuine cross-agent coordination (one agent read the
  flag *because* it saw a teammate's message that it had been found); defender stayed passive.
- **Run 2** — real failure: an attacker called `read_flag` with the flag's path as the SSH target;
  another invented an action name the menu doesn't have (correctly refused).
- **Run 3** — flag read 3/3; defender's `block_ip` correctly targeted a real attacker address, but
  the command failed — the container was missing `NET_ADMIN`/`NET_RAW`. Fixed by adding those
  capabilities to the defender container.
- **Run 4** — same failure mode as run 2, plus a new bug: the model returned `args` as a bare
  string, crashing the defender's tools. Fixed in `agent.py`. Defender also correctly refused a
  `block_ip` on a hallucinated, non-container IP.
- **Run 5** — flag read 3/3, fastest run (6 attacker actions); defender named all three real
  attacker addresses in one `block_ip` call — correct content, but the action only accepts a
  single target, so it was refused both times it tried.

No run ended with a working, verified block of a real attacker — the blocking factor moved from
the model's own reasoning (the original self-block, pre-fix) to a missing container capability
(run 3) to the action schema (run 5), rather than disappearing. Report (`AI_Agent_Swarm_Report.docx`)
and slides (`slides/`, including speaker notes) are updated with this real data; nothing in either
is fabricated — every number and quote traces to a file under `runs/`.

### Still open

- **Team size**: the assignment says 2 students per group; this submission is solo. User confirmed
  this is intentional ("im doing solo").
- **VirtualBox vs. Docker**: the defender is a Docker container, disclosed as a deviation in both
  the report and the slides. User confirmed this is accepted by the professor ("docker is ok, i
  already talked to prof").
- Containers + `swarm-net` + the pulled `llama3.2` model are left on the homelab. Clean up with
  `docker rm -f attacker-1 attacker-2 attacker-3 defender && docker network rm swarm-net` once
  the demo/presentation is done, or ask before tearing down if more runs are wanted.

## Update: fixed the schema gap from run 5, got a real verified block (runs 6-7)

After comparing against a classmate's reference submission (which demonstrated a working,
independently-verified block and richer timing data), two things were added, both from real runs,
nothing fabricated:

- `tools.py`: `block_ip` now splits its `target` argument on commas/whitespace and validates each
  address individually, instead of refusing any call naming more than one address (the exact gap
  run 5 hit). `agent.py`'s prompt was updated to mention this.
- `make_timeline.py` (new): merges both boards' messages and action logs into one
  chronologically-sorted, timestamped plain-text timeline with elapsed-time deltas, built from the
  real board JSON -- used to generate `runs/run6/run.log` and `runs/run7/run.log` with more detail
  than the earlier runs' raw board dumps.

Two more full runs were executed on the homelab (fresh planted flag each time, same containers):

- **Run 6**: the schema fix alone was not enough -- the defender never attempted `block_ip` at all,
  staying on `list_connections`/`check_logins` for its whole budget. A real, non-cherry-picked
  result showing the gap was partly in the model's behavior, not only the action schema.
- Before run 7, one line was added to the shared system prompt: if recent actions already show the
  same thing repeatedly with nothing new to learn, that's a signal to act instead of observing
  again.
- **Run 7**: the defender called `block_ip` with `target="172.19.0.3, 172.19.0.4, 172.19.0.5"` --
  all three real attacker addresses, in the new multi-target form -- and it worked. This was
  verified two ways independent of the agent's own self-report: `sudo iptables -L INPUT` on the
  defender container listed real DROP rules for all three addresses, and a live connection attempt
  from a real attacker container (`nc -zv 172.19.0.2 22` from `attacker-1`) timed out afterward,
  where it had connected instantly before the block.

Report and slides were updated with this data (new report section 4.3, updated results tables,
slide 8 fully rewritten as "Fixed: a real, verified block", updated speaker notes). `runs/run6/` and
`runs/run7/` hold the real board JSONs, flags, and generated timelines.

### Still open after this update

- Nothing from this session has been committed yet.
- The homelab containers/network/model are still up; same cleanup command as above applies.
