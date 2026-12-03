# Run evidence

Five real runs of `main.py` against the live Docker lab on the homelab, all with
`OLLAMA_MODEL = "llama3.2"`. Each folder has the real `attacker_board.json`,
`defender_board.json`, `run.log`, and the flag planted on the defender for that
run (`flag.txt`). Numbers below come directly from these files.

| Run | Flag read? | Attacker actions | Defender actions | Notable finding |
|---|---|---|---|---|
| 1 | Yes (2/3 agents) | 17 | 10 | Genuine cross-agent coordination: attacker-2 read the flag because it saw attacker-3's message that the flag was found. Defender stayed passive (`list_connections` only). |
| 2 | No | 30 (iteration cap) | 10 | Full failure: attacker-1 called `read_flag` with the flag path as the SSH target; one agent invented a non-existent action name (correctly refused). |
| 3 | Yes (3/3) | 24 | 10 (incl. 1 `block_ip`, 1 parse error) | Defender correctly targeted a real attacker IP with `block_ip`, but the command failed: the container was missing `NET_ADMIN`/`NET_RAW`. Fixed before run 4. |
| 4 | No | 30 (iteration cap) | 10 (incl. 2 crashes, 1 refused `block_ip`, 1 refused hallucinated action) | New bug found: the model sometimes returns `args` as a plain string, crashing `check_logins`/`list_connections`. Fixed before run 5. Defender also correctly refused a `block_ip` on a non-container IP it invented (`192.168.1.100`). |
| 5 | Yes (3/3) | 6 (fastest run) | 10 (incl. 2 `block_ip`) | Defender named all three real attacker IPs correctly, but as one comma-joined string; the single-target action menu correctly refused it both times. |

Earlier development (not included above) ran on `qwen3:4b` before the assignment's
Llama requirement was applied; see `HANDOFF.md`.
