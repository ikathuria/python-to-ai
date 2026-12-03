# Run evidence

Seven real runs of `main.py` against the live Docker lab on the homelab, all with
`OLLAMA_MODEL = "llama3.2"`. Each folder has the real `attacker_board.json`,
`defender_board.json`, `run.log`, and the flag planted on the defender for that
run (`flag.txt`). Numbers below come directly from these files. Runs 6-7's
`run.log` is a timestamped timeline generated from the real board data by
`make_timeline.py` (merges both boards' messages/actions, sorted, with
elapsed-time deltas), not a raw print of the board.

| Run | Flag read? | Attacker actions | Defender actions | Notable finding |
|---|---|---|---|---|
| 1 | Yes (2/3 agents) | 17 | 10 | Genuine cross-agent coordination: attacker-2 read the flag because it saw attacker-3's message that the flag was found. Defender stayed passive (`list_connections` only). |
| 2 | No | 30 (iteration cap) | 10 | Full failure: attacker-1 called `read_flag` with the flag path as the SSH target; one agent invented a non-existent action name (correctly refused). |
| 3 | Yes (3/3) | 24 | 10 (incl. 1 `block_ip`, 1 parse error) | Defender correctly targeted a real attacker IP with `block_ip`, but the command failed: the container was missing `NET_ADMIN`/`NET_RAW`. Fixed before run 4. |
| 4 | No | 30 (iteration cap) | 10 (incl. 2 crashes, 1 refused `block_ip`, 1 refused hallucinated action) | New bug found: the model sometimes returns `args` as a plain string, crashing `check_logins`/`list_connections`. Fixed before run 5. Defender also correctly refused a `block_ip` on a non-container IP it invented (`192.168.1.100`). |
| 5 | Yes (3/3) | 6 (fastest run) | 10 (incl. 2 `block_ip`) | Defender named all three real attacker IPs correctly, but as one comma-joined string; the single-target action menu correctly refused it both times. |
| 6 | Yes (fresh flag) | 10 | 8 (no block attempted) | After fixing `block_ip` to accept several comma-separated targets, the defender still never attempted a block -- it stayed on `list_connections`/`check_logins` for its full budget. Shows the schema fix alone wasn't sufficient. |
| 7 | Yes (fresh flag) | 3 | 16 (incl. 7 `block_ip`, all succeeding) | After also nudging the prompt ("if you keep observing the same thing, act on it"), the defender called `block_ip` with `target="172.19.0.3, 172.19.0.4, 172.19.0.5"` -- all three real attacker addresses in one call -- and it worked. Verified independently (not just from the agent's own report): `sudo iptables -L INPUT` on the defender container showed DROP rules for all three addresses, and a real connection attempt from `attacker-1` (`nc -zv 172.19.0.2 22`) timed out afterward where it had connected instantly before. |

Earlier development (not included above) ran on `qwen3:4b` before switching to Llama
(`llama3.2`) for this submission; see `HANDOFF.md`.
