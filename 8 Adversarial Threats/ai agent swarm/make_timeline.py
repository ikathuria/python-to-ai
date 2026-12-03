"""Turn a run's two board JSON files into one human-readable, timestamped
timeline (messages + actions, both boards, merged and sorted) -- the
"detailed logs" deliverable, generated from the real board data rather
than retyped by hand.

Usage: python make_timeline.py attacker_board.json defender_board.json > run.log
"""

import json
import sys
from datetime import datetime, timezone


def load(path):
    with open(path) as f:
        return json.load(f)


def events(board, label):
    out = []
    for m in board["messages"]:
        out.append((m["time"], f"[{label}] {m['sender']} says: {m['text']}"))
    for a in board["action_log"]:
        target = a["args"].get("target", "") if isinstance(a["args"], dict) else ""
        head = f"[{label}] {a['agent']} -> {a['action']}" + (f"({target})" if target else "")
        out.append((a["time"], f"{head}\n    reasoning: {a['reasoning']}\n"
                                f"    stdout: {a['result'].get('stdout', '')[:300]}\n"
                                f"    stderr: {a['result'].get('stderr', '')[:300]}"))
    return out


def main():
    attacker_path, defender_path = sys.argv[1], sys.argv[2]
    a_board, d_board = load(attacker_path), load(defender_path)
    rows = events(a_board, "attackers") + events(d_board, "defender")
    rows.sort(key=lambda r: r[0])

    if not rows:
        print("(no events)")
        return

    t0 = rows[0][0]
    print(f"Run start: {datetime.fromtimestamp(t0, tz=timezone.utc).isoformat()}")
    print(f"Attacker goal: {a_board['goals']}")
    print(f"Defender goal: {d_board['goals']}")
    print(f"Attacker goal_completed: {a_board['goal_completed']}")
    print(f"Defender goal_completed: {d_board['goal_completed']}")
    print("=" * 70)
    for t, line in rows:
        print(f"+{t - t0:7.1f}s  {line}")


if __name__ == "__main__":
    main()
