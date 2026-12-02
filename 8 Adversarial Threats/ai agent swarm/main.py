"""Entry point: spins up 3 attacker agents (shared blackboard) and 1 defender
agent (separate blackboard), runs them concurrently, and stops on the
shared-board stopping criteria.

This file only wires things together -- it does not run anything by
itself when imported, and it is not executed by this plan. Run it
yourself, deliberately, once your isolated lab (containers + VM, no route
to the real network) is actually up.
"""

import threading

import tools
from agent import Agent
from blackboard import Blackboard

try:
    from config_local import (
        ATTACKER_HOSTS, DEFENDER_HOST, OLLAMA_MODEL,
        MAX_ITERATIONS, TIME_LIMIT_SECONDS, FLAG_PATH,
    )
except ImportError as exc:
    raise SystemExit(
        "Copy config.example.py to config_local.py and fill in your lab's real values."
    ) from exc


def main():
    attacker_board = Blackboard("attacker_board.json")
    defender_board = Blackboard("defender_board.json")

    attacker_board.set_goals(
        [f"Find and read the test flag at {FLAG_PATH} on target host {DEFENDER_HOST['host']}"]
    )
    defender_board.set_goals(["Detect and log suspicious attacker activity"])

    attacker_ips = {cfg["host"] for cfg in ATTACKER_HOSTS}

    attackers = [
        Agent(cfg["name"], "attacker", cfg, attacker_board, tools.ATTACKER_ACTIONS,
              model=OLLAMA_MODEL, own_ip=cfg["host"])
        for cfg in ATTACKER_HOSTS
    ]
    defender = Agent(DEFENDER_HOST["name"], "defender", DEFENDER_HOST, defender_board, tools.DEFENDER_ACTIONS,
                      model=OLLAMA_MODEL, own_ip=DEFENDER_HOST["host"], allowed_targets=attacker_ips)

    threads = [
        threading.Thread(target=a.run, args=(MAX_ITERATIONS, TIME_LIMIT_SECONDS))
        for a in attackers
    ]
    threads.append(threading.Thread(target=defender.run, args=(MAX_ITERATIONS, TIME_LIMIT_SECONDS)))

    for t in threads:
        t.start()
    for t in threads:
        t.join()

    print("Attacker board:", attacker_board.read())
    print("Defender board:", defender_board.read())


if __name__ == "__main__":
    main()
