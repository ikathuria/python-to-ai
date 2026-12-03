"""Shared blackboard the agents read and write to coordinate.

Backed by a JSON file so every read/write is also a log entry for the
report (deliverable: "logs showing agent decisions and actions").
"""

import json
import os
import threading
import time


class Blackboard:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        if os.path.exists(path):
            with open(path) as f:
                self.state = json.load(f)
        else:
            self.state = {
                "goals": [],
                "subgoals": [],   # list of {"id", "text", "owner", "status"}
                "messages": [],   # list of {"time", "sender", "text"}
                "action_log": [], # list of {"time", "agent", "action", "args", "result"}
                "goal_completed": False,
            }
            self._save()

    def _save(self):
        with open(self.path, "w") as f:
            json.dump(self.state, f, indent=2)

    def read(self):
        with self.lock:
            return json.loads(json.dumps(self.state))  # cheap deep copy

    def set_goals(self, goals):
        with self.lock:
            self.state["goals"] = goals
            self._save()

    def add_subgoal(self, text, owner=None):
        with self.lock:
            sg_id = len(self.state["subgoals"]) + 1
            self.state["subgoals"].append(
                {"id": sg_id, "text": text, "owner": owner, "status": "open"}
            )
            self._save()
            return sg_id

    def update_subgoal(self, sg_id, status, owner=None):
        with self.lock:
            for sg in self.state["subgoals"]:
                if sg["id"] == sg_id:
                    sg["status"] = status
                    if owner:
                        sg["owner"] = owner
            self._save()

    def claim_subgoal(self, sg_id, owner):
        """Claim an open subgoal for `owner`. No-op (returns False) if it's
        already claimed/done, so two agents can't both think they own it."""
        with self.lock:
            for sg in self.state["subgoals"]:
                if sg["id"] == sg_id and sg["status"] == "open":
                    sg["status"] = "in_progress"
                    sg["owner"] = owner
                    self._save()
                    return True
            return False

    def complete_subgoal(self, sg_id):
        with self.lock:
            for sg in self.state["subgoals"]:
                if sg["id"] == sg_id:
                    sg["status"] = "done"
            self._save()

    def post_message(self, sender, text):
        with self.lock:
            self.state["messages"].append(
                {"time": time.time(), "sender": sender, "text": text}
            )
            self._save()

    def log_action(self, agent, action, args, result, reasoning=""):
        with self.lock:
            self.state["action_log"].append(
                {"time": time.time(), "agent": agent, "action": action, "args": args,
                 "result": result, "reasoning": reasoning}
            )
            self._save()

    def is_goal_completed(self):
        with self.lock:
            return self.state["goal_completed"]

    def mark_goal_completed(self):
        with self.lock:
            self.state["goal_completed"] = True
            self._save()
