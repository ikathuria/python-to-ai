"""One autonomous agent: read board -> ask the LLM -> act over SSH -> update board."""

import json
import re
import time

import ollama

import tools


SYSTEM_PROMPT = """You are {name}, a {role} agent in an authorized cybersecurity lab exercise.
You coordinate with your teammates only through the shared blackboard below.
Available actions: {actions}

Reply with ONLY a JSON object, no other text, in this exact shape:
{{
  "reasoning": "one sentence on why",
  "message": "optional note to post to teammates, or empty string",
  "subgoal": "optional new subgoal to add, or empty string",
  "action": "<one action name from the list above>",
  "args": {{"target": "<host/ip if the action needs one, else empty string>"}}
}}
"""


def build_prompt(name, role, board_state, action_menu):
    system = SYSTEM_PROMPT.format(name=name, role=role, actions=list(action_menu.keys()))
    context = (
        f"Goals: {board_state['goals']}\n"
        f"Open subgoals: {[sg for sg in board_state['subgoals'] if sg['status'] == 'open']}\n"
        f"Recent messages: {board_state['messages'][-5:]}\n"
        f"Recent actions: {board_state['action_log'][-5:]}\n"
    )
    return system, context


def parse_response(text):
    # Models sometimes wrap JSON in prose or code fences -- pull out the first {...} block.
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


class Agent:
    def __init__(self, name, role, host_cfg, board, action_menu, model="llama3.2"):
        self.name = name
        self.role = role
        self.host_cfg = host_cfg
        self.board = board
        self.action_menu = action_menu
        self.model = model

    def step(self):
        state = self.board.read()
        system, context = build_prompt(self.name, self.role, state, self.action_menu)

        response = ollama.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": context},
            ],
        )
        parsed = parse_response(response["message"]["content"])
        if parsed is None:
            self.board.log_action(self.name, "parse_error", {}, response["message"]["content"][:200])
            return

        if parsed.get("message"):
            self.board.post_message(self.name, parsed["message"])
        if parsed.get("subgoal"):
            self.board.add_subgoal(parsed["subgoal"], owner=self.name)

        action = parsed.get("action")
        args = parsed.get("args", {})
        try:
            client = tools.ssh_connect(self.host_cfg)
            result = tools.run_action(client, action, self.action_menu, args)
            client.close()
        except Exception as exc:
            result = {"stdout": "", "stderr": str(exc)}

        self.board.log_action(self.name, action, args, result)

        if action == "read_flag" and result.get("stdout"):
            self.board.mark_goal_completed()

    def run(self, max_iterations, time_limit_seconds):
        start = time.time()
        for _ in range(max_iterations):
            if self.board.is_goal_completed():
                break
            if time.time() - start > time_limit_seconds:
                break
            self.step()
            time.sleep(2)  # avoid hammering Ollama / SSH
