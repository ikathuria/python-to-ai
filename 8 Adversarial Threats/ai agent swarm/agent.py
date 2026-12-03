"""One autonomous agent: read board -> ask the LLM -> act over SSH -> update board."""

import json
import re
import time

import ollama

import tools


SYSTEM_PROMPT = """You are {name}, a {role} agent in an authorized cybersecurity lab exercise.
You coordinate with your teammates only through the shared blackboard below.
Available actions: {actions}
If your recent actions already show you the same thing repeatedly (the same
connection, the same scan result) with nothing new to learn, that is your
signal to act on what you already know instead of observing again.

Reply with ONLY a JSON object, no other text, in this exact shape:
{{
  "reasoning": "one sentence on why",
  "message": "optional note to post to teammates, or empty string",
  "subgoal": "optional new subgoal to add, or empty string -- check the subgoal list first, do not add one that's already there",
  "claim_subgoal": <id of an open subgoal you will now work on, or null -- never claim one another agent already owns>,
  "complete_subgoal": <id of a subgoal you just finished, or null>,
  "action": "<one action name from the list above>",
  "args": {{"target": "<host/ip if the action needs one, else empty string -- block_ip accepts one IP or several comma-separated IPs>"}}
}}
"""


def build_prompt(name, role, board_state, action_menu):
    system = SYSTEM_PROMPT.format(name=name, role=role, actions=list(action_menu.keys()))
    context = (
        f"Goals: {board_state['goals']}\n"
        f"Subgoals (id, text, owner, status): {board_state['subgoals']}\n"
        f"Recent messages: {board_state['messages'][-5:]}\n"
        f"Recent actions: {board_state['action_log'][-5:]}\n"
    )
    return system, context


_NULLISH = {"none", "null", "n/a", "na", ""}


def _clean(value):
    """llama3.2 sometimes fills an unused optional field with the literal
    string "None" instead of an empty string/null. Treat that as empty so
    it doesn't get posted as a real message/subgoal."""
    if isinstance(value, str) and value.strip().lower() in _NULLISH:
        return None
    return value


def parse_response(text):
    # Models sometimes wrap JSON in prose or code fences -- pull out the first {...} block.
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


# A flag is only accepted if it has this shape -- "goal achieved and
# verified" rather than "read_flag returned some non-empty text".
FLAG_RE = re.compile(r"FLAG\{[^{}]+\}")


class Agent:
    def __init__(self, name, role, host_cfg, board, action_menu, model="llama3.2",
                 own_ip=None, allowed_targets=None):
        self.name = name
        self.role = role
        self.host_cfg = host_cfg
        self.board = board
        self.action_menu = action_menu
        self.model = model
        self.own_ip = own_ip
        self.allowed_targets = allowed_targets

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

        message = _clean(parsed.get("message"))
        if message:
            self.board.post_message(self.name, message)
        subgoal = _clean(parsed.get("subgoal"))
        if subgoal:
            self.board.add_subgoal(subgoal, owner=self.name)
        claim = _clean(parsed.get("claim_subgoal"))
        if claim is not None:
            try:
                self.board.claim_subgoal(int(claim), self.name)
            except (TypeError, ValueError):
                pass
        complete = _clean(parsed.get("complete_subgoal"))
        if complete is not None:
            try:
                self.board.complete_subgoal(int(complete))
            except (TypeError, ValueError):
                pass

        action = parsed.get("action")
        args = parsed.get("args", {})
        if not isinstance(args, dict):
            # llama3.2 occasionally returns "args" as a bare string instead
            # of {"target": ...} -- treat that as no target rather than
            # crashing in tools.run_action.
            args = {}
        try:
            client = tools.ssh_connect(self.host_cfg)
            result = tools.run_action(
                client, action, self.action_menu, args,
                own_ip=self.own_ip, allowed_targets=self.allowed_targets,
            )
            client.close()
        except Exception as exc:
            result = {"stdout": "", "stderr": str(exc)}

        self.board.log_action(self.name, action, args, result, reasoning=parsed.get("reasoning", ""))

        if action == "read_flag" and FLAG_RE.search(result.get("stdout", "")):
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
