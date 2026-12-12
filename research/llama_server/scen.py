"""Scenarios for the llama-server prompt-cache benchmark (fastpath Plan 4, step 1).

Every scenario is a sequence of calls; `request(name, step, ...)` gives the chat request body (messages, tools) of
call `step`. Sizes are in tokens of the served model: the client measures characters per token once with the
server's own /tokenize, so no tokenizer is downloaded. `salt` is a first line that keeps one benchmark run from
reusing another run's cache (the same salt within a run, a new one per run).

- new4k : "[benchmark run r]" + 4k document tokens + summarize ask. Differs at token ~7: nothing to reuse.
- doc4k / doc16k / doc60k : the same first 4k / 16k / 60k document tokens, then question r (same document, new
          question). doc60k is the size real OpenCode sessions reach (~60k tokens).
- sys   : a fixed ~1.5k-token system message, then question r on its own ~500-token excerpt.
- agent : OpenCode-like. A fixed ~8k-token system prompt plus 12 tool definitions, a task, then per call one more
          turn: an assistant tool call and a ~1.5k-token tool result; every third turn the user adds a follow-up.
          Append-only: call r+1 starts with all of call r.
- agent-replay : the same, but only the newest assistant turn carries its thinking (`reasoning_content`); the next
          call drops it, so the prompt leaves the stored one inside the history, at an assistant message.
- nar-replay : NAR run B's recorded narrator prompts in order (6 calls), sent the way NAR's bridge sends them: its
          one system line plus ONE user message holding the whole prompt. Consecutive prompts diverge inside that
          message (the tracked-state block)."""
import glob
import json
import os

STAGING = "<staging>"
CORPUS_GLOB = STAGING + "/Kmic-68/research/261118-transferable-ideas/**/*.md"
NAR_CALLS = "<narrator-calls>"
# the narrator app's one system line (not published), sent as the system message of every call
NAR_SYSTEM = "<omitted: narrator-app system prompt>"
QUESTIONS = ["What are the three most important findings, and why?",
             "Which numbers in the text look least reliable? Explain.",
             "Write a one-paragraph summary for a busy engineer.",
             "List every tool or library the text names.",
             "What would you test next, based on this text?"]
ASK = "\n\nSummarize the document above as a numbered list of its key findings, with numbers."
SCENARIOS = ["new4k", "doc4k", "doc16k", "doc60k", "sys", "agent", "agent-replay", "nar-replay"]
DOC_TOKENS = {"doc4k": 4000, "doc16k": 16000, "doc60k": 60000}
AGENT_TOOLS = ["read_file", "write_file", "edit_file", "list_dir", "grep", "glob", "bash", "web_fetch",
               "todo_read", "todo_write", "task", "ask_user"]


def load_corpus(pattern=CORPUS_GLOB):
    docs = sorted(glob.glob(pattern, recursive=True))
    assert docs, f"no corpus files match {pattern}"
    return "\n\n".join(open(p).read() for p in docs) * 3


class Doc:
    """The corpus cut by token counts, using a measured characters-per-token ratio."""

    def __init__(self, text, chars_per_token):
        assert chars_per_token > 0
        self.text, self.cpt = text, chars_per_token

    def take(self, start, n):
        a, b = int(start * self.cpt), int((start + n) * self.cpt)
        assert b <= len(self.text), f"corpus too short for tokens {start}..{start + n}"
        return self.text[a:b]


def tool_defs():
    return [{"type": "function", "function": {
        "name": name, "description": f"{name.replace('_', ' ').capitalize()}. Use it only when the task needs it; "
                                     "paths are relative to the project root.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "File or folder path."},
            "query": {"type": "string", "description": "Pattern, command or text, depending on the tool."},
            "limit": {"type": "integer", "description": "Most lines or results to return."}},
            "required": ["path"]}}} for name in AGENT_TOOLS]


def _agent_turn(doc, t, thinking):
    call_id = f"call_{t}"
    assistant = {"role": "assistant", "content": f"Reading part {t} of the notes.",
                 "tool_calls": [{"id": call_id, "type": "function", "function": {
                     "name": "read_file", "arguments": json.dumps({"path": f"notes/part{t}.md", "limit": 400})}}]}
    if thinking:
        assistant["reasoning_content"] = (f"The task needs part {t}. I have read parts 0 to {t - 1}; the next one "
                                          "should say which measurements were repeated. " + doc.take(60000 + 200 * t, 150))
    out = [assistant, {"role": "tool", "tool_call_id": call_id, "content": doc.take(40000 + 1500 * t, 1500)}]
    if t % 3 == 2:
        out.append({"role": "user", "content": "Also: " + QUESTIONS[t % len(QUESTIONS)]})
    return out


def _agent(doc, step, salt, replay):
    system = (salt + "You are a coding agent working in the user's repository. Use the tools to read before you "
              "write, keep edits small, and report what you changed.\n\n# Project notes\n" + doc.take(0, 8000))
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": "Read the notes part by part and list every measured speedup with its number."}]
    for t in range(step):
        msgs += _agent_turn(doc, t, thinking=replay and t == step - 1)
    return {"messages": msgs, "tools": tool_defs()}


def nar_prompts(calls_dir=NAR_CALLS):
    files = sorted(glob.glob(os.path.join(calls_dir, "*-gm-prompt.txt")))
    assert files, f"no *-gm-prompt.txt in {calls_dir}"
    return files


def n_steps(name, rounds, calls_dir=NAR_CALLS):
    return min(rounds, len(nar_prompts(calls_dir))) if name == "nar-replay" else rounds


def request(name, step, doc, salt="", calls_dir=NAR_CALLS):
    """Chat request body (without model/sampling settings) for call `step` of scenario `name`."""
    q = QUESTIONS[step % len(QUESTIONS)]
    if name == "new4k":
        return {"messages": [{"role": "user", "content": salt + f"[benchmark run {step}]\n" + doc.take(0, 4000) + ASK}]}
    if name in DOC_TOKENS:
        n = DOC_TOKENS[name]
        return {"messages": [{"role": "user", "content": salt + doc.take(0, n) + "\n\n" + q}]}
    if name == "sys":
        return {"messages": [
            {"role": "system", "content": salt + "You are a careful technical reviewer. Reference notes:\n" + doc.take(20000, 1500)},
            {"role": "user", "content": q + "\n\n" + doc.take(30000 + step * 600, 500)}]}
    if name in ("agent", "agent-replay"):
        return _agent(doc, step, salt, replay=name == "agent-replay")
    if name == "nar-replay":
        prompt = open(nar_prompts(calls_dir)[step]).read()
        return {"messages": [{"role": "system", "content": salt + NAR_SYSTEM}, {"role": "user", "content": prompt}]}
    raise ValueError(name)
