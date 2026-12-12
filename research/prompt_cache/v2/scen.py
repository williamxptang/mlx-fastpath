"""Shared-start scenarios for the PromptCache v2 proof (same messages for every stack). Round r of each:
- new4k : "[benchmark run r]" + first 4k corpus tokens + summarize ask. Differs at token ~7: nothing to reuse.
- doc4k / doc16k : the same first 4k / 16k corpus tokens, then question r (same document, new question).
- sys   : a fixed ~1.5k-token system message, then question r on its own ~500-token excerpt (new conversation)."""
import glob
QUESTIONS = ["What are the three most important findings, and why?",
             "Which numbers in the text look least reliable? Explain.",
             "Write a one-paragraph summary for a busy engineer.",
             "List every tool or library the text names.",
             "What would you test next, based on this text?"]
ASK = "\n\nSummarize the document above as a numbered list of its key findings, with numbers."
SCENARIOS = ["new4k", "doc4k", "doc16k", "sys"]


def corpus_ids(tok):
    docs = sorted(glob.glob("<staging>/Kmic-68/research/261118-transferable-ideas/**/*.md", recursive=True))
    return tok.encode("\n\n".join(open(p).read() for p in docs) * 3, add_special_tokens=False)


def messages(tok, corpus, scen, r):
    q = QUESTIONS[r % len(QUESTIONS)]
    if scen == "new4k":
        return [{"role": "user", "content": f"[benchmark run {r}]\n" + tok.decode(corpus[:4000]) + ASK}]
    if scen in ("doc4k", "doc16k"):
        n = 4000 if scen == "doc4k" else 16000
        return [{"role": "user", "content": tok.decode(corpus[:n]) + "\n\n" + q}]
    if scen == "sys":
        excerpt = tok.decode(corpus[30000 + r * 600: 30000 + r * 600 + 500])
        return [{"role": "system", "content": "You are a careful technical reviewer. Reference notes:\n" + tok.decode(corpus[20000:21500])},
                {"role": "user", "content": q + "\n\n" + excerpt}]
    raise ValueError(scen)
