"""Patch A2 on top of Patch A (fastpath Plan 4): periodic checkpoints never add a prompt batch.

Patch A broke the prompt batch at every multiple of --checkpoint-every. On Qwen4 with --cpu-moe each extra batch
costs ~0.65 s (expert weights go to the GPU once per ubatch), so a break that splits a ubatch costs more than the
checkpoint. A2: a periodic checkpoint is taken at the first batch start at least N tokens past the previous
checkpoint, with no forced break (spacing follows -b); the junction keeps its one forced break.
Exact-text edits, each must match once. usage: python3 apply_patch_a2.py /path/to/llama.cpp"""
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])

EDITS = {
    "tools/server/server-context.cpp": [
        ("    // a prompt position that gets a checkpoint besides user-message starts and the prompt end\n"
         "    bool is_extra_checkpoint_pos(int32_t pos, int32_t every) const {\n"
         "        return pos > 0 && (pos == n_junction || (every > 0 && pos % every == 0));\n"
         "    }\n",
         "    // the junction gets a checkpoint, with a batch break so that a batch starts there\n"
         "    bool is_junction_pos(int32_t pos) const {\n"
         "        return pos > 0 && pos == n_junction;\n"
         "    }\n"),
        ("                        // break at the junction and every checkpoint_every tokens, so a batch starts there\n"
         "                        if (do_checkpoint && slot.is_extra_checkpoint_pos(slot.prompt.n_tokens(), params_base.checkpoint_every)) {\n",
         "                        // break at the junction, so a batch starts there (periodic checkpoints take the\n"
         "                        // natural batch starts instead: a break would add a batch)\n"
         "                        if (do_checkpoint && slot.is_junction_pos(slot.prompt.n_tokens())) {\n"),
        ("                    const bool is_extra_pos = slot.is_extra_checkpoint_pos(n_tokens_start, params_base.checkpoint_every);\n",
         "                    // periodic: the first batch start at least checkpoint_every tokens past the previous checkpoint\n"
         "                    const bool is_periodic_pos = params_base.checkpoint_every > 0 && n_tokens_start > 0 &&\n"
         "                        (slot.prompt.checkpoints.empty() ||\n"
         "                         n_tokens_start >= slot.prompt.checkpoints.back()->n_tokens + params_base.checkpoint_every);\n"
         "                    const bool is_extra_pos = slot.is_junction_pos(n_tokens_start) || is_periodic_pos;\n"),
    ],
    "common/arg.cpp": [(
        "        string_format(\"also create a context checkpoint every N prompt tokens, inside messages too \"\n"
        "            \"(default: %d, 0 = off)\", params.checkpoint_every),\n",
        "        string_format(\"also create a context checkpoint at the first prompt batch start at least N tokens past \"\n"
        "            \"the previous one, inside messages too; adds no batches, so the spacing follows --batch-size \"\n"
        "            \"(default: %d, 0 = off)\", params.checkpoint_every),\n",
    )],
    "common/common.h": [(
        "    int32_t checkpoint_every        = 0;   // also a checkpoint every N prompt tokens (0 = off)\n",
        "    int32_t checkpoint_every        = 0;   // also a checkpoint at the first batch start >= N tokens past the\n"
        "                                           // previous one (0 = off)\n",
    )],
    "tools/server/README.md": [(
        "| `--checkpoint-every N` | also create a context checkpoint every N prompt tokens, inside messages too (default: 0, 0 = off)<br/>(env: LLAMA_ARG_CHECKPOINT_EVERY) |\n",
        "| `--checkpoint-every N` | also create a context checkpoint at the first prompt batch start at least N tokens past the previous one, inside messages too; adds no batches, so the spacing follows --batch-size (default: 0, 0 = off)<br/>(env: LLAMA_ARG_CHECKPOINT_EVERY) |\n",
    )],
}

for rel, edits in EDITS.items():
    p = ROOT / rel
    s = p.read_text()
    for old, new in edits:
        n = s.count(old)
        assert n == 1, f"{rel}: anchor found {n} times: {old[:80]!r}"
        s = s.replace(old, new)
    p.write_text(s)
    print(f"patched {rel} ({len(edits)} edits)")
