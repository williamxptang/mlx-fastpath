"""Patch A for llama.cpp 8e821c7 (fastpath Plan 4): context checkpoints inside one prompt.

--checkpoint-junction-min N (default 512, 0 = off): when a new prompt leaves the slot's cached one at position j
(the shared prefix) and j is at least N tokens past what is reused, prefill makes a checkpoint at j, so the next
prompt with the same front restores it.
--checkpoint-every N (default 0 = off): also a checkpoint every N prompt tokens.
Both keep a 64-token gap to the previous checkpoint. Every edit is an exact-text replacement that must match once.
usage: python3 apply_patch_a.py /path/to/llama.cpp"""
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
GAP = 64

EDITS = {
    "common/common.h": [(
        "    int32_t checkpoint_min_step = 8192;  // minimum spacing between context checkpoints\n",
        "    int32_t checkpoint_min_step = 8192;  // minimum spacing between context checkpoints\n"
        "    int32_t checkpoint_every        = 0;   // also a checkpoint every N prompt tokens (0 = off)\n"
        "    int32_t checkpoint_junction_min = 512; // checkpoint where a prompt leaves the cached one, if >= N tokens\n"
        "                                           // past the reused state (0 = off)\n",
    )],
    "common/arg.cpp": [(
        "    ).set_env(\"LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT\").set_examples({LLAMA_EXAMPLE_SERVER}));\n",
        "    ).set_env(\"LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT\").set_examples({LLAMA_EXAMPLE_SERVER}));\n"
        "    add_opt(common_arg(\n"
        "        {\"--checkpoint-every\"}, \"N\",\n"
        "        string_format(\"also create a context checkpoint every N prompt tokens, inside messages too \"\n"
        "            \"(default: %d, 0 = off)\", params.checkpoint_every),\n"
        "        [](common_params & params, int value) {\n"
        "            if (value < 0) {\n"
        "                throw std::invalid_argument(\"checkpoint-every must be non-negative\");\n"
        "            }\n"
        "            params.checkpoint_every = value;\n"
        "        }\n"
        "    ).set_env(\"LLAMA_ARG_CHECKPOINT_EVERY\").set_examples({LLAMA_EXAMPLE_SERVER}));\n"
        "    add_opt(common_arg(\n"
        "        {\"--checkpoint-junction-min\"}, \"N\",\n"
        "        string_format(\"create a context checkpoint where a new prompt leaves the cached one, if that point \"\n"
        "            \"is at least N tokens past the reused state, so the next prompt with the same start can reuse it \"\n"
        "            \"(default: %d, 0 = off)\", params.checkpoint_junction_min),\n"
        "        [](common_params & params, int value) {\n"
        "            if (value < 0) {\n"
        "                throw std::invalid_argument(\"checkpoint-junction-min must be non-negative\");\n"
        "            }\n"
        "            params.checkpoint_junction_min = value;\n"
        "        }\n"
        "    ).set_env(\"LLAMA_ARG_CHECKPOINT_JUNCTION_MIN\").set_examples({LLAMA_EXAMPLE_SERVER}));\n",
    )],
    "tools/server/server-context.cpp": [
        ("struct server_slot {\n    int id;\n",
         "struct server_slot {\n    int id;\n\n"
         "    // where the current prompt leaves the previously cached one, if it gets a checkpoint (-1 = none)\n"
         "    int32_t n_junction = -1;\n\n"
         "    // a prompt position that gets a checkpoint besides user-message starts and the prompt end\n"
         "    bool is_extra_checkpoint_pos(int32_t pos, int32_t every) const {\n"
         "        return pos > 0 && (pos == n_junction || (every > 0 && pos % every == 0));\n"
         "    }\n"),
        ("    void reset() {\n        SLT_DBG(*this, \"%s\", \"\\n\");\n\n        spec_is_replay = false;\n",
         "    void reset() {\n        SLT_DBG(*this, \"%s\", \"\\n\");\n\n        spec_is_replay = false;\n"
         "        n_junction     = -1;\n"),
        # after the checkpoints past the shared prefix are erased: n_prefix and the restored n_past are final
        ("                                        it = slot.prompt.checkpoints.erase(it);\n"
         "                                    } else {\n"
         "                                        ++it;\n"
         "                                    }\n"
         "                                }\n"
         "                            }\n",
         "                                        it = slot.prompt.checkpoints.erase(it);\n"
         "                                    } else {\n"
         "                                        ++it;\n"
         "                                    }\n"
         "                                }\n"
         "                            }\n\n"
         "                            // the junction: where the new prompt leaves the cached one. A checkpoint there lets\n"
         "                            // the next prompt with the same start reuse it, also inside one message\n"
         "                            slot.n_junction = -1;\n"
         "                            if (params_base.checkpoint_junction_min > 0 && n_prefix < slot.task->n_tokens() &&\n"
         "                                n_prefix - n_past >= params_base.checkpoint_junction_min) {\n"
         "                                slot.n_junction = n_prefix;\n"
         "                                SLT_TRC(slot, \"junction checkpoint planned at n_tokens = %d (n_past = %d)\\n\", n_prefix, n_past);\n"
         "                            }\n"),
        ("                            if (pos == last_user_pos || checkpoints.empty() || pos > checkpoints.back()->n_tokens + params_base.checkpoint_min_step) {\n"
         "                                break;\n"
         "                            }\n"
         "                        }\n",
         "                            if (pos == last_user_pos || checkpoints.empty() || pos > checkpoints.back()->n_tokens + params_base.checkpoint_min_step) {\n"
         "                                break;\n"
         "                            }\n"
         "                        }\n\n"
         "                        // break at the junction and every checkpoint_every tokens, so a batch starts there\n"
         "                        if (do_checkpoint && slot.is_extra_checkpoint_pos(slot.prompt.n_tokens(), params_base.checkpoint_every)) {\n"
         "                            break;\n"
         "                        }\n"),
        ("                    const bool is_last_user_message = n_tokens_start == last_user_pos;\n",
         "                    const bool is_last_user_message = n_tokens_start == last_user_pos;\n"
         "                    const bool is_extra_pos = slot.is_extra_checkpoint_pos(n_tokens_start, params_base.checkpoint_every);\n"),
        ("                        if (!is_user_start && !near_prompt_end) {\n",
         "                        if (!is_user_start && !near_prompt_end && !is_extra_pos) {\n"),
        ("                            n_tokens_start > slot.prompt.checkpoints.back()->n_tokens + params_base.checkpoint_min_step);\n",
         "                            n_tokens_start > slot.prompt.checkpoints.back()->n_tokens + params_base.checkpoint_min_step ||\n"
         f"                            (is_extra_pos && n_tokens_start >= slot.prompt.checkpoints.back()->n_tokens + {GAP}));\n"),
    ],
    "tools/server/README.md": [(
        "| `-cms, --checkpoint-min-step N` | minimum spacing between context checkpoints in tokens (default: 8192, 0 = no minimum)<br/>(env: LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT) |\n",
        "| `-cms, --checkpoint-min-step N` | minimum spacing between context checkpoints in tokens (default: 8192, 0 = no minimum)<br/>(env: LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT) |\n"
        "| `--checkpoint-every N` | also create a context checkpoint every N prompt tokens, inside messages too (default: 0, 0 = off)<br/>(env: LLAMA_ARG_CHECKPOINT_EVERY) |\n"
        "| `--checkpoint-junction-min N` | create a context checkpoint where a new prompt leaves the cached one, if that point is at least N tokens past the reused state, so the next prompt with the same start can reuse it (default: 512, 0 = off)<br/>(env: LLAMA_ARG_CHECKPOINT_JUNCTION_MIN) |\n",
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
