"""Prompt (prefix) cache for `generate` / `generate_ngram`: a repeated or extended prompt prefills only the tokens after
its longest saved checkpoint.

    pc = fp.PromptCache(max_bytes=2 << 30)
    fp.generate(engine, ids, cache=pc)          # first call: full prefill, saves copies at checkpoints
    fp.generate(engine, ids, cache=pc)          # same prompt again: only the tokens after the last checkpoint

Built on mlx-lm's `LRUPromptCache` (its trie and byte counters; eviction and limits are kept here). What is added:
- Checkpoints: the end of the first chat turn (system prompt + tools, for a new conversation with the same setup), the
  end of the last chat turn (a follow-up replays the answer differently from how this prompt opened it, so it agrees
  only up to there; a prompt that ends in an end-of-turn token has no such checkpoint) and `len(prompt) - 1` (an exact repeat still has a token left to feed; optiq's engine refuses an
  empty prompt; a saved state never holds generated or draft tokens). A checkpoint is stored only if it adds at least
  `min_tokens` tokens to the previous one (the previous planned checkpoint, whether or not it was then stored). The last one stored is a full entry; the tokens after it (at most
  `min_tokens`) go to the engine in one pass (one chunk while `min_tokens` < `prefill_step`), so a new prompt costs
  one model pass more than its prefill blocks per checkpoint stored off the block grid (`len - 1` for a plain prompt;
  the first and last turn ends of a chat prompt; a junction, below).
  Hybrid models (Qwen3.5: GDN layers can't be trimmed) store the earlier checkpoints as snapshots: a copy of only the
  layers that can't be trimmed (the GDN state, 18.6 MB on Qwen3.5-2B), owned by the prompt's full entry (that GDN
  state plus the attention KV up to it: 32 KB/token + 48 MB on the 9B). A snapshot is restored as the owner's state
  with its other layers (attention KV) cut back to the snapshot, copying only the KV rows up to it (in 256-row steps),
  and the snapshot's layers put in: bit for bit the owner's state at that point. Snapshots are also taken every
  `snapshot_every` tokens (2048; a multiple of `prefill_step` costs no extra pass) and, when a new prompt leaves the
  stored prompts at least `JUNCTION_MIN_TOKENS` (512) past what it reused, at that point (DeepSeek-V4's periodic
  checkpoints of the fixed-size state; oMLX's junction snapshot). So the same document with a new question reuses it
  up to the last `snapshot_every` boundary, and a third question up to where the second left the first. The same
  min-gap rule applies, so a turn end under `min_tokens` past a snapshot is not stored. Snapshots wait in memory
  until the full entry is stored; the full entry is stored first and the earliest snapshots are dropped if all don't
  fit. A snapshot is evicted before its owner (the owner is moved behind its snapshots on every store and hit) and
  goes with it.
  Prefill chunks stay on the `prefill_step` grid wherever a prompt resumes. A checkpoint off the grid (a turn end, a
  junction, `len - 1`) splits a chunk, so a cached run's chunks differ from an uncached prefill's and its greedy text
  can differ at bf16 near-ties (3 of 20 requests in the M5 benchmark, the same 3 as with 0.1.12).
  An attention-only model (trimmable cache) gets only the `len - 1` checkpoint: a longer saved prompt is cut back to
  the shared prefix.
  Sliding-window caches (Gemma 4) count as trimmable until the window fills (a longer entry then drops shorter
  ones); past the window a longer entry can't be cut back, so a new conversation there reuses nothing (speed only).
  Whether a prompt takes snapshots is decided by the cache it starts from: a fresh Gemma 4 cache is trimmable, so
  only a prompt resumed from an entry past the window takes them. There, window layers that can't be trimmed are
  snapshotted like GDN state. A snapshot whose owner has a layer that can't be cut back falls back to a shorter
  entry. This path is untested on Gemma 4 (DeepSeek-V4's recompute route for windows is not done).
- Budget: stored entries + snapshots waiting for their owner + the working copy <= `max_bytes`, enforced before a saved
  state is copied out, after every prefill chunk (`prefill_step`, 1024 by default) and before every snapshot copy
  (the earliest waiting snapshots are dropped while they and their prompt's entry can't fit next to its working
  copy, as they would never be stored; then stored entries are evicted), at every checkpoint and before the
  engine's last pass (the attention KV's growth for the remaining tokens; an entry that would not fit next to that
  is not stored). Not covered: the growth inside one chunk; decoding, which
  adds the generated tokens to the working copy; and, with `kv_bits`, the moment the engine holds the bf16 and the 4-bit
  copy of the attention KV together. An entry that can't fit next to the working copy is not stored, and
  older entries are still evicted to make room for the working copy.
- Eviction is least recently used: a hit moves its entry to the back. Evicting does not empty MLX's buffer pool (the
  next prefill reuses those buffers) unless the pool has grown past `max_bytes`.
- Lookup walks the new prompt down the trie once. Only for a trimmable cache does it then look below the point where
  the prompt leaves the trie for the nearest longer entry, breadth first, each node once (mlx-lm 0.32.2's own search
  copies the path at every step there: quadratic in the stored prompt's length, 0.16 s next to a stored 16k prompt,
  2.8 s next to a 64k one). The cost depends on the new prompt, plus for trimmable caches the trie nodes (all
  branches) above the nearest longer entry. Unlike mlx-lm, a saved one-token prefix is reused. Keys that ever stored a
  trimmable entry keep the longer-entry search (Gemma 4 past its window: linear, result unused).
- At most `max_entries` (64) entries, snapshots included.
- Entries are kept apart per model; an id reused by a new model after the old one is freed clears the cache.
- Limits: an entry is stored only if twice its size fits `max_bytes` (the entry next to its working copy, plus that
  copy's growth in the engine's last pass, up to one 256-row KV step); on the 9B
  (32 KB/token + 48 MB) the 2 GB default stores prompts up to ~31k tokens. A working copy larger than `max_bytes` empties
  the cache but still exceeds the budget (only stored entries can be evicted). A checkpoint shorter than `min_tokens`
  (e.g. a system prompt under 64 tokens) is not stored. Reads and updates mlx-lm's `LRUPromptCache`
  internals (`_trie`, `_lru`, its byte counters):
  tested on the versions in `apply.TESTED` only; `PromptCache()` warns on another mlx-lm.
- Entries are always bf16. With `kv_bits` (4-bit KV above 24k tokens by default) the engine quantises the working copy
  after prefill, exactly as without the cache, so 4-bit state is never stored or handed to another request.
Prefill here runs the model body only: the LM-head output is never evaluated (MLX is lazy), so it costs nothing.
The end-of-turn rule matches optiq's server (`optiq/serve.py` `_first_message_end`; a test checks they agree; unlike
optiq, a tokenizer without `eos_token_ids` falls back to the engine's EOS ids); it is
not imported there because that module pulls in mlx-lm's server.
"""
import copy
import time
import warnings
import weakref

import mlx.core as mx

from . import prefill

DEFAULT_MAX_BYTES = 2 << 30
DEFAULT_MAX_ENTRIES = 64       # full entries and snapshots: a 30k-token chat prompt stores up to 17 (16 snapshots), 18 with a junction
DEFAULT_MIN_TOKENS = 64        # a checkpoint must add at least this many tokens; fewer are cheap to prefill again
DEFAULT_SNAPSHOT_EVERY = 2048  # GDN snapshot spacing (a multiple of prefill_step costs no extra model pass)
JUNCTION_MIN_TOKENS = 512      # a snapshot where a new prompt leaves a stored one, if this far past the reused part


def cache_bytes(cache):
    return sum(c.nbytes for c in cache)


def first_turn_end(eos_ids, ids):
    """Index just past the first end-of-turn token (the end of the system message); 0 if none."""
    for i, t in enumerate(ids):
        if t in eos_ids:
            return i + 1
    return 0


def last_turn_end(eos_ids, ids):
    """Index just past the last end-of-turn token: where the conversation ends and the generation prompt begins.
    The next turn agrees with this prompt only up to here: the template replays the answer without the generation
    prompt's opening (Qwen3.5: the empty think block). 0 if none."""
    for i in range(len(ids) - 1, -1, -1):
        if ids[i] in eos_ids:
            return i + 1
    return 0


class _Snapshot(list):
    """Copies of a prompt's layers that can't be trimmed (Qwen3.5's GDN state) at one point, stored with the full entry
    of the same prompt further on (its owner): on restore the owner's other layers (attention KV) are cut back to it."""

    def __init__(self, layers, owner, owner_tokens):
        super().__init__(c for _, c in layers)
        self.index = [i for i, _ in layers]
        self.owner, self.owner_tokens = owner, owner_tokens


class PromptCache:
    """Saved prompt states, least recently used evicted first, within `max_bytes` (see the module docstring)."""

    def __init__(self, max_bytes=DEFAULT_MAX_BYTES, max_entries=DEFAULT_MAX_ENTRIES, min_tokens=DEFAULT_MIN_TOKENS,
                 snapshot_every=DEFAULT_SNAPSHOT_EVERY):
        from .apply import TESTED, installed_versions
        if installed_versions()["mlx-lm"] != TESTED["mlx-lm"]:
            warnings.warn(f"PromptCache reads mlx-lm internals tested on {TESTED['mlx-lm']} only; installed "
                          f"{installed_versions()['mlx-lm']}", stacklevel=2)
        self.max_bytes = int(max_bytes)
        self.max_entries = int(max_entries)
        self.min_tokens = int(min_tokens)
        self.snapshot_every = int(snapshot_every)
        if self.snapshot_every < 1 or self.min_tokens < 1 or self.max_entries < 1:
            raise ValueError("snapshot_every, min_tokens and max_entries must be at least 1")
        self._reset()
        self.last = {}          # the latest request: {"reused": tokens taken from the cache, "prefilled": tokens computed}
        self._pending = []      # (position, layers) snapshots taken during the current prefill, waiting for their owner

    def _reset(self):
        from mlx_lm.models.cache import LRUPromptCache
        self._lru = LRUPromptCache(max_size=self.max_entries, max_bytes=self.max_bytes)   # limits kept here, not there
        self._models = {}
        self._trimmable = set()   # keys with a trimmable entry stored: only those need the search for a longer entry
        self._snaps = {}          # id(full entry of a hybrid prompt) -> [(key, tokens) of its snapshots]

    def __len__(self):
        return len(self._lru)

    @property
    def pending_bytes(self):
        """Bytes of the snapshots taken during the current prefill that wait for their prompt's entry."""
        return sum(c.nbytes for _, layers in self._pending for _, c in layers)

    @property
    def nbytes(self):
        return self._lru.nbytes

    def key(self, model):
        """Entry key for this model. If a freed model's id now belongs to another model, start empty."""
        ref = self._models.get(id(model))
        if ref is not None and ref() is not model:
            self._reset()
        self._models[id(model)] = weakref.ref(model)
        return id(model)

    def fit(self, live_bytes, entries=None):
        """Evict least recently used entries until stored + live_bytes <= max_bytes (and at most `entries` remain)."""
        lru, n = self._lru, self.max_entries if entries is None else entries
        dropped = False
        while len(lru) and (lru.nbytes + live_bytes > self.max_bytes or len(lru) > n):
            self._drop(*lru._lru.pop())
            dropped = True
        if dropped:
            self._release()

    def _release(self):
        """After an eviction: keep MLX's buffer pool for the next prefill unless it has outgrown the budget."""
        if mx.get_cache_memory() > self.max_bytes:
            mx.clear_cache()

    def _drop(self, key, tokens):
        """Remove one entry (already off the LRU order or not); a full entry takes its snapshots with it."""
        lru = self._lru
        lru._lru.remove(key, tokens)
        entry = lru._trie.pop(key, tokens)
        lru._n_bytes -= entry.nbytes
        lru._n_bytes_by_type[entry.cache_type] -= entry.nbytes
        for snap in self._snaps.pop(id(entry), ()):
            self._drop(*snap)
        if isinstance(entry.prompt_cache, _Snapshot):
            own = self._snaps.get(id(entry.prompt_cache.owner))
            if own is not None and (key, tokens) in own:
                own.remove((key, tokens))

    def _insert(self, key, tokens, value):
        from mlx_lm.models.cache import LRUPromptCache
        entry = LRUPromptCache.CacheEntry(value, cache_bytes(value), "user")
        lru = self._lru
        try:
            lru._trie.get(key, tokens)
        except KeyError:
            pass
        else:
            self._drop(key, tokens)                                 # replaced: its bytes, order and snapshots go
        lru._trie.add(key, tokens, entry)
        lru._n_bytes += entry.nbytes
        lru._n_bytes_by_type["user"] += entry.nbytes
        lru._lru.push(key, tokens, "user")
        return entry

    def _touch(self, key, tokens):
        """Make an entry the most recently used."""
        self._lru._lru.remove(key, tokens)
        self._lru._lru.push(key, tokens, "user")

    def _search(self, key, ids):
        """(lengths of the saved prefixes of ids, shortest longer entry, common prefix), as mlx-lm's `PromptTrie.search`
        without its quadratic walk: the longer entry is looked up only for keys with trimmable entries (no other kind
        can use it), breadth first."""
        root = self._lru._trie._trie.get(key)
        if root is None:
            return [], None, 0
        node, hits, i = root, [], 0
        while i < len(ids) and ids[i] in node:
            node = node[ids[i]]
            i += 1
            if "__value__" in node:
                hits.append(i)
        longer = None
        if (not hits or hits[-1] < len(ids)) and i > 0 and key in self._trimmable:
            nodes, j = [(node, -1, None)], 0                     # (node, parent index, token from the parent)
            while j < len(nodes):
                cur = nodes[j][0]
                if "__value__" in cur:
                    tail = []
                    while nodes[j][1] >= 0:
                        tail.append(nodes[j][2])
                        j = nodes[j][1]
                    longer = ids[:i] + tail[::-1]
                    break
                nodes.extend((child, j, tok) for tok, child in cur.items() if tok != "__value__")
                j += 1
        return hits, longer, i

    def _restore(self, key, tokens, snap):
        """The owner's state cut back to len(tokens), with the snapshot's layers in place; None if it can't be cut."""
        q = len(tokens)
        owner = snap.owner.prompt_cache
        cut = len(snap.owner_tokens) - q
        if any(not c.is_trimmable() for i, c in enumerate(owner) if i not in snap.index):
            return None
        self._touch(key, tokens)
        self._touch(key, snap.owner_tokens)                         # the owner stays the newer of the two
        from mlx_lm.models.cache import KVCache
        layers = dict(zip(snap.index, snap))

        def rows(c):                                                # KV rows copied: up to the snapshot, in steps
            return min(c.keys.shape[2], (q + c.step - 1) // c.step * c.step)
        size = 0
        for i, c in enumerate(owner):
            if i in layers:
                size += layers[i].nbytes
            elif type(c) is KVCache and c.keys is not None:
                size += rows(c) * (c.keys.nbytes + c.values.nbytes) // c.keys.shape[2]
            else:
                size += c.nbytes
        self.fit(size)                                              # room for the copy about to be made
        cache = []
        for i, c in enumerate(owner):
            if i in layers:
                cache.append(copy.deepcopy(layers[i]))
            elif type(c) is KVCache and c.keys is not None:
                rows_q = rows(c)
                kv = KVCache()
                kv.keys, kv.values = mx.array(c.keys[..., :rows_q, :]), mx.array(c.values[..., :rows_q, :])
                kv.offset = q
                cache.append(kv)
            else:
                c = copy.deepcopy(c)
                c.trim(cut)
                cache.append(c)
        mx.eval([c.state for c in cache])
        return cache

    def _fetch(self, key, ids):
        """fetch, plus the common prefix with the stored prompts (where a new prompt leaves them)."""
        from mlx_lm.models.cache import can_trim_prompt_cache, trim_prompt_cache
        ids = list(ids)
        hits, longer, common = self._search(key, ids)
        short = hits[-1] if hits else 0
        if short < len(ids) and longer is not None and common > short:
            entry = self._lru._trie.get(key, longer)
            if can_trim_prompt_cache(entry.prompt_cache):
                covered = min(len(ids), common)                     # ids already leaves the last token out
                self._touch(key, longer)
                self.fit(entry.nbytes)
                cache = copy.deepcopy(entry.prompt_cache)
                trim_prompt_cache(cache, len(longer) - covered)
                return cache, covered, common
        for n in reversed(hits):
            tokens = ids[:n]
            entry = self._lru._trie.get(key, tokens)
            if isinstance(entry.prompt_cache, _Snapshot):
                cache = self._restore(key, tokens, entry.prompt_cache)
                if cache is None:
                    continue
                return cache, n, common
            self._touch(key, tokens)
            self.fit(entry.nbytes)
            return copy.deepcopy(entry.prompt_cache), n, common
        return None, 0, common

    def fetch(self, key, ids):
        """(a copy of the longest usable saved state, tokens it covers); (None, 0) on a miss. The hit becomes the most
        recently used entry, and older entries are evicted to make room for its copy before it is made. Reuses as many
        tokens as mlx-lm's `LRUPromptCache.fetch_nearest_cache`, except that a saved one-token prefix is reused
        (mlx-lm skips it), a snapshot is restored with its owner's KV cut back, and of several longer entries the
        nearest (the smallest copy) is cut back."""
        cache, covered, _ = self._fetch(key, ids)
        return cache, covered

    def _store(self, key, ids, state, live_bytes):
        """Store a full copy of `state` (the cache after `ids`) if it fits next to the live working copy. Returns the
        entry, or None."""
        from mlx_lm.models.cache import can_trim_prompt_cache
        nb = cache_bytes(state)
        if nb + live_bytes > self.max_bytes:
            return None
        ids = list(ids)
        trimmable = can_trim_prompt_cache(state)
        node, old = self._lru._trie._trie.get(key, {}), []        # entries this one replaces go before eviction
        for i in range(len(ids) + 1):
            if "__value__" in node and (trimmable or i == len(ids)):   # a longer trimmable entry covers its prefixes
                old.append(i)
            if i < len(ids):
                node = node.get(ids[i], {})
        for i in old:
            self._drop(key, ids[:i])
        if old:
            self._release()
        if trimmable:
            self._trimmable.add(key)
        self.fit(live_bytes + nb, self.max_entries - 1)
        entry = self._insert(key, ids, copy.deepcopy(state))
        if not trimmable:
            self._snaps[id(entry)] = []
        return entry

    def save(self, key, ids, state, live_bytes):
        """Store a copy of `state` (the cache after `ids`) if it fits next to the live working copy (prefill has already
        made room for that copy). Returns True if stored."""
        return self._store(key, ids, state, live_bytes) is not None

    def _store_snapshot(self, key, tokens, layers, owner, owner_tokens, live_bytes):
        """Store a snapshot of the prompt `owner_tokens` (stored as `owner`) at len(tokens), if it fits."""
        snap = _Snapshot(layers, owner, owner_tokens)
        nb = cache_bytes(snap)
        if nb + owner.nbytes + live_bytes > self.max_bytes or self.max_entries < 2:   # never evicts its owner
            return
        self.fit(live_bytes + nb, self.max_entries - 1)
        if id(owner) not in self._snaps:                            # evicted to make room
            return
        self._insert(key, list(tokens), snap)
        self._snaps[id(owner)].append((key, list(tokens)))
        self._touch(key, owner_tokens)                              # snapshots go before their owner


def _keep_budget(cache, pc, extra=0):
    """Drop the earliest pending snapshots while they and their prompt's entry can't fit next to its working copy
    (they would never be stored); then evict stored entries until stored + working copy + pending (+ `extra`, a
    snapshot about to be copied) fit, which the first step makes possible."""
    live = cache_bytes(cache)
    while pc._pending and 2 * live + pc.pending_bytes + extra > pc.max_bytes:
        pc._pending.pop(0)
    pc.fit(live + pc.pending_bytes + extra)


def _prefill(engine, cache, ids, start, end, step, pc):
    """Run ids[start:end] into the cache in chunks on the global `step` grid (the same chunks as a prefill from 0, so a
    state restored at a grid point continues exactly); only the cache state is evaluated. Keeps the budget, pending
    snapshots included, after every chunk."""
    pos = start
    while pos < end:
        k = min(step - pos % step, end - pos)
        engine._inner(mx.array([ids[pos:pos + k]]), cache=cache)
        mx.eval([c.state for c in cache])
        _keep_budget(cache, pc)
        pos += k


def _tail_bytes(cache, r):
    """Bytes the attention KV grows by when the engine feeds r more tokens, as mlx-lm's `KVCache.update_and_fetch`
    grows it: `ceil(r / step) * step` rows after the buffer, which is first cut to `offset` unless that is a multiple
    of `step` (a buffer kept past a cut-back offset stays). A layer with no KV yet is not counted (its row size is
    unknown); other cache kinds count 0."""
    from mlx_lm.models.cache import KVCache
    extra = 0
    for c in cache:
        if type(c) is not KVCache or c.keys is None:                    # a sliding window does not grow past it
            continue
        k, v = c.keys, c.values
        if c.offset + r > k.shape[2]:
            base = k.shape[2] if c.offset % c.step == 0 else c.offset
            rows = base + (r + c.step - 1) // c.step * c.step
            extra += (rows - k.shape[2]) * (k.nbytes + v.nbytes) // k.shape[2]
    return extra


def prepare(engine, ids, pc):
    """Bring a working cache up to its last checkpoint, from the prompt cache where possible, saving checkpoints on the
    way. Returns (cache, tokens still to feed, prefill seconds)."""
    from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache
    pc.last = {}
    ids = [int(t) for t in ids]
    if not ids:
        raise ValueError("prompt_ids is empty")
    n = len(ids)
    key = pc.key(engine._model)
    t0 = time.perf_counter()
    cache, done, common = pc._fetch(key, ids[:-1])
    if cache is None:
        cache = make_prompt_cache(engine._model)
    reused = done
    eos = set(getattr(engine.tokenizer, "eos_token_ids", None) or ()) or set(engine._eos_ids())
    step = prefill._state.get("step", prefill.DEFAULT_STEP)
    hybrid = not can_trim_prompt_cache(cache)
    if hybrid:                                # turn ends, n - 1, snapshot grid, where this prompt leaves a stored one
        p = pc.snapshot_every
        marks = {first_turn_end(eos, ids), last_turn_end(eos, ids), n - 1, *range(p, n - 1, p)}
        if common - done >= JUNCTION_MIN_TOKENS:
            marks.add(common)
    else:                                     # attention-only: a saved prompt is cut back to a shared prefix, so one
        marks = {n - 1}                       # entry per prompt (a longer entry covers its prefixes)
    keep, prev = [], done
    for b in sorted(b for b in marks if done < b <= n - 1):
        if b - prev >= pc.min_tokens:
            keep.append(b)
            prev = b
    pc._pending = []                          # snapshots wait for their owner, the full entry at the last checkpoint
    try:
        for b in keep:
            _prefill(engine, cache, ids, done, b, step, pc)
            done = b
            if hybrid and b < keep[-1]:
                nb = cache_bytes(c for c in cache if not c.is_trimmable())
                if 2 * cache_bytes(cache) + nb > pc.max_bytes:     # the entry it waits for can't fit: no snapshot
                    continue
                _keep_budget(cache, pc, nb)                         # room for the copy before it is made
                pc._pending.append((b, [(i, copy.deepcopy(c)) for i, c in enumerate(cache) if not c.is_trimmable()]))
                del pc._pending[:-(pc.max_entries - 1) or len(pc._pending)]   # only the latest that can be stored
        rest = ids[done:]
        live = cache_bytes(cache) + _tail_bytes(cache, len(rest))   # the working copy after the engine's last pass
        if keep:
            while pc._pending and live + cache_bytes(cache) + pc.pending_bytes > pc.max_bytes:  # the full entry first,
                pc._pending.pop(0)                                                            # then the later snapshots
            owner = pc._store(key, ids[:done], cache, live + pc.pending_bytes)
            if owner is not None:
                owner_tokens = ids[:done]
                while pc._pending:
                    b, layers = pc._pending.pop(0)
                    pc._store_snapshot(key, ids[:b], layers, owner, owner_tokens, live + pc.pending_bytes)
    finally:
        pc._pending = []
    pc.fit(live)
    pc.last = {"reused": reused, "prefilled": n - reused}
    return cache, rest, time.perf_counter() - t0
