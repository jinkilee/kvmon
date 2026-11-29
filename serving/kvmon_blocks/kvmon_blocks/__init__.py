"""vLLM general plugin: snapshots of the PagedAttention block pool.

vLLM loads `vllm.general_plugins` in every process. Only the EngineCore
process runs the scheduler, so patching `Scheduler` here only has an effect
there. After the scheduler's own steps we copy, at most every
KVMON_BLOCKS_INTERVAL seconds:

  - every physical block's ref_cnt and whether it carries a prefix-cache hash
    (BlockPool.blocks)
  - every request's block table: logical block i -> physical block id
    (SingleTypeKVCacheManager.req_to_blocks of KV cache group 0)
  - copy-on-write events (SingleTypeKVCacheManager._apply_cow), when the
    engine does them

The copy is plain Python data taken on the scheduler thread, so it is
consistent with one scheduler step. A background thread turns it into JSON
and writes it atomically to KVMON_BLOCKS_PATH, which the exporter serves at
:9400/blocks.

Written against vLLM 0.33.0 internals; on other versions the patch logs a
warning and does nothing rather than break the engine.
"""

import base64
import collections
import json
import logging
import os
import threading
import time

# under "vllm." so the message goes through vLLM's own log handler
logger = logging.getLogger("vllm.kvmon_blocks")

PATH = os.environ.get("KVMON_BLOCKS_PATH", "/tmp/kvmon/blocks.json")
INTERVAL = float(os.environ.get("KVMON_BLOCKS_INTERVAL", "0.25"))
ENABLED = os.environ.get("KVMON_BLOCKS", "1") != "0"

MAX_REF = 0x7F   # low 7 bits of a block byte: ref_cnt (clamped)
HASHED = 0x80    # high bit: block has a prefix-cache hash

_cow_events = collections.deque(maxlen=64)


def register():
    if not ENABLED:
        return
    try:
        from vllm.v1.core.sched.scheduler import Scheduler
        from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager
    except Exception:  # different vLLM layout: stay out of the way
        logger.warning("kvmon_blocks: vLLM scheduler not found, block view disabled")
        return
    if getattr(Scheduler, "_kvmon_patched", False):
        return
    Scheduler._kvmon_patched = True

    def after(name, force):
        orig = getattr(Scheduler, name, None)
        if orig is None:
            logger.warning("kvmon_blocks: Scheduler.%s missing, not hooked", name)
            return

        def wrapper(self, *args, **kwargs):
            result = orig(self, *args, **kwargs)
            try:
                _capture(self, force(self))
            except Exception:
                _disable(self)
            return result

        wrapper.__wrapped__ = orig
        setattr(Scheduler, name, wrapper)

    # __init__(): an empty pool, so the view has something before any request.
    after("__init__", lambda s: True)
    # schedule(): blocks were just allocated for this step.
    after("schedule", lambda s: False)
    # update_from_output()/finish_requests(): requests may have finished and
    # freed their blocks. If nothing is left running the engine goes idle and
    # schedule() stops being called, so take that last picture right away.
    after("update_from_output", lambda s: not s.running)
    after("finish_requests", lambda s: not s.running)
    after("reset_prefix_cache", lambda s: True)

    orig_cow = getattr(SingleTypeKVCacheManager, "_apply_cow", None)
    if orig_cow is not None:
        def apply_cow(self, request_id, block_idx, source_block, cow_block):
            _cow_events.append({
                "t": time.time(), "req": request_id, "logical": block_idx,
                "src": source_block.block_id, "dst": cow_block.block_id,
            })
            return orig_cow(self, request_id, block_idx, source_block, cow_block)
        SingleTypeKVCacheManager._apply_cow = apply_cow

    logger.info("kvmon_blocks: block snapshots -> %s every %.2fs", PATH, INTERVAL)


class _State:
    def __init__(self, sched):
        self.last = 0.0
        self.seq = 0
        self.disabled = False
        self.static = _static_info(sched)
        dp = self.static.get("dp_rank", 0)
        self.path = PATH if not dp else f"{PATH}.dp{dp}"
        self.writer = _Writer(self.path)


def _static_info(sched):
    mgr = sched.kv_cache_manager
    groups = sched.kv_cache_config.kv_cache_groups
    stm = mgr.coordinator.single_type_managers[0]
    bytes_per_block = 0
    for g in groups:
        bytes_per_block += g.kv_cache_spec.page_size_bytes * len(g.layer_names)
    vc = sched.vllm_config
    return {
        "model": vc.model_config.served_model_name or vc.model_config.model,
        "num_blocks": mgr.block_pool.num_gpu_blocks,
        "block_size": stm.block_size,
        "bytes_per_block": bytes_per_block,  # per GPU (one TP shard), all layers
        "kv_cache_groups": len(groups),
        "max_model_len": sched.max_model_len,
        "prefix_caching": bool(mgr.block_pool.enable_caching),
        "null_block": mgr.block_pool.null_block.block_id,
        "tp": vc.parallel_config.tensor_parallel_size,
        "dp_rank": getattr(vc.parallel_config, "data_parallel_index", 0) or 0,
    }


def _disable(sched):
    """Called from an except block: log once, then never snapshot again."""
    st = sched.__dict__.get("_kvmon")
    if st is None:
        sched._kvmon = _Disabled()
    elif not st.disabled:
        st.disabled = True
    else:
        return
    logger.exception("kvmon_blocks: snapshot failed, block view disabled")


class _Disabled:
    disabled = True


def _capture(sched, force):
    st = sched.__dict__.get("_kvmon")
    if st is None:
        st = sched._kvmon = _State(sched)
    if st.disabled:
        return
    now = time.monotonic()
    if not force and now - st.last < INTERVAL:
        return
    st.last = now
    st.seq += 1

    mgr = sched.kv_cache_manager
    blocks = mgr.block_pool.blocks
    # Two list comprehensions over ~10^4-10^5 blocks: a few ms per snapshot.
    refs = [b.ref_cnt for b in blocks]
    hashed = [b.block_hash is not None for b in blocks]

    table = mgr.coordinator.single_type_managers[0].req_to_blocks
    reqs = []
    for rid, r in sched.requests.items():
        blks = table.get(rid)  # .get: req_to_blocks is a defaultdict
        reqs.append((
            rid, r.status.name, r.num_prompt_tokens, r.num_tokens,
            r.num_computed_tokens, r.max_tokens, r.arrival_time,
            [b.block_id for b in blks] if blks else [],
        ))

    st.writer.submit({
        "seq": st.seq, "ts": time.time(), "static": st.static,
        "refs": refs, "hashed": hashed, "reqs": reqs,
        "cow": list(_cow_events),
    })


class _Writer:
    """Encodes and writes the newest snapshot off the scheduler thread."""

    def __init__(self, path):
        self.path = path
        self.pending = None
        self.cv = threading.Condition()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        threading.Thread(target=self._run, name="kvmon-blocks", daemon=True).start()

    def submit(self, snap):
        with self.cv:
            self.pending = snap  # older unsent snapshot is simply replaced
            self.cv.notify()

    def _run(self):
        while True:
            with self.cv:
                while self.pending is None:
                    self.cv.wait()
                snap, self.pending = self.pending, None
            try:
                self._write(snap)
            except Exception:
                logger.exception("kvmon_blocks: write failed")

    def _write(self, snap):
        refs, hashed = snap.pop("refs"), snap.pop("hashed")
        null = snap["static"]["null_block"]
        packed = bytearray(len(refs))
        for i, (r, h) in enumerate(zip(refs, hashed)):
            packed[i] = (r if r < MAX_REF else MAX_REF) | (HASHED if h else 0)
        packed[null] = 0  # null block: placeholder, its ref_cnt is not maintained
        snap["blocks"] = base64.b64encode(bytes(packed)).decode()
        snap["requests"] = [
            {"id": rid, "status": status, "prompt": prompt, "tokens": tokens,
             "computed": computed, "max_tokens": max_tokens, "arrival": arrival,
             "blocks": ids}
            for rid, status, prompt, tokens, computed, max_tokens, arrival, ids
            in snap.pop("reqs")
        ]
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(snap, f, separators=(",", ":"))
        os.replace(tmp, self.path)
