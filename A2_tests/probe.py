"""只在内存中载入两个源码快照中的 C2 构建函数，不导入或修改已安装的 vllm_ascend。"""

import __future__
import ast
import os
import sys
from collections import Counter, namedtuple
from pathlib import Path
from types import SimpleNamespace as NS

if os.name == "nt":
    _dll = os.add_dll_directory(sys.prefix)
import torch

ROOT = Path(__file__).resolve().parent
FIELDS = ("c2_complete_mask", "c2_source_positions", "c2_source_cos", "c2_source_sin")
Task = namedtuple("Task", "stage run group_id")


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


class OpCounter:
    def __init__(self):
        self.counts = Counter()

    def __getattr__(self, name):
        return getattr(torch, name)

    def gather(self, *args, **kwargs):
        self.counts["gather"] += 1
        return torch.gather(*args, **kwargs)

    def searchsorted(self, *args, **kwargs):
        self.counts["searchsorted"] += 1
        return torch.searchsorted(*args, **kwargs)


def load(version):
    dsa, pcp = [
        ast.parse((ROOT / "sources" / version / f).read_text(encoding="utf-8"))
        for f in ("dsa_v41.py", "dsa_v41_cp.py")
    ]

    def find(tree, name):
        return next(n for n in tree.body if getattr(n, "name", None) == name)

    def method(tree, cls, name):
        return find(find(tree, cls), name)

    # The scheduler, full attention metadata and PCP layout are synthetic.
    # Keep the actual PCP branch selection, global dispatch and C2 tasks.
    class Adapter:
        _cache_kind = "compressor_state"
        _supports_device_ops = True
        _build_compressor_metadata = True
        _uses_a5_packed_cache = False
        _device_metadata_in_graph = False
        _device_metadata_tasks = ()
        _is_decode_sharded = False
        _pcp_rank, _pcp_world_size = 0, 4
        vllm_config = object()
        _pcp_context_owner = NS(_prepare_graph_pcp_context=lambda ctx, **kw: ctx)

        def __init__(self, rope, deferred):
            self._device_metadata_enabled = deferred
            self._c2_full_source_rope = rope
            self._c2_ring_replay_views = env["DecodeReplayPrefixViews"]()
            self._c2_token_replay_views = env["DecodeReplayPrefixViews"]()
            self._max_tokens = 8192
            dev = rope[0].device
            self._seq_lens = torch.zeros(32, device=dev, dtype=torch.int32)
            self._c2_ring_metadata = torch.full(
                (160,), -1, dtype=torch.int32, device=dev
            )
            self._c2_complete_mask = torch.ones(8192, dtype=torch.bool, device=dev)
            self._c2_source_positions = torch.full(
                (8192,), -2, dtype=torch.long, device=dev
            )
            self._c2_source_cos = torch.full_like(rope[0], -3)
            self._c2_source_sin = torch.full_like(rope[1], -4)

        def build(self, prefix, common, fast, **kwargs):
            req = common.req
            self.options = kwargs
            self.common_v41_metadata = kwargs.get("common_v41_metadata", {})
            self._build_compressor_cache(common, req, **kwargs)
            return req

        def _build_local_common_attn_metadata(self, ctx, common, idx, prefill):
            return common

        def _attach_dcp_read_layout(self, *args, **kwargs):
            pass

        def _build_pcp_rope_views(self, *args, **kwargs):
            return None

        def _build_empty_local_metadata(self, common):
            return NS(c2_ring_metadata=None)

        def run_tasks(self, req):
            tasks = self.take_device_metadata_tasks()
            require(len(tasks) == int(self._device_metadata_enabled), "task count")
            require(req.c2_metadata_group_id == id(self._c2_complete_mask), "group id")
            for task in tasks:
                require(task.group_id == req.c2_metadata_group_id, "task id")
                task.run()

    env = dict(
        torch=torch,
        Adapter=Adapter,
        DeviceMetadataTask=Task,
        DeviceMetadataStage=NS(COMPRESSOR="C2"),
        has_requests_to_run_as_prefill=lambda batch: batch.prefill,
        AscendDSAPCPMetadataBuilder=NS(
            _build_global_common_attn_metadata=lambda ctx, *a: ctx.g
        ),
        build_v41_pcp_c2_metadata=lambda *a, **kw: None,
        AscendDSAV41PCPMetadata=NS(
            from_local_metadata=lambda local_view, g, *a: (local_view, g)
        ),
    )
    wrapper = ast.parse("class PCP(Adapter): pass").body[0]
    wrapper.body = [
        method(pcp, "AscendDSAV41PCPMetadataBuilder", "build"),
        method(pcp, "_ReplicatedCacheMetadataBuilder", "_build_global_metadata"),
    ]
    cls = "AscendDSAV41MetadataBuilder"
    nodes = [
        find(dsa, "DecodeReplayPrefixViews"),
        method(dsa, cls, "_publish_task"),
        method(dsa, cls, "take_device_metadata_tasks"),
        method(dsa, "AscendDSAV41StateMetadataBuilder", "_build_compressor_cache"),
        wrapper,
    ]
    module = ast.Module(body=nodes, type_ignores=[])
    exec(
        compile(module, version, "exec", flags=__future__.annotations.compiler_flag),
        env,
    )
    for node in nodes[1:-1]:
        setattr(Adapter, node.name, env[node.name])
    return NS(adapter=Adapter, pcp=env["PCP"], env=env)


def table(device):
    x = (
        torch.arange(8192 * 64, dtype=torch.float32).reshape(-1, 1, 1, 64) + 1
    ) / 524288
    return x.to(device), (-x).to(device)


def plane(dev, lens, offsets, blocks=None, pad=0):
    pos, starts = [], [0]
    for n, off in zip(lens, offsets):
        pos.extend(range(off, off + n))
        starts.append(len(pos))
    n, t = len(lens), len(pos)
    blocks = list(blocks if blocks is not None else range(1, n + 1))
    ends = [o + s for o, s in zip(offsets, lens)]
    if pad:
        pos += [0] * pad
        starts.append(len(pos))
        blocks.append(0)
        ends.append(0)

    def ints(x):
        return torch.tensor(x, dtype=torch.int32, device=dev)

    req = NS(
        num_reqs=len(ends),
        num_actual_reqs=n,
        num_actual_tokens=t,
        num_input_tokens=len(pos),
        seq_lens=ints(ends),
        positions=torch.tensor(pos, device=dev, dtype=torch.long),
        cache_kind="compressor_state",
        dcp_read_layout=None,
    )
    return NS(
        req=req,
        num_reqs=len(ends),
        num_input_tokens=len(pos),
        num_actual_tokens=t,
        query_start_loc=ints(starts),
        block_table_tensor=ints(blocks).view(-1, 1),
    )


def layout(dev, case, rank=0):
    if isinstance(case, int):
        chunk = case // 8
        g = plane(dev, [case], [16])
        local_view = plane(
            dev, [chunk, chunk], [16 + rank * chunk, 16 + (7 - rank) * chunk], [1, 1]
        )
    elif case == "mixed":
        g = plane(dev, [11, 1], [3, 19], pad=4)
        local_view = plane(dev, [1, 2, 1], [19, 3, 13], [2, 1, 1], pad=4)
    elif case == "masked":
        g = plane(dev, [3, 2], [5, 8], [0, 9])
        local_view = plane(dev, [1, 0, 1], [7, 8, 9], [0, 9, 9])
    elif case in ("one", "empty"):
        g = plane(dev, [1], [3])
        local_view = plane(dev, [int(case == "one"), 0], [3, 4], [1, 1])
    else:
        g = plane(dev, [1, 1], [3, 8])
        local_view = plane(dev, [1], [3])
    prefill = case not in ("decode", "sharded", "replicated")
    local_view.pcp_context = NS(
        global_batch=NS(prefill=prefill, num_reqs=g.req.num_actual_reqs),
        g=g,
        hidden_restore_idx=None,
        segments_by_rank=None,
    )
    local_view.pcp_cache_group_idx = 0
    local_view.pcp_partitioned = case != "replicated"
    return local_view


def prepare(mod, rope, case, deferred=False, rank=0, packed=False, device_ops=True):
    a = mod.pcp(rope, deferred)
    b = a._global_builder = mod.adapter(rope, deferred)
    a._is_decode_sharded = case == "sharded"
    a._pcp_rank = rank
    a._uses_a5_packed_cache = b._uses_a5_packed_cache = packed
    a._supports_device_ops = b._supports_device_ops = device_ops
    local_view = layout(rope[0].device, case, rank)
    value = a.build(0, local_view, common_v41_metadata={})
    local, glob = value if isinstance(value, tuple) else (value, None)
    if glob is not None:
        b.run_tasks(glob)
    if local.c2_ring_metadata is not None:
        a.run_tasks(local)
    return a, b, local_view, local, glob


def same(a, b, field):
    x, y = getattr(a, field), getattr(b, field)
    if x is None or y is None:
        require(x is y, field)
    else:
        torch.testing.assert_close(x.cpu(), y.cpu(), atol=0, rtol=0)


def verify(mods, rope, rank=0):
    counters = [OpCounter(), OpCounter()]
    for m, counter in zip(mods, counters):
        m.env["torch"] = counter
    checked = 0
    for deferred in (False, True):
        for case in (
            "one",
            "empty",
            "masked",
            "mixed",
            128,
            1024,
            4096,
            "decode",
            "sharded",
            "replicated",
            "packed",
        ):
            # CPU fallback on both revisions for the packed guard. No A5 operator is invoked.
            packed = case == "packed"
            for c in counters:
                c.counts.clear()
            base, head = [
                prepare(m, rope, case, deferred, rank, packed, not packed) for m in mods
            ]
            a, _, local_view, local, glob = head
            skip = (
                local_view.pcp_partitioned
                and local_view.pcp_context.global_batch.prefill
                and not packed
                and case != "empty"
            )
            same(base[3], local, "c2_ring_metadata")
            require((glob is None) == (base[4] is None), "global metadata")
            if glob is not None:
                for field in ("c2_ring_metadata", *FIELDS):
                    same(base[4], glob, field)
            if skip:
                require(
                    all(getattr(local, key) is None for key in FIELDS),
                    "stale local field",
                )
                for key, value in zip(FIELDS, (True, -2, -3, -4)):
                    tensor = getattr(a, "_" + key)
                    require(
                        bool((tensor.cpu() == value).all()),
                        "local buffer overwritten " + key,
                    )
                require(
                    counters[0].counts == {"gather": 4, "searchsorted": 2}, "base calls"
                )
                require(
                    counters[1].counts == {"gather": 2, "searchsorted": 1}, "head calls"
                )
            else:
                require(counters[0].counts == counters[1].counts, "unexpected change")
                if case != "empty":
                    for field in FIELDS:
                        same(base[3], local, field)
            checked += 1
    for mod in mods:
        mod.env["torch"] = torch
    return checked


def measurement(mod, rope, size, rank, both):
    # Use options from the real branch once. Reset task-deduplication state on EVERY invocation.
    a, b, local_view, local, glob = prepare(mod, rope, size, rank=rank)
    g = local_view.pcp_context.g
    left, right = a.options, b.options
    require(left["common_v41_metadata"] is not right["common_v41_metadata"], "scope")

    def run():
        if both:
            b.common_v41_metadata.clear()
            b._build_compressor_cache(g, glob, **right)
        a.common_v41_metadata.clear()
        a._build_compressor_cache(local_view, local, **left)

    return run


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        n = verify([load("base"), load("head")], table("cpu"))
        print(
            f"CPU PASS {n} cases. Local+global C2: gather 4->2, searchsorted 2->1 on prefill."
        )
