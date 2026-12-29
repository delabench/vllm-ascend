"""Offline A/B. Run with --cpu or torchrun --standalone --nproc-per-node=2."""

from __future__ import annotations

import argparse
import ast
import gc
import json
import os
import sys
from contextlib import nullcontext
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace as NS
from typing import NamedTuple, TypeVar, cast

if sys.platform == "win32":
    _dll_dirs = [os.add_dll_directory(sys.prefix), os.add_dll_directory(os.path.join(sys.prefix, "Scripts"))]

import torch
import torch.distributed as dist

SRC = Path(__file__).resolve().parent / "sources"
PF = "_dcp_prefill_current_kv_buffers"
DC = "_dcp_current_kv_buffers"
DT = torch.bfloat16
MIB = 2**20


def check(cond, message):
    if not cond:
        raise AssertionError(message)


def cdiv(a, b):
    return (a + b - 1) // b


def parse(file):
    return ast.parse((SRC / file).read_text(encoding="utf-8")).body


def subset(tree, name, methods, base="object"):
    cls = next(n for n in tree if isinstance(n, ast.ClassDef) and n.name == name)
    names = set(methods.split())
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    missing = names - {n.name for n in cls.body}
    check(not missing, f"{name} missing {missing}")
    cls.bases = [ast.Name(id=base, ctx=ast.Load())]
    return cls


def load_impl(variant, npu=None):
    # Execute the pinned method bodies, including the real persistent-resource cache.
    # Do not import a local vLLM or call the full worker/model initialization.
    env = dict(
        torch=torch,
        torch_npu=npu if npu else NS(npu_mla_prolog_v3=True),
        cast=cast,
        nullcontext=nullcontext,
        T=TypeVar("T"),
        NamedTuple=NamedTuple,
        _workspace_lane=ContextVar("lane", default=0),
        envs=NS(VLLM_DEBUG_WORKSPACE=False),
        cdiv=cdiv,
        AscendW8A8LinearMethod=type("Static", (), {}),
        AscendW8A8DynamicLinearMethod=type("Dynamic", (), {}),
        AscendW8A8MXFP8DynamicLinearMethod=type("MX", (), {}),
        ACL_FORMAT_FRACTAL_NZ=29,
        _manager=None,
        wait_for_kv_layer_from_connector=lambda *_: None,
        notify_kv_cache_written=lambda *_: None,
        F=torch.nn.functional,
    )
    ws = parse("workspace.py")
    ml = parse("mla_v1.py")
    cp = parse("mla_cp_candidate.py" if variant == "B" else "mla_cp.py")
    nodes = [subset(ws, "WorkspaceManager", "__init__ lock is_locked _get_workspace_id get_persistent_resource")]
    nodes += [
        n
        for n in ws
        if isinstance(n, ast.FunctionDef)
        and n.name in {"is_workspace_manager_initialized", "current_workspace_manager"}
    ]
    nodes += [
        n
        for n in ml
        if isinstance(n, ast.Assign)
        and any(getattr(t, "id", "") == "PROLOG_V3_SUPPORTED_INPUT_SIZES" for t in n.targets)
    ]
    nodes += [
        n
        for n in ml
        if isinstance(n, ast.ClassDef) and n.name in {"DecodeMLAPreprocessResult", "PrefillMLAPreprocessResult"}
    ]
    nodes += [subset(ml, "AscendMLABackend", "get_supported_kernel_block_sizes")]
    nodes += [
        subset(
            ml,
            "AscendMLAImpl",
            """
        _get_dcp_current_kv_workspace _get_context_prolog_quant_method supports_prolog_v3_quantization
        supports_prolog_v3_projection supports_prolog_v3_dtype _supports_prolog_v3_ops _supports_prolog_v3_input_size
        _supports_strided_mla_projection supports_prolog_v3_writer _prepare_prolog_v3_weights _build_prolog_v3_weights
        _prepare_prolog_v3_token _prolog_v3_writer_workspace _run_prolog_v3 _unpack_prolog_decode_q
        _flatten_prolog_rope_table _fused_qkv_a_kv_end mla_preprocess_prolog_v3 rope_single
        _forward_prefill _compute_prefill_context _is_token_fused_mla_cache
        _validate_mla_cache_layout _cache_requires_prolog_v3_writer
    """,
        )
    ]
    methods = """
        _required_dcp_current_kv_capacity _required_dcp_prefill_current_kv_capacity
        _allocate_dcp_current_kv_buffers _prepare_dcp_current_kv_buffers
        _dcp_current_kv_buffers_are_sufficient _prefill_requires_current_kv
    """
    if variant == "B":
        methods += " _get_dcp_prefill_buffers"
    nodes += [subset(cp, "AscendMlaDCPImpl", methods, "AscendMLAImpl")]
    code = compile(
        ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), "<pinned-" + variant + ">", "exec"
    )
    exec(code, env)
    return env


def config(d, p):
    return NS(
        scheduler_config=NS(max_num_batched_tokens=p, max_num_seqs=d), parallel_config=NS(use_ubatching=False)
    )


def build(env, cfg, token, **overrides):
    obj = env["AscendMlaDCPImpl"]()
    obj.vllm_config = cfg
    obj.speculative_config = None
    obj.is_draft_model = False
    obj.use_dcp, obj.use_pcp = True, False
    obj.dtype, obj.num_kv_heads = DT, 1
    obj.q_lora_rank, obj.kv_lora_rank, obj.qk_rope_head_dim = 1536, 512, 64
    obj.fused_qkv_a_proj = NS(weight=token, input_size=7168)
    obj.q_proj = obj.q_a_layernorm = obj.kv_a_layernorm = NS()
    obj.use_mla_rope, obj.fa_quant_layer = True, False
    obj._dcp_current_kv_buffers = obj._dcp_prefill_current_kv_buffers = None
    vars(obj).update(overrides)
    check(obj.supports_prolog_v3_writer(), "BF16 PROLOG_V3 gate not reached")
    obj._prepare_dcp_current_kv_buffers()
    check(obj._dcp_current_kv_buffers_are_sufficient(), "capacity")
    return obj


def guards():
    e = load_impl("B")
    token = torch.empty(1)
    cfg = config(128, 128)

    def pair(**options):
        return [build(e, cfg, token, **options) for _ in range(2)]

    def isolated(xs):
        check(getattr(xs[0], PF) is not getattr(xs[1], PF), "unexpected sharing")

    isolated(pair())
    e["_manager"] = e["WorkspaceManager"](torch.device("cpu"))
    first, peer = pair()
    check(getattr(first, PF) is getattr(peer, PF), "no reuse")
    for kw in ({"is_draft_model": True}, {"speculative_config": NS(num_speculative_tokens=1)}):
        isolated(pair(**kw))
    cfg.parallel_config.use_ubatching = True
    isolated(pair())
    cfg.parallel_config.use_ubatching = False
    isolated([first, build(e, cfg, token, kv_lora_rank=256)])
    isolated([first, build(e, config(128, 128), token)])
    cfg.scheduler_config.max_num_batched_tokens = 129
    isolated([first, build(e, cfg, token)])
    check(not first._dcp_current_kv_buffers_are_sufficient(), "underallocation should not be admitted")
    cfg.scheduler_config.max_num_batched_tokens = 128
    e["_manager"].lock()
    isolated(pair())
    for field, value in (("q_lora_rank", None), ("dtype", torch.float16), ("fa_quant_layer", True)):
        setattr(peer, field, value)
        check(not peer.supports_prolog_v3_writer(), "gate " + field)
        setattr(peer, field, getattr(first, field))
    # Negative control. A retained RoPE view is overwritten by the next writer.
    args = (128, getattr(first, DC)[:2])
    view = first._get_dcp_current_kv_workspace(*args, prefill=True)[3]
    view.fill_(3)
    again = build(e, cfg, token)
    check(getattr(again, PF) is not getattr(first, PF), "new layer while locked")
    # Use a pre-lock peer, not the post-lock fallback.
    peer._get_dcp_current_kv_workspace(*args, prefill=True)[3].fill_(9)
    check(bool((view == 9).all()), "expected alias missing")
    print("CPU guards OK, negative control confirmed overwrite of retained RoPE", flush=True)


def addresses(layers):
    return [[t.data_ptr() for field in (DC, PF) for t in getattr(x, field)] for x in layers]


def measure(env, variant, device, layers, d, p, rank):
    is_npu = device.type == "npu"
    env["_manager"] = env["WorkspaceManager"](device)
    token, cfg = torch.empty(1, device=device), config(d, p)
    row = dict(variant=variant, rank=rank, layers=layers, decode=d, prefill=p, device=str(device))
    if is_npu:
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        before = torch.npu.memory_allocated()
    objs = [build(env, cfg, token) for _ in range(layers)]
    if is_npu:
        torch.npu.synchronize()
        row.update(
            allocated_delta_B=torch.npu.memory_allocated() - before,
            peak_delta_B=torch.npu.max_memory_allocated() - before,
        )
    ptrs = addresses(objs)
    n_pf = layers if variant == "A" else 1
    size = {t.data_ptr(): t.untyped_storage().nbytes() for x in objs for f in (DC, PF) for t in getattr(x, f)}
    check(len(size) == 3 * (layers + n_pf), "bad storage count")
    check(len({tuple(r[:3]) for r in ptrs}) == layers, "decode should be private")
    check(len({tuple(r[3:]) for r in ptrs}) == n_pf, "prefill share count")

    def storage(n):
        return cdiv(n, 128) * 128 * 576 * 2 + 8 * n

    check(sum(size.values()) == layers * storage(d) + n_pf * storage(p), "unexpected storage size")
    row.update(storage_count=len(size), storage_MiB=sum(size.values()) / MIB)
    env["_manager"].lock()
    for i, x in enumerate(objs):
        x._prepare_dcp_current_kv_buffers()
        dummy = getattr(x, DC)[:2]
        dec = x._get_dcp_current_kv_workspace(d, dummy)
        pre = x._get_dcp_current_kv_workspace(p, dummy, prefill=True)
        for t in dec[2:]:
            t.fill_(i + 1)
        for t in pre[2:]:
            t.fill_(-i - 1)
        for values, n, fill in ((dec, d, i + 1), (pre, p, -i - 1)):
            check(torch.equal(values[1].cpu(), torch.arange(n)), "indices")
            for t in values[2:]:
                check(t.shape[0] == n and bool((t == fill).all()), "mixed-phase contamination")
    check(ptrs == addresses(objs), "changed pointers on re-prepare")
    env["_manager"] = None
    return row


def emit(row):
    line = json.dumps(row, allow_nan=False)
    print(line, flush=True)
    dest = os.environ.get("A2_RECORDS")
    if dest and dist.is_initialized():
        with (Path(dest) / f"rank{dist.get_rank()}.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")


def start(cpu):
    if cpu:
        torch.set_num_threads(1)
        return torch.device("cpu"), 0, None
    import torch_npu

    check(int(os.environ.get("WORLD_SIZE", 0)) == 2, "use torchrun with two ranks")
    local = int(os.environ["LOCAL_RANK"])
    device = torch.device("npu", local)
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl")
    rank = dist.get_rank()
    emit(
        dict(
            rank=rank,
            device=torch.npu.get_device_name(local),
            torch=str(torch.__version__),
            torch_npu=str(torch_npu.__version__),
        )
    )
    tmp = torch.ones(1, device=device)
    dist.all_reduce(tmp)
    check(tmp.item() == 2, "HCCL handshake")
    return device, rank, torch_npu


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--reverse", action="store_true", help="B first")
    args = parser.parse_args()
    guards()
    device, rank, npu = start(args.cpu)
    try:
        impls = {v: load_impl(v, npu) for v in "AB"}
        for layers, d, p in ((4, 128, 128), (3, 131, 1025), (16, 256, 4096), (32, 256, 8192)):
            rows = {}
            for v in "BA" if args.reverse else "AB":
                gc.collect()
                if npu:
                    torch.npu.synchronize()
                    torch.npu.empty_cache()
                    dist.barrier()
                rows[v] = measure(impls[v], v, device, layers, d, p, rank)
            a, b = rows["A"], rows["B"]
            rows["saved_MiB"] = a["storage_MiB"] - b["storage_MiB"]
            if npu:
                rows["allocated_saved_MiB"] = (a["allocated_delta_B"] - b["allocated_delta_B"]) / MIB
            emit(rows)
            if npu:
                check(rows["allocated_saved_MiB"] > 0, "no reduction in live NPU allocation")
    finally:
        if npu:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
