"""Mixed DCP operator differential. CPU mode tests wiring only."""

from __future__ import annotations

import argparse
from types import SimpleNamespace as NS

import bench
from bench import DT, PF, cdiv, check, dist, torch


class FakeOps:
    """Simple CPU substitutes for exercising orchestration, never used for NPU."""

    @staticmethod
    def npu_format_cast(t, fmt):
        return t

    @staticmethod
    def npu_interleave_rope(x, cos, sin):
        return x * cos

    @staticmethod
    def npu_mla_prolog_v3(**kw):
        t = kw["token_x"]
        a, b = t[:, :512], t[:, 512:576]
        for key, data in (("kv_cache", a), ("kr_cache", b)):
            kw[key].view(-1, data.shape[1])[kw["cache_index"]] = data
        return a.repeat(1, 8), b.repeat(1, 8), None

    @staticmethod
    def npu_scatter_pa_kv_cache(key, value, key_cache, value_cache, slot_mapping, **_):
        for cache, x in ((key_cache, key), (value_cache, value)):
            ok = slot_mapping >= 0
            i = slot_mapping[ok].long()
            cache[i // 128, i % 128] = x[ok]

    @staticmethod
    def npu_fused_infer_attention_score(q, k, v, **kw):
        return q + k + v + kw["key_rope"].repeat(1, 1, 2), None


class Linear:
    def __init__(self, w):
        self.weight = w
        self.input_size = w.shape[1]

    def __call__(self, x):
        return (torch.nn.functional.linear(x, self.weight),)


class Norm:
    def __init__(self, n, device):
        self.weight = torch.ones(n, device=device, dtype=DT)
        self.variance_epsilon = 1e-5

    def __call__(self, x):
        y = x.float()
        return (y * (y.square().mean(-1, keepdim=True) + self.variance_epsilon).rsqrt()).to(DT) * self.weight


def rand(g, shape, device, scale=1.0):
    return (torch.randn(shape, generator=g) * scale).to(DT).to(device)


def prepare(device, ops, count, budget):
    for op in (
        "npu_mla_prolog_v3",
        "npu_fused_infer_attention_score",
        "npu_scatter_pa_kv_cache",
        "npu_interleave_rope",
        "npu_format_cast",
    ):
        check(hasattr(ops, op), "missing " + op)
    gen = torch.Generator().manual_seed(141)
    pairs = {v: [] for v in "AB"}
    envs = {v: bench.load_impl(v, ops) for v in pairs}
    cfg = bench.config(8, budget)
    token = torch.empty(1, device=device)

    def scatter(key, value, key_cache, value_cache, slot_mapping):
        ops.npu_scatter_pa_kv_cache(
            key=key.contiguous(),
            value=value.contiguous(),
            key_cache=key_cache,
            value_cache=value_cache,
            slot_mapping=slot_mapping.contiguous(),
            cache_mode="Norm",
        )

    for e in envs.values():
        e["_manager"] = e["WorkspaceManager"](device)
        e["DeviceOperator"] = NS(reshape_and_cache=scatter)
    for i in range(count):
        weights = dict(
            fused_qkv_a_proj=Linear(rand(gen, (2112, 7168), device, 0.012)),
            q_proj=Linear(rand(gen, (8 * 192, 1536), device, 0.02)),
            kv_b_proj=Linear(rand(gen, (8 * 256, 512), device, 0.03)),
            q_a_layernorm=Norm(1536, device),
            kv_a_layernorm=Norm(512, device),
            mlapo_W_UK_T=rand(gen, (8, 128, 512), device, 0.02),
        )
        for v, e in envs.items():
            x = bench.build(e, cfg, token, **weights)
            x.layer_name, x.layerwise_kv_cache_hook = str(i), None
            x.scale, x.num_heads, x.head_padding = 192**-0.5, 8, 0
            x.qk_head_dim, x.qk_nope_head_dim, x.v_head_dim = 192, 128, 128
            x.use_flashmla = False
            # Force split decode for the mixed lifetime test. No decode all-to-all in this fixture.
            x._decode_requires_current_kv = lambda md: md.num_decode_tokens > 0
            x.reorg_decode_q = lambda a, b: (a, b)
            if v == "A":
                x._prepare_prolog_v3_weights()
            else:
                x._prolog_v3_weights = pairs["A"][i]._prolog_v3_weights
            pairs[v].append(x)
    for v, xs in pairs.items():
        envs[v]["_manager"].lock()
        check(len({getattr(x, PF)[0].data_ptr() for x in xs}) == (count if v == "A" else 1), "wrong alias")
    return pairs


def context(rank, device, n, d):
    gen = torch.Generator().manual_seed(287 + n)
    positions = torch.arange(n + d)
    slots = torch.where(positions % 2 == rank, positions // 2, -1).to(torch.int32).to(device)
    angle = torch.randn((n + d, 1, 1, 32), generator=gen).repeat(1, 1, 1, 2)
    cos, sin = angle.cos().to(DT).to(device), angle.sin().to(DT).to(device)
    mask = torch.ones((2048, 2048), dtype=torch.bool).triu(1).to(device)
    return NS(
        num_decode_tokens=d,
        num_actual_tokens=n + d,
        external_flashmla=None,
        slot_mapping=slots,
        decode=NS(cos=cos[:d], sin=sin[:d]),
        prefill=NS(cos=cos[d:], sin=sin[d:], actual_seq_lengths_q=[n], attn_mask=mask, chunked_context=None),
    )


def histories(xs, md, device):
    pages = max(2, cdiv(cdiv(md.num_actual_tokens, 2), 128))
    result = []
    for x in xs:
        buf = torch.empty((pages, 128 * 576), dtype=DT, device=device)
        a, b = buf.split((128 * 512, 128 * 64), dim=1)
        cache = (a.view(pages, 128, 1, 512), b.view(pages, 128, 1, 64))
        check(x._cache_requires_prolog_v3_writer(cache), "strided writer gate missing")
        result.append((buf, cache))
    return result


def run(xs, inputs, md, history):
    out = {}
    # No host sync, barriers or CPU reads between layer writers.
    for i, (x, (base, cache)) in enumerate(zip(xs, history)):
        base.fill_(42)
        decode, pf = x.mla_preprocess_prolog_v3(inputs[i], cache, md)
        vals = []
        if md.num_decode_tokens:
            vals.append(torch.cat((decode.current_k_nope, decode.current_k_pe), dim=-1))
            out[i, "dq"] = torch.cat((decode.ql_nope, decode.q_pe), dim=-1)
        out[i, "fia"] = x._forward_prefill(*pf, cache, md)
        cur = x._get_dcp_current_kv_workspace(md.num_actual_tokens - md.num_decode_tokens, cache, prefill=True)
        vals.append(torch.cat(cur[2:], dim=-1))
        out[i, "kv"] = torch.cat(vals, dim=0)
    for i, (_, cache) in enumerate(history):
        out[i, "history"] = torch.cat(cache, dim=-1).view(-1, 1, 576)
    return out


def equal(a, b, key):
    check(a.shape == b.shape and a.dtype == b.dtype, f"shape/dtype {key}")
    check(bool(torch.isfinite(a.float()).all() and torch.isfinite(b.float()).all()), f"nonfinite {key}")
    if not torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)):
        raise AssertionError(f"{key}: max_abs={float((a.float() - b.float()).abs().max())}")


def compare(ref, current, case):
    check(ref.keys() == current.keys(), "output keys")
    for key in ref:
        equal(ref[key], current[key], (case, key))


def verify_owners(out, layers, rank, device):
    for i in range(layers):
        kv, hist = out[i, "kv"], out[i, "history"]
        owned = kv[rank::2]
        equal(owned, hist[: len(owned)], ("owner", rank, i))
        check(bool((hist[len(owned) :] == 42).all()), "non-owner or padding write")
        if device.type == "npu":
            x = hist.to(device).contiguous()
            received = [torch.empty_like(x) for _ in range(2)]
            dist.all_gather(received, x)
            merged = torch.stack([y.cpu() for y in received], dim=1).flatten(0, 1)[: len(kv)]
            equal(merged, kv, ("HCCL reconstruction", i))


def host(out):
    return {k: v.detach().cpu().clone() for k, v in out.items()}


def case(pairs, device, rank, n, d, graph, reps):
    layers = len(pairs["A"])
    md = context(rank, device, n, d)
    args = {
        v: (xs, torch.empty((layers, n + d, 7168), dtype=DT, device=device), md, histories(xs, md, device))
        for v, xs in pairs.items()
    }
    gen = torch.Generator().manual_seed(n + d + 19)
    graphs = {}
    if graph:
        for v, a in args.items():
            a[1].copy_(rand(gen, a[1].shape, device))
            stream = torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                for _ in range(3):
                    run(*a)
            torch.npu.synchronize()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g):
                fixed = run(*a)
            graphs[v] = (g, fixed)
            torch.npu.synchronize()
    last = None
    for r in range(reps):
        data = rand(gen, args["A"][1].shape, device)
        for a in args.values():
            a[1].copy_(data)
        ref = host(run(*args["A"]))
        check(last is None or not torch.equal(last, ref[0, "fia"]), "stale reference")
        last = ref[0, "fia"]
        compare(ref, host(run(*args["A"])), "A/A")
        for v, a in args.items():
            if graph:
                g, fixed = graphs[v]
                g.replay()
                out = host(fixed)
            else:
                if v == "A":
                    continue
                out = host(run(*a))
            compare(ref, out, (v, n, d, r, graph))
            verify_owners(out, layers, rank, device)
    bench.emit(
        dict(
            rank=rank,
            prefill=n,
            decode=d,
            layers=layers,
            graph=graph,
            repeats=reps,
            test="CPU_wiring" if device.type == "cpu" else "A2_operators",
            bitwise=True,
        )
    )


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--graph", action="store_true")
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--repeat", type=int, default=3)
    opt = p.parse_args()
    check(not (opt.cpu and opt.graph), "graph requires NPU")
    check(opt.layers >= 2 and opt.repeat >= 2, "need at least two layers and inputs")
    device, rank, npu = bench.start(opt.cpu)
    try:
        pairs = prepare(device, npu or FakeOps, opt.layers, 512)
        for owner in [0, 1] if opt.cpu else [rank]:
            for n, d in ((127, 0), (128, 2), (129, 2), (257, 2), (510, 2)):
                case(pairs, device, owner, n, d, opt.graph, opt.repeat)
    finally:
        if npu:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
