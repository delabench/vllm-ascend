"""Validate rank-local receipts and print only aggregate values."""

import argparse
import json
import re
from pathlib import Path

MIB = 1024**2
CONFIGS = [(4, 128, 128), (3, 131, 1025), (16, 256, 4096), (32, 256, 8192)]
SHAPES = [(127, 0), (128, 2), (129, 2), (257, 2), (510, 2)]


def require(ok, what):
    if not ok:
        raise ValueError("Incomplete or inconsistent measurement: " + what)


def size(n):
    return ((n + 127) // 128 * 128 * 576 * 2 + 8 * n) / MIB


def summary(root, memory_only=False):
    meta = {}
    rows = []
    for name in ["AB", "BA"] if memory_only else ["AB", "BA", "eager", "graph"]:
        path = root / name
        require((path / "complete").is_file(), name + " did not exit cleanly")
        for rank in range(2):
            source = path / f"rank{rank}.jsonl"
            hdr, *data = [json.loads(line) for line in source.read_text().splitlines()]
            require(hdr["rank"] == rank and hdr == meta.setdefault(rank, hdr), "environment")
            if name in ("eager", "graph"):
                expected = [
                    dict(
                        rank=rank,
                        prefill=n,
                        decode=d,
                        layers=3,
                        graph=name == "graph",
                        repeats=10 if name == "graph" else 5,
                        test="A2_operators",
                        bitwise=True,
                    )
                    for n, d in SHAPES
                ]
                require(data == expected, f"{name} rank {rank}")
                continue
            require(len(data) == len(CONFIGS), "memory matrix")
            for record, (layers, d, p) in zip(data, CONFIGS):
                require("".join(k for k in record if k in ("A", "B")) == name, "order")
                for v, copies in (("A", layers), ("B", 1)):
                    z = record[v]
                    require(
                        (z["rank"], z["layers"], z["decode"], z["prefill"], z["variant"])
                        == (rank, layers, d, p, v)
                        and z["device"] == f"npu:{rank}",
                        "NPU sample",
                    )
                    require(z["storage_count"] == 3 * (layers + copies), "allocation count")
                    require(z["storage_MiB"] == layers * size(d) + copies * size(p), "tensor storage")
                    require(z["peak_delta_B"] >= z["allocated_delta_B"] > 0, "allocator counters")
                a, b = record["A"], record["B"]
                saved = (a["allocated_delta_B"] - b["allocated_delta_B"]) / MIB
                require(saved == record["allocated_saved_MiB"] and saved > 0, "live allocation reduction")
                rows.append(
                    f"| {name} | {rank} | {layers} | {d}/{p} | {a['storage_MiB']:.4f} | "
                    f"{b['storage_MiB']:.4f} | {a['allocated_delta_B'] / MIB:.4f} | "
                    f"{b['allocated_delta_B'] / MIB:.4f} | {saved:.4f} |"
                )
    env = []
    for i in range(2):
        info = [meta[i][k] for k in ("device", "torch", "torch_npu")]
        require(all(re.fullmatch(r"[ a-zA-Z0-9_()+.-]{1,72}", s) for s in info), "version text")
        env.append(f"- Rank {i}, {info[0]}, torch {info[1]}, torch_npu {info[2]}")
    out = [
        "**Two-device allocation measurements**",
        "",
        *env,
        "",
        "BF16, one KV head, 512 + 64 dimensions. All sizes are MiB per rank. Live allocation is the synchronized change during setup.",
        "",
        "| Order | Rank | Layers | Decode/Prefill | A storage | B storage | A live | B live | Live saved |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
    ]
    if not memory_only:
        out.extend(
            [
                "",
                "**Operator accuracy**",
                "",
                "Three layers with synthetic weights. Each rank passed all five prefill/decode cases (127/0, 128/2, 129/2, 257/2, 510/2).",
                "- Eager, five inputs per case. A/A and A/B were bitwise equal.",
                "- Serial ACLGraph replay, ten inputs per case. Both A and B matched the eager reference bitwise.",
                "- Current KV, per-layer history, available decode Q, prefill attention outputs and HCCL history reconstruction passed. No nonfinite values were observed.",
                "",
                "These measurements cover an operator harness with forced split decode preprocessing. Full decode attention, concurrent graphs and end-to-end inference were not run.",
            ]
        )
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--memory-only", action="store_true")
    args = parser.parse_args()
    print(summary(args.directory, args.memory_only))
