"""在本地验证实验数据并输出英文摘要。"""

import argparse
import json
import math
import re
import statistics
from pathlib import Path

from protocol import (
    BASE,
    HEAD,
    LOOPS,
    PAIRS,
    SCOPES,
    SIZES,
    WARMUP,
    check,
    verify_files,
)


def read_data(path, bundle):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    for key, value in dict(bundle=bundle, base=BASE, head=HEAD).items():
        check(d[key] == value, "结果来源不匹配 " + key)
    return d


def render(files, ut=None):
    bundle = verify_files()
    rows = [read_data(path, bundle) for path in files]
    worlds = [d["world"] for d in rows]
    check(
        1 <= len(rows) <= 2 and len(set(worlds)) == len(rows),
        "每种卡数只能提供一份结果",
    )
    lines = [
        "**Ascend A2 · C2 metadata microbenchmark**",
        "",
        f"Baseline `{BASE}` → candidate `{HEAD}`.",
        "The harness runs the C2 builder methods from the two source snapshots on synthetic "
        "DeepSeek V4.1 prefill layouts. Each rank has two local chunks in a PCP4 layout. "
        "No model, KV transfer or attention kernels are timed.",
        "",
        f"After {WARMUP} warmups per variant, {PAIRS} alternating AB/BA pairs of {LOOPS} builds "
        "were timed with device synchronization at block boundaries. Values are medians of "
        "block means in µs/build. Savings are the median paired (baseline − candidate) / baseline. "
        "A negative value is a slowdown.",
    ]
    for d in sorted(rows, key=lambda item: item["world"]):
        w = d["world"]
        check(
            d["mode"] == "npu" and type(w) is int and w in (1, 8),
            "只允许 A2 实测，禁止 CPU 或模拟数据",
        )
        check(
            re.fullmatch(r"(?:Ascend)?910B[0-9A-Za-z_-]{0,16}", d["device"], re.I),
            "设备不匹配",
        )
        for field in ("torch", "torch_npu"):
            check(re.fullmatch(r"[0-9][A-Za-z0-9.+_-]{0,48}", d[field]), "版本字段异常")
        check(
            (d["pairs"], d["warmup"], d["loops"], d["checks"])
            == (PAIRS, WARMUP, LOOPS, 22),
            "数据不完整",
        )
        check(len(d["values"]) == 6, "场景数不匹配")
        info = (
            "single rank"
            if w == 1
            else "two sets of four rank layouts, max over eight ranks per block, HCCL synchronization outside timing"
        )
        lines += [
            "",
            f"**{w} × {d['device']}** ({info}). PyTorch "
            + d["torch"]
            + ", torch_npu "
            + d["torch_npu"]
            + ".",
            "",
            "| Global / local tokens | C2 work | Baseline µs | Candidate µs | Paired savings [IQR] | Candidate faster |",
            "|---:|:---|---:|---:|---:|---:|",
        ]
        for item, (size, scope) in zip(
            d["values"], ((s, r) for s in SIZES for r in SCOPES)
        ):
            check(item["size"] == size and item["scope"] == scope, "错误的工作负载")
            samples = item["samples_us"]
            check(len(samples) == PAIRS, "轮次数不匹配")
            for pair in samples:
                check(
                    isinstance(pair, list)
                    and len(pair) == 2
                    and all(
                        type(x) in (int, float) and math.isfinite(x) and 0 < x < 1e8
                        for x in pair
                    ),
                    "耗时异常",
                )
            a, b = (statistics.median(v) for v in zip(*samples))
            pct = [100 * (x - y) / x for x, y in samples]
            q1, mid, q3 = statistics.quantiles(pct, n=4, method="inclusive")
            lines.append(
                f"| {size} / {size // 4} | {scope} | {a:.2f} | {b:.2f} | {mid:+.2f}% "
                f"[{q1:+.2f}%, {q3:+.2f}%] | {sum(p > 0 for p in pct)}/{PAIRS} |"
            )
    lines += [
        "",
        "22 checks per rank passed, including immediate and deferred tasks, exact local ring and global "
        "C2 field comparisons, padding, mixed input and decode controls. The packed-path guard was checked "
        "without invoking an A5 kernel. This measures metadata only. Model accuracy and end-to-end TTFT "
        "or throughput were not evaluated by this harness.",
    ]
    if ut:
        u = read_data(ut, bundle)["results"]
        for name in ("base", "head"):
            p, s, t = u[name]
            check(
                all(type(x) is int and 0 <= x < 10000 for x in (p, s, t))
                and p >= t == 28,
                "UT 数据不正确",
            )
            lines.append(
                f"\nRepository PCP and shared metadata tests ({name}): {p} passed, {s} skipped, all 28 core cases passed."
            )
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--ut", type=Path)
    args = ap.parse_args()
    print(render(args.files, args.ut))
