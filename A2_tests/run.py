"""单机 1 或 8 张 A2 上的 C2 元数据构建对比。无需模型、服务或 git。"""

import argparse
import json
import os
import re
import time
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True, choices=["cpu", "npu"])
    parser.add_argument("--index", type=int, default=0, help="单卡可见设备序号")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--trace", type=Path, help="仅限单卡，在计时完成后生成本地 NPU trace"
    )
    args = parser.parse_args()
    check(not args.out.exists(), "结果文件已存在，请指定新的文件")
    check(not args.trace or not args.trace.exists(), "指定的 trace 路径已存在")
    bundle = verify_files()
    from probe import load, measurement, table, torch, verify
    import torch.distributed as dist

    world = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0"))
    check(world in (1, 8) and 0 <= rank < world, "只支持单机单卡或单机八卡")
    many = world == 8
    cpu = args.device == "cpu"
    check(
        not many
        or (
            int(os.getenv("LOCAL_WORLD_SIZE", "0")) == 8
            and int(os.getenv("LOCAL_RANK", "-1")) == rank
            and args.index == 0
        ),
        "八卡必须使用单机 torchrun，不传 --index",
    )
    check(
        not (cpu and many) and (not args.trace or (not cpu and not many)),
        "不支持该模式",
    )
    torch.set_num_threads(1)
    if cpu:
        kind, dev, npu_ver = "CPU", "cpu", ""

        def sync():
            return None
    else:
        import torch_npu

        idx = rank if many else args.index
        check(
            torch.npu.is_available() and 0 <= idx < torch.npu.device_count(),
            "NPU 不可用",
        )
        torch.npu.set_device(idx)
        dev = f"npu:{idx}"
        kind = torch.npu.get_device_name(idx).replace(" ", "")
        check(
            re.fullmatch(r"(?:Ascend)?910B[0-9A-Za-z_-]*", kind, re.I),
            "无法确认设备为 A2，停止",
        )
        npu_ver = str(torch_npu.__version__)
        sync = torch.npu.synchronize
        if many:
            from datetime import timedelta

            dist.init_process_group("hccl", timeout=timedelta(minutes=3))

    def barrier():
        if many:
            dist.barrier()
        sync()

    def timed(fn, repeat):
        barrier()
        start = time.perf_counter_ns()
        for _ in range(repeat):
            fn()
        sync()
        us = (time.perf_counter_ns() - start) / (1000 * repeat)
        if many:
            # 只在计时段外归约，记录每个采样块中最慢 rank 的平均耗时。
            val = torch.tensor([us], device=dev, dtype=torch.float32)
            dist.all_reduce(val, op=dist.ReduceOp.MAX)
            us = val.item()
        return round(us, 5)

    results = []
    try:
        with torch.no_grad():
            mods = [load("base"), load("head")]
            rope = table(dev)
            n = verify(mods, rope, rank % 4)
            check(n == 22, "验证不完整")
            barrier()
            if rank == 0:
                print(
                    f"{kind} x {world} | {n} checks/rank PASS | base {BASE[:7]} head {HEAD[:7]}",
                    flush=True,
                )
            pairs, warm, loops = (2, 1, 2) if cpu else (PAIRS, WARMUP, LOOPS)
            for size in SIZES:
                for scope in SCOPES:
                    fns = [
                        measurement(mod, rope, size, rank % 4, scope == SCOPES[1])
                        for mod in mods
                    ]
                    for fn in fns:
                        timed(fn, warm)
                    values = []
                    for i in range(pairs):
                        row = [None, None]
                        for side in (0, 1) if i % 2 == 0 else (1, 0):
                            row[side] = timed(fns[side], loops)
                        values.append(row)
                    results.append(dict(size=size, scope=scope, samples_us=values))
                    if rank == 0:
                        from statistics import median

                        print(
                            size,
                            scope,
                            "base/head (us)",
                            *(round(median(x), 3) for x in zip(*values)),
                            flush=True,
                        )
            if args.trace:
                import torch_npu.profiler as prof

                args.trace.mkdir(parents=True)
                for tag, fn in zip(("base", "head"), fns):
                    with prof.profile(
                        activities=[
                            prof.ProfilerActivity.CPU,
                            prof.ProfilerActivity.NPU,
                        ],
                        record_shapes=True,
                        on_trace_ready=prof.tensorboard_trace_handler(
                            str(args.trace / tag)
                        ),
                    ) as p:
                        for _ in range(5):
                            with torch.autograd.profiler.record_function(
                                "C2_global_local_" + tag
                            ):
                                fn()
                            p.step()
                        sync()
            barrier()
            if rank == 0:
                data = dict(
                    head=HEAD,
                    base=BASE,
                    bundle=bundle,
                    device=kind,
                    world=world,
                    torch=str(torch.__version__),
                    torch_npu=npu_ver,
                    checks=n,
                    warmup=warm,
                    pairs=pairs,
                    loops=loops,
                    mode=args.device,
                    values=results,
                )
                args.out.parent.mkdir(parents=True, exist_ok=True)
                with args.out.open("x", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
                print("已保存", args.out)
    finally:
        if many and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
