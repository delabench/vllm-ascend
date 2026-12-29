# Two-card MLA prefill workspace experiment

This isolated harness contains only the source excerpts and checks needed for allocation, operator accuracy and serial graph replay. Run it on two allocated Ascend A2 devices with a matching CANN, PyTorch, torch_npu and HCCL installation. No checkpoint or inference server is required. Stop after this experiment. No end-to-end test is included.

| Variant | Code revision | Allocation |
| --- | --- | --- |
| A | `90905050a7b5e0c0d557194cf110ac6a1bfed210` | One private current prefill tuple per layer |
| B | `d0011fdda588163e1d69f7f1195a5d556604242e` | One prefill tuple shared by matching serialized layers |

Decode current buffers and history pages remain private. The Python harness compiles the selected method bodies from the local sources directory. It exercises the allocation and selection methods, prefill preprocessing, projection weight preparation, prolog writer and attention code. The class shells, synthetic weights, metadata, dense linear and norm wrappers, split decode selection and connector stubs isolate the experiment. Both variants use the same attention math. The native scatter operation writes a component-major strided history cache. There is no layer-to-layer host synchronization inside the operator chain. Model scheduling, full decode attention, production communication overlap and concurrent graph execution are outside the scope.

## Run

Read GPT_A2.txt for the task boundaries. Check the actual devices and access first. Keep the assigned visibility mapping. Run this from the extracted A2_tests directory.

```bash
bash run.sh
```

The script checks the manifest, launches two ranks per run and stops on a failed command. The four steps are equivalent to the following launches. Use the script to collect the complete record files.

```bash
torchrun --standalone --nproc-per-node=2 bench.py
torchrun --standalone --nproc-per-node=2 bench.py --reverse
torchrun --standalone --nproc-per-node=2 operators.py --repeat 5
torchrun --standalone --nproc-per-node=2 operators.py --graph --repeat 10
```

## Read the data

- Memory tests use 4, 3, 16 and 32 layers with decode/prefill capacity pairs 128/128, 131/1025, 256/4096 and 256/8192. Each rank measures synchronized live allocation around preparation and reports peak growth separately. Count unique tensor storage independently of allocator rounding. The 32-layer case should save 280.9375 MiB of tensor storage per device. Report both AB and BA. Large order dependence needs investigation.
- Three synthetic layers use BF16 with input width 7168, compressed query width 1536, one KV head of width 512 + 64, eight local query heads, and pages of 128 rows. The ranks own alternating history rows with negative slots for non-owners. Check padding sentinels and reconstruct the complete current chunk using HCCL. No full model or throughput estimate is implied.
- Eager trials compare a repeat of A with A and then B. Serial graph trials capture A and B separately and compare both with eager A under changing inputs. The current KV, available decode queries, history and prefill attention output must be finite and equal byte for byte. The graph contains only local operators. Cross-rank reconstruction happens outside capture.
- Results go into a fresh local results directory. The report requires completed stages, both ranks, correct order, the full shape matrix, required repeats and allocator counters. The run script never uploads results. Optional publication requires a separately supplied destination, a matching draft and an explicit write flag. Keep all raw logs local.
- With no NPU, `python bench.py --cpu` and `python operators.py --cpu --repeat 2` check the harness only. CPU operator stand-ins cannot generate a publishable report.
