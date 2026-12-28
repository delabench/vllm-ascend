"""在临时目录中从本地只读版本或快照运行测试，不改动原环境。"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from protocol import BASE, HEAD, check, verify_files

SOURCE_HASHES = {
    "base": {
        "dsa_v41.py": "ae2e90dee834c1ec715caa7fb0326356b1ffee3097e2ef8f59680fb36be44d2f",
        "dsa_v41_cp.py": "874dd005e15d3a06230436bd5305cd687369be34364a8a8976500a98b3b82e7b",
    },
    "head": {
        "dsa_v41.py": "64f23626ddd036ec7c2c2da9e8c8d1477134350ca4147a512b9a899df6ee1a54",
        "dsa_v41_cp.py": "f5b5868fc8c83f7ab0d5a05ee90a2c0727c3486d2bba9a38af80365c45e98182",
    },
}

RUN = """
import importlib.util, pathlib, sys, pytest
root=pathlib.Path.cwd()
spec=importlib.util.find_spec("vllm_ascend")
if not spec or pathlib.Path(spec.origin).resolve()!=root/"vllm_ascend/__init__.py":
    raise SystemExit("vllm_ascend import path mismatch")
raise SystemExit(pytest.main(sys.argv[1:]))
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    sources = ap.add_mutually_exclusive_group(required=True)
    sources.add_argument("--repo", type=Path, help="已经包含两版固定提交的本地只读仓库")
    sources.add_argument(
        "--snapshots", type=Path, help="已提供的 base.zip 和 head.zip 所在目录"
    )
    args = ap.parse_args()
    dest = args.out.resolve()
    check(not dest.exists(), "请指定新结果目录")
    bundle = verify_files()
    dest.mkdir(parents=True)
    results = {}
    failed = False
    for tag, sha in (("base", BASE), ("head", HEAD)):
        with tempfile.TemporaryDirectory(prefix="pcp_c2_ut_") as td:
            if args.repo:
                archive = Path(td) / "inputs.zip"
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(args.repo.resolve()),
                        "-c",
                        "core.autocrlf=false",
                        "archive",
                        "--format=zip",
                        "--output=" + str(archive),
                        sha,
                        "--",
                        "LICENSE",
                        "vllm_ascend",
                        "tests/__init__.py",
                        "tests/ut/__init__.py",
                        "tests/ut/conftest.py",
                        "tests/ut/attention/__init__.py",
                        "tests/ut/attention/test_dsa_v41_cp.py",
                        "tests/ut/attention/test_dsa_v41_shared_metadata.py",
                        "pyproject.toml",
                    ],
                    check=True,
                    env=dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0"),
                )
            else:
                archive = args.snapshots / (tag + ".zip")
            with zipfile.ZipFile(archive) as src:
                check(src.comment == sha.encode(), "快照 SHA 不匹配")
                src.extractall(td)
            for f in ("dsa_v41.py", "dsa_v41_cp.py"):
                suffix = "context_parallel/" if f.endswith("_cp.py") else ""
                srcfile = Path(td) / "vllm_ascend" / "attention" / suffix / f
                check(
                    hashlib.sha256(srcfile.read_bytes()).hexdigest()
                    == SOURCE_HASHES[tag][f],
                    "源文件不一致",
                )
            xml = dest / (tag + ".xml")
            log = dest / (tag + ".log")
            env = dict(
                os.environ,
                PYTHONDONTWRITEBYTECODE="1",
                PYTEST_ADDOPTS="",
                PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
            )
            cmd = [
                sys.executable,
                "-B",
                "-c",
                RUN,
                "-p",
                "no:cacheprovider",
                "-q",
                "--tb=short",
                "--junitxml=" + str(xml),
                "tests/ut/attention/test_dsa_v41_cp.py",
                "tests/ut/attention/test_dsa_v41_shared_metadata.py",
            ]
            with log.open("x", encoding="utf-8") as out:
                r = subprocess.run(
                    cmd, cwd=td, env=env, stdout=out, stderr=subprocess.STDOUT
                )
            if r.returncode or not xml.is_file():
                print(tag, "未通过，请查看", log)
                failed = True
                continue
            cases = list(ET.parse(xml).iter("testcase"))
            valid = [
                c
                for c in cases
                if not any(
                    c.find(s) is not None for s in ("failure", "error", "skipped")
                )
            ]
            target = sum(
                c.get("name", "").startswith(
                    "test_local_queries_and_global_cache_planes["
                )
                for c in valid
            )
            check(target == 28, "未覆盖全部 28 组核心参数")
            results[tag] = [len(valid), len(cases) - len(valid), target]
            print(tag, "passed / skipped / core", results[tag])
    check(not failed, "UT 未全部通过，禁止报告通过。请保留日志并反馈")
    result = dict(head=HEAD, base=BASE, bundle=bundle, results=results)
    (dest / "ut.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
