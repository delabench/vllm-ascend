"""固定的版本、输入和完整性校验。"""

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = "90905050a7b5e0c0d557194cf110ac6a1bfed210"
HEAD = "c4d54e8efa94f013675345622c472ef97842a9ef"
SIZES = (128, 1024, 4096)
SCOPES = ("local", "global + local")
PAIRS, WARMUP, LOOPS = 12, 30, 50


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def verify_files():
    manifest = (ROOT / "SHA256SUMS").read_bytes()
    for line in manifest.decode("utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        check(
            ROOT in path.parents
            and hashlib.sha256(path.read_bytes()).hexdigest() == digest,
            "文件与清单不符 " + name,
        )
    return hashlib.sha256(manifest).hexdigest()
