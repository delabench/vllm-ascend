"""Optional result-only publication with an explicit destination and write flag."""

import argparse
import json
import re
import subprocess
from pathlib import Path

from report import require, summary

BASE = "90905050a7b5e0c0d557194cf110ac6a1bfed210"
HEAD = "d0011fdda588163e1d69f7f1195a5d556604242e"
BEGIN = "<!-- A2_RESULTS_BEGIN -->"
END = "<!-- A2_RESULTS_END -->"


def rpc(path, data=None):
    cmd = ["gh", "api", path]
    if data is not None:
        cmd.extend(["--method", "PATCH", "--input", "-"])
    response = subprocess.check_output(cmd, input=None if data is None else json.dumps(data).encode())
    return json.loads(response)


def validate(snapshot, repo, number):
    require(snapshot["draft"] and snapshot["state"] == "open" and snapshot["number"] == number, "open draft")
    require(snapshot["user"]["login"] == "delabench", "author")
    for side, sha, branch in (
        ("base", BASE, "base/mla-dcp-prefill"),
        ("head", HEAD, "perf/mla-dcp-prefill-sharing"),
    ):
        target = snapshot[side]
        require(target["repo"]["full_name"] == repo and target["sha"] == sha and target["ref"] == branch, side)
    body = snapshot["body"]
    require(body.count(BEGIN) == body.count(END) == 1 and body.index(BEGIN) < body.index(END), "section")
    return body


def update(directory, repo, number, publish=False):
    require(re.fullmatch(r"delabench/[a-zA-Z0-9_.-]+", repo) and number > 0, "destination")
    report = summary(directory)
    require(report == (directory / "results.md").read_text(encoding="utf-8").strip(), "reviewed output")
    path = f"repos/{repo}/pulls/{number}"
    first = rpc(path)
    body = validate(first, repo, number)
    left, remaining = body.split(BEGIN)
    previous, right = remaining.split(END)
    if previous.strip() == report:
        print("The measured report is already present.")
        return
    require(previous.strip().startswith("Pending."), "previous measurements exist")
    new = left + BEGIN + "\n" + report + "\n" + END + right
    if not publish:
        print(report)
        print("Dry run only. Review the device type and environment before publication.")
        return
    require(rpc("user")["login"] == "delabench", "authenticated account")
    latest = rpc(path)
    require(
        validate(latest, repo, number) == body and latest["updated_at"] == first["updated_at"],
        "description changed",
    )
    rpc(path, {"body": new})
    require(validate(rpc(path), repo, number).replace("\r\n", "\n") == new.replace("\r\n", "\n"), "readback")
    print("Results section updated and verified.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--repo", required=True)
    p.add_argument("--number", required=True, type=int)
    p.add_argument("--publish", action="store_true")
    args = p.parse_args()
    update(args.directory, args.repo, args.number, args.publish)
