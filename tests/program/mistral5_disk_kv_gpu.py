"""A Mistral 5 conversation on disk must survive a restart only under its own KV format.

    python3 tests/program/mistral5_disk_kv_gpu.py ENGINE MODEL.basalt [-- ENGINE_ARGS...]
"""
from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.greedy_identity import Engine, set_args, solo_reply  # noqa: E402


def restart(engine: str, args: list[str], logs: Path, label: str, prompt: str) -> int:
    # One request per process, so only the disk store can supply a prefix.
    eng = Engine(label, engine, args, logs)
    reused = -1
    try:
        eng.ready()
        eng.send(f"GEN 12 temperature=0 {prompt}")
        lines = []
        while True:
            line = eng.read()
            lines.append(line)
            if line.startswith("REUSED "):
                reused = int(line.split()[1])
            if line.startswith("DONE "):
                break
        solo_reply(lines, 12)
    finally:
        eng.close()
    if eng.proc.returncode or reused < 0:
        raise RuntimeError(f"{label}: engine exit {eng.proc.returncode}, reused {reused}")
    # A restore error can also yield zero reused tokens. Check the index before any read.
    log = (logs / f"{label}.err").read_text(errors="replace")
    match = re.search(r"conversation cache on disk: .*, (\d+) conversations of this model", log)
    if not match or int(match[1]) != int(reused > 0):
        raise RuntimeError(f"{label}: disk index and prefix reuse disagree")
    return reused


def main(engine: str, model: str, *extra: str) -> None:
    prompt = (ROOT / "data/bench/mistral5/conv.ids").read_text().splitlines()[0].strip()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        store = folder / "cache"
        store.mkdir()
        args = set_args(list(extra[1:] if extra and extra[0] == "--" else extra),
                        ["--model", model, "--prompt-cache", "2", "--conversation-cache-dir", str(store),
                         "--conversation-cache-disk-mib", "1024", "--conversation-cache-disk-min-tokens", "1"])
        for i, kv in enumerate(("int8", "fp8", "int8", "fp8")):
            label = f"{i}-{kv}"
            reused = restart(engine, set_args(args, ["--kv", kv]), folder, label, prompt)
            print(f"{label}: reused {reused} tokens")
            if (reused > 0) != (i >= 2):
                raise RuntimeError(f"{label}: expected reuse only on the second start with the same format")


if __name__ == "__main__":
    main(*sys.argv[1:])
