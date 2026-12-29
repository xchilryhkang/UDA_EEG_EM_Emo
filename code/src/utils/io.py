"""Configuration files, the run log and run metadata."""
import json
import platform
import subprocess
from pathlib import Path

import torch
import yaml

CODE_DIR = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = CODE_DIR / "outputs"


def load_config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def lock_config(folder, config):
    """One folder holds one configuration."""
    file = folder / "config.yaml"
    if file.exists() and load_config(file) != config:
        raise SystemExit(f"{file} holds a different configuration: give the new one another file name")
    folder.mkdir(parents=True, exist_ok=True)
    file.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def append_run(folder, record):
    """One line per finished run. A line cut by a crash is closed first, so that it cannot damage the next one."""
    file = folder / "runs.jsonl"
    cut = file.exists() and file.stat().st_size and not file.read_bytes().endswith(b"\n")
    with open(file, "a", encoding="utf-8") as f:
        f.write(("\n" if cut else "") + json.dumps(record) + "\n")


def read_runs(folder):
    """Finished runs by name. If a run was repeated, the last one counts."""
    file, runs = folder / "runs.jsonl", {}
    for line in file.read_text(encoding="utf-8").splitlines() if file.exists() else ():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # cut by a crash: the run is not finished
        runs[record["run"]] = record
    return runs


def _git(*args):
    return subprocess.run(["git", *args], cwd=CODE_DIR, capture_output=True, text=True).stdout.strip()


def code_version():
    """Commit of the project, and whether the code was changed since."""
    return {"commit": _git("rev-parse", "HEAD"), "uncommitted_changes": bool(_git("status", "--porcelain", "--", "src",
                                                                               "trainer", "scripts", "protocols")),
            "python": platform.python_version(), "torch": torch.__version__}
