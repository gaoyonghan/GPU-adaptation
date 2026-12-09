from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo


def timestamp():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def write_json(path, data):
    staged = path.with_name(path.name + ".partial")
    staged.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    staged.replace(path)


def update_status(run_dir, **changes):
    path = run_dir / "status.json"
    state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    state.update(changes)
    state["updated_at"] = timestamp()
    write_json(path, state)


def resolve_result_dir(model_dir, requested):
    root = (model_dir / "result").resolve()
    selected = requested.expanduser().resolve()
    if not root.is_relative_to(model_dir):
        raise ValueError("The model result directory resolves outside this model.")
    if not selected.is_relative_to(root):
        raise ValueError(f"--result-dir must be inside this model's result directory: {root}")
    return selected


@contextmanager
def capture_output(run_dir):
    """Keep console output visible and save parent and child process output."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved_stdout, saved_stderr = os.dup(1), os.dup(2)
    process = subprocess.Popen(["tee", str(run_dir / "run.log")], stdin=subprocess.PIPE)
    try:
        os.dup2(process.stdin.fileno(), 1)
        os.dup2(process.stdin.fileno(), 2)
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved_stdout, 1)
        os.dup2(saved_stderr, 2)
        os.close(saved_stdout)
        os.close(saved_stderr)
        process.stdin.close()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=5)
