"""File handling for named rank-allocation training runs."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
from shutil import copyfile, copyfileobj
from tempfile import NamedTemporaryFile


@contextmanager
def exclusive_run(destination, *, resume):
    """Reserve a fresh output, or hold an OS lock on an existing run until exit."""
    if not resume:
        destination.mkdir(parents=True, exist_ok=False)
    lock_path = destination / ".rank-run.lock"
    with lock_path.open("a+b") as lock:
        if lock.seek(0, os.SEEK_END) == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Could not lock training directory {destination}: {error}") from error
        # Closing the handle releases the OS lock, including after process termination.
        yield


def recover_training_log(destination, committed_step):
    """Keep every committed row. Archive any uncommitted tail before retraining it."""
    path = destination / "training.jsonl"
    with path.open("r+b") as log:
        for step in range(1, committed_step + 1):
            row = log.readline()
            try:
                saved_step = json.loads(row)["step"]
            except (ValueError, KeyError, TypeError) as error:
                raise RuntimeError(f"Incomplete training log at committed step {step}") from error
            if saved_step != step:
                raise RuntimeError(f"Training log row {step} records step {saved_step}")
        committed_end = log.tell()
        if log.read(1):
            log.seek(committed_end)
            with NamedTemporaryFile(mode="wb", prefix=f"interrupted-after-{committed_step}-",
                                    suffix=".jsonl", dir=destination, delete=False) as archive:
                copyfileobj(log, archive)
                archive.flush()
                os.fsync(archive.fileno())
            log.truncate(committed_end)


def snapshot_rank_sources(root, destination, runner, scheme):
    """Capture the entry point, its local imports, and the scheme it consumed."""
    copyfile(runner, destination / Path(runner).name)
    for filename in ("rank_allocation.py", "rank_run_io.py"):
        copyfile(root / filename, destination / filename)
    if scheme["name"] != "uniform":
        config_name = scheme["name"] + ".json"
        config_dir = destination / "rank_configs"
        config_dir.mkdir()
        copyfile(root / "rank_configs" / config_name, config_dir / config_name)
