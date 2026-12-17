"""DecisionOS Core, DecisionTrace Time-Cut Corpus v1.0 and TimeCut v2."""

import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path, write):
    path = Path(path)
    tmp = path.with_name("." + path.name + ".tmp")
    with tmp.open("wb") as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def supervise(command, retry_args=()):
    """Retry a killed worker immediately, back off on repeated failures/EX_TEMPFAIL."""
    attempts = 0
    while True:
        status = subprocess.call([*command, *(retry_args if attempts else ())])
        if status >= 0 and status != 75:
            return status
        if status == -2:  # explicit interrupt
            return 130
        if attempts or status == 75:
            time.sleep(min(60, 2 ** min(attempts, 6)))
        attempts += 1


def run_cli(module, main):
    if "--_worker" in sys.argv:
        sys.argv.remove("--_worker")
        main()
    else:
        command = [sys.executable, "-m", module, "--_worker", *sys.argv[1:]]
        raise SystemExit(supervise(command, ["--resume"]))


def single_writer(args, work):
    """Lock the output directory itself so a dead worker never leaves a stale lock."""
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(args.out_dir, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return work(**vars(args))
    finally:
        os.close(fd)
