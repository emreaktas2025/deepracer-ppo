"""
Raw, analysis-facing records for one DeepRacer run (Revision 8 spec §7.5).

The analysis reads only these files, never TensorBoard:
  episodes.csv   one row per finished episode
  manifest.json  the cell config, its hash, and one entry per session
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import io
import json
import os
import platform
import socket
import subprocess
import tempfile
from pathlib import Path

EPISODE_FIELDS: tuple[str, ...] = (
    'global_step', 'update', 'length', 'ret', 'progress',
    'terminated', 'truncated', 'is_offtrack',
)


# The PPO hyperparameters run.py records in each manifest's config next to the
# cell fields (so a resume under different values is refused), read from
# HYPER_PARAMS_FILE (relative to deepracer/, run.py's working directory).
# protocol/build_protocol.py freezes them from here and analysis/all.py
# requires every DeepRacer run to match them -- one list, never a copy.
HYPER_PARAMS_FILE: str = 'configs/hyper_params.yaml'
MANIFEST_HPARAM_KEYS: tuple[str, ...] = (
    'learning_rate', 'ent_coef', 'gamma', 'gae_lambda', 'clip_coef',
    'num_steps', 'num_epochs', 'minibatch_size', 'vf_coef',
    'max_grad_norm', 'anneal_lr',
)


def manifest_hparams(hparams) -> dict:
    """The MANIFEST_HPARAM_KEYS subset of a hyperparameter mapping, in that order."""
    return {k: hparams[k] for k in MANIFEST_HPARAM_KEYS}


def config_hash(config: dict) -> str:
    """The cell identity used by the protocol (Plan 4 calls this too)."""
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]


def _atomic_write_text(path: Path, text: str) -> None:
    """Write `text` to `path` via a same-directory temp file + os.replace, so a
    SIGKILL mid-write (e.g. after SLURM's grace window expires) can never leave
    a truncated manifest.json or episodes.csv behind — the old file stays
    intact until the new one is fully durable, then the rename is atomic."""
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=path.name + '.', suffix='.tmp'
    )
    try:
        with os.fdopen(fd, 'w', newline='') as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class EpisodeLog:
    def __init__(self, path: str | Path, resume_from_step: int | None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if resume_from_step is None:
            if self.path.exists():
                raise FileExistsError(f'{self.path} exists; a fresh run needs an empty run dir')
            self._f = open(self.path, 'w', newline='')
            self._w = csv.DictWriter(self._f, fieldnames=EPISODE_FIELDS)
            self._w.writeheader()
            self._f.flush()
            return

        kept: list[dict] = []
        if self.path.exists():
            with open(self.path, newline='') as f:
                kept = [r for r in csv.DictReader(f)
                        if int(r['global_step']) <= resume_from_step]

        # Rebuild the truncated log in memory and swap it in atomically,
        # instead of truncating episodes.csv in place: a crash between the
        # truncate and the rewrite would otherwise lose every episode from a
        # prior session, not just the ones after the checkpoint.
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=EPISODE_FIELDS)
        writer.writeheader()
        for r in kept:
            writer.writerow(r)
        _atomic_write_text(self.path, buf.getvalue())

        self._f = open(self.path, 'a', newline='')
        self._w = csv.DictWriter(self._f, fieldnames=EPISODE_FIELDS)

    def append(self, **row) -> None:
        self._w.writerow({k: row[k] for k in EPISODE_FIELDS})
        self._f.flush()

    def close(self) -> None:
        self._f.close()


def _git_sha() -> str:
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return 'unknown'


def _cpu_model() -> str:
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def check_manifest_hash(path: str | Path, config: dict) -> None:
    """Refuse a config whose hash differs from an existing manifest's."""
    path = Path(path)
    if path.exists():
        h, saved = config_hash(config), json.loads(path.read_text())['config_hash']
        if saved != h:
            raise RuntimeError(f"manifest config_hash {saved} != current {h}")


def start_session(path: str | Path, config: dict, start_step: int) -> None:
    path = Path(path)
    h = config_hash(config)
    check_manifest_hash(path, config)
    if path.exists():
        data = json.loads(path.read_text())
    else:
        data = {'config': config, 'config_hash': h, 'sessions': [], 'completed': False}
    data['sessions'].append({
        'start_step': start_step, 'last_step': start_step, 'sps': None,
        'host': socket.gethostname(), 'cpu': _cpu_model(), 'git_sha': _git_sha(),
        'slurm_job': os.environ.get('SLURM_JOB_ID'),
        'started_at': datetime.datetime.now().isoformat(timespec='seconds'),
    })
    _atomic_write_text(path, json.dumps(data, indent=2))


def record_progress(path: str | Path, global_step: int, sps: float, completed: bool = False) -> None:
    path = Path(path)
    data = json.loads(path.read_text())
    data['sessions'][-1].update(last_step=global_step, sps=sps)
    data['completed'] = bool(completed)
    _atomic_write_text(path, json.dumps(data, indent=2))
