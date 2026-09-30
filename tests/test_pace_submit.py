"""
pace/submit.sh refuses to submit the Revision 8 array unless the prereg-v8
tag exists and HEAD descends from it (final review I5). The script runs from
a tmp copy of the repo layout with fake `git` and `sbatch` on PATH, so nothing
touches the real repository, its logs/ directory or SLURM.
"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

FAKE_GIT = """#!/bin/bash
case "$1" in
  rev-parse) [ "$FAKE_TAG" = 1 ] && [ "${@: -1}" = "refs/tags/prereg-v8" ] ;;
  merge-base) [ "$FAKE_ANC" = 1 ] && [ "$2" = "--is-ancestor" ] && [ "$3" = "prereg-v8" ] && [ "$4" = "HEAD" ] ;;
  *) exit 99 ;;
esac
"""
FAKE_SBATCH = """#!/bin/bash
echo "$@" > "$SBATCH_LOG"
"""


def _fake_bin(tmp_path):
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    for name, body in (('git', FAKE_GIT), ('sbatch', FAKE_SBATCH)):
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    return bin_dir


def _submit(tmp_path, tag: bool, ancestor: bool):
    repo = tmp_path / 'repo'
    (repo / 'pace').mkdir(parents=True)
    shutil.copy(ROOT / 'pace' / 'submit.sh', repo / 'pace' / 'submit.sh')
    sif = tmp_path / 'dr.sif'
    sif.write_text('')
    log = tmp_path / 'sbatch.log'
    env = dict(os.environ, PATH=f"{_fake_bin(tmp_path)}:{os.environ['PATH']}", PY='python', DR_SIF=str(sif),
               FAKE_TAG='1' if tag else '0', FAKE_ANC='1' if ancestor else '0', SBATCH_LOG=str(log))
    r = subprocess.run(['bash', str(repo / 'pace' / 'submit.sh'), '08:00:00', '8', '0-34'], env=env,
                       capture_output=True, text=True)
    return r, log


def test_submits_when_head_descends_from_the_tag(tmp_path):
    r, log = _submit(tmp_path, tag=True, ancestor=True)
    assert r.returncode == 0, r.stderr
    assert '--array=0-34%8' in log.read_text()


@pytest.mark.parametrize('tag,ancestor', [(False, True), (True, False), (False, False)])
def test_refuses_without_the_tag_or_off_its_descendants(tmp_path, tag, ancestor):
    r, log = _submit(tmp_path, tag=tag, ancestor=ancestor)
    assert r.returncode != 0 and 'prereg-v8' in r.stderr
    assert not log.exists()                                   # sbatch never ran
    assert not (tmp_path / 'repo' / 'logs').exists()          # refused before anything else


def test_only_the_array_submit_is_guarded():
    # The ICE probe runs after the freeze but is instrument data (spec §0.6);
    # the ruling guards the array only.
    assert 'prereg-v8' not in (ROOT / 'pace' / 'submit_probe.sh').read_text()
