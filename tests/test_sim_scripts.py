import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / 'deepracer'


def _stub(tmp_path, name):
    log = tmp_path / f'{name}.log'
    stub = tmp_path / 'bin' / name
    stub.parent.mkdir(exist_ok=True)
    stub.write_text(f'#!/bin/bash\necho "$@" >> {log}\n')
    stub.chmod(0o755)
    return log


def _env(tmp_path, **extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith('DR_')}
    # hide any real docker/apptainer behind the stubs
    env['PATH'] = f"{tmp_path / 'bin'}:/usr/bin:/bin"
    env.update(extra)
    return env


def test_apptainer_start_uses_the_job_identity_and_skips_the_build(tmp_path):
    log = _stub(tmp_path, 'apptainer')
    sif = tmp_path / 'deepracer.sif'; sif.write_text('x')
    cfg = tmp_path / 'cfg'; cfg.mkdir()
    env = _env(tmp_path, DR_INSTANCE='deepracer_4412007_3', DR_GYM_PORT='20009',
               DR_GAZEBO_PORT='20010', DR_ROS_PORT='20011', DR_CONFIGS_DIR=str(cfg),
               DR_SIF=str(sif), DR_SIM_CPUS='4', DR_SIM_MEM='8g')
    subprocess.run(['bash', 'scripts/start_deepracer.sh'], cwd=ROOT, env=env, check=True,
                   capture_output=True)
    calls = log.read_text()
    assert 'pull' not in calls and 'build' not in calls
    run = [l for l in calls.splitlines() if l.startswith('instance run')][0]
    assert 'deepracer_4412007_3' in run and str(sif) in run
    assert f'--bind {cfg}:/configs:ro' in run          # read-only, as under Docker (spec §7.2)
    assert 'GYM_PORT=20009' in run and 'localhost:20010' in run and 'localhost:20011' in run
    assert '--cpus=4' in run and '--memory=8g' in run


def test_apptainer_start_flags_off_still_rebuilds_even_if_a_default_sif_exists(tmp_path):
    # Regression guard: with DR_SIF unset, the on-disk cache at the default
    # $SCRATCH_DIR/$image.sif path must NOT be trusted. On a non-PACE host
    # SCRATCH_DIR is $PWD, which subprocess sets to ROOT (deepracer), so a
    # stale/pre-existing image there must not be reused, matching the
    # original (always rebuild) behaviour when no DR_* variable is set.
    log = _stub(tmp_path, 'apptainer')
    default_sif = ROOT / 'deepracer.sif'
    if default_sif.exists():
        # A real image already sits at the default path (e.g. built by
        # pace/build_sif.sh). Never touch, overwrite, or delete it.
        pytest.skip(f'{default_sif} already exists; refusing to touch a real image')
    default_sif.write_text('stale')
    try:
        env = _env(tmp_path)
        subprocess.run(['bash', 'scripts/start_deepracer.sh'], cwd=ROOT, env=env, check=True,
                       capture_output=True)
        calls = log.read_text()
        assert 'pull' in calls and 'build' in calls
    finally:
        # Only remove the file this test created. The stub apptainer never
        # creates deepracer_base.sif, so there is nothing else to clean up
        # here; on a real cluster run, deepracer_base.sif is the multi-GB
        # base image pace/build_sif.sh pulls, and this test must never touch
        # it.
        default_sif.unlink(missing_ok=True)


def test_apptainer_stop_targets_the_job_instance(tmp_path):
    log = _stub(tmp_path, 'apptainer')
    env = _env(tmp_path, DR_INSTANCE='deepracer_4412007_3')
    subprocess.run(['bash', 'scripts/stop_deepracer.sh'], cwd=ROOT, env=env, check=True,
                   capture_output=True)
    assert 'instance stop deepracer_4412007_3' in log.read_text()


def test_docker_start_maps_the_job_port_and_configs(tmp_path):
    log = _stub(tmp_path, 'docker')
    cfg = tmp_path / 'cfg'; cfg.mkdir()
    env = _env(tmp_path, DR_INSTANCE='dr_smoke', DR_GYM_PORT='20009', DR_CONFIGS_DIR=str(cfg))
    subprocess.run(['bash', 'scripts/start_deepracer.sh'], cwd=ROOT, env=env, check=True,
                   capture_output=True)
    run = [l for l in log.read_text().splitlines() if l.startswith('run ')][0]
    assert '--name=dr_smoke' in run and '-p 20009:8888' in run
    assert f'{os.path.realpath(cfg)}:/configs:ro' in run     # macOS: /var -> /private/var
