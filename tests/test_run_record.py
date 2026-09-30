import csv
import json

import pytest

from src.run_record import (EPISODE_FIELDS, EpisodeLog, config_hash,
                            record_progress, start_session)


def _row(step):
    return dict(global_step=step, update=1, length=10, ret=1.5, progress=3.0,
                terminated=True, truncated=False, is_offtrack=True)


def _rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_episode_log_writes_a_header_and_rows(tmp_path):
    log = EpisodeLog(tmp_path / 'episodes.csv', resume_from_step=None)
    log.append(**_row(10)); log.append(**_row(20)); log.close()
    rows = _rows(tmp_path / 'episodes.csv')
    assert [int(r['global_step']) for r in rows] == [10, 20]
    assert tuple(rows[0].keys()) == EPISODE_FIELDS


def test_resume_drops_episodes_after_the_checkpoint(tmp_path):
    # steps after the last checkpoint are replayed on resume; keeping their
    # rows would double-count episodes in the final-window endpoint
    p = tmp_path / 'episodes.csv'
    log = EpisodeLog(p, resume_from_step=None)
    for s in (100, 200, 300):
        log.append(**_row(s))
    log.close()
    log = EpisodeLog(p, resume_from_step=250)
    log.append(**_row(260)); log.close()
    assert [int(r['global_step']) for r in _rows(p)] == [100, 200, 260]


def test_fresh_run_refuses_an_existing_log(tmp_path):
    p = tmp_path / 'episodes.csv'
    EpisodeLog(p, resume_from_step=None).close()
    with pytest.raises(FileExistsError):
        EpisodeLog(p, resume_from_step=None)


def test_config_hash_is_order_independent_and_sensitive():
    a = {'reward': 'v1', 'seed': 0}
    assert config_hash(a) == config_hash({'seed': 0, 'reward': 'v1'})
    assert config_hash(a) != config_hash({'reward': 'v2', 'seed': 0})
    assert len(config_hash(a)) == 16


def test_manifest_records_sessions_and_completion(tmp_path):
    m = tmp_path / 'manifest.json'
    cfg = {'reward': 'v1', 'seed': 0}
    start_session(m, cfg, start_step=0)
    record_progress(m, global_step=512, sps=20.0)
    start_session(m, cfg, start_step=512)
    record_progress(m, global_step=1024, sps=21.0, completed=True)
    d = json.loads(m.read_text())
    assert d['config'] == cfg and d['config_hash'] == config_hash(cfg)
    assert [s['start_step'] for s in d['sessions']] == [0, 512]
    assert d['sessions'][-1]['last_step'] == 1024 and d['completed'] is True


def test_manifest_refuses_a_different_config(tmp_path):
    m = tmp_path / 'manifest.json'
    start_session(m, {'reward': 'v1'}, start_step=0)
    with pytest.raises(RuntimeError, match='config_hash'):
        start_session(m, {'reward': 'v2'}, start_step=512)


def test_manifest_writes_leave_no_tmp_file_behind(tmp_path):
    # manifest.json must be replaced atomically (temp file + os.replace), so
    # a SIGKILL mid-write can never truncate it — and never leaves a stray
    # temp file lying around either.
    m = tmp_path / 'manifest.json'
    cfg = {'reward': 'v1', 'seed': 0}
    start_session(m, cfg, start_step=0)
    record_progress(m, global_step=512, sps=20.0)
    record_progress(m, global_step=1024, sps=21.0, completed=True)
    assert list(tmp_path.glob('*.tmp*')) == []
    assert json.loads(m.read_text())['completed'] is True


def test_episode_log_resume_leaves_no_tmp_file_and_appends_correctly(tmp_path):
    # The resume path rebuilds episodes.csv out-of-place and swaps it in with
    # os.replace, rather than truncating it in place, so a crash mid-rewrite
    # can never lose a prior session's episodes.
    p = tmp_path / 'episodes.csv'
    log = EpisodeLog(p, resume_from_step=None)
    for s in (10, 20, 30):
        log.append(**_row(s))
    log.close()

    log = EpisodeLog(p, resume_from_step=20)
    assert list(tmp_path.glob('*.tmp*')) == []      # clean immediately after the swap
    log.append(**_row(25))
    log.close()

    assert list(tmp_path.glob('*.tmp*')) == []
    assert [int(r['global_step']) for r in _rows(p)] == [10, 20, 25]


def test_manifest_hparams_picks_the_shared_keys_from_the_hyperparameter_file():
    from pathlib import Path
    import yaml
    from src.run_record import HYPER_PARAMS_FILE, MANIFEST_HPARAM_KEYS, manifest_hparams
    hp = yaml.safe_load((Path(__file__).resolve().parents[1] / 'deepracer' / HYPER_PARAMS_FILE).read_text())
    got = manifest_hparams(hp)
    assert tuple(got) == MANIFEST_HPARAM_KEYS
    assert got['learning_rate'] == hp['learning_rate'] and got['anneal_lr'] is hp['anneal_lr']
