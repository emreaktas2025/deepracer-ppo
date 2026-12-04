"""The two first-run logs say what the write-up says about them."""
import pytest

from analysis import phase1_plateau_telemetry as p1


def test_the_stuck_run_is_flat_for_300k_steps():
    run = p1.load('stuck_run')
    s = p1.summary(run)
    assert int(run['settings']['total_timesteps']) == 300_000
    assert float(run['settings']['learning_rate']) == pytest.approx(1.5e-4)
    assert 290_000 < s['last_step'] <= 300_000
    lengths = [v for _, v in p1.windows(run, 'charts/episodic_length')]
    assert 32 < min(lengths) and max(lengths) < 36
    assert s['progress_last'] == pytest.approx(12.7, abs=0.3)


def test_the_recovered_run_takes_off_after_300k():
    run = p1.load('recovered_run')
    assert float(run['settings']['learning_rate']) == pytest.approx(1.0e-4)
    by_window = dict(p1.windows(run, 'charts/episodic_length'))
    assert all(v < 50 for lo, v in by_window.items() if lo < 300_000)
    assert next(lo for lo, v in by_window.items() if v > 50) == 420_000


def test_main_prints_both_runs(capsys):
    p1.main()
    out = capsys.readouterr().out
    assert 'stuck_run' in out and 'recovered_run' in out and 'does not rule out training length' in out
