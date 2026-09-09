"""
Tests for the grid construction in `testbed/sweep.py` -- the part of S1 that
can be wrong silently. These check cell/run counts against spec §5.1 and that
each cell within an experiment differs from its sibling cells in only the
dimension that experiment's row says varies, everything else held identical.

The sweep itself (actually training 170 cells) is explicitly out of scope for
a unit test per the task; these tests exercise only grid construction, which
runs in milliseconds.
"""
import dataclasses

from testbed.sweep import GRIDS, SEEDS_5, SEEDS_10, grid_t1, grid_t2, grid_t3, grid_t4, grid_t5


def _varying_fields(cfg_a, cfg_b) -> set:
    a, b = dataclasses.asdict(cfg_a), dataclasses.asdict(cfg_b)
    return {k for k in a if a[k] != b[k]}


def _cells_by_id(cells):
    by_id = {}
    for cell_id, cfg, seed in cells:
        by_id.setdefault(cell_id, []).append((cfg, seed))
    return by_id


def test_t1_is_40_runs_of_a_reward_by_observability_2x2():
    cells = grid_t1()
    assert len(cells) == 40
    by_id = _cells_by_id(cells)
    assert set(by_id) == {'ratio_k1', 'ratio_k4', 'absolute_k1', 'absolute_k4'}
    for cell_id, entries in by_id.items():
        assert len(entries) == 10
        assert {seed for _, seed in entries} == set(SEEDS_10)
    # Every pair of cells must differ only in reward and/or num_frames.
    configs = {cell_id: entries[0][0] for cell_id, entries in by_id.items()}
    ids = list(configs)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            assert _varying_fields(configs[ids[i]], configs[ids[j]]) <= {'reward', 'num_frames'}
    # include_velocity must be off everywhere -- T1 manipulates observability
    # through frame count, not explicit velocity.
    for cfg in configs.values():
        assert cfg.include_velocity is False


def test_t2_is_40_runs_varying_only_num_frames():
    cells = grid_t2()
    assert len(cells) == 40
    by_id = _cells_by_id(cells)
    assert set(by_id) == {'k1', 'k2', 'k3', 'k4'}
    for cell_id, entries in by_id.items():
        assert len(entries) == 10
        assert {seed for _, seed in entries} == set(SEEDS_10)
    configs = {cell_id: entries[0][0] for cell_id, entries in by_id.items()}
    ids = list(configs)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            assert _varying_fields(configs[ids[i]], configs[ids[j]]) <= {'num_frames'}
    # "v1 reward held" -- every cell uses the ratio form.
    for cfg in configs.values():
        assert cfg.reward == 'ratio'
        assert cfg.include_velocity is False


def test_t3_is_30_runs_each_a_single_dimension_change_from_a_blind_k1_baseline():
    cells = grid_t3()
    assert len(cells) == 30
    by_id = _cells_by_id(cells)
    assert set(by_id) == {'explicit_velocity_k1', 'shuffled_k4', 'gru_k1'}
    for cell_id, entries in by_id.items():
        assert len(entries) == 10
        assert {seed for _, seed in entries} == set(SEEDS_10)

    baseline = dict(num_frames=1, include_velocity=False, shuffle_frames=False, policy='mlp')
    configs = {cell_id: entries[0][0] for cell_id, entries in by_id.items()}

    ev = configs['explicit_velocity_k1']
    assert ev.include_velocity is True and ev.num_frames == 1 and ev.policy == 'mlp'
    assert ev.shuffle_frames is False

    sh = configs['shuffled_k4']
    assert sh.num_frames == 4 and sh.shuffle_frames is True and sh.include_velocity is False
    assert sh.policy == 'mlp'

    gru = configs['gru_k1']
    assert gru.policy == 'gru' and gru.num_frames == 1 and gru.include_velocity is False
    assert gru.shuffle_frames is False

    # Each arm changes exactly the dimension its name says, nothing else,
    # relative to the shared blind-k1-MLP baseline.
    for cell_id, cfg in configs.items():
        cfg_d = dataclasses.asdict(cfg)
        changed = {k for k, v in baseline.items() if cfg_d[k] != v}
        if cell_id == 'explicit_velocity_k1':
            assert changed == {'include_velocity'}
        elif cell_id == 'shuffled_k4':
            assert changed == {'num_frames', 'shuffle_frames'}
        elif cell_id == 'gru_k1':
            assert changed == {'policy'}


def test_t4_is_30_runs_varying_only_first_corner_at():
    cells = grid_t4()
    assert len(cells) == 30
    by_id = _cells_by_id(cells)
    assert set(by_id) == {'corner100', 'corner150', 'corner200'}
    for cell_id, entries in by_id.items():
        assert len(entries) == 10
        assert {seed for _, seed in entries} == set(SEEDS_10)
    configs = {cell_id: entries[0][0] for cell_id, entries in by_id.items()}
    assert configs['corner100'].first_corner_at == 100
    assert configs['corner150'].first_corner_at == 150
    assert configs['corner200'].first_corner_at == 200
    ids = list(configs)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            assert _varying_fields(configs[ids[i]], configs[ids[j]]) <= {'first_corner_at'}
    for cfg in configs.values():
        assert cfg.num_frames == 1 and cfg.include_velocity is False
        # Track and cap are NOT part of what this experiment varies.
        assert cfg.length == 400 and cfg.max_episode_steps == 500


def test_t5_is_30_runs_of_an_inertia_by_observability_grid():
    cells = grid_t5()
    assert len(cells) == 30
    by_id = _cells_by_id(cells)
    expected_ids = {
        f'inertia{inertia}_k{k}' for inertia in (0.0, 0.75, 0.96) for k in (1, 4)
    }
    assert set(by_id) == expected_ids
    for cell_id, entries in by_id.items():
        assert len(entries) == 5
        assert {seed for _, seed in entries} == set(SEEDS_5)
    configs = {cell_id: entries[0][0] for cell_id, entries in by_id.items()}
    ids = list(configs)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            assert _varying_fields(configs[ids[i]], configs[ids[j]]) <= {'inertia', 'num_frames'}
    for cfg in configs.values():
        assert cfg.include_velocity is False


def test_total_grid_matches_spec_5_1_exactly():
    counts = {name: len(fn()) for name, fn in GRIDS.items()}
    assert counts == {'T1': 40, 'T2': 40, 'T3': 30, 'T4': 30, 'T5': 30}
    assert sum(counts.values()) == 170


def test_every_cell_config_uses_the_default_testbed_config_seed():
    # The swept seed axis is train()'s own `seed` argument, not
    # TestbedConfig.seed (see sweep.py module docstring) -- varying the
    # latter per seed would let post-corner track noise confound the
    # comparisons (T4 in particular). Every generated config must therefore
    # sit at the default seed=0.
    for fn in GRIDS.values():
        for _, cfg, _seed in fn():
            assert cfg.seed == 0
