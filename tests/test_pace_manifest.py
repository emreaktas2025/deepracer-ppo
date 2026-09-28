import importlib.util
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('manifest', ROOT / 'pace' / 'manifest.py')
manifest = importlib.util.module_from_spec(spec); spec.loader.exec_module(manifest)
ROWS = manifest.build_manifest(ROOT / 'pace' / 'cells.yaml')

SPEC_CELLS = {  # Revision 8 spec §6 table, copied by hand
    'C': ('v1', 1, 'ordered', False), 'P': ('v2', 4, 'ordered', False),
    'A': ('v1', 4, 'ordered', False), 'D': ('v1', 2, 'ordered', False),
    'E': ('v1', 4, 'repeated', False), 'B': ('v2', 1, 'ordered', False),
    'F': ('v1', 1, 'ordered', True),
}


def test_thirty_five_unique_runs_matching_the_spec():
    assert len(ROWS) == 35
    assert len({(r['cell'], r['seed']) for r in ROWS}) == 35
    for r in ROWS:
        assert (r['reward'], r['num_frames'], r['stack_mode'], r['fix_dones']) == SPEC_CELLS[r['cell']]
        assert r['budget'] == 700000 and r['world'] == 'reInvent2019_wide'
        assert r['seed'] in range(5)


def test_indices_are_dense_and_gates_come_first():
    assert [r['index'] for r in ROWS] == list(range(35))
    assert {r['cell'] for r in ROWS[:10]} == {'C', 'P'}


def test_committed_runs_csv_matches_the_manifest():
    out = subprocess.run([sys.executable, str(ROOT / 'pace/manifest.py'), '--print-csv'],
                         capture_output=True, text=True, check=True).stdout
    assert out == (ROOT / 'pace/runs.csv').read_text()


def test_index_exports_are_shell_ready():
    out = subprocess.run([sys.executable, str(ROOT / 'pace/manifest.py'), '--index', '34'],
                         capture_output=True, text=True, check=True).stdout
    assert out.strip() == ('export CELL=F SEED=4 REWARD=v1 NUM_FRAMES=1 STACK_MODE=ordered '
                           'FIX_DONES=true BUDGET=700000 WORLD=reInvent2019_wide')


def test_held_hyperparameters_are_the_spec_values():
    hp = yaml.safe_load((ROOT / 'deepracer/configs/hyper_params.yaml').read_text())
    assert (hp['learning_rate'], hp['ent_coef'], hp['gamma'], hp['gae_lambda'],
            hp['clip_coef'], hp['num_steps'], hp['num_epochs'], hp['minibatch_size'],
            hp['anneal_lr']) == (1.0e-4, 0.015, 0.99, 0.95, 0.2, 512, 4, 128, True)
