import importlib.util
from pathlib import Path

import numpy as np
import pytest

FIX = Path(__file__).resolve().parent / 'fixtures'
spec = importlib.util.spec_from_file_location('golden', FIX / 'make_testbed_legacy_golden.py')
golden = importlib.util.module_from_spec(spec); spec.loader.exec_module(golden)
STORED = np.load(FIX / 'testbed_legacy_golden.npz')


@pytest.mark.parametrize('name', list(golden.CONFIGS))
def test_legacy_trajectories_are_bit_identical(name):
    got = golden.rollout(golden.CONFIGS[name])
    for key, value in got.items():
        np.testing.assert_array_equal(value, STORED[f'{name}__{key}'], err_msg=f'{name}/{key}')
