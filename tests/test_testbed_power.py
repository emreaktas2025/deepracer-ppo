from analysis.testbed_power import seeds_for_power


def test_known_values_with_floor_and_cap():
    assert seeds_for_power(0.05) == 10          # n_raw = 6  -> floor
    assert seeds_for_power(0.08) == 15          # n_raw = 15
    assert seeds_for_power(0.10) == 20          # n_raw = 24 -> cap


def test_monotone_in_sd():
    assert seeds_for_power(0.06) <= seeds_for_power(0.07) <= seeds_for_power(0.09)
