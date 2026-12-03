"""analysis.readme_figure: the README's lead figure is drawn from the committed per-bin table."""
from analysis import readme_figure


def test_it_reads_five_runs_for_each_of_the_two_cells():
    data = readme_figure.load()
    assert set(data) == {'C', 'F'}
    assert all(len(seeds) == 5 for seeds in data.values())


def test_the_fixed_trainer_ends_far_above_the_original():
    data = readme_figure.load()
    fixed, original = (readme_figure.average(data[c])[-1][1] for c in ('F', 'C'))
    assert fixed > 90 and original < 25


def test_it_writes_the_image(tmp_path):
    out = readme_figure.draw(readme_figure.load(), tmp_path / 'figure.png')
    assert out.stat().st_size > 10_000
