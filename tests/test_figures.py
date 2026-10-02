"""
`python -m analysis.figures` writes every paper figure (PDF + PNG) and table
(CSV + TeX) from committed data, deterministically. Runs against tmp
directories only (OUT_ROOT monkeypatched); never touches results/.

The end-to-end test reads ~555k DeepRacer episode rows and runs the
registered 10k-draw bootstraps twice (~10 s), so it is marked slow; the
table-writer test is the fast check.
"""
import pytest

import analysis.figures as figs


@pytest.mark.slow
def test_writes_every_figure_and_table_and_tables_are_deterministic(tmp_path, monkeypatch):
    first, second = tmp_path / 'first', tmp_path / 'second'
    monkeypatch.setattr(figs, 'OUT_ROOT', first)
    assert figs.main([]) == 0
    expected = ([first / 'figures' / f'{n}.{ext}' for n in figs.FIGURES for ext in ('pdf', 'png')]
                + [first / 'tables' / f'{n}.{ext}' for n in figs.TABLES for ext in ('csv', 'tex')])
    for p in expected:
        assert p.is_file() and p.stat().st_size > 0, p

    # Second, independent run (tables only: the figure pass does not feed the tables).
    figs.run(second, figures=False)
    for n in figs.TABLES:
        for ext in ('csv', 'tex'):
            assert (first / 'tables' / f'{n}.{ext}').read_bytes() == (second / 'tables' / f'{n}.{ext}').read_bytes()

    # Wording rules (spec §0.6): DeepRacer is labelled descriptive; testbed is "fraction of reference".
    dr_tex = (first / 'tables' / 'deepracer_cells.tex').read_text()
    assert 'descriptive (gate failed: C reproduced in 2/5 seeds)' in dr_tex
    tb_tex = (first / 'tables' / 'testbed_ceilings.tex').read_text()
    assert 'fraction of reference' in tb_tex and 'optimum' not in tb_tex


def test_table_writer_is_deterministic_and_escapes_tex(tmp_path):
    header = ['prediction', 'clause', 'estimate']
    rows = [['T3', 'ordered_k4 > k1', figs._fmt(0.068792993971)],
            ['geometry', 'C IQM within ±20% of prediction', figs._fmt(42.96789416994312)]]
    a = figs._write_table('t', header, rows, rows, 'caption & 10% σ', 'llr', tmp_path / 'a', group_col=0)
    b = figs._write_table('t', header, rows, rows, 'caption & 10% σ', 'llr', tmp_path / 'b', group_col=0)
    assert [p.read_bytes() for p in a] == [p.read_bytes() for p in b]
    csv_text, tex = a[0].read_text(), a[1].read_text()
    assert csv_text.splitlines()[1] == 'T3,ordered_k4 > k1,0.068793'
    assert r'ordered\_k4 $>$ k1' in tex and r'$\pm$20\%' in tex and r'caption \& 10\% $\sigma$' in tex
    assert r'\toprule' in tex and r'\bottomrule' in tex and tex.count(r'\addlinespace') == 1
