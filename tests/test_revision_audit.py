from pathlib import Path

import yaml

from analysis.revision_audit import build

ROOT = Path(__file__).resolve().parents[1]


def test_audit_has_eight_rows_with_required_fields():
    cls = yaml.safe_load((ROOT / 'protocol/revision_classification.yaml').read_text())
    rows = build([ROOT / 'docs/specs/2026-09-08-observability-plateau-study-design.md',
                  ROOT / 'docs/specs/2026-09-27-observability-study-rev8-design.md'], cls)
    assert [r['revision'] for r in rows] == list(range(1, 9))
    for r in rows:
        assert set(r) >= {'revision', 'date', 'commit', 'what_changed', 'outcome_data_seen', 'kind'}
    assert rows[5]['outcome_data_seen'] is True and rows[0]['outcome_data_seen'] is False
