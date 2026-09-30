import subprocess
from pathlib import Path

import yaml

from analysis.revision_audit import build

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATHS = [ROOT / 'docs/specs/2026-09-08-observability-plateau-study-design.md',
              ROOT / 'docs/specs/2026-09-27-observability-study-rev8-design.md']


def test_audit_has_eight_rows_with_required_fields():
    cls = yaml.safe_load((ROOT / 'protocol/revision_classification.yaml').read_text())
    rows = build(SPEC_PATHS, cls)
    assert [r['revision'] for r in rows] == list(range(1, 9))
    for r in rows:
        assert set(r) >= {'revision', 'date', 'commit', 'what_changed', 'outcome_data_seen', 'kind'}
    assert rows[5]['outcome_data_seen'] is True and rows[0]['outcome_data_seen'] is False
    assert rows[4]['outcome_data_seen'] is True


def test_revision_1_uses_the_spec_files_creation_commit():
    cls = yaml.safe_load((ROOT / 'protocol/revision_classification.yaml').read_text())
    rows = build(SPEC_PATHS, cls)
    log = subprocess.run(
        ['git', 'log', '--diff-filter=A', '--follow', '--abbrev=12', '--format=%h %ad', '--date=short',
         '--', str(SPEC_PATHS[0])],
        capture_output=True, text=True, cwd=ROOT,
    ).stdout.strip()
    expected_commit = log.splitlines()[0].split()[0]
    assert rows[0]['commit'] == expected_commit
    assert rows[0]['commit'] != rows[1]['commit']


def test_main_writes_into_the_given_results_dir(tmp_path):
    # Plan 4 Task 9 ruling 5: analysis.all passes --results through.
    from analysis import revision_audit
    revision_audit.main(tmp_path)
    rows = list(__import__('csv').DictReader(open(tmp_path / 'revision_audit.csv', encoding='utf-8')))
    assert [int(r['revision']) for r in rows] == list(range(1, 9))
    assert not list(tmp_path.glob('*.tmp'))


def test_commit_hashes_are_12_characters():
    # Final review minor: a fixed abbreviation, so the audit does not change
    # when the repository grows and git lengthens its default %h.
    cls = yaml.safe_load((ROOT / 'protocol/revision_classification.yaml').read_text())
    rows = build(SPEC_PATHS, cls)
    assert all(len(r['commit']) == 12 for r in rows)
