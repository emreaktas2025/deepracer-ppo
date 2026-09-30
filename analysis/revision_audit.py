"""The revision audit as data (Revision 8 spec §3): one row per spec revision, from git plus a hand classification."""
from __future__ import annotations

import csv
import io
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
ABBREV = 12                 # fixed hash length: git's default %h grows with the repository


def _git(*args) -> str:
    return subprocess.run(['git', *args], capture_output=True, text=True, cwd=REPO).stdout.strip()


def build(spec_paths, classification) -> list[dict]:
    rows = []
    for c in classification:
        n = c['revision']
        if n == 1:
            # "Revision 1" was a label applied retroactively -- a plain -S
            # search for it finds Revision 2's commit (the first one that
            # actually contains the string), not the original design's. Use
            # the commit that created the spec file instead.
            log = _git('log', '--diff-filter=A', '--follow', f'--abbrev={ABBREV}', '--format=%h %ad',
                       '--date=short', '--', str(spec_paths[0]))
        else:
            log = _git('log', '--reverse', f'--abbrev={ABBREV}', '--format=%h %ad', '--date=short',
                       '-S', f'Revision {n}', '--', *[str(p) for p in spec_paths])
        first = log.splitlines()[0].split() if log else [None, None]
        rows.append(dict(revision=n, date=first[1], commit=c.get('commit') or first[0],
                         what_changed=c['summary'], outcome_data_seen=bool(c['outcome_data_seen']),
                         kind=c['kind']))
    return rows


def main(results=None) -> None:
    """Write revision_audit.csv into `results` (default: the repo's results/),
    atomically (temp file + os.replace) and in UTF-8."""
    cls = yaml.safe_load((REPO / 'protocol' / 'revision_classification.yaml').read_text(encoding='utf-8'))
    rows = build([REPO / 'docs/specs/2026-09-08-observability-plateau-study-design.md',
                  REPO / 'docs/specs/2026-09-27-observability-study-rev8-design.md'], cls)
    out = Path(results) if results is not None else REPO / 'results'
    out.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    target = out / 'revision_audit.csv'
    tmp = target.with_name(target.name + '.tmp')
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        f.write(buf.getvalue())
    os.replace(tmp, target)
    print(f'{len(rows)} revisions')


if __name__ == '__main__':
    main()
