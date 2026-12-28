"""Validate Exam 2 structure, evidence links and aggregate arithmetic without patient data."""
import csv
import hashlib
import json
import math
import re
from pathlib import Path


def verify(group):
    group = Path(group)
    report = group / 'report/kiem_tra_lan_2.md'
    text = report.read_text(encoding='utf-8-sig')
    for heading in ['### A1.', '### A2.', '### A3.', '### A4.', '### B1.', '### B2.',
                    '### B3.', '### B4.', '### B5.', '### C1.', '### C2.', '### C3.',
                    '### C4.', '## D.']:
        assert heading in text, f'Missing section {heading}'
    for target in re.findall(r'\]\(([^)]+)\)', text):
        if not target.startswith(('https://', 'http://', '#')):
            assert (report.parent / target.split('#')[0]).resolve().is_file(), target
    table_width = None
    for line in text.splitlines():
        if line.startswith('|'):
            cells = re.split(r'(?<!\\)\|', line.strip())[1:-1]
            if table_width is None:
                table_width = len(cells)
            assert len(cells) == table_width, f'Malformed table: {line}'
            assert all(cell.strip() for cell in cells), f'Empty table cell: {line}'
        else:
            table_width = None
    matrix = text.split('### A2.', 1)[1].split('### A3.', 1)[0]
    numbers = re.findall(r'^\| (\d+) \|', matrix, re.M)
    assert len(numbers) >= 10 and len(set(numbers)) == len(numbers)
    sources = json.loads((group / 'results/exam2_literature_sources.json').read_text(encoding='utf-8'))
    assert {p['matrix_number'] for p in sources['papers']} == {int(n) for n in numbers}
    receipt = json.loads((group / 'results/colab_results_receipt.json').read_text())
    for name, expected in receipt['source_sha256'].items():
        assert hashlib.sha256((group / 'results' / name).read_bytes()).hexdigest() == expected, name
    with (group / 'results/test_metrics.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        p, r = float(row['precision']), float(row['recall'])
        assert math.isclose(5*p*r/(4*p+r), float(row['f2']), abs_tol=1e-12), row['model']
        assert f"{float(row['f2']):.4f}" in text
    c2 = text.split('| TRIPOD+AI main item |', 1)[1].split('Item numbering follows', 1)[0]
    statuses = re.findall(r'^\| \d+[^|]*\| ([^|]+) \|', c2, re.M)
    counts = {s: sum(v.strip() == s for v in statuses) for s in ['Met', 'Not yet', 'Not applicable']}
    assert counts == {'Met': 10, 'Not yet': 16, 'Not applicable': 1}, counts
    return {'status': 'PASS', 'sections': 14, 'literature_papers': len(numbers),
            'relative_links_and_tables': 'PASS', 'colab_export_hashes': 'PASS',
            'f2_arithmetic': 'PASS', 'tripod_main_items': counts,
            'scope': 'Structure and aggregate consistency only; no training, clinical validation or member sign-off'}


if __name__ == '__main__':
    print(json.dumps(verify(Path(__file__).resolve().parents[1]), indent=2))
