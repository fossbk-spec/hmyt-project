"""Public, CPU-only arithmetic/fixture check. Does not run a trained model."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output == ROOT.resolve() or output.is_relative_to(ROOT.resolve()):
        raise ValueError('Keep generated logs outside the submission source folder')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'smoke.json').write_text('{"status":"RUNNING"}', encoding='utf-8')
    temporary = output / 'tmp'
    temporary.mkdir(exist_ok=True)
    environment = {**os.environ, 'TEMP': str(temporary), 'TMP': str(temporary), 'TMPDIR': str(temporary)}
    checks = []
    commands = [('aggregate', [sys.executable, str(ROOT / 'src/verify_kt3_aggregate.py'), '--receipt', str(output / 'aggregate.json')])]
    for mode, flags in [('normal', []), ('optimized', ['-O'])]:
        commands.append((mode, [sys.executable, *flags, '-m', 'unittest', 'discover', '-s', str(ROOT / 'tests'), '-p', 'test_kt3_*.py']))
    for name, command in commands:
        run = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True, encoding='utf-8')
        (output / f'{name}.log').write_text(run.stdout + run.stderr, encoding='utf-8')
        checks.append(dict(name=name, exit_code=run.returncode))
        if run.returncode:
            (output / 'smoke.json').write_text(json.dumps(dict(status='FAILED', checks=checks)), encoding='utf-8')
            raise SystemExit(run.returncode)
        if name != 'aggregate' and 'Ran 13 tests' not in run.stderr:
            (output / 'smoke.json').write_text('{"status":"FAILED","reason":"test count"}', encoding='utf-8')
            raise RuntimeError('Unexpected test count; inspect logs instead of claiming success')
    aggregate = json.loads((output / 'aggregate.json').read_text(encoding='utf-8'))
    result = dict(status='PASSED', scope='saved-count arithmetic and synthetic fixtures only',
                  trained_model_inference=False, retraining=False, auc_recomputed=False,
                  independent_validation=False, python=platform.python_version(), platform=platform.platform(),
                  tests_per_mode=13, checks=checks,
                  retained_fnr=aggregate['original']['fnr'], retained_fpr=aggregate['original']['fpr'],
                  candidate_fnr=aggregate['candidate_threshold_result']['fnr'],
                  candidate_fpr=aggregate['candidate_threshold_result']['fpr'])
    (output / 'smoke.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
