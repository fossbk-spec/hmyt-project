import subprocess
import sys

scripts = [
    "rule_based/audit/scripts/parse_allhypo.py",
    "rule_based/audit/scripts/audit_comparison.py",
    "rule_based/audit/scripts/audit_leakage.py",
    "rule_based/audit/scripts/evaluate_c5_rules.py"
]

print("=== BẮT ĐẦU THỰC THI TOÀN BỘ QUY TRÌNH KIỂM ĐỊNH (AUDIT PIPELINE) ===")
for script in scripts:
    print(f"\n>>> Đang chạy: {script} ...")
    res = subprocess.run([sys.executable, script], capture_output=True, text=True, encoding='utf-8')
    if res.returncode != 0:
        print(f"LỖI khi chạy {script}:")
        print(res.stderr)
        sys.exit(res.returncode)
    else:
        print(res.stdout)

print("\n=== HOÀN TẤT TOÀN BỘ QUY TRÌNH KIỂM ĐỊNH THÀNH CÔNG ===")
