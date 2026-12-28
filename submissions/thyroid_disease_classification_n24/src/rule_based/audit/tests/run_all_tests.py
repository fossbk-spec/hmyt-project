import unittest
import sys
import os

# Add audit scripts to sys.path
sys.path.insert(0, os.path.abspath('rule_based/audit/scripts'))

def run_tests():
    print("=== CHẠY TOÀN BỘ CÁC BÀI KIỂM THỬ (UNIT TESTS & BOUNDARY TESTS) ===")
    loader = unittest.TestLoader()
    suite = loader.discover('rule_based/audit/tests', pattern='test_*.py')
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        print("CÓ BÀI KIỂM THỬ THẤT BẠI!")
        sys.exit(1)
    else:
        print("\n=== TẤT CẢ CÁC BÀI KIỂM THỬ ĐÃ ĐẠT (100% PASS) ===")

if __name__ == '__main__':
    run_tests()
