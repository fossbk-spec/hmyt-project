import urllib.request
import hashlib
import os

urls = [
    ('hypothyroid.data', 'https://archive.ics.uci.edu/ml/machine-learning-databases/thyroid-disease/hypothyroid.data'),
    ('hypothyroid.names', 'https://archive.ics.uci.edu/ml/machine-learning-databases/thyroid-disease/hypothyroid.names')
]

os.makedirs('rule_based/audit/raw', exist_ok=True)

for filename, url in urls:
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=15) as response:
            content = response.read()
            out_path = os.path.join('rule_based/audit/raw', filename)
            with open(out_path, 'wb') as f:
                f.write(content)
            sha256 = hashlib.sha256(content).hexdigest()
            line_count = len(content.decode('latin1').splitlines())
            print(f"Downloaded {filename}: {len(content)} bytes, {line_count} lines, SHA256: {sha256}")
    except Exception as e:
        print(f"Failed {filename}: {e}")
