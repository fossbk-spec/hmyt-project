"""Print the exact versions in the current runtime (run it at the end of the Colab session that produced
results.csv, then copy the lines into requirements.txt):   python print_versions.py"""
import importlib, platform, sys

print("python", platform.python_version())
for m, pip_name in [("numpy", "numpy"), ("pandas", "pandas"), ("scipy", "scipy"), ("sklearn", "scikit-learn"),
                    ("librosa", "librosa"), ("soundfile", "soundfile"), ("matplotlib", "matplotlib"),
                    ("torch", "torch")]:
    try:
        v = importlib.import_module(m).__version__
        print(f"{pip_name}=={v}")
    except Exception as e:
        print(f"# {pip_name}: not importable ({type(e).__name__})", file=sys.stderr)
try:
    import torch
    print("# cuda available:", torch.cuda.is_available(), "| cuda:", torch.version.cuda,
          "| gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
except Exception:
    pass
