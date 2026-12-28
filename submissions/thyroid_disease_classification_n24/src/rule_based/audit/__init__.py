import os, sys
# Ensure the internal script directory is on sys.path so that tests can import
_script_dir = os.path.join(os.path.dirname(__file__), "script")
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)
