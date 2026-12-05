import os
import subprocess
import sys
from pathlib import Path


def test_retrieval_import_falls_back_when_faiss_missing_under_cp1252():
    ml_dir = Path(__file__).resolve().parents[1] / "ml"
    child_code = r'''
import builtins, sys
sys.path.insert(0, sys.argv[1])
original_import = builtins.__import__
def import_without_faiss(name, *args, **kwargs):
    if name == "faiss":
        raise ImportError("forced missing FAISS")
    return original_import(name, *args, **kwargs)
builtins.__import__ = import_without_faiss
import retrieval
assert retrieval.FAISS_OK is False
assert sys.stdout.encoding.lower().replace("-", "") in {"cp1252", "windows1252"}
print("fallback import completed")
'''
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "cp1252:strict"
    result = subprocess.run(
        [sys.executable, "-c", child_code, str(ml_dir)],
        capture_output=True,
        text=True,
        encoding="cp1252",
        errors="replace",
        env=env,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "NumPy dot-product fallback" in result.stdout
    assert "fallback import completed" in result.stdout
