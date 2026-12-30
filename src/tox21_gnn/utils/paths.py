from pathlib import Path


def project_root() -> Path:
    # Adjust if needed; here we assume src/tox21_gnn/utils/paths.py
    return Path(__file__).resolve().parents[3]
