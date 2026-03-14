from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_json(path: str | Path) -> Any:
    # All demo data is stored as small JSON files on disk.
    return json.loads(Path(path).read_text())


def load_env(path: str | Path) -> None:
    env_path = Path(path)
    if not env_path.exists():
        return

    import os

    # Keep env loading lightweight so the scripts do not depend on python-dotenv.
    for raw_line in env_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())
