from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import TextIO

from mm_infer.config import default_domain_index, load_config, select_domain


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
_configured_python = os.environ.get("MM_INFER_PYTHON", "")
_fallback_python = Path("/root/my_project/phase3-code/jmuse-fusion/.venv/bin/python")
if _configured_python:
    VENV_BIN = Path(_configured_python).resolve().parent
elif (PROJECT_ROOT / ".venv" / "bin" / "python").is_file():
    VENV_BIN = PROJECT_ROOT / ".venv" / "bin"
elif _fallback_python.is_file():
    VENV_BIN = _fallback_python.parent
else:
    VENV_BIN = PROJECT_ROOT / ".venv" / "bin"


def configured_path(value: str | None = None) -> Path:
    return Path(value or os.environ.get("CONFIG") or os.environ.get("MM_INFER_CONFIG") or "configs/local.yaml")


def load_selected_domain(
    config_path: str | None,
    *,
    domain_index: int = -1,
    domain_model_name: str = "",
    active_domain: str = "",
):
    config = load_config(configured_path(config_path))
    selected_index = domain_index if domain_index >= 0 else default_domain_index(config)
    domain = select_domain(
        config,
        domain_index=selected_index,
        domain_model_name=domain_model_name,
        active_domain=active_domain,
    )
    return config, domain


def emit_shell_value(key: str, value: object, output: TextIO) -> None:
    output.write(f"{key}={shlex.quote(str(value))}\n")


def configured_environment(config: object) -> dict[str, str]:
    hf_home = config.environment.hf_home
    if not hf_home.is_absolute():
        hf_home = PROJECT_ROOT / hf_home
    return {"HF_HOME": str(hf_home)}
