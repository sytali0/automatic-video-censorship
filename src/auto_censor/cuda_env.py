"""Windows CUDA DLL registration helper for CTranslate2 / faster-whisper.

On Linux and Google Colab this module is a safe no-op.
"""

from __future__ import annotations

import os
import site
import sys
from pathlib import Path

_REGISTERED_HANDLES: list[object] = []


def _candidate_site_packages() -> list[Path]:
    paths: list[Path] = []
    for getter in (site.getsitepackages,):
        try:
            for item in getter():
                paths.append(Path(item))
        except Exception:
            pass
    try:
        user_site = site.getusersitepackages()
        if user_site:
            paths.append(Path(user_site))
    except Exception:
        pass
    venv_site = Path(sys.prefix) / "Lib" / "site-packages"
    if venv_site.exists():
        paths.append(venv_site)
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen and rp.exists():
            seen.add(rp)
            unique.append(rp)
    return unique


def bootstrap_cuda_dlls() -> list[Path]:
    """Register nvidia-cublas-cu12 and nvidia-cudnn-cu12 bin folders on Windows."""
    if sys.platform != "win32":
        return []

    added: list[Path] = []
    existing_path_entries = set(os.environ.get("PATH", "").split(os.pathsep))
    subpaths = (
        Path("nvidia") / "cublas" / "bin",
        Path("nvidia") / "cudnn" / "bin",
        Path("nvidia") / "cuda_runtime" / "bin",
    )

    for sp in _candidate_site_packages():
        for rel in subpaths:
            dll_dir = sp / rel
            if not dll_dir.is_dir():
                continue
            dll_dir_str = str(dll_dir)
            if hasattr(os, "add_dll_directory"):
                try:
                    _REGISTERED_HANDLES.append(os.add_dll_directory(dll_dir_str))
                except OSError:
                    pass
            if dll_dir_str not in existing_path_entries:
                os.environ["PATH"] = dll_dir_str + os.pathsep + os.environ.get("PATH", "")
                existing_path_entries.add(dll_dir_str)
            added.append(dll_dir)
    return added
