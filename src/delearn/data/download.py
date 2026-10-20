"""Explicit HTTPS acquisition shared by resource orchestrators."""
from __future__ import annotations
from pathlib import Path
import subprocess


def download(url: str, target: Path) -> None:
    """curl uses the host TLS trust store; fail on HTTP errors, never disable TLS."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError("Refusing to overwrite acquisition bytes")
    subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--max-time", "600", "--user-agent", "delearn-research/0.1", url, "--output", str(target)], check=True)
