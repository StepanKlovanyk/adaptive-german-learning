"""Launcher and direct HTTP smoke check for the local LanguageTool server."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

from delearn.linguistics.resources import verify_frozen_resource
from delearn.repro import ROOT

JAVA_ENV = "LANGUAGETOOL_JAVA"


def resolve_java(explicit: str | None = None) -> str:
    configured = explicit or os.environ.get(JAVA_ENV) or shutil.which("java")
    if not configured:
        raise RuntimeError(f"Java was not found; set {JAVA_ENV} or pass --java")
    candidate = Path(configured)
    if candidate.parent != Path(".") or candidate.is_absolute():
        if not candidate.is_file():
            raise FileNotFoundError(f"Java executable does not exist: {candidate.name}")
        java = str(candidate)
    else:
        java = shutil.which(configured)
        if not java:
            raise FileNotFoundError("Java executable was not found on PATH")
    version = subprocess.run([java, "-version"], capture_output=True, text=True, check=False)
    version_text = version.stdout + version.stderr
    match = re.search(r'version\s+"(?:1\.)?(\d+)', version_text)
    if version.returncode != 0 or not match or int(match.group(1)) < 17:
        raise RuntimeError("LanguageTool 6.6 requires a working Java 17 or newer executable")
    return java


def _safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for item in bundle.infolist():
            member = PurePosixPath(item.filename)
            if member.is_absolute() or ".." in member.parts or ":" in item.filename:
                raise ValueError("Unsafe path in LanguageTool distribution")
            unix_mode = item.external_attr >> 16
            if stat.S_ISLNK(unix_mode):
                raise ValueError("Symbolic links are not accepted in the LanguageTool distribution")
            target = (destination / Path(*member.parts)).resolve()
            if target != root and root not in target.parents:
                raise ValueError("LanguageTool archive entry escapes its extraction directory")
        bundle.extractall(destination)


def server_jar() -> Path:
    recipe, _ = verify_frozen_resource("languagetool")
    archive = ROOT / recipe["path"] / recipe["artifacts"][0]["filename"]
    destination = ROOT / "data/processed/linguistics/languagetool-6.6"
    marker = destination / ".archive-sha256"
    if marker.is_file() and marker.read_text(encoding="ascii").strip() == recipe["artifacts"][0]["sha256"]:
        candidates = list(destination.rglob("languagetool-server.jar"))
        if len(candidates) == 1:
            return candidates[0]
    if destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lt-extract-", dir=destination.parent) as temp_name:
        temporary = Path(temp_name) / "distribution"
        _safe_extract(archive, temporary)
        candidates = list(temporary.rglob("languagetool-server.jar"))
        if len(candidates) != 1:
            raise FileNotFoundError("LanguageTool distribution must contain exactly one server JAR")
        marker_path = temporary / ".archive-sha256"
        marker_path.write_text(recipe["artifacts"][0]["sha256"] + "\n", encoding="ascii")
        temporary.replace(destination)
    candidates = list(destination.rglob("languagetool-server.jar"))
    if len(candidates) != 1:
        raise FileNotFoundError("Extracted LanguageTool server JAR could not be located")
    return candidates[0]


def serve(java_argument: str | None = None, port: int = 8081) -> None:
    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535")
    java = resolve_java(java_argument)
    jar = server_jar()
    command = [java, "-cp", jar.name, "org.languagetool.server.HTTPServer", "--port", str(port)]
    print(f"Starting local LanguageTool HTTP server on 127.0.0.1:{port}", flush=True)
    subprocess.run(command, cwd=jar.parent, check=True)


def smoke(base_url: str = "http://127.0.0.1:8081", timeout: float = 30.0) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("LanguageTool smoke checks must target a local HTTP endpoint")
    endpoint = base_url.rstrip("/") + "/v2/check"
    fields = {
        "language": "de-DE",
        "text": "Er gehen heute nach Hause.",
        "enabledOnly": "false",
    }
    request = urllib.request.Request(
        endpoint,
        data=urllib.parse.urlencode(fields).encode("utf-8"),
        headers={"Content-Type": "application/x-www-form-urlencoded; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError(f"LanguageTool returned HTTP {response.status}")
        payload = json.loads(response.read().decode("utf-8"))
    language = payload.get("language")
    if not isinstance(language, dict) or language.get("code") != "de-DE":
        raise RuntimeError(f"LanguageTool did not honor explicit de-DE: {language}")
    matches = payload.get("matches")
    if not isinstance(matches, list):
        raise RuntimeError("LanguageTool response has no matches list")
    return {
        "endpoint": endpoint,
        "request_language": fields["language"],
        "response_language": language["code"],
        "http_status": 200,
        "matches_for_handcrafted_error": len(matches),
        "result": "passed",
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m delearn.linguistics.languagetool")
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("serve", help="launch the frozen local server")
    start.add_argument("--java")
    start.add_argument("--port", type=int, default=8081)
    check = sub.add_parser("smoke", help="check the local HTTP API using explicit de-DE")
    check.add_argument("--base-url", default="http://127.0.0.1:8081")
    args = parser.parse_args()
    if args.command == "serve":
        serve(args.java, args.port)
    else:
        print(json.dumps(smoke(args.base_url), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
