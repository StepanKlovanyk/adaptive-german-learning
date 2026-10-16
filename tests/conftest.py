"""Default tests are offline, including unmarked tests."""
import socket
import subprocess
from pathlib import Path

import pytest
from hypothesis import settings

settings.register_profile("ci", max_examples=100, derandomize=True, deadline=None)
settings.load_profile("ci")


def pytest_configure(config):
    # pytest creates basetemp itself, but not its ignored parent on a fresh clone.
    (Path(config.rootpath) / 'data').mkdir(exist_ok=True)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("Network access is disabled in the default suite")

    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)
    monkeypatch.setattr(socket, "socket", denied)
    monkeypatch.setattr(socket, "create_connection", denied)
    monkeypatch.setattr(socket, "getaddrinfo", denied)
    original_run = subprocess.run

    def local_only(command, *args, **kwargs):
        executable = str(command[0]).lower()
        if executable in {"curl", "wget", "powershell", "pwsh"}:
            denied()
        return original_run(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", local_only)
