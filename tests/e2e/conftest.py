"""Permit only the event loop's private wakeup pair, never an outbound socket."""

import socket
import types

import pytest

# Capture before the repository-wide no-network fixture patches Python methods.
_PAIR = socket.socketpair
_SOCKET = socket.socket
_CONNECT = socket.socket.connect
_CONNECT_EX = socket.socket.connect_ex


class WakeupSocket(_SOCKET):
    connect = _CONNECT
    connect_ex = _CONNECT_EX

    def accept(self):
        fd, address = self._accept()
        return WakeupSocket(self.family, self.type, self.proto, fileno=fd), address


@pytest.fixture(autouse=True)
def event_loop_wakeup_only(no_network, monkeypatch):
    # Windows implements socketpair using a private loopback pair. The cloned
    # function alone gets the original socket constructor; application sockets,
    # DNS, HTTP transports and their connect methods remain disabled.
    # IOCP uses isinstance(..., socket.socket); retain the class, whose ordinary
    # connect methods are still denied by no_network.
    monkeypatch.setattr(socket, "socket", _SOCKET)
    if isinstance(_PAIR, types.FunctionType):
        pair = types.FunctionType(
            _PAIR.__code__,
            {**_PAIR.__globals__, "socket": WakeupSocket},
            _PAIR.__name__,
            _PAIR.__defaults__,
            _PAIR.__closure__,
        )
        monkeypatch.setattr(socket, "socketpair", pair)
