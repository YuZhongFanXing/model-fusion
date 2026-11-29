"""Bounded length-prefixed frames for the native engine gate."""
from __future__ import annotations

import json
import socket
import struct
from typing import Any

MAX_FRAME_BYTES = 64 * 1024 * 1024


def _read_exact(connection: socket.socket, size: int) -> bytes:
    chunks = []
    while size:
        chunk = connection.recv(size)
        if not chunk:
            raise ConnectionError("native gate closed mid-frame")
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


def send_frame(connection: socket.socket, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if not 0 < len(encoded) <= MAX_FRAME_BYTES:
        raise ValueError("native gate frame exceeds size limit")
    connection.sendall(struct.pack("!I", len(encoded)) + encoded)


def recv_frame(connection: socket.socket) -> dict[str, Any]:
    try:
        header = _read_exact(connection, 4)
    except ConnectionError as exc:
        raise ConnectionError("native gate closed mid-header") from exc
    size = struct.unpack("!I", header)[0]
    if not 0 < size <= MAX_FRAME_BYTES:
        raise ValueError(f"invalid native gate frame length: {size}")
    payload = json.loads(_read_exact(connection, size).decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("native gate frame must be an object")
    return payload


def concrete_request_ids(values: object) -> tuple[str, ...]:
    if not isinstance(values, (tuple, list)) or not values:
        raise ValueError("native gate requires concrete request IDs")
    if any(not isinstance(value, str) or not value or value == "*" for value in values):
        raise ValueError("native gate requires nonempty concrete request IDs")
    result = tuple(values)
    if len(result) != len(set(result)):
        raise ValueError("native gate request IDs must be unique")
    return result
