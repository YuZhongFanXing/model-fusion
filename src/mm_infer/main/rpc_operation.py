"""Suspend an existing transaction at RPC boundaries without worker threads."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RpcOperation:
    client: Any
    method: str
    request: Any

    def call(self):
        return getattr(self.client, self.method)(self.request)

    def start(self):
        return getattr(self.client, self.method + "_future")(self.request)


def run_synchronously(transaction):
    value = None
    error = None
    while True:
        try:
            operation = transaction.throw(error) if error is not None else transaction.send(value)
        except StopIteration as stop:
            return stop.value
        try:
            value = operation.call()
            error = None
        except Exception as exc:
            error = exc
