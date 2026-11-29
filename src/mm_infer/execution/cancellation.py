"""Request-scoped control markers, independent of synchronous forward IPC.

Only Gateway-generated route UUIDs identify markers. A marker remains valid
until physical cleanup is acknowledged and the public request record expires.
"""
import os
import re
import shutil
from pathlib import Path
from mm_infer.observability.run_log import event


class InferenceCancelled(RuntimeError):
    pass


_ROUTE = r'mm-(?:main|domain)-[a-f0-9]{32}'
_BATCH = re.compile(_ROUTE + r'-batch([0-9]+)(?:-([0-9]+)(?=-|$))?')


def marker_path(request_id: str) -> Path | None:
    root = os.getenv('MM_INFER_CANCEL_DIR')
    match = re.search(_ROUTE, request_id)
    return Path(root) / match.group() if root and match else None


def prepare_batch(request_id: str):
    path = marker_path(request_id)
    if path is not None and _BATCH.search(request_id):
        path.with_suffix('.children').mkdir(mode=0o700, parents=True)


def request_cancel(request_id: str):
    path = marker_path(request_id)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        path.touch(mode=0o600, exist_ok=True)


def is_cancelled(request_id: str) -> bool:
    path = marker_path(request_id)
    return path is not None and path.exists()


def acknowledge_cleanup(request_id: str):
    path = marker_path(request_id)
    if path is None:
        return
    batch = _BATCH.search(request_id)
    if batch:
        index = batch[2]
        if index is not None and int(index) < int(batch[1]):
            # Include children that finished normally before a sibling was
            # cancelled. A duplicate terminal notification is idempotent.
            try:
                (path.with_suffix('.children') / index).touch(mode=0o600)
                event("child_cleanup_ack", engine_id=request_id, child=int(index), expected=int(batch[1]))
            except FileNotFoundError:
                pass  # Gateway already retired the group.
    elif path.exists():
        path.with_suffix('.done').touch(mode=0o600, exist_ok=True)
        event('cleanup_ack', engine_id=request_id)


def cleanup_acknowledged(request_id: str) -> bool:
    path = marker_path(request_id)
    if path is None or not path.exists():
        return False
    batch = _BATCH.search(request_id)
    if batch:
        children = path.with_suffix('.children')
        return all((children / str(i)).exists() for i in range(int(batch[1])))
    return path.with_suffix('.done').exists()


def forget_acknowledged(request_id: str):
    """Prune only after native cleanup joined all work for this identity."""
    path = marker_path(request_id)
    if path is not None and (not path.exists() or cleanup_acknowledged(request_id)):
        if _BATCH.search(request_id) and path.with_suffix('.children').exists():
            shutil.rmtree(path.with_suffix('.children'))
        path.unlink(missing_ok=True)
        path.with_suffix('.done').unlink(missing_ok=True)
