from __future__ import annotations

from collections.abc import Iterable
import json
import os
from typing import Any


_MIG_PARENT_MAP_ENV = "MM_INFER_VLLM_MIG_PARENT_MAP"


def _mig_uuids(device_specs: Iterable[str]) -> tuple[str, ...]:
    return tuple(
        device
        for spec in device_specs
        for device in (part.strip() for part in spec.split(","))
        if device.startswith("MIG-")
    )


def _resolve_mig_parent_indices(
    pynvml: Any,
    mig_uuids: Iterable[str],
) -> dict[str, int]:
    pynvml.nvmlInit()
    try:
        physical_indices = {
            pynvml.nvmlDeviceGetUUID(pynvml.nvmlDeviceGetHandleByIndex(index)): index
            for index in range(pynvml.nvmlDeviceGetCount())
        }
        resolved: dict[str, int] = {}
        for mig_uuid in mig_uuids:
            mig_handle = pynvml.nvmlDeviceGetHandleByUUID(mig_uuid)
            parent_handle = pynvml.nvmlDeviceGetDeviceHandleFromMigDeviceHandle(
                mig_handle
            )
            parent_uuid = pynvml.nvmlDeviceGetUUID(parent_handle)
            resolved[mig_uuid] = physical_indices[parent_uuid]
        return resolved
    finally:
        pynvml.nvmlShutdown()


def install_vllm_mig_uuid_compat(*device_specs: str) -> dict[str, int]:
    """Teach the pinned vLLM NVML helpers how to resolve MIG UUIDs.

    CUDA continues to use the MIG UUID for compute isolation. Only vLLM's NVML
    capability lookup is redirected to the MIG instance's parent physical GPU.
    The mapping is exported so the vLLM plugin can apply it in spawned workers.
    """
    mig_uuids = _mig_uuids(device_specs)
    if not mig_uuids:
        return {}

    import pynvml

    parent_indices = _resolve_mig_parent_indices(pynvml, mig_uuids)
    os.environ[_MIG_PARENT_MAP_ENV] = json.dumps(parent_indices, sort_keys=True)
    _install_parent_indices(parent_indices)
    return parent_indices


def _install_parent_indices(parent_indices: dict[str, int]) -> None:
    from vllm.platforms import current_platform

    platform_type = type(current_platform)
    original = getattr(
        platform_type,
        "_mm_infer_original_device_id_to_physical_device_id",
        platform_type.device_id_to_physical_device_id,
    )
    existing = dict(
        getattr(platform_type, "_mm_infer_mig_parent_indices", {})
    )
    existing.update(parent_indices)

    def device_id_to_physical_device_id(cls: type[Any], device_id: int) -> int:
        control_value = cls.device_control_env_var
        visible_devices = os.environ.get(control_value, "")
        if visible_devices:
            device = visible_devices.split(",")[device_id].strip()
            if device in cls._mm_infer_mig_parent_indices:
                return cls._mm_infer_mig_parent_indices[device]
        return original(device_id)

    platform_type._mm_infer_original_device_id_to_physical_device_id = original
    platform_type._mm_infer_mig_parent_indices = existing
    platform_type.device_id_to_physical_device_id = classmethod(
        device_id_to_physical_device_id
    )


def vllm_mig_uuid_plugin() -> None:
    """Install the mapping inside each spawned vLLM EngineCore process."""
    raw_mapping = os.environ.get(_MIG_PARENT_MAP_ENV, "")
    if not raw_mapping:
        return
    parsed = json.loads(raw_mapping)
    _install_parent_indices({str(key): int(value) for key, value in parsed.items()})
