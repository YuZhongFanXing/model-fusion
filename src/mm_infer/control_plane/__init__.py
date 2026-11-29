"""Control-plane service for cooperative inference."""

from .builder import build_registry_from_config
from .client import GrpcControlPlaneClient
from .errors import resolve_model_error
from .overrides import apply_domain_status_override
from .registry import DomainRecord, DomainRegistry, ResolveRouteResult
from .server import ControlPlaneBindError, RunningControlPlaneServer
from .service import ControlPlaneServicer
from .snapshot import (
    registry_to_snapshot,
    save_registry_snapshot,
)

__all__ = [
    "apply_domain_status_override",
    "build_registry_from_config",
    "ControlPlaneBindError",
    "ControlPlaneServicer",
    "DomainRecord",
    "DomainRegistry",
    "GrpcControlPlaneClient",
    "ResolveRouteResult",
    "registry_to_snapshot",
    "resolve_model_error",
    "RunningControlPlaneServer",
    "save_registry_snapshot",
]
