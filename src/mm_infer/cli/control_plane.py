from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path

from mm_infer.config import default_domain_index, load_config, select_domain
from mm_infer.control_plane import (
    build_registry_from_config,
    save_registry_snapshot,
    RunningControlPlaneServer,
)

from .common import configured_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cooperative inference control-plane service entrypoint."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to the inference configuration YAML.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind the control-plane gRPC server.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Port to bind the control-plane gRPC server.",
    )
    parser.add_argument(
        "--domain-index",
        type=int,
        default=-1,
        help="Select the active Domain config to preload into registry.",
    )
    parser.add_argument(
        "--domain-model-name",
        default="",
        help="Select the active Domain config by model name to preload into registry.",
    )
    parser.add_argument(
        "--active-domain",
        default="",
        help="Select active Domain by catalog key, model name, or service id.",
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="Print resolved control-plane configuration as JSON.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Start the server and exit immediately after printing target.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(configured_path(args.config))
    domain_index = args.domain_index if args.domain_index >= 0 else default_domain_index(config)
    try:
        active_domain = select_domain(
            config,
            domain_index=domain_index,
            domain_model_name=args.domain_model_name,
            active_domain=args.active_domain,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    registry = build_registry_from_config(
        config,
        active_service_id=active_domain.service_id,
    )
    registry_runtime_path = config.deployment.runtime_dir / "registry.json"
    save_registry_snapshot(registry=registry, path=registry_runtime_path)

    payload = {
        "entrypoint": "control-plane-service",
        "config_path": str(config.source_path),
        "generic_model_alias": registry.generic_model_alias,
        "record_count": len(registry.records()),
        "active_domain_service_id": active_domain.service_id,
        "active_domain": active_domain.key,
        "active_domain_model_name": active_domain.model_name,
        "host": args.host,
        "port": args.port,
        "registry_runtime_path": str(registry_runtime_path),
        "status": "ready",
    }
    if args.print_json:
        print(json.dumps(payload, ensure_ascii=True, sort_keys=True))
        return 0

    server = RunningControlPlaneServer(
        registry=registry,
        host=args.host,
        port=args.port,
        expected_protocol_version=config.policy.protocol_version,
    )
    server.start()
    save_registry_snapshot(registry=registry, path=registry_runtime_path)
    print(
        json.dumps(
            {
                **payload,
                "port": server.port,
                "target": server.target,
                "status": "started",
            },
            ensure_ascii=True,
            sort_keys=True,
        ),
        flush=True,
    )
    if args.once:
        server.stop()
        return 0

    def _shutdown(signum: int, frame: object) -> None:
        print(f"Received signal {signum}, shutting down...", flush=True)
        server.request_shutdown()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    try:
        server.wait_for_termination()
    finally:
        server.stop()
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
