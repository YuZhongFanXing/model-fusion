"""Control-plane service_id duel prevention.

A service_id is a global identity chosen by the deployment config author
with no external naming authority.  The registry must therefore refuse
the two ways that becomes a duel on a shared host:

  * identity hijack: re-registering a known service_id at a DIFFERENT
    endpoint silently moves the route and poisons the shared key for
    MarkDomainUnavailable -> refused (ServiceIdEndpointConflict).
  * declaration downgrade: re-registering with a previously recorded
    static field emptied -> refused by the pre-existing mismatch check.

Refresh at the same endpoint and filling-in (upgrade) remain allowed so
restarts keep working.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mm_infer.control_plane.registry import (  # noqa: E402
    DomainRegistry,
    PHASE2_REQUIRED_CAPABILITIES,
)


def _kwargs(reg_kwargs=None, **over):
    base = dict(
        protocol_version=3,
        expected_protocol_version=3,
        service_id="svc-a",
        model_name="model-a",
        endpoint="127.0.0.1:9111",
        health_service="127.0.0.1:9111",
        model_path="/m/a",
        capabilities=sorted(PHASE2_REQUIRED_CAPABILITIES),
        context_limit=1024,
        tokenizer_id="tok-1",
        model_version="v1",
        main_model="mm",
        diff_base_model="db",
        domain_model="dm",
    )
    base.update(over)
    return base


def test_endpoint_hijack_refused():
    reg = DomainRegistry(generic_model_alias="main")
    assert reg.register_domain(**_kwargs()).accepted
    hijack = reg.register_domain(**_kwargs(endpoint="127.0.0.1:9112",
                                           health_service="127.0.0.1:9112"))
    assert not hijack.accepted
    assert hijack.error_code == "ServiceIdEndpointConflict"
    assert reg.resolve_route("model-a").endpoint == "127.0.0.1:9111"


def test_refresh_and_upgrade_allowed_demotion_refused():
    reg = DomainRegistry(generic_model_alias="main")
    assert reg.register_domain(**_kwargs()).accepted
    assert reg.register_domain(**_kwargs()).accepted          # same endpoint
    assert reg.register_domain(**_kwargs(model_version="v2")).accepted
    down = reg.register_domain(**_kwargs(main_model="", diff_base_model="",
                                         domain_model=""))
    assert not down.accepted
    assert down.error_code == "RegistrationDeclarationMismatch"


def test_two_services_two_names_route_independently():
    reg = DomainRegistry(generic_model_alias="main")
    assert reg.register_domain(**_kwargs()).accepted
    assert reg.register_domain(**_kwargs(
        service_id="svc-b", model_name="model-b",
        endpoint="127.0.0.1:9113", health_service="127.0.0.1:9113",
    )).accepted
    assert reg.resolve_route("model-a").endpoint == "127.0.0.1:9111"
    assert reg.resolve_route("model-b").endpoint == "127.0.0.1:9113"


if __name__ == "__main__":
    test_endpoint_hijack_refused()
    test_refresh_and_upgrade_allowed_demotion_refused()
    test_two_services_two_names_route_independently()
    print("control-plane registry guards: PASS")
