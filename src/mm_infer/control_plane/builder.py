from __future__ import annotations

from mm_infer.config import InferenceConfig

from .registry import DomainRecord, DomainRegistry


def build_registry_from_config(
    config: InferenceConfig,
    *,
    active_service_id: str = "",
) -> DomainRegistry:
    registry = DomainRegistry(generic_model_alias=config.main.served_model_name)
    if not active_service_id:
        active_service_id = next(
            (domain.service_id for domain in config.domains if domain.active_by_default),
            config.domains[0].service_id if config.domains else "",
        )
    for domain in config.domains:
        routable = domain.service_id == active_service_id
        registry.upsert(
            DomainRecord(
                service_id=domain.service_id,
                model_name=domain.model_name,
                model_path=str(domain.domain_model_path),
                endpoint=domain.endpoint,
                health_service=domain.health_service,
                model_version=domain.model_version,
                context_limit=domain.context_limit,
                tokenizer_id=domain.tokenizer_id,
                capabilities=domain.capabilities,
                model_type="domain",
                architecture=domain.key,
                main_model=domain.main_model or config.main.model_name,
                diff_base_model=domain.diff_base_model,
                domain_model=domain.domain_model,
                routable=routable,
                route_block_reason="" if routable else "domain_not_active",
            )
        )
    return registry
