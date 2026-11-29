from __future__ import annotations

from mm_infer.config.schema import DomainConfig, InferenceConfig


def select_domain(
    config: InferenceConfig,
    *,
    domain_index: int = 0,
    domain_model_name: str = "",
    active_domain: str = "",
) -> DomainConfig:
    if active_domain:
        for domain in config.domains:
            if active_domain in {domain.key, domain.model_name, domain.service_id}:
                return domain
        raise ValueError(
            f"unknown active domain: {active_domain}; "
            f"available={available_domain_keys(config)} "
            f"model_names={available_domain_model_names(config)}"
        )
    if domain_model_name:
        for domain in config.domains:
            if domain.model_name == domain_model_name:
                return domain
        raise ValueError(
            f"unknown domain model name: {domain_model_name}; "
            f"available={available_domain_model_names(config)}"
        )
    if not 0 <= domain_index < len(config.domains):
        raise ValueError(
            f"invalid domain_index={domain_index}; "
            f"available domains={len(config.domains)}"
        )
    return config.domains[domain_index]


def default_domain_index(config: InferenceConfig) -> int:
    for index, domain in enumerate(config.domains):
        if domain.key == config.deployment.active_domain:
            return index
    for index, domain in enumerate(config.domains):
        if domain.active_by_default:
            return index
    return 0


def available_domain_model_names(config: InferenceConfig) -> list[str]:
    return [domain.model_name for domain in config.domains]


def available_domain_keys(config: InferenceConfig) -> list[str]:
    return [domain.key for domain in config.domains]
