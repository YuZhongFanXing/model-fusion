from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from mm_infer.config.schema import GuardrailsConfig
from mm_infer.utils.immutability import freeze_dataclass_containers


@dataclass(frozen=True)
class TokenizerCompatibilityResult:
    compatible: bool
    reasons: list[str]

    def __post_init__(self) -> None:
        freeze_dataclass_containers(self)


def check_tokenizer_compatibility(
    *,
    base_model_path: str | Path,
    domain_model_path: str | Path,
    guardrails: GuardrailsConfig,
) -> TokenizerCompatibilityResult:
    base_path = Path(base_model_path)
    domain_path = Path(domain_model_path)
    reasons: list[str] = []

    required_files = [
        ("tokenizer.json", guardrails.require_same_tokenizer_json),
        ("vocab.json", guardrails.require_same_vocab_json),
        ("merges.txt", guardrails.require_same_merges_txt),
    ]
    for file_name, enabled in required_files:
        if not enabled:
            continue
        base_file = base_path / file_name
        domain_file = domain_path / file_name
        if not base_file.exists() or not domain_file.exists():
            reasons.append(f"missing {file_name}")
            continue
        if _sha256_file(base_file) != _sha256_file(domain_file):
            reasons.append(f"{file_name} mismatch")

    if guardrails.require_same_chat_template:
        base_template = _tokenizer_config_value(base_path, "chat_template")
        domain_template = _tokenizer_config_value(domain_path, "chat_template")
        if base_template != domain_template:
            reasons.append("chat_template mismatch")

    if guardrails.require_same_vocab_size:
        base_vocab_size = infer_vocab_size(base_path)
        domain_vocab_size = infer_vocab_size(domain_path)
        if base_vocab_size is None or domain_vocab_size is None:
            reasons.append("vocab_size unavailable")
        elif base_vocab_size != domain_vocab_size:
            reasons.append(
                f"vocab_size mismatch: base={base_vocab_size} domain={domain_vocab_size}"
            )

    return TokenizerCompatibilityResult(compatible=not reasons, reasons=reasons)


def check_sparse_diff_tokenizer_compatibility(
    *,
    main_model_path: str | Path,
    base_model_path: str | Path,
    domain_model_path: str | Path,
    guardrails: GuardrailsConfig,
) -> TokenizerCompatibilityResult:
    """Validate that sparse-diff token IDs have one meaning in all three models."""
    strict_guardrails = replace(
        guardrails,
        require_same_tokenizer_json=True,
        require_same_vocab_size=True,
    )
    comparisons = (
        ("main/base", main_model_path, base_model_path),
        ("main/domain", main_model_path, domain_model_path),
        ("base/domain", base_model_path, domain_model_path),
    )
    reasons: list[str] = []
    for label, left_path, right_path in comparisons:
        result = check_tokenizer_compatibility(
            base_model_path=left_path,
            domain_model_path=right_path,
            guardrails=strict_guardrails,
        )
        reasons.extend(f"{label} {reason}" for reason in result.reasons)
    return TokenizerCompatibilityResult(compatible=not reasons, reasons=reasons)


def load_special_token_ids(model_path: str | Path) -> set[int]:
    path = Path(model_path)
    try:
        from transformers import AutoTokenizer  # type: ignore

        kwargs = {"trust_remote_code": True}
        local_hint = path.exists() or path.parent.exists() or (
            len(path.parts) > 1 and path.parts[0] in {".", "..", "models", "var", "tmp"}
        )
        if local_hint:
            # A local model path must never trigger a Hub request while a
            # guardrail is being checked; malformed/incomplete local files
            # should fail over to the local JSON parser immediately.
            kwargs["local_files_only"] = True
        tokenizer = AutoTokenizer.from_pretrained(str(path), **kwargs)
        return {
            int(token_id)
            for token_id in getattr(tokenizer, "all_special_ids", []) or []
            if token_id is not None
        }
    except Exception:
        return _special_token_ids_from_tokenizer_json(path)


def infer_vocab_size(model_path: str | Path) -> int | None:
    path = Path(model_path)
    config_size = _config_vocab_size(path)
    if config_size is not None:
        return config_size
    try:
        from transformers import AutoTokenizer  # type: ignore

        kwargs = {"trust_remote_code": True}
        local_hint = path.exists() or path.parent.exists() or (
            len(path.parts) > 1 and path.parts[0] in {".", "..", "models", "var", "tmp"}
        )
        if local_hint:
            kwargs["local_files_only"] = True
        tokenizer = AutoTokenizer.from_pretrained(str(path), **kwargs)
        tokenizer_len = len(tokenizer)
        if tokenizer_len > 0:
            return int(tokenizer_len)
    except Exception:
        pass
    return _vocab_size_from_tokenizer_json(path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _tokenizer_config_value(model_path: Path, key: str) -> Any:
    return _read_json(model_path / "tokenizer_config.json").get(key)


def _config_vocab_size(model_path: Path) -> int | None:
    value = _read_json(model_path / "config.json").get("vocab_size")
    return _positive_int_or_none(value)


def _vocab_size_from_tokenizer_json(model_path: Path) -> int | None:
    tokenizer_json = _read_json(model_path / "tokenizer.json")
    max_id = -1

    vocab = (tokenizer_json.get("model") or {}).get("vocab")
    if isinstance(vocab, dict):
        for value in vocab.values():
            token_id = _positive_int_or_none(value, allow_zero=True)
            if token_id is not None:
                max_id = max(max_id, token_id)

    added_tokens = tokenizer_json.get("added_tokens")
    if isinstance(added_tokens, list):
        for token in added_tokens:
            if not isinstance(token, dict):
                continue
            token_id = _positive_int_or_none(token.get("id"), allow_zero=True)
            if token_id is not None:
                max_id = max(max_id, token_id)

    if max_id >= 0:
        return max_id + 1
    return None


def _special_token_ids_from_tokenizer_json(model_path: Path) -> set[int]:
    tokenizer_json = _read_json(model_path / "tokenizer.json")
    token_ids: set[int] = set()
    added_tokens = tokenizer_json.get("added_tokens")
    if not isinstance(added_tokens, list):
        return token_ids
    for token in added_tokens:
        if not isinstance(token, dict) or not bool(token.get("special")):
            continue
        token_id = _positive_int_or_none(token.get("id"), allow_zero=True)
        if token_id is not None:
            token_ids.add(token_id)
    return token_ids


def _positive_int_or_none(value: Any, *, allow_zero: bool = False) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value > 0 or (allow_zero and value == 0):
        return value
    return None
