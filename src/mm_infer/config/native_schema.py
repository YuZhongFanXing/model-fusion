"""Typed native execution profiles, independent of vLLM scheduler budgets."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from mm_infer.utils.immutability import freeze_dataclass_containers

PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class TokenizerConfig:
    path: Path
    adapter: str = "byte_level_bpe"
    sha256: str = ""
    added_tokens: str = "reject"
    gguf_aliases: Mapping[int, str] = field(default_factory=dict)
    gguf_padding: int = 0

    def __post_init__(self):
        freeze_dataclass_containers(self)


@dataclass(frozen=True)
class ExecutionConfig:
    engine: str
    model: Path
    binary: Path
    gpu: int
    context: int
    tokenizer: TokenizerConfig
    sequences: int = 1
    chunk: int = 512
    rank: Path | None = None
    arena_gb: float = 20.0
    main_gb: float = -2.0
    aux_gb: float = 0.0


@dataclass(frozen=True)
class NativeConfig:
    visible_devices: str
    assigner_index: Path
    fmgate_dir: Path
    main: ExecutionConfig
    base: ExecutionConfig
    domains: Mapping[str, ExecutionConfig]
    logical_context: int
    tree_width: int = 4
    tree_depth: int = 2
    top_k: int = 38
    sparse_main: bool = True
    main_prefetch: bool = True
    special_tokens: Mapping[str, str | None | Mapping[str, str]] = field(default_factory=dict)

    def __post_init__(self):
        freeze_dataclass_containers(self)

