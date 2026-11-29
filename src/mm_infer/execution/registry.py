"""Internal engine adapters. Add explicit factories and role contracts here."""
from dataclasses import dataclass
from typing import Callable


def _dsx(profile, role):
    from mm_infer.llama_cpp.dsx_worker import DsxMainWorker
    return DsxMainWorker(str(profile.model), gpu=str(profile.gpu), context=profile.context,
                         chunk=profile.chunk, role=role, binary=str(profile.binary),
                         rank=str(profile.rank), arena_gb=profile.arena_gb,
                         main_gb=profile.main_gb, aux_gb=profile.aux_gb)


def _llama(profile, role):
    from mm_infer.llama_cpp.native_worker import NativeLlamaWorker
    return NativeLlamaWorker(str(profile.model), gpu=str(profile.gpu), context=profile.context,
                             sequences=profile.sequences, role=role, binary=str(profile.binary))


@dataclass(frozen=True)
class EngineAdapter:
    name: str
    version: int
    roles: tuple[str, ...]
    capabilities: tuple[str, ...]
    factory: Callable


ENGINE_ADAPTERS = {
    'dsx': EngineAdapter('dsx', 1, ('main',),
                         ('logits_batch', 'candidate_scores', 'prepare_prefix', 'candidates', 'stats', 'abort', 'close'), _dsx),
    'llama_cpp': EngineAdapter('llama_cpp', 1, ('main', 'base', 'domain'),
                               ('logits_batch', 'score_tree', 'commit', 'candidates', 'stats', 'abort', 'close'), _llama),
}


def adapter_for(name, role):
    adapter = ENGINE_ADAPTERS.get(name)
    if adapter is None or role not in adapter.roles:
        raise ValueError(f'unsupported engine {name!r} for role {role}')
    return adapter
