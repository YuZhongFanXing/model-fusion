from __future__ import annotations

import os
import hashlib
from dataclasses import fields
from pathlib import Path

from mm_infer.tokenization import inspect_tokenizer, validate_pair
from mm_infer.tokenization.gguf import validate_vocabulary
from .registry import adapter_for


def profiles(config, domain_key):
    n = config.native
    return {'main': n.main, 'base': n.base, 'domain': n.domains[domain_key]}


def validate_assets(config, domain_key):
    n = config.native
    report = {}
    for role, profile in profiles(config, domain_key).items():
        for name in ('model', 'binary', 'rank'):
            path = getattr(profile, name)
            if path is not None and not path.is_file():
                raise ValueError(f'{role}.execution.{name}: missing file {path}')
        if not os.access(profile.binary, os.X_OK):
            raise ValueError(f'{role}.execution.binary is not executable: {profile.binary}')
        try:
            report[role] = inspect_tokenizer(profile.tokenizer)
            report[role].update(validate_vocabulary(profile.model, profile.tokenizer, report[role]))
        except (ValueError, OSError) as exc:
            raise ValueError(f'{role}.execution.tokenizer: {exc}') from exc
    validate_pair(report['base'], report['domain'])
    if n.main.engine == 'dsx' and config.vllm.main.max_model_len > n.main.chunk:
        from mm_infer.tokenization.gguf import tokenizer_metadata
        keys = ('deepseek41.num_hidden_layers', 'deepseek41.sliding_window',
                'deepseek41.candidate_source_layer_id')
        metadata = tokenizer_metadata(n.main.model, extra_keys=keys)
        if not all(k in metadata for k in keys):
            raise ValueError('DSX long prefill requires verified decoder cone metadata')
        layers, window, candidate = (int(metadata[k]) for k in keys)
        cone = (layers - 1 - candidate) * window
        if n.main.chunk < cone:
            raise ValueError(f'main.execution.chunk must be >= DSX decoder cone ({cone}) for multi-chunk prefill')
        report['main']['prefill_decoder_cone'] = cone
    for source, target in n.special_tokens.items():
        if source not in report['main']['special_tokens']:
            raise ValueError(f'common.native.special_tokens: unknown Main symbol {source!r}')
        if isinstance(target, str) and target not in report['domain']['special_tokens']:
            raise ValueError(f'common.native.special_tokens: unknown Domain symbol {target!r}')
    if not n.assigner_index.is_file():
        raise ValueError(f'common.native.assigner_index: missing file {n.assigner_index}')
    if not list(n.fmgate_dir.glob('fmgate*.so')):
        raise ValueError(f'common.native.fmgate_dir: missing fmgate extension in {n.fmgate_dir}')
    return report


def native_environment(config, domain_key):
    if config.native is None:
        return {}
    n = config.native
    env = {'MM_INFER_LLAMA_TRANSPORT': 'native', 'MM_INFER_PHASE3_CROSSTOKEN': '1',
           'CUDA_VISIBLE_DEVICES': n.visible_devices,
           'MM_INFER_NATIVE_CONFIG': str(config.source_path.resolve()),
           'MM_INFER_NATIVE_CONFIG_SHA256': hashlib.sha256(config.source_path.read_bytes()).hexdigest(),
           'MM_INFER_NATIVE_DOMAIN_KEY': domain_key,
           'MM_INFER_CANCEL_DIR': str((Path(config.deployment.runtime_dir) / 'cancelled').resolve()),
           'MM_INFER_LLAMA_NATIVE_VISIBLE_DEVICES': n.visible_devices,
           'MM_INFER_DSX_VISIBLE_GPUS': n.visible_devices,
           'MM_INFER_PHASE3_ASSIGNER_INDEX': str(n.assigner_index),
           'MM_INFER_PHASE3_FMGATE_DIR': str(n.fmgate_dir),
           'MM_INFER_PHASE3_TREE_WIDTH': str(n.tree_width), 'MM_INFER_PHASE3_TREE_DEPTH': str(n.tree_depth),
           'MM_INFER_LLAMA_TOP_K': str(n.top_k),
           'MM_INFER_LLAMA_SPARSE_MAIN': str(int(n.sparse_main)),
           'MM_INFER_LLAMA_MAIN_PREFETCH': str(int(n.main_prefetch)),
           'MM_INFER_LLAMA_VLLM_METADATA_MODEL': str(config.main.model_path)}
    for role, p in profiles(config, domain_key).items():
        upper = role.upper()
        env[f'MM_INFER_LLAMA_NATIVE_{upper}_MODEL'] = str(p.model)
        env[f'MM_INFER_LLAMA_{upper}_GPU'] = str(p.gpu)
        env[f'MM_INFER_LLAMA_{upper}_CONTEXT'] = str(p.context)
        env[f'MM_INFER_LLAMA_{upper}_SEQUENCES'] = str(p.sequences)
        env[f'MM_INFER_LLAMA_{upper}_TOKENIZER'] = str(p.tokenizer.path)
    env['MM_INFER_LLAMA_NATIVE_TOKENIZER'] = str(n.main.tokenizer.path)
    env['MM_INFER_LLAMA_MAIN_ENGINE'] = n.main.engine
    env['MM_INFER_LLAMA_NATIVE_BINARY'] = str(n.base.binary)
    if n.main.engine == 'dsx':
        env.update({'MM_INFER_DSX_WORKER_BINARY': str(n.main.binary), 'MM_INFER_DSX_RANK': str(n.main.rank),
                    'MM_INFER_DSX_MAIN_GPU': str(n.main.gpu), 'MM_INFER_DSX_CONTEXT': str(n.main.context),
                    'MM_INFER_DSX_CHUNK': str(n.main.chunk), 'MM_INFER_DSX_ARENA_GB': str(n.main.arena_gb),
                    'MM_INFER_DSX_MAIN_GB': str(n.main.main_gb), 'MM_INFER_DSX_AUX_GB': str(n.main.aux_gb)})
    return env


def resolve_native():
    path = os.environ.get('MM_INFER_NATIVE_CONFIG')
    if not path:
        return None
    expected = os.environ.get('MM_INFER_NATIVE_CONFIG_SHA256')
    if expected and hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
        raise ValueError('native manifest changed after launch; restart with the new configuration')
    from mm_infer.config import load_config
    config = load_config(path)
    if config.native is None:
        raise ValueError('MM_INFER_NATIVE_CONFIG requires common.native')
    return config


def create_worker(profile, role, tokenizer_report):
    adapter = adapter_for(profile.engine, role)
    worker = adapter.factory(profile, role)
    try:
        health = worker.health()
        if health.get('status') != 'ok' or health.get('vocab_size') != tokenizer_report['model_vocab_size']:
            raise RuntimeError(f'{role}: worker/tokenizer vocabulary size mismatch: {health}')
        for method in adapter.capabilities:
            if not callable(getattr(worker, method, None)):
                raise RuntimeError(f'{role}: {adapter.name} worker lacks {method}')
        worker.execution_identity = {
            'role': role, 'engine': adapter.name, 'adapter_version': adapter.version,
            'model': str(profile.model), 'configured_context': profile.context,
            'configured_gpu': profile.gpu, 'configured_sequences': profile.sequences,
            'tokenizer_semantic_sha256': tokenizer_report.get('semantic_sha256'),
            'model_vocab_sha256': tokenizer_report.get('model_vocab_sha256'),
            'observed_health': health,
        }
    except BaseException:
        worker.close()
        raise
    return worker


def describe(config, domain_key):
    if config.native is None:
        return None
    reports = validate_assets(config, domain_key)
    return {'roles': {role: {**{f.name: str(getattr(p, f.name)) for f in fields(p) if f.name != 'tokenizer'},
                            'adapter_version': adapter_for(p.engine, role).version,
                            'declared_capabilities': adapter_for(p.engine, role).capabilities,
                            'launcher_sha256': hashlib.sha256(p.binary.read_bytes()).hexdigest()}
                      for role, p in profiles(config, domain_key).items()},
            'logical_context': config.native.logical_context,
            'logical_context_unit': 'main_tokens',
            'tokenizers': {r: {k: v for k, v in t.items() if k not in ('special_tokens', 'tokens')}
                           for r, t in reports.items()},
            'environment': native_environment(config, domain_key)}
