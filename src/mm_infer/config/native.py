"""Strict parsing for native execution profiles."""
from pathlib import Path
from mm_infer.execution.registry import adapter_for
from .native_schema import ExecutionConfig, NativeConfig, TokenizerConfig, PROJECT_ROOT
from .values import (_mapping, _only_keys, _required_str, _required_int,
                     _optional_int, _optional_str, _optional_bool, _required_float)


def _path(raw, key, where):
    p = Path(_required_str(raw, key, where)).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


def _positive(raw, key, where, default=None):
    value = (_required_int(raw, key, where) if default is None
             else _optional_int(raw, key, default, where))
    if value <= 0:
        raise ValueError(f"{where}.{key} must be positive")
    return value


def parse_execution(value, where, role):
    raw = _mapping(value, where)
    _only_keys(raw, {"engine", "model", "binary", "gpu", "context", "tokenizer",
                     "sequences", "chunk", "rank", "arena_gb", "main_gb", "aux_gb"}, where)
    engine = _required_str(raw, "engine", where)
    try:
        adapter_for(engine, role)
    except ValueError as exc:
        raise ValueError(f'{where}.engine: {exc}') from exc
    exclusive = {"sequences"} if engine == "dsx" else {"chunk", "rank", "arena_gb", "main_gb", "aux_gb"}
    if exclusive & raw.keys():
        raise ValueError(f"{where}: fields incompatible with {engine}: {sorted(exclusive & raw.keys())}")
    tok = _mapping(raw.get("tokenizer"), f"{where}.tokenizer")
    _only_keys(tok, {"path", "adapter", "sha256", "added_tokens", "gguf_aliases", "gguf_padding"}, f"{where}.tokenizer")
    adapter = _optional_str(tok, "adapter", "byte_level_bpe", where)
    if adapter not in {"auto", "byte_level_bpe"}:
        raise ValueError(f"{where}.tokenizer.adapter: unsupported {adapter!r}")
    added_policy = _optional_str(tok, 'added_tokens', 'reject', where)
    if added_policy not in {'reject', 'atomic'}:
        raise ValueError(f'{where}.tokenizer.added_tokens must be reject or atomic')
    fingerprint = _optional_str(tok, "sha256", "", where)
    if fingerprint and (len(fingerprint) != 64 or any(c not in '0123456789abcdef' for c in fingerprint)):
        raise ValueError(f"{where}.tokenizer.sha256 must be a lowercase SHA256 digest")
    aliases = _mapping(tok.get('gguf_aliases', {}), f'{where}.tokenizer.gguf_aliases')
    if any(type(k) is not int or k < 0 or not isinstance(v, str) or not v for k, v in aliases.items()):
        raise ValueError(f'{where}.tokenizer.gguf_aliases must map nonnegative integer IDs to GGUF symbols')
    padding = _optional_int(tok, 'gguf_padding', 0, f'{where}.tokenizer')
    if padding < 0 or (role == 'main' and padding):
        raise ValueError(f'{where}.tokenizer.gguf_padding must be nonnegative and is only supported for auxiliaries')
    gpu = _required_int(raw, "gpu", where)
    if gpu < 0:
        raise ValueError(f"{where}.gpu must be nonnegative")
    sizes = {k: _required_float(raw, k, where) if k in raw else d
             for k, d in (("arena_gb", 20.), ("main_gb", -2.), ("aux_gb", 0.))}
    if sizes['arena_gb'] < 0 or sizes['aux_gb'] < 0:
        raise ValueError(f"{where}: arena_gb and aux_gb must be nonnegative")
    sequences = _positive(raw, "sequences", where, 1 if engine == 'dsx' else (20 if role != 'main' else 4))
    if sequences > 512:
        raise ValueError(f"{where}.sequences must be <= 512")
    if role != 'main' and sequences < 2:
        raise ValueError(f'{where}.sequences needs a canonical and a branch slot')
    context = _positive(raw, "context", where)
    chunk = _positive(raw, "chunk", where, min(512, context))
    if chunk > context:
        raise ValueError(f"{where}.chunk exceeds context")
    return ExecutionConfig(engine, _path(raw, "model", where), _path(raw, "binary", where),
                           gpu, context, TokenizerConfig(_path(tok, "path", where), adapter, fingerprint, added_policy, aliases, padding),
                           sequences, chunk, _path(raw, "rank", where) if engine == 'dsx' else None, **sizes)


def parse_native(common, main, domain, public_context):
    raw = common.get("native")
    entries = domain['domains']
    present = [main.get('execution'), domain['base'].get('execution'),
               *(d.get('execution') for d in entries)]
    if raw is None:
        if any(v is not None for v in present):
            raise ValueError('execution profiles require common.native')
        return None
    raw = _mapping(raw, 'common.native')
    _only_keys(raw, {'visible_devices', 'assigner_index', 'fmgate_dir', 'logical_context',
                    'tree_width', 'tree_depth', 'top_k', 'sparse_main', 'main_prefetch',
                    'special_tokens'}, 'common.native')
    if any(d['mode'] != 'local' for d in entries):
        raise ValueError('common.native requires local domains')
    devices = _required_str(raw, 'visible_devices', 'common.native')
    mask = devices.split(',')
    if any(not d.isdigit() for d in mask) or len(set(mask)) != len(mask):
        raise ValueError('common.native.visible_devices must contain distinct numeric GPU IDs')
    main_exec = parse_execution(main.get('execution'), 'main.execution', 'main')
    base_exec = parse_execution(domain['base'].get('execution'), 'domain.base.execution', 'base')
    domains = {d['key']: parse_execution(d.get('execution'), f"domain.domains[{i}].execution", 'domain')
               for i, d in enumerate(entries)}
    logical = _positive(raw, 'logical_context', 'common.native')
    for role, e in [('main', main_exec), ('base', base_exec), *((f'domain[{k}]', v) for k, v in domains.items())]:
        if e.gpu >= len(mask):
            raise ValueError(f'{role}.execution.gpu is outside common.native.visible_devices')
        if (public_context if role == 'main' else logical) >= e.context:
            raise ValueError(f'{role}.execution.context must exceed its logical budget (next-token guard)')
    sparse = _optional_bool(raw, 'sparse_main', True, 'common.native')
    if sparse and main_exec.engine != 'dsx':
        raise ValueError('common.native.sparse_main currently requires dsx Main')
    prefetch = _optional_bool(raw, 'main_prefetch', True, 'common.native')
    if prefetch and 'prepare_prefix' not in adapter_for(main_exec.engine, 'main').capabilities:
        raise ValueError('common.native.main_prefetch requires a prepare_prefix engine capability')
    symbols = _mapping(raw.get('special_tokens', {}), 'common.native.special_tokens')
    def valid_target(value):
        return (value is None or isinstance(value, str) and bool(value)
                or isinstance(value, dict) and set(value) == {'text'}
                and isinstance(value['text'], str) and 0 < len(value['text']) <= 4096)
    if any(not isinstance(k, str) or not k or not valid_target(v) for k, v in symbols.items()):
        raise ValueError('common.native.special_tokens targets must be symbols, null, or {text: string}')
    return NativeConfig(devices, _path(raw, 'assigner_index', 'common.native'),
                        _path(raw, 'fmgate_dir', 'common.native'), main_exec, base_exec, domains,
                        logical, _positive(raw, 'tree_width', 'common.native', 4),
                        _positive(raw, 'tree_depth', 'common.native', 2),
                        _positive(raw, 'top_k', 'common.native', 38), sparse,
                        prefetch, symbols)
