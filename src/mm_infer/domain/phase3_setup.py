"""Phase 3 service components: attachment committers/assigner + session factory.

Component wiring ported verbatim from the deleted domain/phase3_service_factory.py
(git show phase3-visualizer:... L88-124, L202-277, L311-351); engine opening
moved from the destroyed MP transport to Phase3TreeRounds over resident
fence workers.  Beam/prefix semantics follow the live stream: domain_prefix
starts EMPTY (prompt lives only in the engine); converter paths are relative
to the prompt boundary; rounds track the engine frontier.
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from transformers import AutoTokenizer

from mm_infer.domain.phase3_hub import (
    DualTreeVerifyAdapter,
    Phase3HubSession,
)
from mm_infer.domain.phase3_tree_rounds import Phase3TreeRounds
from mm_infer.phase3_validation import (
    ConversionConfig,
    Phase3Converter,
    Phase3StreamState,
)
from mm_infer.phase3_validation.attachment_adapters import (
    AttachmentCommitter,
    AttachmentCorpusAssigner,
)
from mm_infer.phase3_validation.types import SpecialSymbol

_CONVERTER_WIDTH = int(os.environ.get("MM_INFER_PHASE3_CONVERTER_WIDTH", "8"))
_BEAM_LIMIT = int(os.environ.get("MM_INFER_PHASE3_BEAM_LIMIT", "8"))
if _CONVERTER_WIDTH <= 0 or _BEAM_LIMIT <= 0 or _BEAM_LIMIT % _CONVERTER_WIDTH:
    raise ValueError("MM_INFER_PHASE3_BEAM_LIMIT must be a positive multiple of converter width")
_TOP_K = int(os.environ.get("MM_INFER_PHASE3_TOP_K", "64"))


class Phase3ServiceSetup:
    def __init__(
        self,
        *,
        main_tokenizer_path: str,
        domain_model_path: str,
        base_model_path: str,
        committer_script: str | Path,
        assigner_script: str | Path,
        assigner_index: str | Path,
        width: int,
        depth: int,
        tokenizer_profiles=None,
        special_token_mapping=None,
        auxiliary_context=None,
    ) -> None:
        self.special_token_mapping = special_token_mapping
        self.auxiliary_context = auxiliary_context
        self.width = width
        self.depth = depth
        if tokenizer_profiles is not None:
            from mm_infer.tokenization import build_committer
            self.main_committer = build_committer(tokenizer_profiles['main'].tokenizer, committer_script)
            self.domain_committer = build_committer(tokenizer_profiles['domain'].tokenizer, committer_script)
        else:
            self.main_committer = AttachmentCommitter(
                committer_script, main_tokenizer_path, fast=True
            )
            self.domain_committer = AttachmentCommitter(
                committer_script, domain_model_path, fast=True
            )
        self.assigner = AttachmentCorpusAssigner(
            assigner_script, assigner_index, self.main_committer
        )
        self.domain_tokenizer = AutoTokenizer.from_pretrained(
            domain_model_path, local_files_only=True, trust_remote_code=True
        )
        base_tokenizer = AutoTokenizer.from_pretrained(
            base_model_path, local_files_only=True, trust_remote_code=True
        )
        if self.domain_tokenizer.get_vocab() != base_tokenizer.get_vocab():
            raise RuntimeError("Domain and Base token vocabularies differ")
        pad = self.domain_tokenizer.pad_token_id
        if pad is None:
            raise RuntimeError("domain tokenizer has no pad_token_id")
        self.pad_token_id = int(pad)

        self.main_pieces = dict(self.main_committer.id_bytes)
        # committer.py excludes added tokens from the byte model; the wrapper
        # contract treats all non-byte tokens as atomic symbols (verbatim note
        # from the deleted factory L112-118).
        for token_id in self.main_committer.special_ids:
            self.main_pieces[int(token_id)] = SpecialSymbol(
                self.main_committer.tokenizer.convert_ids_to_tokens(token_id)
            )
        self.domain_pieces = dict(self.domain_committer.id_bytes)
        self.domain_specials = {}
        for token_id in self.domain_committer.special_ids:
            symbol = SpecialSymbol(
                self.domain_tokenizer.convert_ids_to_tokens(token_id)
            )
            self.domain_pieces[int(token_id)] = symbol
            self.domain_specials[symbol] = int(token_id)

    def domain_prompt_context(self, domain_prompt_ids: list[int]) -> bytes:
        """Return bytes after the last special token in a Domain prompt."""
        context = bytearray()
        for token_id in domain_prompt_ids:
            try:
                piece = self.domain_pieces[int(token_id)]
            except KeyError as exc:
                raise RuntimeError(
                    f"cannot convert Domain prompt token {int(token_id)}"
                ) from exc
            if isinstance(piece, bytes):
                context.extend(piece)
            else:
                context.clear()
        return bytes(context)

    def canonical_domain_prompt(self, prompt):
        """Convert Main token pieces to a canonical Domain prompt."""
        domain_ids = []
        byte_segment = bytearray()
        context = bytearray()

        def flush_bytes():
            if not byte_segment:
                return
            from mm_infer.tokenization.projection import encode_projected_bytes
            domain_ids.extend(encode_projected_bytes(bytes(byte_segment),
                encode_text=lambda text: self.domain_tokenizer.encode(text, add_special_tokens=False),
                committer=getattr(self, 'domain_committer', None)))
            byte_segment.clear()

        for piece in prompt:
            if isinstance(piece, bytes):
                byte_segment.extend(piece)
                context.extend(piece)
                continue
            flush_bytes()
            mapping = getattr(self, 'special_token_mapping', None)
            if mapping is not None and piece.name in mapping:
                target = mapping[piece.name]
                if isinstance(target, Mapping):
                    projected = self.domain_tokenizer.encode(target['text'], add_special_tokens=False)
                    domain_ids.extend(int(t) for t in projected)
                    for t in projected:
                        projected_piece = self.domain_pieces[int(t)]
                        if isinstance(projected_piece, bytes):
                            context.extend(projected_piece)
                        else:
                            context.clear()
                    continue
                token_id = self.domain_specials.get(SpecialSymbol(target)) if target is not None else None
            else:
                token_id = self.domain_specials.get(piece)
                if mapping is not None and token_id is None:
                    raise ValueError(f'unmapped Main special token: {piece!r}')
            if token_id is not None:
                domain_ids.append(int(token_id))
            context.clear()
        flush_bytes()
        return tuple(domain_ids), bytes(context)

    def make_session(self, request_id: str, main_prompt_ids: list[int],
                     rounds: Phase3TreeRounds) -> Phase3HubSession:
        """Convert the Main PromptView IDs into the Domain engine prefix.

        The v3 wire contract currently carries the Main-side PromptView token
        sequence and its Main tokenizer identity.  Conversion to canonical
        Domain IDs belongs here, before resident workers are opened.
        """
        try:
            main_prompt = tuple(
                self.main_pieces[int(token_id)] for token_id in main_prompt_ids
            )
        except KeyError as exc:
            raise RuntimeError(
                f"cannot convert Main prompt token {int(exc.args[0])}"
            ) from exc
        canonical_ids, context = self.canonical_domain_prompt(main_prompt)
        if not canonical_ids:
            raise RuntimeError("canonical domain prompt is empty")
        capacity = getattr(self, 'auxiliary_context', None)
        if capacity is not None and len(canonical_ids) + self.depth + 1 > capacity:
            raise ValueError('projected auxiliary prefix exceeds physical context with tree reserve')
        rounds.open(request_id, list(canonical_ids))
        adapter = DualTreeVerifyAdapter(
            rounds=rounds,
            token_pieces=self.domain_pieces,
            request_id=request_id,
        )
        stream = Phase3StreamState(
            adapter,
            self.domain_committer,
            special_to_domain=self.domain_specials,
            initial_history=context,
            fixed_token_boundary=True,
            special_mapping={SpecialSymbol(k): (
                tuple(self.domain_pieces[int(t)] for t in self.domain_tokenizer.encode(v['text'], add_special_tokens=False))
                if isinstance(v, Mapping) else SpecialSymbol(v) if v is not None else None)
                             for k, v in self.special_token_mapping.items()}
            if getattr(self, 'special_token_mapping', None) is not None else None,
        )
        adapter.bind_stream(stream)
        converter = Phase3Converter(
            adapter,
            self.main_committer,
            self.assigner,
            ConversionConfig(
                theta=0.05,
                tau=0.05,
                tree_width=_CONVERTER_WIDTH,
                beam_limit=_BEAM_LIMIT,
                max_depth=self.depth,
                top_k=_TOP_K,
            ),
            stream.resolve_status,
        )
        return Phase3HubSession(
            converter=converter,
            stream=stream,
            rounds=rounds,
            adapter=adapter,
            context=context,
        )
