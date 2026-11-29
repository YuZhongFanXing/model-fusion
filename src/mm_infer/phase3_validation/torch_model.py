"""PyTorch-backed model adapter for offline Phase 3 validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import time

import torch

from mm_infer.phase3_validation.types import SpecialSymbol, TokenPiece


class TorchCausalModelAdapter:
    """Expose one causal LM as sparse next-token distributions."""

    def __init__(
        self,
        model,
        *,
        prefix_ids: Sequence[int],
        token_pieces: Mapping[int, bytes],
        special_tokens: Mapping[int, str] | None = None,
        top_k: int = 256,
        pad_token_id: int = 0,
        max_batch_rows: int | None = None,
        tree_attention: bool = False,
        tree_depth: int | None = None,
        hybrid_cache_factory=None,
    ) -> None:
        if not prefix_ids:
            raise ValueError("prefix_ids must not be empty")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if max_batch_rows is not None and max_batch_rows <= 0:
            raise ValueError("max_batch_rows must be positive")
        if tree_depth is not None and tree_depth <= 0:
            raise ValueError("tree_depth must be positive")
        if tree_attention and (max_batch_rows is None or tree_depth is None):
            raise ValueError(
                "tree_attention requires fixed max_batch_rows and tree_depth"
            )
        if hybrid_cache_factory is not None and not tree_attention:
            raise ValueError("hybrid tree cache requires tree_attention")
        self._model = model
        self._prefix_ids = tuple(int(token_id) for token_id in prefix_ids)
        self._committed_path_prefix: tuple[int, ...] = ()
        self._token_pieces = token_pieces
        self._special_tokens = dict(special_tokens or {})
        self._top_k = top_k
        self._pad_token_id = int(pad_token_id)
        self._max_batch_rows = max_batch_rows
        self._tree_attention = tree_attention
        self._tree_depth = tree_depth
        self._hybrid_cache_factory = hybrid_cache_factory
        self.forward_calls = 0
        self.forward_rows = 0
        self.forward_seconds = 0.0

    @property
    def model_count(self) -> int:
        return 1

    @property
    def token_pieces(self) -> Mapping[int, bytes]:
        return self._token_pieces

    @property
    def special_tokens(self) -> Mapping[int, str]:
        return self._special_tokens

    def next_distributions(
        self,
        paths: Sequence[tuple[int, ...]],
        *,
        candidate_token_ids: Sequence[Sequence[int]] | None = None,
        candidate_top_k: int = 0,
    ) -> Sequence[tuple[Mapping[int, float], ...]]:
        if not paths:
            return []
        batch_size = self._max_batch_rows or len(paths)
        results = []
        if candidate_token_ids is not None and len(candidate_token_ids) != len(paths):
            raise ValueError("candidate token pools must match paths")
        for start in range(0, len(paths), batch_size):
            batch = paths[start : start + batch_size]
            pools = (
                candidate_token_ids[start : start + batch_size]
                if candidate_token_ids is not None
                else None
            )
            results.extend(
                self._next_tree_batch(batch, pools, candidate_top_k)
                if self._tree_attention
                else self._next_batch(batch, pools, candidate_top_k)
            )
        return results

    def advance_prefix(self, token_ids: Sequence[int]) -> None:
        committed = tuple(int(token_id) for token_id in token_ids)
        self._prefix_ids += committed
        self._committed_path_prefix += committed

    def _next_tree_batch(
        self, paths, candidate_token_ids=None, candidate_top_k=0
    ) -> list[tuple[Mapping[int, float], ...]]:
        tree_width = self._max_batch_rows
        tree_depth = self._tree_depth
        if tree_width is None or tree_depth is None:
            raise RuntimeError("fixed tree shape is not configured")
        if len(paths) > tree_width:
            raise ValueError("tree batch exceeds configured width")
        draft_paths = []
        committed_length = len(self._committed_path_prefix)
        for path in paths:
            if tuple(path[:committed_length]) != self._committed_path_prefix:
                raise ValueError("tree path does not start with committed prefix")
            draft_paths.append(tuple(path[committed_length:]))
        if any(len(path) > tree_depth for path in draft_paths):
            raise ValueError("tree path exceeds configured depth")
        if self._hybrid_cache_factory is not None:
            from mm_infer.phase3_validation.qwen35_tree_forward import forward_qwen35_tree

            with torch.inference_mode():
                started = time.perf_counter()
                logits = torch.stack(
                    forward_qwen35_tree(
                        self._model,
                        self._prefix_ids,
                        draft_paths,
                        cache_factory=self._hybrid_cache_factory,
                    )
                )
                probabilities = torch.softmax(logits, dim=-1)
                indices, values = self._select_candidates(
                    probabilities, candidate_token_ids, candidate_top_k
                )
                if logits.device.type == "cuda":
                    torch.cuda.synchronize(logits.device)
                self.forward_seconds += time.perf_counter() - started
                distinct_nodes = {
                    path[:depth]
                    for path in draft_paths
                    for depth in range(1, len(path) + 1)
                }
                self.forward_calls += 1 + len(distinct_nodes)
                self.forward_rows += len(paths)
            return self._sparse_rows(indices, values)

        prefix_length = len(self._prefix_ids)
        flat_tokens = list(self._prefix_ids)
        position_ids = list(range(prefix_length))
        columns = []
        endpoints = []
        for column_index in range(tree_width):
            path = draft_paths[column_index] if column_index < len(paths) else ()
            start = len(flat_tokens)
            flat_tokens.extend(path)
            flat_tokens.extend([self._pad_token_id] * (tree_depth - len(path)))
            position_ids.extend(range(prefix_length, prefix_length + tree_depth))
            columns.append(tuple(range(start, start + tree_depth)))
            if column_index < len(paths):
                endpoints.append(start + len(path) - 1 if path else prefix_length - 1)

        total_length = len(flat_tokens)
        input_ids = torch.tensor(
            [flat_tokens], dtype=torch.long, device=self._model.device
        )
        positions = torch.tensor(
            [position_ids], dtype=torch.long, device=input_ids.device
        )
        mask_dtype = getattr(self._model, "dtype", torch.float32)
        attention_mask = torch.full(
            (1, 1, total_length, total_length),
            torch.finfo(mask_dtype).min,
            dtype=mask_dtype,
            device=input_ids.device,
        )
        prefix = torch.arange(prefix_length, device=input_ids.device)
        for query in range(prefix_length):
            attention_mask[0, 0, query, prefix[: query + 1]] = 0.0
        for column in columns:
            for depth, query in enumerate(column):
                attention_mask[0, 0, query, prefix] = 0.0
                attention_mask[0, 0, query, list(column[: depth + 1])] = 0.0

        with torch.inference_mode():
            started = time.perf_counter()
            output = self._model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=positions,
                use_cache=False,
            )
            row_indices = torch.tensor(
                endpoints, device=input_ids.device
            )
            logits = output.logits[0, row_indices, :].float()
            probabilities = torch.softmax(logits, dim=-1)
            indices, values = self._select_candidates(
                probabilities, candidate_token_ids, candidate_top_k
            )
            if logits.device.type == "cuda":
                torch.cuda.synchronize(logits.device)
            self.forward_seconds += time.perf_counter() - started
            self.forward_calls += 1
            self.forward_rows += len(paths)

        return self._sparse_rows(indices, values)

    def _next_batch(
        self, paths, candidate_token_ids=None, candidate_top_k=0
    ) -> list[tuple[Mapping[int, float], ...]]:
        sequences = [self._prefix_ids + tuple(path) for path in paths]
        max_length = max(map(len, sequences))
        input_ids = torch.full(
            (len(sequences), max_length),
            self._pad_token_id,
            dtype=torch.long,
            device=self._model.device,
        )
        attention_mask = torch.zeros_like(input_ids)
        position_ids = torch.zeros_like(input_ids)
        for row, sequence in enumerate(sequences):
            length = len(sequence)
            input_ids[row, -length:] = torch.tensor(sequence, device=input_ids.device)
            attention_mask[row, -length:] = 1
            position_ids[row, -length:] = torch.arange(
                length, device=input_ids.device
            )

        with torch.inference_mode():
            started = time.perf_counter()
            output = self._model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
                logits_to_keep=1,
            )
            logits = output.logits[:, -1, :].float()
            probabilities = torch.softmax(logits, dim=-1)
            indices, values = self._select_candidates(
                probabilities, candidate_token_ids, candidate_top_k
            )
            if logits.device.type == "cuda":
                torch.cuda.synchronize(logits.device)
            self.forward_seconds += time.perf_counter() - started
            self.forward_calls += 1
            self.forward_rows += len(paths)

        return self._sparse_rows(indices, values)

    def _select_candidates(self, probabilities, pools, rescue_top_k):
        count = min(self._top_k, probabilities.shape[-1])
        global_values, global_indices = probabilities.topk(count, dim=-1)
        if not pools or rescue_top_k <= 0:
            return global_indices, global_values
        row_indices = []
        row_values = []
        for row, pool in enumerate(pools):
            selected = set(global_indices[row].tolist())
            if pool:
                pool_tensor = torch.tensor(pool, dtype=torch.long, device=probabilities.device)
                pool_values = probabilities[row].index_select(0, pool_tensor)
                take = min(rescue_top_k, len(pool))
                rescue = pool_tensor[pool_values.topk(take).indices]
                selected.update(rescue.tolist())
            ids = torch.tensor(sorted(selected), dtype=torch.long, device=probabilities.device)
            row_indices.append(ids)
            row_values.append(probabilities[row].index_select(0, ids))
        return row_indices, row_values

    @staticmethod
    def _sparse_rows(indices, values):
        results: list[tuple[Mapping[int, float], ...]] = []
        for token_ids, token_probabilities in zip(indices, values, strict=True):
            distribution = {
                int(token_id): float(probability)
                for token_id, probability in zip(
                    token_ids.cpu().tolist(),
                    token_probabilities.cpu().tolist(),
                    strict=True,
                )
            }
            results.append((distribution,))
        return results

    def token_piece(self, token_id: int) -> TokenPiece:
        if token_id in self._special_tokens:
            return SpecialSymbol(self._special_tokens[token_id])
        try:
            return self._token_pieces[token_id]
        except KeyError:
            return SpecialSymbol(f"UNMAPPED_TOKEN_{token_id}")
