"""Logical tree paths and separately proven physical KV row provenance."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PhysicalRow:
    position: int
    slot: int
    block: int
    tokens: tuple[int, ...]
    column: int


class EvolvingTreeKV:
    def __init__(self):
        self.identity: tuple[int, int] | None = None
        self._paths: set[tuple[int, ...]] = set()
        self.request_id: str | None = None
        self.blocks: tuple[int, ...] = ()
        self.block_size = 0
        self.canonical_extent = 0
        self.root_slot: int | None = None
        self.canonical_tokens: tuple[int, ...] = ()
        self.rows: tuple[PhysicalRow, ...] = ()
        self.valid = False

    @property
    def nodes(self) -> frozenset[tuple[int, ...]]:
        return frozenset(self._paths)

    def update_metadata(self, *, identity, paths, width, tree_slots,
                        include_root=False, request_id=None, blocks=(), block_size=0,
                        root_position=None, column_rows=None, canonical_tokens=(),
                        node_count=None):
        paths = tuple(tuple(path) for path in paths)
        if any(isinstance(token, bool) or not isinstance(token, int) or token < 0
               for path in paths for token in path):
            raise ValueError("invalid retained tree token IDs")
        if isinstance(width, bool) or not isinstance(width, int) or width < 1 or len(paths) > width:
            raise ValueError("invalid tree width")
        current = {(column,) + path[:level]
                   for column, path in enumerate(paths)
                   for level in range(1, len(path) + 1)}
        if include_root:
            current.add(())
        if node_count is None:
            node_count = sum(map(len, paths))
        if (isinstance(node_count, bool) or not isinstance(node_count, int)
                or node_count < 0
                or len(tree_slots) != node_count + int(include_root)):
            raise ValueError("retained tree slot count differs from real nodes")
        if self.identity is not None:
            if identity[1] != self.identity[1] or identity[0] < self.identity[0]:
                raise RuntimeError("retained KV canonical prefix or generation changed")
        physical = request_id is not None
        if physical:
            if (root_position != identity[1] - 1
                    or block_size < 1 or len(blocks) * block_size <= root_position
                    or column_rows is None or len(column_rows) != width):
                raise ValueError("retained tree physical provenance is incomplete")
            block_ids = tuple(int(block) for block in blocks)
            slots = tuple(int(slot) for slot in tree_slots)
            if any(slot < 0 for slot in slots) or len(set(slots)) != len(slots):
                raise ValueError("retained tree physical slots overlap")
            boundary_slot = (block_ids[root_position // block_size] * block_size
                             + root_position % block_size)
            if include_root:
                if slots[0] != boundary_slot:
                    raise RuntimeError("retained tree root slot differs from block ownership")
            else:
                # Zero-trunk capture: slots covers only node rows 1..N. The
                # retained boundary must already own its provenance (from the
                # earlier trunk>=1 capture of this round), and these slots
                # must never include the boundary slot, or retention is dead.
                if self.root_slot != boundary_slot:
                    raise RuntimeError("zero-trunk capture lacks the retained root slot")
                if boundary_slot in set(slots):
                    raise RuntimeError("zero-trunk capture overwrites the retained boundary")
            row_offset = 0 if include_root else 1
            rows_by_index = {}
            for column, path in enumerate(paths):
                if len(column_rows[column]) != len(path):
                    raise ValueError("retained tree column row count differs")
                for depth, row in enumerate(column_rows[column]):
                    if (isinstance(row, bool) or not isinstance(row, int)
                            or row < 1 or row > node_count):
                        raise ValueError("retained tree physical row lacks allocated block")
                    tokens = path[:depth + 1]
                    if row in rows_by_index:
                        if rows_by_index[row].tokens != tokens:
                            raise ValueError("retained tree shared row has different tokens")
                        continue
                    position = identity[1] + depth
                    physical_position = identity[1] + row - 1
                    if (row - row_offset >= len(slots)
                            or physical_position // block_size >= len(block_ids)):
                        raise ValueError("retained tree physical row lacks allocated block")
                    slot = slots[row - row_offset]
                    block = block_ids[physical_position // block_size]
                    if slot != block * block_size + physical_position % block_size:
                        raise RuntimeError("retained tree slot differs from block ownership")
                    rows_by_index[row] = PhysicalRow(position, slot, block, tokens, column)
            if set(rows_by_index) != set(range(1, node_count + 1)):
                raise ValueError("retained tree physical rows are incomplete")
            rows = tuple(rows_by_index[row] for row in range(1, node_count + 1))
            canonical_tokens = tuple(canonical_tokens)
            if len(canonical_tokens) != identity[1]:
                raise ValueError("canonical token provenance differs from prefix")
            extent = identity[1]
            if (self.valid and self.request_id == request_id and self.identity is not None
                    and canonical_tokens[:len(self.canonical_tokens)] == self.canonical_tokens):
                # Query rows from this forward may overwrite previously valid rows.
                overwritten = set(slots)
                if all(self.slot_at(pos) not in overwritten for pos in range(identity[1], self.canonical_extent)):
                    extent = max(extent, self.canonical_extent)
            self.rows = tuple(rows)
            if include_root:
                self.root_slot = slots[0]
            self.blocks = block_ids
            self.block_size = block_size
            self.request_id = request_id
            self.canonical_tokens = canonical_tokens
            self.canonical_extent = extent
            self.valid = True
        else:
            self.invalidate()
        self._paths = current
        self.identity = identity

    def slot_at(self, position):
        if not self.valid or position < 0 or position // self.block_size >= len(self.blocks):
            return None
        return self.blocks[position // self.block_size] * self.block_size + position % self.block_size

    def invalidate(self):
        self.valid = False
        self.rows = ()
        self.root_slot = None
        self.canonical_extent = 0
        self.canonical_tokens = ()
        self.blocks = ()
        self.block_size = 0
        self.request_id = None

    def rebase(self, *, identity, tokens):
        tokens = tuple(tokens)
        if not tokens or (self.identity is None or identity[1] != self.identity[1]
                          or identity[0] < self.identity[0]):
            raise RuntimeError("retained KV canonical identity mismatch")
        self._paths = {(path[0],) + path[len(tokens) + 1:]
                       for path in self._paths if path
                       and path[1:len(tokens) + 1] == tokens
                       and len(path) > len(tokens) + 1}
        self.rows = tuple(PhysicalRow(row.position, row.slot, row.block,
                                      row.tokens[len(tokens):], row.column)
                          for row in self.rows
                          if len(row.tokens) > len(tokens)
                          and row.tokens[:len(tokens)] == tokens)
        if self.valid:
            self.canonical_tokens += tokens
            new_prefix = identity[1] + len(tokens)
            self.root_slot = (self.slot_at(new_prefix - 1)
                              if new_prefix <= self.canonical_extent else None)
        self.identity = (identity[0], identity[1] + len(tokens))

    def clear(self):
        self._paths.clear()
        self.identity = None
        self.invalidate()
