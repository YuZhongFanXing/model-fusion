"""Pure compact tree layout with logical root row zero."""
from __future__ import annotations

from dataclasses import dataclass, field


IntVector = list[int] | tuple[int, ...]
IntRows = list[IntVector] | tuple[IntVector, ...]


def _integer(value: object, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _integers(values: IntVector, name: str) -> tuple[int, ...]:
    if not isinstance(values, (tuple, list)):
        raise ValueError(f"{name} must be a list or tuple")
    return tuple(_integer(value, name) for value in values)


def _rows(values: IntRows, name: str) -> tuple[tuple[int, ...], ...]:
    if not isinstance(values, (tuple, list)):
        raise ValueError(f"{name} must be a list or tuple of rows")
    return tuple(_integers(row, name) for row in values)


@dataclass(frozen=True)
class CompactTreeLayout:
    """Branch-major proposal rows, optionally merging equal token prefixes.

    ``token_ids`` excludes the canonical root. Every row index in ``parent_rows``,
    ``column_rows`` and ``terminal_rows`` includes logical root row 0. With a
    canonical trunk of length T, logical row r is physical query row T - 1 + r.
    ``depths`` contains semantic depths relative to that final canonical root.
    """

    width: int
    depth: int
    paths: IntRows
    variable_width: bool = False
    shared_prefixes: bool = False
    token_ids: tuple[int, ...] = field(init=False)
    choices: tuple[tuple[int, ...], ...] = field(init=False)
    parent_rows: tuple[int, ...] = field(init=False)
    depths: tuple[int, ...] = field(init=False)
    column_rows: tuple[tuple[int, ...], ...] = field(init=False)
    terminal_rows: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        _integer(self.width, "tree width", 1)
        _integer(self.depth, "tree depth", 1)
        if not isinstance(self.paths, (tuple, list)):
            raise ValueError("tree token IDs must be a list or tuple of rows")
        if len(self.paths) > self.width:
            raise ValueError("path count exceeds tree width")
        for path in self.paths:
            if not isinstance(path, (tuple, list)):
                raise ValueError("tree token IDs must be a list or tuple")
            if len(path) > self.depth:
                raise ValueError("path length exceeds tree depth")
        paths = _rows(self.paths, "tree token IDs")
        if self.variable_width:
            # Delta/forward-only shape: drop depth-0 beams. A beam sitting exactly
            # on the committed boundary has nothing new to verify -- its
            # continuation is the boundary distribution already returned when that
            # frontier was last forwarded -- so it is not a column and must not
            # force a boundary row-0 (which is what made every round re-forward the
            # spine). An all-depth-0 set is the trunk-only N=0 case.
            paths = tuple(path for path in paths if path)
            if len(paths) > self.width:
                raise ValueError("path count exceeds tree width")
            object.__setattr__(self, "width", len(paths))
        else:
            if len(paths) > self.width:
                raise ValueError("path count exceeds tree width")
            paths += ((),) * (self.width - len(paths))
        tokens, choices, parents, depths = [], [], [], []
        columns: list[list[int]] = [[] for _ in range(self.width)]
        prefixes: dict[tuple[int, ...], int] = {}
        for column, path in enumerate(paths):
            for level, token in enumerate(path):
                prefix = path[:level + 1]
                row = prefixes.get(prefix) if self.shared_prefixes else None
                if row is None:
                    parents.append(columns[column][-1] if columns[column] else 0)
                    tokens.append(token)
                    choices.append((column,) + (0,) * level)
                    depths.append(level + 1)
                    row = len(tokens)
                    if self.shared_prefixes:
                        prefixes[prefix] = row
                columns[column].append(row)
        values = {
            "paths": paths,
            "token_ids": tuple(tokens),
            "choices": tuple(choices),
            "parent_rows": tuple(parents),
            "depths": tuple(depths),
            "column_rows": tuple(tuple(rows) for rows in columns),
            "terminal_rows": tuple(rows[-1] if rows else 0 for rows in columns),
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    @property
    def lengths(self) -> tuple[int, ...]:
        return tuple(map(len, self.paths))

    @property
    def node_count(self) -> int:
        return len(self.token_ids)

    @property
    def position_offsets(self) -> tuple[int, ...]:
        return (0,) + self.depths

    def validate_against(self, *, token_ids: IntVector,
                         choices: IntRows | None = None,
                         parent_rows: IntVector | None = None,
                         depths: IntVector | None = None,
                         column_rows: IntRows | None = None,
                         terminal_rows: IntVector | None = None) -> None:
        """Reject submitted tokens or topology that differs from the real paths.

        Omitted topology is derived locally; supplied topology is never trusted.
        JSON lists and immutable tuples are accepted without coercing values.
        """
        vectors = {"token_ids": token_ids, "parent_rows": parent_rows,
                   "depths": depths, "terminal_rows": terminal_rows}
        for name, values in vectors.items():
            if values is None and name != "token_ids":
                continue
            if _integers(values, name) != getattr(self, name):
                raise ValueError(f"compact tree {name} differs from paths")
        for name, values in (("choices", choices), ("column_rows", column_rows)):
            if values is not None and _rows(values, name) != getattr(self, name):
                raise ValueError(f"compact tree {name} differs from paths")


def build_compact_tree(paths: IntRows, *, width: int,
                       depth: int,
                       variable_width: bool = False,
                       shared_prefixes: bool = False) -> CompactTreeLayout:
    return CompactTreeLayout(width=width, depth=depth, paths=paths,
                             variable_width=variable_width,
                             shared_prefixes=shared_prefixes)
