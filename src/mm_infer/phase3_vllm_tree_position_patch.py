"""Keep tree KV slots physical while reusing logical RoPE depth positions.

Pure helper only.  It is called from the maintained vLLM source
(vllm/v1/worker/mm_infer_phase3_hook.py); nothing here replaces anything
at runtime - the runtime-replacement era of this program is over.
"""

from __future__ import annotations


def logical_position_offsets(tree_choices: list[tuple[int, ...]]) -> list[int]:
    # Row 0 is the real (committed) token; each choice row occupies depth
    # len(choice) positions counting from the root.
    return [0] + [len(choice) for choice in tree_choices]
