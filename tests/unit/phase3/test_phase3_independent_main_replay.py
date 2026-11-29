from types import SimpleNamespace

from mm_infer.cli.phase3_independent_main_replay import _token_piece
from mm_infer.phase3_validation import SpecialSymbol


def test_token_piece_treats_added_non_hf_special_as_atomic_symbol():
    tokenizer = SimpleNamespace(
        all_special_ids=[],
        convert_ids_to_tokens=lambda token_id: "<think>",
    )
    committer = SimpleNamespace(
        tokenizer=tokenizer,
        special_ids={248068},
        id_bytes={},
    )

    assert _token_piece(committer, 248068) == SpecialSymbol("<think>")


def test_token_piece_keeps_regular_vocab_entries_as_bytes():
    tokenizer = SimpleNamespace(
        all_special_ids=[],
        convert_ids_to_tokens=lambda token_id: "regular",
    )
    committer = SimpleNamespace(
        tokenizer=tokenizer,
        special_ids=set(),
        id_bytes={7: b"regular"},
    )

    assert _token_piece(committer, 7) == b"regular"
