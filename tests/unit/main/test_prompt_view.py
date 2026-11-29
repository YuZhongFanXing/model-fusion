from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError

from mm_infer.config import PromptViewConfig
from mm_infer.main.prompt_view import (
    COMPLETION_RESERVE_ERROR,
    PROMPT_VIEW_OVERFLOW_ERROR,
    build_prompt_view,
    prompt_view_build_to_trace_record,
)
from mm_infer.protocol import (
    TokenSpan,
    stable_prompt_hash,
    stable_token_sequence_hash,
)


class PromptViewBuilderTest(unittest.TestCase):
    def test_rollover_view_carries_handoff_and_recent_canonical_tail(self) -> None:
        output = (20, 21, 22)
        result = build_prompt_view(
            [1, 2, 3, 4, *output],
            tokenizer_id="tok",
            omission_marker_token_ids=(99,),
            domain_context_limit=9,
            max_completion_tokens=2,
            config=self.config(head_tokens=2, reserve_cap=4),
            subquery_id=1,
            canonical_start_index=3,
            parent_view_id="parent-view",
            source_output_token_ids=output,
            min_recent_generated_tokens=2,
            hard_next_token_guard=1,
        )

        self.assertTrue(result.collaboration_enabled)
        assert result.view is not None
        descriptor = result.view.descriptor
        self.assertEqual(descriptor.canonical_start_index, 3)
        self.assertEqual(descriptor.parent_view_id, "parent-view")
        self.assertEqual(descriptor.source_output_token_count, 3)
        self.assertEqual(
            descriptor.source_output_hash, stable_token_sequence_hash(output)
        )
        self.assertEqual(
            descriptor.source_kind, "main_prompt_plus_canonical_output"
        )
        self.assertEqual(descriptor.prompt_budget, 5)
        self.assertEqual(result.view.domain_prompt_token_ids[-2:], (21, 22))

    def config(
        self,
        *,
        head_tokens: int = 3,
        reserve_cap: int = 16,
        safety_margin: int = 1,
        overflow_behavior: str = "strict_error",
    ) -> PromptViewConfig:
        return PromptViewConfig(
            enabled=True,
            policy="head_tail_v1",
            policy_version=1,
            head_tokens=head_tokens,
            generation_reserve_cap=reserve_cap,
            safety_margin_tokens=safety_margin,
            omission_marker="[omitted]",
            overflow_behavior=overflow_behavior,
        )

    def build(self, tokens, **kwargs):
        return build_prompt_view(
            tokens,
            tokenizer_id="tok-a",
            omission_marker_token_ids=(90, 91),
            domain_context_limit=kwargs.pop("domain_context_limit", 12),
            max_completion_tokens=kwargs.pop("max_completion_tokens", 2),
            config=kwargs.pop("config", self.config()),
            **kwargs,
        )

    def test_identity_view_at_budget_boundary(self) -> None:
        result = self.build(range(9))

        self.assertTrue(result.collaboration_enabled)
        assert result.view is not None
        self.assertEqual(result.view.domain_prompt_token_ids, tuple(range(9)))
        self.assertEqual(result.view.descriptor.prompt_budget, 9)
        self.assertEqual(result.view.descriptor.kept_spans, (TokenSpan(0, 9),))
        self.assertEqual(result.view.descriptor.omitted_spans, ())

    def test_head_tail_uses_marker_and_all_remaining_tail_budget(self) -> None:
        result = self.build(range(20))

        assert result.view is not None
        self.assertEqual(
            result.view.domain_prompt_token_ids,
            (0, 1, 2, 90, 91, 16, 17, 18, 19),
        )
        descriptor = result.view.descriptor
        self.assertEqual(descriptor.kept_spans, (TokenSpan(0, 3), TokenSpan(16, 20)))
        self.assertEqual(descriptor.omitted_spans, (TokenSpan(3, 16),))
        self.assertEqual(
            descriptor.domain_prompt_hash,
            stable_prompt_hash(
                list(result.view.domain_prompt_token_ids), tokenizer_id="tok-a"
            ),
        )

    def test_same_input_and_policy_are_deterministic(self) -> None:
        first = self.build(range(20), revision=1)
        second = self.build(list(range(20)), revision=1)

        self.assertEqual(first, second)
        assert first.view is not None
        assert second.view is not None
        self.assertEqual(first.view.descriptor.view_id, second.view.descriptor.view_id)

    def test_capacity_formula_holds_for_boundary_case_table(self) -> None:
        cases = (
            (1, 8, 0, 0),
            (8, 8, 0, 0),
            (9, 12, 2, 1),
            (50, 16, 4, 2),
            (100, 32, 8, 3),
        )
        for source_len, context_limit, reserve, safety in cases:
            with self.subTest(source_len=source_len, context_limit=context_limit):
                result = build_prompt_view(
                    range(source_len),
                    tokenizer_id="tok-a",
                    omission_marker_token_ids=(90,),
                    domain_context_limit=context_limit,
                    max_completion_tokens=reserve,
                    config=self.config(
                        head_tokens=1,
                        reserve_cap=max(1, reserve),
                        safety_margin=safety,
                    ),
                )
                self.assertTrue(result.collaboration_enabled)
                assert result.view is not None
                descriptor = result.view.descriptor
                self.assertLessEqual(
                    descriptor.domain_token_count
                    + descriptor.output_reserve
                    + descriptor.safety_margin,
                    descriptor.domain_context_limit,
                )

    def test_required_window_overflow_returns_stable_error(self) -> None:
        result = self.build(
            range(20),
            domain_context_limit=6,
            config=self.config(head_tokens=3, safety_margin=1),
        )

        self.assertEqual(result.decision, "error")
        self.assertEqual(result.error_code, PROMPT_VIEW_OVERFLOW_ERROR)
        self.assertIsNone(result.view)

    def test_overflow_can_be_decided_as_main_only_before_generation(self) -> None:
        result = self.build(
            range(20),
            domain_context_limit=6,
            config=self.config(
                head_tokens=3,
                safety_margin=1,
                overflow_behavior="main_only_fallback",
            ),
        )

        self.assertEqual(result.decision, "main_only_fallback")
        self.assertFalse(result.collaboration_enabled)
        self.assertEqual(result.error_code, PROMPT_VIEW_OVERFLOW_ERROR)

    def test_completion_reserve_is_never_silently_capped(self) -> None:
        result = self.build(
            range(4),
            max_completion_tokens=17,
            domain_context_limit=64,
        )

        self.assertEqual(result.error_code, COMPLETION_RESERVE_ERROR)
        self.assertIsNone(result.view)

    def test_view_and_nested_token_sequences_are_immutable(self) -> None:
        result = self.build(range(20))
        assert result.view is not None

        with self.assertRaises(FrozenInstanceError):
            result.view.descriptor.view_id = "changed"  # type: ignore[misc]
        with self.assertRaises(TypeError):
            result.view.domain_prompt_token_ids[0] = 99  # type: ignore[index]

    def test_default_trace_contains_no_prompt_tokens(self) -> None:
        result = self.build(range(20))

        record = prompt_view_build_to_trace_record(result)
        self.assertIn("source_prompt_hash", record)
        self.assertIn("domain_prompt_hash", record)
        self.assertNotIn("domain_prompt_token_ids", record)
        self.assertNotIn("source_prompt_token_ids", record)


if __name__ == "__main__":
    unittest.main()
