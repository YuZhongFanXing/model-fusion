from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from mm_infer.vllm_bridge.commit_hook import (
    publish_final_from_vllm,
    publish_from_vllm,
)
from mm_infer.vllm_bridge.dispatch_hook import get_main_dispatch_registry


class CommitHookTest(unittest.TestCase):
    def setUp(self) -> None:
        get_main_dispatch_registry().clear()

    def tearDown(self) -> None:
        get_main_dispatch_registry().clear()

    def test_only_scheduler_final_tokens_are_published_as_canonical(self) -> None:
        scheduler_output = SimpleNamespace(
            num_scheduled_tokens={"req-a": 4, "req-b": 4}
        )
        get_main_dispatch_registry().attach_metadata_for_test(
            scheduler_output,
            dispatch_id=7,
            step_id=3,
        )
        final_outputs = SimpleNamespace(
            outputs=[
                SimpleNamespace(
                    request_id="req-a",
                    new_token_ids=[10, 20],
                    finished=True,
                    finish_reason="length",
                ),
                SimpleNamespace(
                    request_id="req-b",
                    new_token_ids=[30, 31, 32],
                    finished=False,
                    finish_reason=None,
                ),
            ]
        )
        manager = SimpleNamespace(session_for=lambda _request_id: object())

        with mock.patch(
            "mm_infer.vllm_bridge.commit_hook.current_main_request_lifecycle_manager",
            return_value=manager,
        ), mock.patch(
            "mm_infer.vllm_bridge.commit_hook.record_coordinated_commit"
        ) as record_commit:
            publish_from_vllm(
                scheduler_output=scheduler_output,
                input_batch=SimpleNamespace(req_ids=["req-a", "req-b"]),
                sampled_token_ids=torch.tensor(
                    [[10, 20, 99, -1], [30, 31, 32, 98]], dtype=torch.long
                ),
            )
            record_commit.assert_not_called()

            publish_final_from_vllm(
                scheduler_output=scheduler_output,
                engine_core_outputs=final_outputs,
            )

        events = [call.args[0] for call in record_commit.call_args_list]
        self.assertEqual([list(event.token_ids) for event in events], [[10, 20], [30, 31, 32]])
        self.assertEqual([event.step_id for event in events], [3, 3])
        self.assertEqual([event.dispatch_id for event in events], [7, 7])
        self.assertEqual([event.tokens_to_advance for event in events], [4, 4])
        self.assertEqual(
            [call.kwargs["terminal"] for call in record_commit.call_args_list],
            [True, False],
        )
        self.assertEqual(
            [call.kwargs["finish_reason"] for call in record_commit.call_args_list],
            ["length", ""],
        )

    def test_terminal_empty_final_output_unblocks_commit_identity(self) -> None:
        scheduler_output = SimpleNamespace(num_scheduled_tokens={"req-a": 1})
        get_main_dispatch_registry().attach_metadata_for_test(
            scheduler_output,
            dispatch_id=9,
            step_id=5,
        )
        manager = SimpleNamespace(session_for=lambda _request_id: object())
        with mock.patch(
            "mm_infer.vllm_bridge.commit_hook.current_main_request_lifecycle_manager",
            return_value=manager,
        ), mock.patch(
            "mm_infer.vllm_bridge.commit_hook.record_coordinated_commit"
        ) as record_commit:
            publish_final_from_vllm(
                scheduler_output=scheduler_output,
                engine_core_outputs=SimpleNamespace(
                    outputs=[
                        SimpleNamespace(
                            request_id="req-a",
                            new_token_ids=[],
                            finished=True,
                            finish_reason="stop",
                        )
                    ]
                ),
            )

        event = record_commit.call_args.args[0]
        self.assertEqual(event.token_ids, [])
        self.assertEqual(event.dispatch_id, 9)
        self.assertTrue(record_commit.call_args.kwargs["terminal"])
        self.assertEqual(record_commit.call_args.kwargs["finish_reason"], "stop")

    def test_duplicate_scheduler_final_output_is_rejected(self) -> None:
        scheduler_output = SimpleNamespace(num_scheduled_tokens={"req-a": 1})
        outputs = SimpleNamespace(
            outputs=[
                SimpleNamespace(request_id="req-a", new_token_ids=[1]),
                SimpleNamespace(request_id="req-a", new_token_ids=[2]),
            ]
        )

        with self.assertRaisesRegex(RuntimeError, "duplicate request"):
            publish_final_from_vllm(
                scheduler_output=scheduler_output,
                engine_core_outputs=outputs,
            )


if __name__ == "__main__":
    unittest.main()
