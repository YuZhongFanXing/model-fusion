from __future__ import annotations

import unittest

from mm_infer.vllm_bridge.runtime_identity import (
    DOMAIN_HOOKS,
    MAIN_HOOKS,
    validate_runtime_role,
)


class RuntimeIdentityTest(unittest.TestCase):
    def test_optimized_main_requires_async_and_complete_hooks(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires async scheduling"):
            validate_runtime_role(
                role="main",
                acceleration_mode="optimized",
                async_scheduling=False,
                enabled_hooks=MAIN_HOOKS,
            )
        with self.assertRaisesRegex(ValueError, "missing hooks"):
            validate_runtime_role(
                role="main",
                acceleration_mode="optimized",
                async_scheduling=True,
                enabled_hooks=MAIN_HOOKS - {"MM_INFER_PHASE1_COMMIT_HOOK"},
            )

    def test_speculative_main_allows_synchronous_grammar_scheduling(self) -> None:
        validate_runtime_role(
            role="main", acceleration_mode="optimized",
            async_scheduling=False, speculative_enabled=True,
            enabled_hooks=MAIN_HOOKS,
        )

    def test_async_speculative_runtime_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires synchronous scheduling"):
            validate_runtime_role(
                role="main", acceleration_mode="optimized",
                async_scheduling=True, speculative_enabled=True,
                enabled_hooks=MAIN_HOOKS,
            )

    def test_runtime_roles_reject_each_others_hooks(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not enable Domain"):
            validate_runtime_role(
                role="main",
                acceleration_mode="optimized",
                async_scheduling=True,
                enabled_hooks=MAIN_HOOKS | DOMAIN_HOOKS,
            )
        with self.assertRaisesRegex(ValueError, "must not enable Main"):
            validate_runtime_role(
                role="domain",
                acceleration_mode="optimized",
                async_scheduling=False,
                enabled_hooks=DOMAIN_HOOKS | MAIN_HOOKS,
            )

    def test_optimized_domain_requires_resident_gate_pair(self) -> None:
        validate_runtime_role(
            role="domain",
            acceleration_mode="optimized",
            async_scheduling=False,
            enabled_hooks=DOMAIN_HOOKS,
        )
        with self.assertRaisesRegex(ValueError, "missing hooks"):
            validate_runtime_role(
                role="domain",
                acceleration_mode="optimized",
                async_scheduling=False,
                enabled_hooks=set(),
            )
        with self.assertRaisesRegex(ValueError, "synchronous vLLM scheduling"):
            validate_runtime_role(
                role="domain",
                acceleration_mode="optimized",
                async_scheduling=True,
                enabled_hooks=DOMAIN_HOOKS,
            )


if __name__ == "__main__":
    unittest.main()
