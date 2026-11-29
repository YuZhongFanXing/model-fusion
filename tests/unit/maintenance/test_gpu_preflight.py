from __future__ import annotations

import unittest
from unittest import mock

from mm_infer.maintenance.gpu_preflight import (
    GpuRequirement,
    ProbeResult,
    aggregate_requirements,
    parse_requirement,
    probe_device,
    validate_probe,
)


class GpuPreflightTest(unittest.TestCase):
    def test_parse_requirement(self) -> None:
        requirement = parse_requirement("domain-base|1|0.275")

        self.assertEqual(
            requirement,
            GpuRequirement(
                label="domain-base",
                device="1",
                required_fraction=0.275,
            ),
        )

    def test_aggregate_requirements_sums_shared_device_fraction(self) -> None:
        requirements = [
            GpuRequirement("base", "1", 0.25),
            GpuRequirement("domain", "1", 0.25),
            GpuRequirement("main", "0", 0.8),
        ]

        aggregated = aggregate_requirements(requirements)

        self.assertEqual(aggregated["1"].label, "base+domain")
        self.assertEqual(aggregated["1"].required_fraction, 0.5)
        self.assertEqual(aggregated["0"].required_fraction, 0.8)

    def test_validate_probe_rejects_insufficient_free_memory(self) -> None:
        errors = validate_probe(
            GpuRequirement("domain", "1", 0.55),
            ProbeResult(free_bytes=20, total_bytes=40, device_name="A100"),
        )

        self.assertTrue(errors)
        self.assertIn("requires 55.0% free", errors[0])

    def test_validate_probe_accepts_sufficient_free_memory(self) -> None:
        errors = validate_probe(
            GpuRequirement("domain", "1", 0.55),
            ProbeResult(free_bytes=39, total_bytes=40, device_name="A100"),
        )

        self.assertEqual(errors, [])

    def test_validate_probe_accepts_existing_use_when_free_memory_is_sufficient(
        self,
    ) -> None:
        gib = 1024**3
        errors = validate_probe(
            GpuRequirement("main", "0", 0.80),
            ProbeResult(
                free_bytes=int(73.5 * gib),
                total_bytes=80 * gib,
                device_name="A100",
            ),
        )

        self.assertEqual(errors, [])

    @mock.patch("mm_infer.maintenance.gpu_preflight.subprocess.run")
    def test_probe_device_starts_fixed_module_name(self, run: mock.Mock) -> None:
        run.return_value = mock.Mock(
            returncode=0,
            stdout=(
                '{"device_name":"A100","free_bytes":39,"total_bytes":40}'
            ),
            stderr="",
        )

        result = probe_device("1")

        command = run.call_args.args[0]
        self.assertEqual(
            command[1:],
            ["-m", "mm_infer.maintenance.gpu_preflight", "--probe-current"],
        )
        self.assertEqual(result.device_name, "A100")


if __name__ == "__main__":
    unittest.main()
