import unittest

from mm_infer.cli.phase3_vllm_tree_cost_probe import _tree_choices, build_parser


class Phase3VllmTreeCostProbeTest(unittest.TestCase):
    def test_tree_choices_are_breadth_first_independent_chains(self):
        self.assertEqual(
            _tree_choices(3, 2),
            [(0,), (1,), (2,), (0, 0), (1, 0), (2, 0)],
        )

    def test_tree_choices_reject_non_positive_shape(self):
        self.assertEqual(_tree_choices(0, 0), [])
        with self.assertRaises(ValueError):
            _tree_choices(0, 2)

    def test_cudagraph_mode_is_explicit_and_defaults_to_eager(self):
        required = [
            "--model", "model",
            "--cuda-visible-device", "0",
            "--width", "4",
            "--depth", "4",
            "--output", "result.json",
        ]
        self.assertEqual(build_parser().parse_args(required).cudagraph_mode, "NONE")
        self.assertEqual(
            build_parser().parse_args(
                required + ["--cudagraph-mode", "FULL_AND_PIECEWISE"]
            ).cudagraph_mode,
            "FULL_AND_PIECEWISE",
        )


if __name__ == "__main__":
    unittest.main()
