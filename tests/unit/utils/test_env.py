from __future__ import annotations

import unittest
from unittest.mock import patch

from mm_infer.utils.env import (
    read_float_list_env,
    read_int_list_env,
    read_nonnegative_int_env,
)


class EnvUtilsTest(unittest.TestCase):
    def test_read_int_list_env_ignores_empty_parts(self) -> None:
        with patch.dict("os.environ", {"MM_TEST_INTS": "1, 2,,3"}, clear=False):
            self.assertEqual(read_int_list_env("MM_TEST_INTS"), [1, 2, 3])

    def test_read_float_list_env_ignores_empty_parts(self) -> None:
        with patch.dict("os.environ", {"MM_TEST_FLOATS": "1.5, ,2"}, clear=False):
            self.assertEqual(read_float_list_env("MM_TEST_FLOATS"), [1.5, 2.0])

    def test_read_nonnegative_int_env_clamps_and_falls_back(self) -> None:
        with patch.dict("os.environ", {"MM_TEST_LIMIT": "-3"}, clear=False):
            self.assertEqual(read_nonnegative_int_env("MM_TEST_LIMIT", 32), 0)
        with patch.dict("os.environ", {"MM_TEST_LIMIT": "bad"}, clear=False):
            self.assertEqual(read_nonnegative_int_env("MM_TEST_LIMIT", 32), 32)


if __name__ == "__main__":
    unittest.main()
