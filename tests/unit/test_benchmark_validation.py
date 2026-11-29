import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('benchmark_validation', Path(__file__).resolve().parents[1] / 'validation' / 'run_benchmark.py')
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class BenchmarkValidationTest(unittest.TestCase):
    def test_http_success_without_trace_is_not_collaborative_pass(self):
        samples = [{'request_id': 'r', 'success': True}]
        metrics = {'canonical_checks': [], 'canonical_mismatch_count': 0, 'errors': {}}
        self.assertTrue(benchmark._validation_errors('collab-subquery-on-spec-off', samples, metrics))
        self.assertEqual(benchmark._validation_errors('main-only-spec-off', samples, metrics), [])
        metrics['canonical_checks'] = [{'request_id': 'r', 'matched': True}]
        self.assertEqual(benchmark._validation_errors('collab-subquery-on-spec-off', samples, metrics), [])
        metrics['canonical_mismatch_count'] = 1
        self.assertTrue(benchmark._validation_errors('collab-subquery-on-spec-off', samples, metrics))
