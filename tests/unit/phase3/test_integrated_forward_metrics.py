"""Focused CPU tests for canonical token work accounting in the staging tree."""
import importlib.util
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

from mm_infer.cli.phase3_vllm_integrated_eval import summarize
from mm_infer.observability.work_accounting import WorkAccounting, aggregate_request_work
from mm_infer.protocol.phase3 import (
    Phase3MassLedger, Phase3RoleWork, Phase3WorkSnapshot, SparseMainVocabDist,
)


def snapshot(index=0, base=None, domain=None, complete=True):
    return Phase3WorkSnapshot(index, complete, base or Phase3RoleWork(), domain or Phase3RoleWork())


class WorkAccountingTests(unittest.TestCase):
    def test_strict_schema_and_absent_vs_measured_zero(self):
        work = WorkAccounting()
        work.observe(None)
        self.assertIsNone(work.summary(2)['base_slots_per_main_token'])
        zero = snapshot()
        self.assertEqual(Phase3WorkSnapshot.from_dict(zero.as_dict()), zero)
        for bad in ({**zero.as_dict(), 'extra': 1},
                    {**zero.as_dict(), 'base': {}},
                    {**zero.as_dict(), 'snapshot_index': True}):
            with self.assertRaises(ValueError):
                Phase3WorkSnapshot.from_dict(bad)
        measured = WorkAccounting()
        measured.observe(zero.as_dict())
        self.assertEqual(measured.summary(1)['base_slots_per_main_token'], 0)
        self.assertIsNone(measured.summary(0)['base_slots_per_main_token'])
        self.assertEqual(measured.summary(0)['base_initial_prefill_slots'], 0)

    def test_cumulative_dedup_regression_roles_and_denominator(self):
        start = snapshot(base=Phase3RoleWork(initial_prefill_forwards=1, initial_prefill_slots=16))
        end = snapshot(1,
            base=Phase3RoleWork(1, 16, 1, 1, 2, 7),
            domain=Phase3RoleWork(0, 0, 1, 2, 2, 9))
        work = WorkAccounting()
        for row in (start, start, end, end):
            work.observe(row.as_dict())
        summary = work.summary(4)
        self.assertTrue(summary['work_accounting_complete'])
        self.assertEqual(summary['base_forwards_per_main_token'], 0.75)
        self.assertEqual(summary['domain_slots_per_main_token'], 2.75)
        self.assertEqual(summary['base_domain_all_in_slots_per_main_token'], 35 / 4)
        self.assertEqual(summary['base_initial_prefill_slots'], 16)
        work.observe(start.as_dict())
        work.observe(snapshot(1, base=Phase3RoleWork(initial_prefill_slots=17)).as_dict())
        self.assertEqual(work.summary(4)['work_accounting_invalid'], 2)
        self.assertIsNone(work.summary(4)['base_slots_per_main_token'])
        self.assertEqual(work.summary(4)['base_verification_slots'], 7)
        dropped = WorkAccounting()
        dropped.observe(snapshot(0).as_dict())
        dropped.observe(snapshot(2).as_dict())
        self.assertEqual(dropped.summary(1)['work_accounting_missing'], 1)
        self.assertIsNone(dropped.summary(1)['base_slots_per_main_token'])

    def test_sum_counts_over_tokens_and_partial_coverage(self):
        one = WorkAccounting()
        one.observe(snapshot(base=Phase3RoleWork(verification_forwards=2)).as_dict())
        two = WorkAccounting()
        two.observe(snapshot(base=Phase3RoleWork(verification_forwards=1)).as_dict())
        rows = [{**one.summary(1), 'committed_token_count': 1},
                {**two.summary(3), 'committed_token_count': 3}]
        result = aggregate_request_work(rows)
        self.assertEqual(result['base_forwards_per_main_token'], 3 / 4)
        self.assertEqual(result['work_accounting_covered_requests'], 2)
        partial = aggregate_request_work([rows[0], {'committed_token_count': 2}])
        self.assertFalse(partial['work_accounting_complete'])
        self.assertIsNone(partial['base_forwards_per_main_token'])
        self.assertEqual(partial['base_verification_forwards'], 2)
        incomplete = WorkAccounting()
        incomplete.observe(snapshot(complete=False, base=Phase3RoleWork(verification_slots=3)).as_dict())
        raw = aggregate_request_work([{**incomplete.summary(2), 'committed_token_count': 2}])
        self.assertEqual(raw['base_verification_slots'], 3)
        self.assertIsNone(raw['base_slots_per_main_token'])

    def test_codec_roundtrip_absent_zero_and_role_asymmetry(self):
        # Requires the official regenerated domain_data_plane_pb2 at integration.
        from mm_infer.grpc.codec import phase3_dist_from_wire, phase3_dist_to_wire

        ledger = Phase3MassLedger(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        template = dict(token_ids=[42], domain_logprobs=[-0.5],
                        base_logprobs=[-1.0], domain_ledger=ledger,
                        base_ledger=ledger, forward_count=1)
        absent = SparseMainVocabDist(**template)
        absent_wire = phase3_dist_to_wire(absent)
        self.assertFalse(absent_wire.HasField('work'))
        self.assertIsNone(phase3_dist_from_wire(absent_wire).work)
        zero = SparseMainVocabDist(**template, work=snapshot())
        zero_wire = phase3_dist_to_wire(zero)
        self.assertTrue(zero_wire.HasField('work'))
        self.assertEqual(phase3_dist_from_wire(zero_wire).work, zero.work)
        asymmetric = SparseMainVocabDist(**template, work=snapshot(
            9, base=Phase3RoleWork(verification_forwards=1, verification_slots=7),
            domain=Phase3RoleWork(verification_forwards=2, verification_slots=15)))
        self.assertEqual(phase3_dist_from_wire(phase3_dist_to_wire(asymmetric)).work,
                         asymmetric.work)
        malformed = phase3_dist_to_wire(zero)
        malformed.work.ClearField('domain')
        with self.assertRaises(ValueError):
            phase3_dist_from_wire(malformed)

    def test_request_aggregator_commits_and_duplicate_async_snapshots(self):
        from mm_infer.observability import request_aggregator as aggregator
        with unittest.mock.patch.object(aggregator, '_write_summary_outputs'):
            step = {'phase3_metrics': {'work': snapshot(
                base=Phase3RoleWork(verification_forwards=2, verification_slots=5)
            ).as_dict()}}
            aggregator.observe_trace_event('lifecycle_open', {'request_id': 'agg', 'accepted': True})
            aggregator.observe_trace_event('dispatch_lifecycle_sessions', {
                'request_ids': ['agg'], 'step_traces_by_request': {'agg': step}})
            aggregator.observe_trace_event('async_run_step_result', {'request_id': 'agg', **step})
            aggregator.observe_trace_event('commit_events', {'committed_request_ids': ['agg'],
                'token_ids_by_request': {'agg': [10, 11, 12]}})
            summary = aggregator.observe_trace_event('lifecycle_finish', {'request_id': 'agg'})[0]
            self.assertEqual(summary['committed_token_count'], 3)
            self.assertEqual(summary['base_forwards_per_main_token'], 2 / 3)
            self.assertEqual(summary['work_accounting_observations'], 2)
            self.assertTrue(summary['work_accounting_complete'])
            aggregator.observe_trace_event('lifecycle_open', {'request_id': 'missing', 'accepted': True})
            aggregator.observe_trace_event('dispatch_lifecycle_sessions', {
                'request_ids': ['missing'], 'step_traces_by_request': {'missing': step}})
            aggregator.observe_trace_event('async_run_step_result', {'request_id': 'missing'})
            aggregator.observe_trace_event('commit_events', {'committed_request_ids': ['missing'],
                'token_ids_by_request': {'missing': [3]}})
            incomplete = aggregator.observe_trace_event('lifecycle_finish', {'request_id': 'missing'})[0]
            self.assertFalse(incomplete['work_accounting_complete'])
            self.assertIsNone(incomplete['base_forwards_per_main_token'])
            aggregator.observe_trace_event('lifecycle_open', {'request_id': 'general', 'accepted': False})
            aggregator.observe_trace_event('dispatch_lifecycle_sessions', {
                'request_ids': ['general'], 'step_traces_by_request': {'general': {}}})
            general = aggregator.observe_trace_event('lifecycle_finish', {'request_id': 'general'})[0]
            self.assertEqual(general['work_accounting_missing'], 0)
            self.assertIsNone(general['model_work'])


    def test_sync_and_async_phase3_event_diagnostics_use_event_denominator(self):
        ledger = dict(S_c=1.0, S_u=0.0, S_i=0.0, S_n=0.0, D=0.0, N=1.0)
        metrics = {'forward_count': 1, 'round_depth': 2,
                   'reached_max_depth': False, 'committer_seconds': 0.0,
                   'assigner_seconds': 0.0, 'tree_forward_seconds': 0.1,
                   'payload_ready_seconds': 0.2, 'domain': ledger, 'base': ledger}
        account = WorkAccounting()
        account.observe(snapshot(base=Phase3RoleWork(verification_forwards=1,
            verification_slots=3)).as_dict())
        for event_name in ('dispatch_lifecycle_sessions',
                           'versioned_async_batch_entry_result', 'async_run_step_result'):
            with self.subTest(event_name=event_name), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                dataset, responses, trace = (root / item for item in ('dataset', 'responses', 'trace'))
                dataset.write_text('{}\n')
                responses.write_text(json.dumps({'http_status': 200, 'response_id': 'r',
                    'category': 'code', 'elapsed_seconds': 1, 'completion_tokens': 2}) + '\n')
                summary = {'event': 'request_summary', 'request_id': 'r',
                           'committed_token_count': 2, **account.summary(2)}
                step = {'event': event_name, 'request_id': 'r', 'phase3_metrics': metrics}
                if event_name == 'dispatch_lifecycle_sessions':
                    step['step_traces_by_request'] = {'r': {'phase3_metrics': metrics}}
                trace.write_text(json.dumps(step) + '\n' + json.dumps(summary) + '\n')
                args = SimpleNamespace(dataset=dataset, responses=responses, trace=trace,
                    seeds='17', temperature=0.8, concurrency=1, stagger_ms=0, max_tokens=2)
                result = summarize(args)
                self.assertTrue(result['complete'])
                record = result['buckets']['overall']
                self.assertEqual(record['phase3_event_count'], 1)
                self.assertEqual(record['logical_converter_calls'], 1)
                self.assertEqual(record['base_forwards_per_main_token'], 0.5)
                self.assertNotIn('physical_forward_per_main_token', record)

    def test_summary_only_and_multitoken_commit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset, responses, trace = (root / item for item in ('dataset', 'responses', 'trace'))
            dataset.write_text('{}\n')
            responses.write_text(json.dumps({'http_status': 200, 'response_id': 'r',
                'category': 'code', 'elapsed_seconds': 1, 'completion_tokens': 3}) + '\n')
            account = WorkAccounting()
            account.observe(snapshot(base=Phase3RoleWork(verification_forwards=2,
                verification_slots=7), domain=Phase3RoleWork(verification_forwards=2,
                verification_slots=7)).as_dict())
            summary = {'event': 'request_summary', 'request_id': 'r',
                       'committed_token_count': 3, **account.summary(3)}
            trace.write_text(json.dumps(summary) + '\n')
            args = SimpleNamespace(dataset=dataset, responses=responses, trace=trace,
                seeds='17', temperature=0.8, concurrency=1, stagger_ms=0,
                max_tokens=3)
            record = summarize(args)['buckets']['overall']
            self.assertEqual(record['base_domain_forwards_per_main_token'], 4 / 3)
            self.assertEqual(record['phase3_event_count'], 0)
            self.assertNotIn('forward_per_main_token', record)
            trace.write_text(json.dumps({'event': 'lifecycle_open', 'request_id': 'r'}) + '\n')
            self.assertFalse(summarize(args)['complete'])
            trace.write_text('')
            self.assertFalse(summarize(args)['complete'])
            trace.write_text(json.dumps(summary) + '\n' + json.dumps(summary) + '\n')
            duplicate = summarize(args)
            self.assertFalse(duplicate['complete'])
            self.assertEqual(duplicate['buckets']['overall']['duplicate_request_summaries'], 1)
            trace.write_text(json.dumps(summary) + '\n')
            summary['committed_token_count'] = 2
            trace.write_text(json.dumps(summary) + '\n')
            record = summarize(args)['buckets']['overall']
            self.assertFalse(record['work_accounting_complete'])
            self.assertEqual(record['canonical_token_count_mismatch_requests'], ['r'])
            self.assertIsNone(record['base_domain_forwards_per_main_token'])


if __name__ == '__main__':
    unittest.main()
