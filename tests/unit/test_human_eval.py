from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

from mm_infer.maintenance.human_eval import coverage, export_review, messages_for, write_json


class HumanEvalTest(unittest.TestCase):
    def test_method_labels_require_actual_trace_evidence(self):
        self.assertFalse(coverage('shared_prompt', [], 3)['method_exercised'])
        initial = {'event': 'prompt_view_built', 'subquery_id': 0, 'omitted_spans': []}
        summary = {'event': 'request_summary', 'committed_token_count': 3}
        self.assertTrue(coverage('shared_prompt', [initial, summary], 3)['method_exercised'])
        self.assertFalse(coverage('cropped_prompt', [initial, summary], 3)['method_exercised'])
        cropped = {**initial, 'omitted_spans': [{'start': 5, 'end': 10}]}
        self.assertTrue(coverage('cropped_prompt', [cropped, summary], 3)['canonical_match'])
        self.assertFalse(coverage('subquery', [cropped, summary], 3)['method_exercised'])
        self.assertTrue(coverage('subquery', [cropped, summary, {'event': 'subquery_rollover'}], 3)['method_exercised'])
        self.assertFalse(coverage('cropped_prompt', [cropped, summary], 4)['canonical_match'])
        self.assertFalse(coverage('main_only', [cropped], 3)['method_exercised'])

    def test_fact_position_changes_without_losing_task(self):
        case = {'facts': 'UNIQUE_FACT', 'question': 'QUESTION', 'position': 'middle'}
        text = messages_for(case, 'system', 4)[1]['content']
        self.assertLess(text.index('档案0001'), text.index('UNIQUE_FACT'))
        self.assertLess(text.index('UNIQUE_FACT'), text.index('档案0002'))
        self.assertTrue(text.endswith('QUESTION'))

    def test_review_scores_are_blank_and_mapping_is_private(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / 'cases.json', [{'case_id': 'case', 'focus': 'facts', 'messages': [], 'methods': ['main_only', 'cropped_prompt']}])
            for method in ('main_only', 'cropped_prompt'):
                write_json(root / 'responses' / (method + '.json'), {
                    'case_id': 'case', 'method': method, 'error': '',
                    'coverage': {'method_exercised': True},
                    'response': {'choices': [{'message': {'content': '<script>alert(1)</script>'}, 'finish_reason': 'stop'}]},
                })
            export_review(root)
            report = (root / 'review' / 'answers.html').read_text()
            self.assertNotIn('<script>', report)
            self.assertNotIn('main_only', report)
            self.assertNotIn('cropped_prompt', report)
            with (root / 'review' / 'scores.csv').open(encoding='utf-8-sig') as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(row['fact_accuracy'] == '' for row in rows))
            self.assertEqual(len(json.loads((root / 'private-answer-key.json').read_text())), 2)
