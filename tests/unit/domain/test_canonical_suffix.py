"""Canonical suffix warm is lazy, paired, bounded, and never a padded tree."""
import unittest
from unittest.mock import patch

from mm_infer.domain.phase3_tree_rounds import Phase3TreeRounds


FIELDS = ('initial_prefill_forwards', 'initial_prefill_slots',
          'canonical_warm_forwards', 'canonical_warm_slots',
          'verification_forwards', 'verification_slots')


class Worker:
    def __init__(self, name):
        self.name = name
        self.commands = []

    def begin(self, command):
        self.commands.append(command)


class CanonicalSuffixTest(unittest.TestCase):
    def make(self):
        result = Phase3TreeRounds(Worker('base'), Worker('domain'), width=2, depth=2)
        result._prefix_len['r'] = 8
        result._computed_len['r'] = 4
        return result

    def test_suffix_warm_lazy_paired_and_bounded(self):
        rounds = self.make()
        def receive(workers, *, captures):
            self.assertFalse(captures)
            self.assertEqual(set(workers), {'base', 'domain'})
            for worker in workers.values():
                target = worker.commands[0]['targets'][0]
                self.assertEqual(target['phase'], 'warm')
                self.assertEqual(target['max_computed_tokens'], 7)
                self.assertEqual(target['proposal_token_ids'], [])
            return {name: {'has_logits': False,
                           'work_by_request': {'r': dict.fromkeys(FIELDS, 0)},
                           'progress_by_request': {'r': {'num_computed_tokens': 7}}}
                    for name in workers}
        rounds.begin_determination('r')
        rounds.end_determination('r')
        self.assertFalse(rounds.base.commands or rounds.domain.commands)
        with patch('mm_infer.domain.phase3_tree_rounds.receive_worker_frames', receive):
            rounds._prepare_canonical_prefix('r')
            rounds._prepare_canonical_prefix('r')
        self.assertEqual(rounds._computed_len['r'], 7)
        self.assertEqual(len(rounds.base.commands), 1)
        self.assertEqual(len(rounds.domain.commands), 1)

    def test_warm_failure_poison_does_not_publish_false_frontier(self):
        rounds = self.make()
        with patch('mm_infer.domain.phase3_tree_rounds.receive_worker_frames',
                   side_effect=RuntimeError('domain failed')):
            with self.assertRaisesRegex(RuntimeError, 'domain failed'):
                rounds._prepare_canonical_prefix('r')
        self.assertEqual(rounds._computed_len['r'], 4)
        with self.assertRaisesRegex(RuntimeError, 'canonical suffix compute failed'):
            rounds._prepare_canonical_prefix('r')
        self.assertEqual(len(rounds.base.commands), 1)

    def test_frontier_ahead_of_root_fails_without_scheduling(self):
        rounds = self.make()
        rounds._computed_len['r'] = 8
        with self.assertRaisesRegex(RuntimeError, 'frontier exceeds'):
            rounds._prepare_canonical_prefix('r')
        self.assertFalse(rounds.base.commands or rounds.domain.commands)


if __name__ == '__main__':
    unittest.main()
