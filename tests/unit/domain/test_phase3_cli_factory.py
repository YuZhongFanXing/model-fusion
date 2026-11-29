"""Actual CLI factory selection without loading tokenizers or model weights."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from mm_infer.config import load_config
from mm_infer.config.domain_selection import select_domain
from mm_infer.cli import domain as cli
from mm_infer.domain import phase3_setup


def test_phase3_baseline_selects_resident_external_tree(monkeypatch):
    config = load_config('tests/fixtures/configs/phase3-local.yaml')
    domain = select_domain(config, active_domain='gas')
    args = SimpleNamespace(runner='dual-vllm', trace_path='', base_model='',
                           domain_model='', domain_capture_top_k=0)
    monkeypatch.setenv('MM_INFER_PHASE3_CROSSTOKEN', '1')
    monkeypatch.setenv('MM_INFER_PHASE3_ASSIGNER_INDEX', 'unused.fm')
    monkeypatch.setattr(cli, '_validate_sparse_diff_token_spaces', Mock())
    monkeypatch.setattr(cli, '_tokenizer_compatibility', lambda **kwargs:
                        SimpleNamespace(compatible=True, reasons=[]))
    captured = {}
    class Resident:
        def __init__(self, **kwargs):
            captured.update(kwargs)
    monkeypatch.setattr(cli, 'ResidentCandidateTrigger', Resident)
    monkeypatch.setattr(cli, 'DualVllmTrigger', Mock(side_effect=AssertionError('legacy selected')))
    setup = SimpleNamespace(pad_token_id=0, make_session=Mock(), main_pieces={})
    monkeypatch.setattr(phase3_setup, 'Phase3ServiceSetup', lambda **kwargs: setup)
    runner = cli._build_runner(args=args, config=config, domain=domain)
    assert isinstance(runner.trigger, Resident)
    assert captured['speculative_method'] == 'external_tree'
    assert captured['num_speculative_tokens'] == 16
    assert config.runtime.acceleration_mode == 'baseline'


class Phase3KvCommitFlagFactoryTest(unittest.TestCase):
    def test_config_true_and_explicit_cli_false_reach_runner_without_changing_bfs_capture(self):
        config = load_config("tests/fixtures/configs/phase3-local.yaml")
        config = SimpleNamespace(
            vllm=SimpleNamespace(
                main=config.vllm.main,
                local_domain=SimpleNamespace(
                    **{**vars(config.vllm.local_domain), "phase3_kv_commit_write": True}
                ),
            ),
            runtime=config.runtime,
            main=config.main,
        )
        domain = select_domain(load_config("tests/fixtures/configs/phase3-local.yaml"), active_domain="gas")
        setup = SimpleNamespace(make_session=Mock(), main_pieces={})
        captured = {}

        class Resident:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        base_args = dict(runner="dual-vllm", trace_path="", base_model="",
                         domain_model="", domain_capture_top_k=0)
        with patch.dict("os.environ", {"MM_INFER_PHASE3_CROSSTOKEN": "1",
                                    "MM_INFER_PHASE3_ASSIGNER_INDEX": "unused.fm"}), \
             patch.object(cli, "_validate_sparse_diff_token_spaces"), \
             patch.object(cli, "_tokenizer_compatibility",
                          return_value=SimpleNamespace(compatible=True, reasons=[])), \
             patch.object(cli, "ResidentCandidateTrigger", Resident), \
             patch.object(phase3_setup, "Phase3ServiceSetup", return_value=setup):
            for override, expected in ((None, True), (False, False), (True, True)):
                with self.subTest(override=override):
                    args = SimpleNamespace(**base_args, phase3_kv_commit_write=override)
                    runner = cli._build_runner(args=args, config=config, domain=domain)
                    self.assertIs(runner.kv_commit_write, expected)
                    self.assertEqual(captured["speculative_token_tree"], str([
                        tuple([column] + [0] * level)
                        for level in range(4) for column in range(4)
                    ]))
