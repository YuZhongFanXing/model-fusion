"""Original Phase3 converter/TFS fusion around llama.cpp model execution."""
import os
from pathlib import Path
import threading

from .domain_runner import create_domain_runner
from .worker import LlamaCppWorker, LlamaCppWorkerConfig


class LlamaCppCollaboration:
    def __init__(self, main, runner, weight=1.0):
        self.main, self.runner, self.weight = main, runner, weight
        self.lock = threading.RLock()
        self.steps = 0
        self.biased_steps = 0

    @classmethod
    def from_environment(cls, main, model_config):
        from mm_infer.domain.phase3_setup import Phase3ServiceSetup
        root = Path(__file__).resolve().parents[3]
        setup = Phase3ServiceSetup(
            main_tokenizer_path=model_config.tokenizer,
            base_model_path=os.environ["MM_INFER_LLAMA_BASE_TOKENIZER"],
            domain_model_path=os.environ["MM_INFER_LLAMA_DOMAIN_TOKENIZER"],
            committer_script=root / "tokenizer_assets/phase3_scripts/committer.py",
            assigner_script=root / "tokenizer_assets/phase3_scripts/revfm/assigner.py",
            assigner_index=os.environ["MM_INFER_PHASE3_ASSIGNER_INDEX"],
            width=int(os.environ.get("MM_INFER_LLAMA_TREE_WIDTH", "2")),
            depth=int(os.environ.get("MM_INFER_LLAMA_TREE_DEPTH", "2")))
        runner = create_domain_runner(
            setup=setup,
            base=LlamaCppWorker(LlamaCppWorkerConfig(os.environ["MM_INFER_LLAMA_BASE_ENDPOINT"], "base")),
            domain=LlamaCppWorker(LlamaCppWorkerConfig(os.environ["MM_INFER_LLAMA_DOMAIN_ENDPOINT"], "domain")),
            max_model_len=model_config.max_model_len,
            top_k=int(os.environ.get("MM_INFER_LLAMA_TOP_K", "64")))
        runner.preload()
        return cls(main, runner, float(os.environ.get("MM_INFER_LLAMA_FUSION_WEIGHT", "1")))

    def score(self, request_id, prefix):
        from mm_infer.main.fusion import phase3_dist_to_sparse_diff
        with self.lock:
            if request_id not in self.runner.sessions:
                self.runner.add_request(request_id, prefix)
            elif self.runner.context_for(request_id) != prefix:
                raise RuntimeError("Main scheduler and Phase3 canonical prefixes diverged")
            payload = self.runner.sessions[request_id].build_payload().to_protocol()
            diff = phase3_dist_to_sparse_diff(payload)
            bias = [[token, self.weight * delta]
                    for token, delta in zip(diff.token_ids, diff.deltas, strict=True)]
            response = self.main.generate(prefix, max_tokens=1, n_probs=1, logit_bias=bias)
            rows = self.main.candidates(response)
            if len(rows) != 1 or type(rows[0]["token_id"]) is not int:
                raise RuntimeError("Main llama.cpp omitted sampled token")
            self.runner.commit_tokens(request_id, (rows[0]["token_id"],))
            self.steps += 1
            self.biased_steps += bool(bias)
            return response

    def abort(self, request_id):
        with self.lock:
            self.runner.abort_request(request_id)

    def close(self):
        with self.lock:
            self.runner.close()
