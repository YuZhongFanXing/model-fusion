"""Factory connecting llama.cpp to the existing cross-tokenizer Domain runner."""
from mm_infer.domain.phase3_runner import Phase3DomainRunner
from .tree_rounds import LlamaCppTreeRounds


class _ExternalTrigger:
    def __init__(self, base, domain):
        self.workers = (base, domain)

    def preload(self):
        for worker in self.workers:
            if worker.health().get("status") != "ok":
                raise RuntimeError("llama.cpp Domain worker is not healthy")

    def close(self):
        pass  # External server ownership remains with the launcher.


def create_domain_runner(*, setup, base, domain, max_model_len, top_k=64,
                         rounds_type=LlamaCppTreeRounds):
    """Use the original converter/stream with the selected model execution rounds."""
    rounds_instances = []
    runner = Phase3DomainRunner(
        trigger=_ExternalTrigger(base, domain), max_model_len=max_model_len,
        width=setup.width, depth=setup.depth, top_k=top_k,
        session_factory=setup.make_session,
        main_token_piece=lambda token_id: setup.main_pieces[int(token_id)],
        rounds_factory=lambda request_id: _new_rounds(
            rounds_instances, rounds_type, base, domain, setup, top_k))
    runner._rounds_instances = rounds_instances
    return runner


def _new_rounds(instances, rounds_type, base, domain, setup, top_k):
    rounds = rounds_type(base=base, domain=domain, width=setup.width,
                         depth=setup.depth, top_k=top_k)
    rounds.auxiliary_context = getattr(setup, 'auxiliary_context', None)
    instances.append(rounds)
    return rounds
