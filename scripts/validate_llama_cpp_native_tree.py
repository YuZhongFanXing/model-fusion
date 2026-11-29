"""GPU correctness checks: trie columns, sibling isolation and canonical KV."""
import argparse
import json
import os
import numpy as np

from mm_infer.llama_cpp.native_worker import NativeLlamaWorker


def _same_rows(left, right):
    """Compare legacy row lists and compact NumPy tree results."""
    if isinstance(left, dict) or isinstance(right, dict):
        if not isinstance(left, dict) or not isinstance(right, dict):
            return False
        return all(np.array_equal(left[key], right[key])
                   for key in ("token_ids", "logits", "log_normalizers"))
    return left == right


def _row(rows, index):
    if isinstance(rows, dict):
        return {"token_ids": rows["token_ids"][index],
                "logits": rows["logits"][index],
                "log_normalizer": rows["log_normalizers"][index]}
    return rows[index]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/root/my_project/models/llama-quantized/Qwen3-8B-Q4_K_M.gguf")
    parser.add_argument("--gpu", default="1")
    args = parser.parse_args()
    worker = NativeLlamaWorker(args.model, gpu=args.gpu, role="tree-validation")
    try:
        prefix = [9707, 198]
        paths = [(), (12,), (12, 13), (12, 14), (15,)]
        tree = worker.score_tree("tree", prefix, paths, 64)
        hybrid_fallback = bool(tree.get("fallback_recurrent"))
        # The compact worker reports one logical row per supplied path; the
        # physical forward count and padded row count depend on ubatch.
        hybrid_seq_cp = os.getenv("MM_INFER_LLAMA_HYBRID_SEQ_CP") == "1"
        trie_replay = os.getenv("MM_INFER_LLAMA_HYBRID_TRIE_REPLAY") == "1"
        if hybrid_seq_cp and not hybrid_fallback:
            # The seq_cp canary deduplicates shared trie nodes. The conservative
            # recurrent fallback reports one row per supplied path instead.
            assert 0 < tree["unique_tree_rows"] <= len(paths)
        elif trie_replay and hybrid_fallback:
            assert 0 < tree["unique_tree_rows"] <= len(paths)
        else:
            assert tree["unique_tree_rows"] == len(paths)
        stats = worker.stats()
        assert stats["forwards"] >= 1 and stats["rows"] >= len(paths), stats
        max_error = 0.0
        for i, path in enumerate(paths):
            row = _row(tree["rows"], i)
            fresh_id = f"fresh-{i}"
            fresh = worker.candidates(worker.score_tokens(prefix+list(path), request_id=fresh_id, top_k=64))[0]
            fresh_probs = {c["token_id"]: c["logprob"] for c in fresh["candidates"]}
            calculated = {t: l-row["log_normalizer"] for t, l in zip(row["token_ids"], row["logits"], strict=True)}
            common = fresh_probs.keys() & calculated.keys()
            assert len(common) >= 48, (path, len(common))
            max_error = max(max_error, *(abs(fresh_probs[t]-calculated[t]) for t in common))
            assert fresh["token_id"] == row["token_ids"][0], (path, fresh["token_id"], row["token_ids"][0])
            worker.abort(fresh_id)
        # Keep the original cross-shape gate; finish the independent isolation
        # and commit checks even when that gate fails, so the failure is visible.
        repeated = worker.score_tree("repeat", prefix, paths, 64)["rows"]
        perturbed = worker.score_tree("sibling", prefix, [(), (12,), (12, 13), (12, 16), (17,)], 64)["rows"]
        assert _same_rows(repeated, tree["rows"]), "identical tree changed its distributions"
        if isinstance(perturbed, dict):
            assert all(np.array_equal(perturbed[key][:3], repeated[key][:3])
                       for key in ("token_ids", "logits", "log_normalizers")), \
                "sibling tokens affected an unrelated branch"
        else:
            assert perturbed[:3] == repeated[:3], "sibling tokens affected an unrelated branch"
        before = worker.stats()
        commit = worker.commit("tree", [12, 13])
        if hybrid_fallback:
            # Qwen3.5/GDN branch state is intentionally replayed from the
            # canonical prefix in temporary sequences.  Reusing physical
            # rows here would mix recurrent state between siblings, so zero
            # reused rows and an additional forward are expected.
            assert commit["reused_rows"] == 0, commit
            assert worker.stats()["forwards"] >= before["forwards"], commit
        else:
            assert commit["reused_rows"] == 2, commit
            assert worker.stats()["forwards"] == before["forwards"], "commit performed an extra forward"
        after_rows = worker.score_tree("tree", prefix+[12, 13], [()], 64)["rows"]
        after = _row(after_rows, 0)
        expected = _row(tree["rows"], 2)
        common = set(after["token_ids"]) & set(expected["token_ids"])
        a = dict(zip(after["token_ids"], after["logits"]))
        b = dict(zip(expected["token_ids"], expected["logits"]))
        commit_error = max(abs((a[t]-after["log_normalizer"])-(b[t]-expected["log_normalizer"])) for t in common)
        assert commit_error < 0.08, commit_error
        worker.abort("tree")
        worker.abort("repeat")
        worker.abort("sibling")
        for prefixes in ({"batch-a": prefix, "batch-b": prefix+[15]},
                         {"batch-a": prefix+[12], "batch-b": prefix+[15, 16]}):
            binary = worker.logits_batch(prefixes)
            for index, (request_id, tokens) in enumerate(prefixes.items()):
                np.testing.assert_array_equal(binary[index], np.asarray(
                    worker.logits(request_id, tokens), dtype=np.float32))
        worker.abort("batch-a")
        worker.abort("batch-b")
        assert worker.stats()["requests"] == 0
        print(json.dumps({"status": "PASS" if max_error < 0.08 else "FAIL_CROSS_SHAPE",
                          "hybrid_recurrent_fallback": hybrid_fallback,
                          "repeat_and_sibling_isolation": "PASS",
                          "binary_logits_and_request_order": "PASS",
                          "cross_shape_tolerance": 0.08,
                          "max_tree_logprob_error": float(max_error),
                          "max_commit_logprob_error": float(commit_error),
                          "unique_tree_rows": tree["unique_tree_rows"],
                          "reused_rows": commit["reused_rows"], "stats": worker.stats()}))
        assert max_error < 0.08, max_error
    finally:
        worker.close()


if __name__ == "__main__":
    main()
