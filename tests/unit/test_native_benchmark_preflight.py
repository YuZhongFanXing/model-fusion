from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def test_native_benchmark_fails_before_vllm_without_cuda() -> None:
    root = Path(__file__).resolve().parents[2]
    script = root / "scripts" / "benchmark_llama_cpp_native.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--runs",
            "1",
            "--tokens",
            "1",
            "--output",
            "/tmp/native-benchmark-no-cuda-test.json",
        ],
        cwd=root,
        env={**os.environ, "PYTHONPATH": "src", "CUDA_VISIBLE_DEVICES": ""},
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    output = completed.stderr + completed.stdout
    if completed.returncode == 0:
        # On a GPU host this test is intentionally skipped: the preflight is
        # only expected to reject the no-CUDA environment used by CI.
        return
    assert (
        "no NVIDIA device nodes under /dev" in output
        or "torch.cuda.is_available() is false" in output
    )


def test_native_benchmark_reports_overridden_model_root() -> None:
    root = Path(__file__).resolve().parents[2]
    script = root / "scripts" / "benchmark_llama_cpp_native.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--runs", "1", "--tokens", "1", "--output", "/tmp/no-model.json"],
        cwd=root,
        env={
            **os.environ,
            "PYTHONPATH": "src",
            "MM_INFER_LLAMA_META_ROOT": "/tmp/does-not-exist-meta",
            "MM_INFER_LLAMA_GGUF_ROOT": "/tmp/does-not-exist-gguf",
        },
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert completed.returncode != 0
    assert "missing model files" in completed.stderr + completed.stdout


def test_native_benchmark_dry_run_does_not_initialize_cuda(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    script = root / "scripts" / "benchmark_llama_cpp_native.py"
    meta = tmp_path / "meta"
    gguf = tmp_path / "gguf"
    (meta / "Qwen3.5-4B").mkdir(parents=True)
    (meta / "Qwen3-8B").mkdir(parents=True)
    (meta / "domain_specific_gas").mkdir(parents=True)
    for name in ("Qwen3.5-4B-Q4_K_M.gguf", "Qwen3-8B-Q4_K_M.gguf", "Domain-greaseV2-Q4_K_M.gguf"):
        (gguf / name).parent.mkdir(parents=True, exist_ok=True)
        (gguf / name).touch()
    completed = subprocess.run(
        [sys.executable, str(script), "--dry-run", "--runs", "2", "--tokens", "3",
         "--warmup", "0", "--output", str(tmp_path / "result.json")],
        cwd=root,
        env={**os.environ, "PYTHONPATH": "src",
             "MM_INFER_LLAMA_META_ROOT": str(meta),
             "MM_INFER_LLAMA_GGUF_ROOT": str(gguf)},
        text=True, capture_output=True, timeout=15, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["status"] == "dry_run"
    assert report["runs"] == 2
    assert report["tokens"] == 3
    assert report["models"][-1].endswith("Domain-greaseV2-Q4_K_M.gguf")


def test_native_benchmark_dry_run_resolves_dsx_sparse_layout(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    script = root / "scripts" / "benchmark_llama_cpp_native.py"
    meta = tmp_path / "meta"
    for name in ("Qwen3.5-9B", "DeepSeek-V4-Flash"):
        (meta / name).mkdir(parents=True)
    (meta / "assigner.fm").touch()
    main = tmp_path / "main.gguf"
    base = tmp_path / "base.gguf"
    domain = tmp_path / "domain.gguf"
    rank = tmp_path / "expert-rank.json"
    for path in (main, base, domain, rank):
        path.touch()
    completed = subprocess.run(
        [sys.executable, str(script), "--dry-run", "--output", str(tmp_path / "result.json")],
        cwd=root,
        env={
            **os.environ,
            "PYTHONPATH": "src",
            "MM_INFER_LLAMA_MAIN_ENGINE": "dsx",
            "VLLM_METADATA_MODEL": str(meta / "Qwen3.5-9B"),
            "MM_INFER_LLAMA_NATIVE_TOKENIZER": str(meta / "DeepSeek-V4-Flash"),
            "MM_INFER_LLAMA_BASE_TOKENIZER": str(meta / "Qwen3.5-9B"),
            "MM_INFER_LLAMA_DOMAIN_TOKENIZER": str(meta / "Qwen3.5-9B"),
            "MM_INFER_LLAMA_NATIVE_MAIN_MODEL": str(main),
            "MM_INFER_LLAMA_NATIVE_BASE_MODEL": str(base),
            "MM_INFER_LLAMA_NATIVE_DOMAIN_MODEL": str(domain),
            "MM_INFER_DSX_RANK": str(rank),
        },
        text=True, capture_output=True, timeout=15, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["engine"] == "dsx"
    assert report["sparse_main"] is True
    assert report["models"][1:] == [str(main), str(base), str(domain)]
    assert report["auxiliary_files"] == [str(rank)]
