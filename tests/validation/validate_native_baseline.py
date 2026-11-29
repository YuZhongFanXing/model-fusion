"""Load the baseline models and validate native fusion and terminal cleanup."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", default="configs/local.yaml")
    parser.add_argument("--dsx-executable", default="var/build/dsx-agent/target/release/main-forward-worker")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    with (out / "native-smoke.log").open("w") as log:
        affinity = subprocess.Popen([
            sys.executable, "-m", "mm_infer.maintenance.dsx_affinity", "--parent", str(os.getpid()),
            "--output", str(out / "affinity.json"), "--binary", args.dsx_executable,
        ], cwd=root, stdout=log, stderr=subprocess.STDOUT)
        try:
            subprocess.run(["bash", "scripts/smoke_vllm_dsx_main.sh", "--requests", "2",
                            "--tokens", "8", "--repeat", "2", "--config", args.config], cwd=root,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
            assert affinity.wait(timeout=5) == 0
        finally:
            if affinity.poll() is None:
                affinity.terminate()
                affinity.wait(timeout=5)
    reports = [json.loads(line) for line in (out / "native-smoke.log").read_text().splitlines()
               if line.startswith('{"status": "PASS"')]
    assert len(reports) == 1, "Missing native smoke report"
    report = reports[0]
    assert report["tokens"] == report["steps"] == 32
    assert 0 < report["biased_steps"] <= report["steps"]
    assert report["open_count"] == report["terminal_count"] == 4
    assert report["repeated_output_equal"]
    assert all(worker["requests"] == 0 for worker in report["workers"][1:])
    assert [item['engine'] for item in report['execution_identity']] == ['dsx', 'llama_cpp', 'llama_cpp']
    (out / "native-smoke.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print("Native fusion, repeat equality and terminal cleanup: PASS")


if __name__ == "__main__":
    main()
