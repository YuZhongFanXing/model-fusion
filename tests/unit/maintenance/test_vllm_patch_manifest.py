from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from mm_infer.maintenance.check_vllm_source_removal_readiness import WHEEL_DIR
from mm_infer.maintenance.vllm_patch_manifest import validate_patch_manifest


class VllmPatchManifestTest(unittest.TestCase):
    def test_manifest_is_the_single_order_and_hash_source(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            patch_dir = root / "patches"
            tree_root = root / "tree"
            binary_root = root / "binaries"
            patch_dir.mkdir()
            (tree_root / "vllm").mkdir(parents=True)
            (binary_root / "vllm").mkdir(parents=True)

            patch_names = ["0001-first.patch", "0002-second.patch"]
            patch_sources = [
                f"Subject: [PATCH 1/2] first\nBase-Commit: {'1' * 40}\n",
                f"Subject: [PATCH 2/2] second\nBase-Commit: {'1' * 40}\n",
            ]
            for name, source in zip(patch_names, patch_sources, strict=True):
                (patch_dir / name).write_text(source, encoding="utf-8")
            tree_file = tree_root / "vllm" / "core.py"
            tree_file.write_text("patched\n", encoding="utf-8")
            binary_file = binary_root / "vllm" / "_C.so"
            binary_file.write_bytes(b"binary")

            tree_hash = _sha256(tree_file)
            manifest = {
                "schema_version": 1,
                "upstream": {
                    "repository": "https://example.invalid/vllm.git",
                    "commit": "1" * 40,
                },
                "patches": [
                    {"file": name, "sha256": _sha256(patch_dir / name)}
                    for name in patch_names
                ],
                "patched_tree_sha256": {"vllm/core.py": tree_hash},
                "compat_binary_sha256": {"vllm/_C.so": _sha256(binary_file)},
            }
            manifest_path = patch_dir / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            runtime_lock = root / "runtime-lock.json"
            runtime_lock.write_text(
                json.dumps({"installed_file_sha256": {"vllm/core.py": tree_hash}}),
                encoding="utf-8",
            )

            _, errors = validate_patch_manifest(
                manifest_path=manifest_path,
                patch_dir=patch_dir,
                runtime_lock_path=runtime_lock,
                patched_tree_root=tree_root,
                compat_binary_root=binary_root,
            )

        self.assertEqual(errors, [])

    def test_manifest_rejects_unlisted_patch_and_subject_drift(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            patch_dir = Path(temp_dir)
            listed = patch_dir / "0001-first.patch"
            listed.write_text(
                f"Subject: [PATCH 1/2] wrong total\nBase-Commit: {'1' * 40}\n",
                encoding="utf-8",
            )
            (patch_dir / "0002-unlisted.patch").write_text(
                f"Subject: [PATCH 2/2] unlisted\nBase-Commit: {'1' * 40}\n",
                encoding="utf-8",
            )
            manifest = {
                "schema_version": 1,
                "upstream": {"commit": "1" * 40},
                "patches": [{"file": listed.name, "sha256": _sha256(listed)}],
                "patched_tree_sha256": {"vllm/core.py": "2" * 64},
                "compat_binary_sha256": {"vllm/_C.so": "3" * 64},
            }
            manifest_path = patch_dir / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            _, errors = validate_patch_manifest(
                manifest_path=manifest_path,
                patch_dir=patch_dir,
                runtime_lock_path=None,
            )

        self.assertTrue(any("subject sequence mismatch" in error for error in errors))
        self.assertTrue(any("directory and manifest differ" in error for error in errors))

    def test_readiness_uses_the_current_artifact_directory(self) -> None:
        self.assertEqual(
            WHEEL_DIR.as_posix().rsplit("/", 3)[-3:],
            ["artifacts", "vllm", "wheel"],
        )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    unittest.main()
