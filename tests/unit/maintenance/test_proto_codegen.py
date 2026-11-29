from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from mm_infer.maintenance.proto_codegen import (
    GENERATED_FILES,
    PROTO_FILES,
    generate_proto,
)


class ProtoCodegenTest(unittest.TestCase):
    def test_generate_and_check_detects_drift(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            proto_dir = root / "proto"
            output_dir = root / "generated"
            proto_dir.mkdir()
            for name in PROTO_FILES:
                shutil.copyfile(Path("proto") / name, proto_dir / name)

            errors, _ = generate_proto(
                proto_dir=proto_dir,
                output_dir=output_dir,
            )
            self.assertEqual(errors, [])
            self.assertEqual(
                sorted(path.name for path in output_dir.glob("*_pb2*.py")),
                sorted(GENERATED_FILES),
            )
            grpc_source = (output_dir / "domain_data_plane_pb2_grpc.py").read_text(
                encoding="utf-8"
            )
            self.assertIn("from . import domain_data_plane_pb2", grpc_source)

            errors, _ = generate_proto(
                proto_dir=proto_dir,
                output_dir=output_dir,
                check=True,
            )
            self.assertEqual(errors, [])

            drifted = output_dir / "control_plane_pb2.py"
            drifted.write_text("drift\n", encoding="utf-8")
            errors, _ = generate_proto(
                proto_dir=proto_dir,
                output_dir=output_dir,
                check=True,
            )

        self.assertTrue(any("has drifted" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
