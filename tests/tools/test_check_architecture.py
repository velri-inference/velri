#!/usr/bin/env python3
"""Unit tests for tools/check_architecture.py boundary enforcement."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CHECKER_PATH = REPO_ROOT / "tools" / "check_architecture.py"

spec = importlib.util.spec_from_file_location("check_architecture", CHECKER_PATH)
assert spec and spec.loader
arch = importlib.util.module_from_spec(spec)
sys.modules["check_architecture"] = arch
spec.loader.exec_module(arch)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _make_clean_repo(root: Path) -> None:
    """Create a minimal synthetic repository tree that satisfies all boundaries."""
    vl = root / "velri-lib"
    ops_body = ",\n".join(
        f"    {op} = {idx}" for idx, op in enumerate(sorted(arch.ALLOWED_OP_KINDS))
    )
    _write(
        vl / "include" / "velri_lib" / "backend.h",
        f"typedef enum {{\n{ops_body}\n}} velri_op_kind;\n",
    )
    _write(vl / "CMakeLists.txt", "set(SRCS core.c)\n")
    _write(vl / "src" / "core" / "core.c", "int velri_core_ok(void) { return 0; }\n")
    _write(vl / "src" / "math" / "slang" / "numeric.slang", "float add1(float x) { return x + 1.0; }\n")

    for be in ("alpha", "beta"):
        bdir = vl / "src" / "backend" / be
        _write(bdir / "CMakeLists.txt", "set(SRCS device.c memory.c pipeline.c lowering.c dispatch.c k.slang)\n")
        for req in ("backend.h", "device.c", "memory.c", "pipeline.c", "lowering.c", "dispatch.c"):
            _write(bdir / req, f"/* {be}/{req} */\n")
        _write(bdir / "kernels" / "k.slang", "import numeric;\n")

    _write(root / "CMakeLists.txt", "add_library(velri_engine src/runtime/eng.c)\n")
    _write(root / "include" / "velri" / "velri.h", "int velri_api(void);\n")
    for mod in ("platform", "util", "json", "config", "formats", "models", "runtime"):
        (root / "src" / mod).mkdir(parents=True, exist_ok=True)
    _write(root / "src" / "runtime" / "eng.c", '#include "velri/velri.h"\nint velri_api(void) { return 0; }\n')
    _write(root / "apps" / "cli" / "main.c", '#include "velri/velri.h"\nint main(void) { return velri_api(); }\n')


class TestCheckArchitecture(unittest.TestCase):
    def test_clean_tree_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            errors: list[str] = []
            arch.check_velri_lib_boundaries(errors, root)
            arch.check_velri_engine_boundaries(errors, root)
            self.assertEqual(errors, [])

    def test_op_kind_allowlist_rejects_17th_op(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            bh = root / "velri-lib" / "include" / "velri_lib" / "backend.h"
            bh.write_text(
                bh.read_text(encoding="utf-8").replace(
                    "} velri_op_kind;",
                    ",\n    VELRI_OP_MYSTERY_FUSED = 16\n} velri_op_kind;",
                ),
                encoding="utf-8",
            )
            errors: list[str] = []
            arch.check_velri_lib_boundaries(errors, root)
            self.assertTrue(any("[impure-ops]" in e and "VELRI_OP_MYSTERY_FUSED" in e for e in errors), errors)

    def test_velri_core_has_wildcard_rejected(self) -> None:
        for macro in ("VELRI_CORE_HAS_CPU", "VELRI_CORE_HAS_METAL", "VELRI_CORE_HAS_VULKAN"):
            with self.subTest(macro=macro), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _make_clean_repo(root)
                _write(root / "velri-lib" / "src" / "core" / "core.c", f"#ifdef {macro}\nint x;\n#endif\n")
                errors: list[str] = []
                arch.check_velri_lib_boundaries(errors, root)
                self.assertTrue(any("[backend-leak]" in e for e in errors), errors)

    def test_backend_name_literals_rejected_in_engine_and_core(self) -> None:
        for name in ("cpu", "vulkan", "metal", "cuda"):
            with self.subTest(backend=name), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _make_clean_repo(root)
                _write(
                    root / "src" / "runtime" / "eng.c",
                    f'#include "velri/velri.h"\nconst char *f(void) {{ return "{name}"; }}\n',
                )
                errors: list[str] = []
                arch.check_velri_engine_boundaries(errors, root)
                self.assertTrue(any("[engine-leak]" in e for e in errors), errors)

    def test_comments_do_not_false_positive(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(
                root / "src" / "runtime" / "eng.c",
                '/* mentions "cpu", "vulkan", "metal", "cuda", VELRI_CORE_HAS_FOO */\n'
                '// "cuda" in line comment\n'
                '#include "velri/velri.h"\nint velri_api(void) { return 0; }\n',
            )
            errors: list[str] = []
            arch.check_velri_engine_boundaries(errors, root)
            self.assertEqual(errors, [])

    def test_cross_backend_include_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(
                root / "velri-lib" / "src" / "backend" / "alpha" / "dispatch.c",
                '#include "../backend/beta/backend.h"\n',
            )
            errors: list[str] = []
            arch.check_velri_lib_boundaries(errors, root)
            self.assertTrue(any("[cross-backend]" in e for e in errors), errors)

    def test_app_boundary_violation_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(root / "apps" / "cli" / "main.c", '#include "velri_lib/velri_lib.h"\n')
            errors: list[str] = []
            arch.check_velri_engine_boundaries(errors, root)
            self.assertTrue(any("[app-boundary]" in e for e in errors), errors)

    def test_backend_private_core_include_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(
                root / "velri-lib" / "src" / "backend" / "alpha" / "backend.h",
                '#include "core_internal.h"\n',
            )
            errors: list[str] = []
            arch.check_velri_lib_boundaries(errors, root)
            self.assertTrue(any("[backend-private-inc]" in e for e in errors), errors)

    def test_real_repo_passes(self) -> None:
        errors: list[str] = []
        arch.check_velri_lib_boundaries(errors, REPO_ROOT)
        arch.check_velri_engine_boundaries(errors, REPO_ROOT)
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
