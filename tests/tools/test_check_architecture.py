#!/usr/bin/env python3
"""Unit tests for tools/check_architecture.py boundary enforcement."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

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
    _write(vl / "src" / "math" / "math_constants.h", "#define VELRI_MATH_ONE 1.0f\n")

    for be in ("alpha", "beta"):
        bdir = vl / "src" / "backend" / be
        _write(bdir / "CMakeLists.txt", "set(SRCS device.c memory.c pipeline.c lowering.c dispatch.c k.comp)\n")
        for req in ("backend.h", "device.c", "memory.c", "pipeline.c", "lowering.c", "dispatch.c"):
            _write(bdir / req, f"/* {be}/{req} */\n")
        _write(bdir / "kernels" / "k.comp", '#include "math_constants.h"\nvoid main() {}\n')

    _write(root / "CMakeLists.txt", "add_library(velri_engine src/runtime/eng.c)\n")
    _write(root / "include" / "velri" / "velri.h", "int velri_api(void);\n")
    for mod in ("platform", "util", "json", "blocks", "config", "formats", "models", "runtime"):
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

    def test_project_module_boundaries(self) -> None:
        cases = (
            ("apps/cli/main.c", "velri/json.h", "app-boundary"),
            ("apps/cli/main.c", "../../src/runtime/runtime_internal.h", "app-boundary"),
            ("apps/cli/main.c", "../../velri-lib/include/velri_lib/graph.h", "app-boundary"),
            ("src/config/a.h", "runtime/runtime_internal.h", "runtime-private"),
            ("src/models/a.h", "../runtime/runtime_internal.h", "runtime-private"),
            ("src/formats/alpha/a.h", "formats/beta/b.h", "format-private"),
            ("src/formats/alpha/a.h", "../beta/b.h", "format-private"),
            ("src/runtime/eng.c", "formats/beta/b.h", "format-private"),
            ("velri-lib/src/ops/a.h", "../../../src/models/arch_registry.h", "lib-engine"),
            ("velri-lib/src/backend/alpha/backend.h", "velri/velri.h", "lib-engine"),
        )
        for source, inc, tag in cases:
            with self.subTest(source=source, inc=inc), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _make_clean_repo(root)
                _write(root / source, f'#include "{inc}"\n')
                errors: list[str] = []
                arch.check_velri_lib_boundaries(errors, root)
                arch.check_velri_engine_boundaries(errors, root)
                self.assertTrue(any(f"[{tag}] {source}:" in e for e in errors), errors)

    def test_project_module_contracts_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(root / "src/formats/alpha/a.h",
                   '#include "formats/alpha/b.h"\n#include "../format.h"\n')
            _write(root / "src/runtime/eng.c",
                   '#include "formats/format.h"\n#include "runtime/runtime_internal.h"\n')
            _write(root / "velri-lib/src/ops/a.h", '#include "../core/util_internal.h"\n')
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
        for inc in ("velri_lib/velri_lib.h", "blocks/blocks.h"):
            with self.subTest(inc=inc), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _make_clean_repo(root)
                _write(root / "apps" / "cli" / "main.c", f'#include "{inc}"\n')
                errors: list[str] = []
                arch.check_velri_engine_boundaries(errors, root)
                self.assertTrue(any("[app-boundary]" in e for e in errors), errors)

    def test_backend_private_core_include_rejected(self) -> None:
        for inc in (
            "core_internal.h",
            "util_internal.h",
            "builder_internal.h",
            "../../core/core_internal.h",
            "../ops/ops_internal.h",
            "../../plan/plan_internal.h",
            "../../runtime/runtime_internal.h",
        ):
            with self.subTest(inc=inc), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _make_clean_repo(root)
                _write(
                    root / "velri-lib" / "src" / "backend" / "alpha" / "backend.h",
                    f'#include "{inc}"\n',
                )
                errors: list[str] = []
                arch.check_velri_lib_boundaries(errors, root)
                self.assertTrue(any("[backend-private-inc]" in e for e in errors), errors)

    def test_backend_dynamic_core_internal_header_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(root / "velri-lib" / "src" / "graph" / "graph_internal.h", "/* private */\n")
            _write(
                root / "velri-lib" / "src" / "backend" / "alpha" / "dispatch.c",
                '#include "../../graph/graph_internal.h"\n',
            )
            errors: list[str] = []
            arch.check_velri_lib_boundaries(errors, root)
            self.assertTrue(any("[backend-private-inc]" in e for e in errors), errors)

    def test_core_and_public_reject_backend_ext_headers(self) -> None:
        targets = (
            ("velri-lib/src/core/core.c", "velri_lib/backend_vulkan_ext.h"),
            ("velri-lib/src/core/core.c", "velri_lib/backend_cpu_ext.h"),
            ("velri-lib/include/velri_lib/velri_lib.h", "velri_lib/backend_alpha_ext.h"),
        )
        for rel_file, inc in targets:
            with self.subTest(file=rel_file, inc=inc), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _make_clean_repo(root)
                _write(root / rel_file, f'#include "{inc}"\n')
                errors: list[str] = []
                arch.check_velri_lib_boundaries(errors, root)
                self.assertTrue(any("[illegal-include]" in e for e in errors), errors)

    def test_cross_backend_ext_header_rejected_and_own_ext_allowed(self) -> None:
        for inc in ("velri_lib/backend_beta_ext.h", "velri_lib/backend_vulkan_ext.h"):
            with self.subTest(inc=inc), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _make_clean_repo(root)
                _write(
                    root / "velri-lib" / "src" / "backend" / "alpha" / "backend.h",
                    f'#include "{inc}"\n',
                )
                errors: list[str] = []
                arch.check_velri_lib_boundaries(errors, root)
                self.assertTrue(any("[cross-backend]" in e for e in errors), errors)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(
                root / "velri-lib" / "src" / "backend" / "alpha" / "backend.h",
                '#include "velri_lib/backend_alpha_ext.h"\n',
            )
            errors = []
            arch.check_velri_lib_boundaries(errors, root)
            self.assertEqual(errors, [])

    def test_engine_generic_dirs_reject_backend_ext_and_core_private_headers(self) -> None:
        cases = (
            ("include/velri/velri.h", '#include "velri_lib/backend_vulkan_ext.h"\n'),
            ("src/runtime/eng.c", '#include "velri_lib/backend_cpu_ext.h"\n'),
            ("src/runtime/eng.c", '#include "util_internal.h"\n'),
            ("src/runtime/eng.c", '#include "builder_internal.h"\n'),
            ("src/runtime/eng.c", '#include "runtime_internal.h"\n'),
            ("src/runtime/eng.c", '#include "../../velri-lib/src/core/core_internal.h"\n'),
            ("src/runtime/eng.c", '#include "../../core/core_internal.h"\n'),
        )
        for rel_file, body in cases:
            with self.subTest(file=rel_file, body=body.strip()), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _make_clean_repo(root)
                _write(root / rel_file, body)
                errors: list[str] = []
                arch.check_velri_engine_boundaries(errors, root)
                self.assertTrue(any("[engine-private-inc]" in e for e in errors), errors)

        # Engine's own src/runtime/runtime_internal.h remains allowed.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(root / "src" / "runtime" / "eng.c", '#include "runtime/runtime_internal.h"\n')
            errors = []
            arch.check_velri_engine_boundaries(errors, root)
            self.assertEqual(errors, [])

        # Format-owned custom-op plugin may include backend_*_ext.h ONLY inside a live
        # `#if ... __has_include(<same header>)` guard block.
        valid_format_cases = (
            (
                "direct_guard",
                "#if __has_include(<velri_lib/backend_cpu_ext.h>)\n"
                "#include <velri_lib/backend_cpu_ext.h>\n"
                "#endif\n",
            ),
            (
                "conjunct_and_nested_ifdef",
                "#if VELRI_HAS_SPIRV && __has_include(<velri_lib/backend_vulkan_ext.h>)\n"
                "#ifdef EXTRA_FLAG\n"
                "#else\n"
                "#include <velri_lib/backend_vulkan_ext.h>\n"
                "#endif\n"
                "#endif\n",
            ),
            (
                "elif_guard_and_line_continuation",
                "#if 0\n"
                "#elif FOO && \\\n"
                "    __has_include(\"velri_lib/backend_cpu_ext.h\")\n"
                "#include \"velri_lib/backend_cpu_ext.h\"\n"
                "#endif\n",
            ),
        )
        for label, src in valid_format_cases:
            with self.subTest(valid_format=label), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _make_clean_repo(root)
                _write(
                    root / "CMakeLists.txt",
                    "add_library(velri_engine src/runtime/eng.c src/formats/fmt_ext.c)\n",
                )
                _write(root / "src" / "formats" / "fmt_ext.c", src)
                errors = []
                arch.check_velri_engine_boundaries(errors, root)
                self.assertEqual(errors, [])

        invalid_format_cases = (
            (
                "unconditional",
                "#include <velri_lib/backend_cpu_ext.h>\n",
            ),
            (
                "unconditional_elsewhere_after_guarded_block",
                "#if __has_include(<velri_lib/backend_cpu_ext.h>)\n"
                "#define HAS_CPU_EXT 1\n"
                "#endif\n"
                "#include <velri_lib/backend_cpu_ext.h>\n",
            ),
            (
                "unconditional_before_guarded_block",
                "#include <velri_lib/backend_cpu_ext.h>\n"
                "#if __has_include(<velri_lib/backend_cpu_ext.h>)\n"
                "#endif\n",
            ),
            (
                "in_else_branch",
                "#if __has_include(<velri_lib/backend_cpu_ext.h>)\n"
                "#define HAS_CPU_EXT 1\n"
                "#else\n"
                "#include <velri_lib/backend_cpu_ext.h>\n"
                "#endif\n",
            ),
            (
                "in_elif_without_guard",
                "#if __has_include(<velri_lib/backend_cpu_ext.h>)\n"
                "#elif OTHER\n"
                "#include <velri_lib/backend_cpu_ext.h>\n"
                "#endif\n",
            ),
            (
                "different_header_guard",
                "#if __has_include(<velri_lib/backend_vulkan_ext.h>)\n"
                "#include <velri_lib/backend_cpu_ext.h>\n"
                "#endif\n",
            ),
            (
                "negated_guard",
                "#if !__has_include(<velri_lib/backend_cpu_ext.h>)\n"
                "#include <velri_lib/backend_cpu_ext.h>\n"
                "#endif\n",
            ),
            (
                "or_bypassed_guard",
                "#if 1 || __has_include(<velri_lib/backend_cpu_ext.h>)\n"
                "#include <velri_lib/backend_cpu_ext.h>\n"
                "#endif\n",
            ),
            (
                "or_and_precedence_bypass",
                "#if 1 || 1 && __has_include(<velri_lib/backend_cpu_ext.h>)\n"
                "#include <velri_lib/backend_cpu_ext.h>\n"
                "#endif\n",
            ),
            (
                "mismatched_delimiters",
                "#if __has_include(\"velri_lib/backend_cpu_ext.h\")\n"
                "#include <velri_lib/backend_cpu_ext.h>\n"
                "#endif\n",
            ),
        )
        for label, src in invalid_format_cases:
            with self.subTest(invalid_format=label), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _make_clean_repo(root)
                _write(
                    root / "CMakeLists.txt",
                    "add_library(velri_engine src/runtime/eng.c src/formats/fmt_ext.c)\n",
                )
                _write(root / "src" / "formats" / "fmt_ext.c", src)
                errors = []
                arch.check_velri_engine_boundaries(errors, root)
                self.assertTrue(any("[engine-private-inc]" in e for e in errors), (label, errors))

        # Outside src/formats/, even a properly guarded __has_include must be rejected.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(
                root / "src" / "runtime" / "eng.c",
                "#if __has_include(<velri_lib/backend_cpu_ext.h>)\n"
                "#include <velri_lib/backend_cpu_ext.h>\n"
                "#endif\n",
            )
            errors = []
            arch.check_velri_engine_boundaries(errors, root)
            self.assertTrue(any("[engine-private-inc]" in e for e in errors), errors)

    def test_format_brick_discovery_and_orphan_checks(self) -> None:
        # Format brick without format.cmake auto-globs top-level *.c cleanly.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(root / "src" / "formats" / "demo" / "demo.c", "int demo_ok(void) { return 0; }\n")
            errors: list[str] = []
            arch.check_velri_engine_boundaries(errors, root)
            self.assertEqual(errors, [])

        # Format brick with format.cmake checks every .c/.comp/.glsl against format.cmake.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(
                root / "src" / "formats" / "demo" / "format.cmake",
                "target_sources(${VELRI_FORMAT_TARGET} PRIVATE ${VELRI_FORMAT_DIR}/demo.c)\n",
            )
            _write(root / "src" / "formats" / "demo" / "demo.c", "int demo_ok(void) { return 0; }\n")
            errors = []
            arch.check_velri_engine_boundaries(errors, root)
            self.assertEqual(errors, [])

            _write(root / "src" / "formats" / "demo" / "unused.c", "int dead(void) { return 1; }\n")
            errors = []
            arch.check_velri_engine_boundaries(errors, root)
            self.assertTrue(any("[orphan-engine-source]" in e and "unused.c" in e for e in errors), errors)

        # Format brick test_*.c referenced from tests.cmake passes (with or without format.cmake),
        # while referencing test_*.c in format.cmake or leaving it unreferenced is flagged.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(root / "src" / "formats" / "demo" / "demo.c", "int demo_ok(void) { return 0; }\n")
            _write(
                root / "src" / "formats" / "demo" / "test_demo.c",
                "int main(void) { return 0; }\n",
            )
            # Without tests.cmake reference, test_demo.c is flagged as an orphan.
            errors = []
            arch.check_velri_engine_boundaries(errors, root)
            self.assertTrue(any("[orphan-engine-source]" in e and "test_demo.c" in e for e in errors), errors)

            # Adding tests.cmake referencing test_demo.c passes cleanly (auto-glob excludes test_*.c).
            _write(
                root / "src" / "formats" / "demo" / "tests.cmake",
                "add_executable(test_demo ${VELRI_FORMAT_DIR}/test_demo.c)\n",
            )
            errors = []
            arch.check_velri_engine_boundaries(errors, root)
            self.assertEqual(errors, [])

            # With format.cmake referencing demo.c and tests.cmake referencing test_demo.c -> passes.
            _write(
                root / "src" / "formats" / "demo" / "format.cmake",
                "target_sources(${VELRI_FORMAT_TARGET} PRIVATE ${VELRI_FORMAT_DIR}/demo.c)\n",
            )
            errors = []
            arch.check_velri_engine_boundaries(errors, root)
            self.assertEqual(errors, [])

            # Compiling test_demo.c via format.cmake into the engine MUST be flagged.
            _write(
                root / "src" / "formats" / "demo" / "format.cmake",
                "target_sources(${VELRI_FORMAT_TARGET} PRIVATE "
                "${VELRI_FORMAT_DIR}/demo.c ${VELRI_FORMAT_DIR}/test_demo.c)\n",
            )
            errors = []
            arch.check_velri_engine_boundaries(errors, root)
            self.assertTrue(any("[test-in-engine]" in e and "test_demo.c" in e for e in errors), errors)

        # A test_*.c placed directly under engine src/ is also flagged as [test-in-engine].
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(root / "src" / "runtime" / "test_leak.c", "int main(void) { return 0; }\n")
            _write(root / "CMakeLists.txt", "add_library(velri_engine src/runtime/eng.c src/runtime/test_leak.c)\n")
            errors = []
            arch.check_velri_engine_boundaries(errors, root)
            self.assertTrue(any("[test-in-engine]" in e and "test_leak.c" in e for e in errors), errors)

    def test_velri_lib_forbids_blocks_layers_and_model_api(self) -> None:
        for rel_path in (
            "velri-lib/src/blocks/mlp.c",
            "velri-lib/src/layers/pre_norm.c",
            "velri-lib/include/velri_lib/blocks.h",
        ):
            with self.subTest(path=rel_path), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _make_clean_repo(root)
                _write(root / rel_path, "/* forbidden */\n")
                errors: list[str] = []
                arch.check_velri_lib_boundaries(errors, root)
                self.assertTrue(any("[forbidden-lib-layer]" in e for e in errors), errors)

        bad_header_snippets = (
            "velri_tensor velri_b_weight(velri_builder *b, const char *name, int dtype);\n",
            "velri_tensor velri_b_state_ex(\n    velri_builder *b,\n    const char *name,\n    int dtype);\n",
            "typedef struct velri_manifest { int n; } velri_manifest;\n",
            "velri_tensor velri_block_mlp(velri_builder *b, velri_tensor x);\n",
            "velri_tensor velri_layer_pre_norm(velri_builder *b, velri_tensor x);\n",
            "void velri_b_push_scope(velri_builder *b, const char *seg);\n",
            "typedef int (*velri_placement_resolve_fn)(void *u);\n",
            "typedef int (*velri_custom_linear_fn)(void *u);\n",
        )
        for snippet in bad_header_snippets:
            with self.subTest(snippet=snippet.strip()), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _make_clean_repo(root)
                _write(root / "velri-lib" / "include" / "velri_lib" / "builder.h", snippet)
                errors = []
                arch.check_velri_lib_boundaries(errors, root)
                self.assertTrue(any("[lib-model-leak]" in e for e in errors), errors)

    def test_engine_blocks_boundaries(self) -> None:
        # Engine blocks may include own headers, C stdlib, and public velri_lib/* headers.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(root / "CMakeLists.txt", "add_library(velri_engine src/runtime/eng.c src/blocks/b.c)\n")
            _write(
                root / "src" / "blocks" / "b.c",
                '#include "blocks/blocks.h"\n#include <velri_lib/velri_lib.h>\n#include <stdint.h>\nint ok(void) { return 0; }\n',
            )
            errors: list[str] = []
            arch.check_velri_engine_boundaries(errors, root)
            self.assertEqual(errors, [])

        # Engine blocks must reject backend names.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(root / "CMakeLists.txt", "add_library(velri_engine src/runtime/eng.c src/blocks/b.c)\n")
            _write(root / "src" / "blocks" / "b.c", 'const char *bad(void) { return "vulkan"; }\n')
            errors = []
            arch.check_velri_engine_boundaries(errors, root)
            self.assertTrue(any("[engine-leak]" in e for e in errors), errors)

        # Engine blocks must reject private velri-lib headers and non-blocks engine headers.
        bad_includes = (
            ('#include "builder_internal.h"\n', "[engine-private-inc]"),
            ('#include <velri_lib/backend_cpu_ext.h>\n', "[engine-private-inc]"),
            ('#include "models/layers.h"\n', "[blocks-boundary]"),
            ('#include "velri/velri.h"\n', "[blocks-boundary]"),
            ('#include <velri/velri.h>\n', "[blocks-boundary]"),
        )
        for inc_line, expected_tag in bad_includes:
            with self.subTest(inc=inc_line.strip()), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _make_clean_repo(root)
                _write(root / "CMakeLists.txt", "add_library(velri_engine src/runtime/eng.c src/blocks/b.c)\n")
                _write(root / "src" / "blocks" / "b.c", inc_line)
                errors = []
                arch.check_velri_engine_boundaries(errors, root)
                self.assertTrue(any(expected_tag in e for e in errors), errors)

    def test_velri_lib_model_leak_all_generic_dirs_tests_and_tools(self) -> None:
        # Rule 5a: VELRI_LIB_MODEL_LEAK_PATTERNS apply to all velri-lib generic dirs
        # (src/{platform,core,ops,graph,plan,runtime,math}), tests, and tools — matching
        # code identifiers, not English prose.
        violation_cases = (
            ("velri-lib/src/platform/p.c", "typedef struct velri_manifest { int n; } velri_manifest;\n", "p.c"),
            ("velri-lib/src/core/core.c", "void f(void) { velri_block_mlp(); }\n", None),
            ("velri-lib/src/ops/o.c", "void f(void) { velri_layer_pre_norm(); }\n", "o.c"),
            ("velri-lib/src/graph/g.c", "void f(void) { velri_b_push_scope(); }\n", "g.c"),
            ("velri-lib/src/plan/pl.c", "typedef int (*velri_placement_resolve_fn)(void *u);\n", "pl.c"),
            ("velri-lib/src/runtime/r.c", "typedef int (*velri_custom_linear_fn)(void *u);\n", "r.c"),
            ("velri-lib/src/math/math_constants.h", "#define velri_block_helper 1\n", None),
            ("velri-lib/tests/t.c", "void f(velri_model_builder *mb) { (void)mb; }\n", None),
            ("velri-lib/tools/bench.c", "void f(void) { velri_b_weight_shared(); }\n", None),
        )
        for rel_file, body, extra_cmake_src in violation_cases:
            with self.subTest(file=rel_file), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _make_clean_repo(root)
                if extra_cmake_src is not None:
                    _write(root / "velri-lib" / "CMakeLists.txt", f"set(SRCS core.c {extra_cmake_src})\n")
                _write(root / rel_file, body)
                errors: list[str] = []
                arch.check_velri_lib_boundaries(errors, root)
                self.assertTrue(any("[lib-model-leak]" in e and rel_file in e for e in errors), errors)

        # Clean tree with English prose ("CMake manifest", "out of scope", "scope for") in
        # comments, string literals, and docs must pass cleanly.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(
                root / "velri-lib" / "src" / "core" / "core.c",
                '/* CMake manifest; out of scope for core; block and layer prose */\n'
                'const char *msg(void) { return "CMake manifest out of scope for velri_block_mlp"; }\n',
            )
            _write(
                root / "velri-lib" / "tests" / "t.c",
                '// CMake manifest and scope for test helpers\nint main(void) { return 0; }\n',
            )
            _write(
                root / "velri-lib" / "docs" / "EN" / "kernels.md",
                "CMake manifest and scope for kernel authoring; out of scope.\n",
            )
            errors = []
            arch.check_velri_lib_boundaries(errors, root)
            self.assertEqual(errors, [])

    def test_velri_lib_src_subdir_allowlist(self) -> None:
        # Rule 5b: reject any velri-lib/src/* subdirectory outside
        # {platform,core,ops,graph,plan,runtime,math,backend}.
        for bad_dir in ("blocks", "layers", "models", "extras"):
            with self.subTest(bad_dir=bad_dir), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _make_clean_repo(root)
                (root / "velri-lib" / "src" / bad_dir).mkdir(parents=True, exist_ok=True)
                errors: list[str] = []
                arch.check_velri_lib_boundaries(errors, root)
                self.assertTrue(
                    any("[forbidden-lib-layer]" in e and bad_dir in e for e in errors), errors
                )

        # Clean tree with all 8 allowed velri-lib/src/* subdirectories passes.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            for allowed in arch.ALLOWED_VELRI_LIB_SRC_DIRS:
                (root / "velri-lib" / "src" / allowed).mkdir(parents=True, exist_ok=True)
            errors = []
            arch.check_velri_lib_boundaries(errors, root)
            self.assertEqual(errors, [])

    def test_velri_lib_builder_and_region_forbid_char_params(self) -> None:
        # Rule 5c: no char-typed parameter (char *, const char *, char name[], etc.)
        # in any velri_b_\w+( / velri_region_\w+( declaration under velri-lib/include/velri_lib/.
        bad_decls = (
            "velri_tensor velri_b_weight(velri_builder *b, const char *name, int dtype);\n",
            "velri_tensor velri_b_foo(velri_builder *b, char *name);\n",
            "velri_tensor velri_b_bar(velri_builder *b, char const *tag, int x);\n",
            "velri_tensor velri_b_baz(velri_builder *b, char name[]);\n",
            "velri_tensor velri_b_qux(velri_builder *b, const char name[64]);\n",
            "velri_tensor velri_b_ch(velri_builder *b, char c);\n",
            "velri_tensor velri_b_cb(velri_builder *b, int (*fn)(const char *s));\n",
            "velri_tensor velri_region_sdpa(\n    velri_builder *b,\n    const char *label);\n",
            "velri_tensor velri_region_custom(velri_builder *b, char *name);\n",
            "velri_tensor velri_region_arr(velri_builder *b, char tag[]);\n",
        )
        for decl in bad_decls:
            with self.subTest(decl=decl.strip()), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _make_clean_repo(root)
                _write(root / "velri-lib" / "include" / "velri_lib" / "builder.h", decl)
                errors: list[str] = []
                arch.check_velri_lib_boundaries(errors, root)
                self.assertTrue(any("[lib-model-leak]" in e for e in errors), errors)

        # Clean tree: numeric logical_id, identifiers containing "char" as substring,
        # and comments mentioning const char * must pass cleanly.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(
                root / "velri-lib" / "include" / "velri_lib" / "builder.h",
                "/* Previously took const char *name; now uses uint64_t logical_id. */\n"
                "velri_tensor velri_b_weight(velri_builder *b, uint64_t logical_id, size_t char_count);\n"
                "velri_tensor velri_region_sdpa(velri_builder *b, /* const char *old */ int mode);\n",
            )
            errors = []
            arch.check_velri_lib_boundaries(errors, root)
            self.assertEqual(errors, [])

    def test_shader_orphan_and_glsl_include_checks(self) -> None:
        # (a) Orphan .comp and .glsl in velri-lib/src/backend/ are rejected.
        for dead_name in ("orphan.comp", "orphan.glsl"):
            with self.subTest(lib_orphan=dead_name), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _make_clean_repo(root)
                _write(root / "velri-lib" / "src" / "backend" / "alpha" / "kernels" / dead_name, "void f() {}\n")
                errors: list[str] = []
                arch.check_velri_lib_boundaries(errors, root)
                self.assertTrue(any("[orphan-shader]" in e and dead_name in e for e in errors), errors)

        # (b) Helper .glsl included via `#include "helper.glsl"` from another shader is accepted.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            kdir = root / "velri-lib" / "src" / "backend" / "alpha" / "kernels"
            _write(kdir / "helper.glsl", "float helper_fn(float x) { return x; }\n")
            _write(kdir / "k.comp", '#include "helper.glsl"\nvoid main() {}\n')
            errors = []
            arch.check_velri_lib_boundaries(errors, root)
            self.assertEqual(errors, [])

        # (c) Format brick .comp/.glsl orphan detection and #include acceptance.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            fdir = root / "src" / "formats" / "demo"
            _write(
                fdir / "format.cmake",
                "target_sources(${VELRI_FORMAT_TARGET} PRIVATE ${VELRI_FORMAT_DIR}/demo.c)\n"
                "set(_sh ${VELRI_FORMAT_DIR}/kernels/demo.comp)\n",
            )
            _write(fdir / "demo.c", "int demo_ok(void) { return 0; }\n")
            _write(fdir / "kernels" / "demo.comp", '#include "demo_helper.glsl"\nvoid main() {}\n')
            _write(fdir / "kernels" / "demo_helper.glsl", "float h(float x) { return x; }\n")
            errors = []
            arch.check_velri_engine_boundaries(errors, root)
            self.assertEqual(errors, [])

            for dead_name in ("unused.comp", "unused.glsl"):
                with self.subTest(fmt_orphan=dead_name):
                    _write(fdir / "kernels" / dead_name, "void dead() {}\n")
                    errors = []
                    arch.check_velri_engine_boundaries(errors, root)
                    self.assertTrue(
                        any("[orphan-engine-source]" in e and dead_name in e for e in errors),
                        errors,
                    )
                    (fdir / "kernels" / dead_name).unlink()

    def test_shared_math_purity_catches_gpu_and_cpu_simd(self) -> None:
        impure_snippets = (
            ("coopmat", "coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> m;\n"),
            ("coopmat_ext", "#extension GL_KHR_cooperative_matrix : require\n"),
            ("shared", "shared float smem[64];\n"),
            ("subgroup_fn", "float s = subgroupAdd(x);\n"),
            ("subgroup_builtin", "uint lane = gl_SubgroupInvocationID;\n"),
            ("vk_ident", "uint vk_foo = 0u;\n"),
            ("m256_type", "__m256 v;\n"),
            ("mm256_intrinsic", "v = _mm256_add_ps(a, b);\n"),
            ("avx_macro", "#ifdef __AVX2__\n#endif\n"),
            ("immintrin", "#include <immintrin.h>\n"),
            ("arm_neon", "#include <arm_neon.h>\n"),
            ("riscv_vector", "#include <riscv_vector.h>\n"),
            ("cpu_ident", "float helper_cpu(float x) { return x; }\n"),
        )
        for label, snippet in impure_snippets:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _make_clean_repo(root)
                _write(root / "velri-lib" / "src" / "math" / "bad.h", snippet)
                errors: list[str] = []
                arch.check_velri_lib_boundaries(errors, root)
                self.assertTrue(any("[impure-math]" in e for e in errors), (label, errors))

    def test_legacy_slang_artifacts_rejected(self) -> None:
        # Leftover velri-lib/src/math/slang/ directory is rejected.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            (root / "velri-lib" / "src" / "math" / "slang").mkdir(parents=True, exist_ok=True)
            errors: list[str] = []
            arch.check_velri_lib_boundaries(errors, root)
            self.assertTrue(any("[legacy-layout]" in e and "math/slang" in e for e in errors), errors)

        # Leftover .slang file anywhere under velri-lib/src/ is rejected.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(root / "velri-lib" / "src" / "backend" / "alpha" / "kernels" / "old.slang", "void main() {}\n")
            errors = []
            arch.check_velri_lib_boundaries(errors, root)
            self.assertTrue(any("[legacy-shader]" in e and "old.slang" in e for e in errors), errors)

        # Leftover .slang file anywhere under src/ is rejected.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(root / "src" / "formats" / "demo" / "kernels" / "old.slang", "void main() {}\n")
            errors = []
            arch.check_velri_engine_boundaries(errors, root)
            self.assertTrue(any("[legacy-shader]" in e and "old.slang" in e for e in errors), errors)

        # Missing velri-lib/src/math/math_constants.h is rejected.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            (root / "velri-lib" / "src" / "math" / "math_constants.h").unlink()
            errors = []
            arch.check_velri_lib_boundaries(errors, root)
            self.assertTrue(any("[missing-layer]" in e and "math_constants.h" in e for e in errors), errors)

    def test_tokenizer_forbids_formats_includes(self) -> None:
        # Tokenizer subsystem (src/tokenizer/) must never include src/formats/ headers
        # (dependency direction is formats -> tokenizer, never the reverse).
        bad_cases = (
            ("src/tokenizer/tok.c", '#include "formats/format.h"\n'),
            ("src/tokenizer/tok.c", "#include <formats/format.h>\n"),
            ("src/tokenizer/tok.c", '#include "../formats/format.h"\n'),
            ("src/tokenizer/formats/hf.c", '#include "../../formats/vtq/vtq_internal.h"\n'),
            ("src/tokenizer/tokenizer_internal.h", '#include "formats/format.h"\n'),
        )
        for rel_file, body in bad_cases:
            with self.subTest(file=rel_file, body=body.strip()), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                _make_clean_repo(root)
                cmake_srcs = "src/runtime/eng.c"
                if rel_file.endswith(".c"):
                    cmake_srcs += f" {rel_file}"
                _write(root / "CMakeLists.txt", f"add_library(velri_engine {cmake_srcs})\n")
                _write(root / rel_file, body)
                errors: list[str] = []
                arch.check_velri_engine_boundaries(errors, root)
                self.assertTrue(
                    any("[tokenizer-boundary]" in e and rel_file in e for e in errors),
                    errors,
                )

        # Clean tree: tokenizer may include its own tokenizer/formats/* headers,
        # and src/formats/ may include tokenizer/tokenizer_source.h.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_clean_repo(root)
            _write(
                root / "CMakeLists.txt",
                "add_library(velri_engine src/runtime/eng.c src/tokenizer/tok.c)\n",
            )
            _write(
                root / "src" / "tokenizer" / "tok.c",
                '#include "tokenizer/tokenizer_source.h"\n'
                '#include "tokenizer/formats/formats_common.h"\n'
                "int tok_ok(void) { return 0; }\n",
            )
            _write(
                root / "src" / "formats" / "format.h",
                '#include "tokenizer/tokenizer_source.h"\n',
            )
            errors = []
            arch.check_velri_engine_boundaries(errors, root)
            self.assertEqual(errors, [])


class TestRepositoryIntegration(unittest.TestCase):
    def test_real_repo_passes(self) -> None:
        errors: list[str] = []
        arch.check_velri_lib_boundaries(errors, REPO_ROOT)
        arch.check_velri_engine_boundaries(errors, REPO_ROOT)
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
