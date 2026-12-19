#!/usr/bin/env python3
"""Automated architectural boundary verifier for Velri and Velri-lib.

Enforces the invariants documented in AGENTS.md:
  1. Strict layer include / import DAG (no upward or cross-backend includes; engine blocks in
     `src/blocks/` may use only own headers, C stdlib, or public `velri_lib/*` headers).
  2. Zero concrete backend leaks (vulkan / cpu / vk_ / device_hooks / allow_f16_matmul)
     in public headers, velri-lib core/ops/graph/plan/runtime, or Velri engine (including `src/blocks/`).
  3. Zero model concepts in `velri-lib`: only `{platform,core,ops,graph,plan,runtime,math,backend}`
     under `velri-lib/src/`, no `velri_lib/blocks.h`, no `char`-typed parameters in `velri_b_*` /
     `velri_region_*` public declarations, and no model/manifest/scope/block/layer/format-hook
     identifiers in `velri-lib` headers, generic src dirs, tests, or tools.
  4. Pure MatOps + sanctioned `VELRI_OP_CUSTOM` only in `velri_op_kind` (21-op allowlist).
  5. Shared math (`velri-lib/src/math/`) stays hardware-agnostic (C23 + GLSL 460 purity).
  6. Canonical symmetric file layout for every backend brick in `velri-lib/src/backend/<name>/`.
  7. Zero legacy `.slang` files and zero orphaned `.c` / `.comp` / `.glsl` files under `velri-lib/src/` and `src/`.
"""

from __future__ import annotations

import argparse
import posixpath
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CANONICAL_BACKEND_FILES = [
    "CMakeLists.txt",
    "backend.h",
    "device.c",
    "memory.c",
    "pipeline.c",
    "lowering.c",
    "dispatch.c",
]

ALLOWED_OP_KINDS = frozenset({
    "VELRI_OP_LINEAR",
    "VELRI_OP_BATCHED_MATMUL",
    "VELRI_OP_RMSNORM",
    "VELRI_OP_LAYERNORM",
    "VELRI_OP_ROPE",
    "VELRI_OP_ACTIVATION",
    "VELRI_OP_SOFTMAX",
    "VELRI_OP_MASK",
    "VELRI_OP_VEC_AXPBY",
    "VELRI_OP_VEC_MUL",
    "VELRI_OP_FWHT",
    "VELRI_OP_QUANTIZE_ROW",
    "VELRI_OP_GATHER",
    "VELRI_OP_SLICE_READ",
    "VELRI_OP_SLICE_WRITE",
    "VELRI_OP_CONV1D",
    "VELRI_OP_DELTA_RULE",
    "VELRI_OP_TOPK",
    "VELRI_OP_INDEXED_LINEAR",
    "VELRI_OP_AXIS_OP",
    "VELRI_OP_CUSTOM",
})

OP_KIND_ENUM_RE = re.compile(
    r"\btypedef\s+enum(?:\s+\w+)?\s*\{([^}]*)\}\s*velri_op_kind\s*;",
    re.DOTALL,
)
OP_KIND_ITEM_RE = re.compile(r"\b(VELRI_OP_[A-Z0-9_]+)\b")

BACKEND_LEAK_PATTERNS = [
    (re.compile(r"\bVELRI_CORE_HAS_\w+\b"), "hardcoded VELRI_CORE_HAS_* macro"),
    (re.compile(r"\bvelri_device_hooks\b"), "hidden velri_device_hooks backdoor"),
    (re.compile(r"\bvelri_(?:cpu|vulkan|metal|cuda)_device_hooks\b"), "hardcoded backend device_hooks"),
    (re.compile(r"\bvelri_(?:cpu|vulkan|metal|cuda)_backend_vtable\b"), "direct backend vtable reference"),
    (re.compile(r"\bVELRI_PLAN_PACK_CPU_\w+\b"), "CPU-specific weight pack flag"),
    (re.compile(r"\ballow_f16(?:_attention)?_matmul\b"), "Vulkan precision flag in generic layer"),
    (re.compile(r"\bvulkan_requested\b"), "hardcoded vulkan_requested field"),
    (re.compile(r"\bvelri_(?:cpu|vulkan|metal|cuda)_backend_cfg\b"), "hardcoded backend config struct"),
    (re.compile(r"\benable_vulkan\b"), "hardcoded enable_vulkan field"),
    (re.compile(r"\bcpu_threads\b|\bcpu_workers\b|\bcpu_reserve_cores\b|\bcpu_variant\b"), "hardcoded CPU config field"),
    (re.compile(r"\bvelri_cpu_(?:info|variant|resolve_variant|variant_supported)\b"), "CPU-specific symbol in generic API/core"),
    (re.compile(r'"(?:vulkan|cpu|metal|cuda)"'), "hardcoded backend name literal"),
]

SHARED_MATH_FORBIDDEN = [
    (re.compile(r"\bcoopmat\b|\bcoopMat[A-Z]\w*|\bGL_KHR_cooperative_matrix\b"), "GPU CoopMat intrinsic/extension in shared math"),
    (re.compile(r"\bgl_Subgroup\w*|\bsubgroup[A-Z]\w*"), "GPU subgroup intrinsic in shared math"),
    (re.compile(r"\bshared\b"), "GPU shared memory qualifier in shared math"),
    (re.compile(r"\bvk_[a-z0-9_]+\b"), "Vulkan identifier in shared math"),
    (re.compile(r"\b__m(?:128|256|512)[di]?\b|\b_mm(?:256|512)?_\w*|\b__AVX\w*"), "CPU x86 SIMD intrinsic/type in shared math"),
    (re.compile(r"<\s*(?:immintrin|arm_neon|riscv_vector)\.h\s*>"), "CPU ISA intrinsic header in shared math"),
    (re.compile(r"\w*_cpu\b"), "CPU identifier in shared math"),
]

ALLOWED_VELRI_LIB_SRC_DIRS = frozenset({
    "platform",
    "core",
    "ops",
    "graph",
    "plan",
    "runtime",
    "math",
    "backend",
})

VELRI_LIB_MODEL_LEAK_PATTERNS = [
    (re.compile(r"\bvelri_manifest\w*\b"), "model manifest identifier in velri-lib"),
    (re.compile(r"\bVELRI_MANIFEST_\w+\b"), "model manifest constant in velri-lib"),
    (re.compile(r"\bVELRI_BUILDER_MAX_SCOPE_\w+\b"), "builder scope constant in velri-lib"),
    (re.compile(r"\bvelri_model_builder\b|\bvelri_mb_\w+\b"), "engine model builder identifier in velri-lib"),
    (re.compile(r"\bvelri_block_\w+\b"), "model block identifier in velri-lib"),
    (re.compile(r"\bvelri_layer_\w+\b"), "model layer identifier in velri-lib"),
    (re.compile(r"\bvelri_b_(?:push|pop)_(?:scope|layer)\b"), "builder scope/layer identifier in velri-lib"),
    (
        re.compile(r"\bvelri_b_(?:has_manifest|weight_shared|weight_tied|resolve_devices)\b"),
        "manifest/scope builder helper in velri-lib",
    ),
    (re.compile(r"\bvelri_placement_resolve_fn\b"), "placement resolver callback in velri-lib"),
    (
        re.compile(r"\bvelri_custom_(?:linear|gather)_fn\b|\bvelri_b_set_custom_\w+\b"),
        "format hook identifier in velri-lib",
    ),
]

BUILDER_REGION_DECL_RE = re.compile(
    r"\b((?:velri_b_|velri_region_|velri_graph_add_(?:storage|tensor))\w*)\s*\("
)
CHAR_PARAM_RE = re.compile(r"\bchar\b")

INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.MULTILINE)
BACKEND_EXT_HEADER_RE = re.compile(r"(?:^|/)backend_(\w+)_ext\.h$")
PP_DIRECTIVE_RE = re.compile(r"^\s*#\s*([A-Za-z_]\w*)(.*)$")
INCLUDE_REST_RE = re.compile(r'^\s*([<"])([^>"]+)([>"])')
HAS_INCLUDE_ATOM_RE = re.compile(r'^__has_include\s*\(\s*([<"])([^>"]+)([>"])\s*\)$')
_DELIM_CLOSE = {"<": ">", '"': '"'}

CORE_PRIVATE_HEADERS = frozenset({
    "builder_internal.h",
    "core_internal.h",
    "ops_internal.h",
    "plan_internal.h",
    "runtime_internal.h",
    "util_internal.h",
})

BACKEND_PRIVATE_BASENAMES = frozenset({"vk_internal.h", "cpu_internal.h"})


def include_basename(inc: str) -> str:
    return inc.replace("\\", "/").rsplit("/", 1)[-1]


def project_include(source: str, inc: str) -> str:
    """Normalize literal project includes without requiring the target to exist."""
    path = posixpath.normpath(inc.replace("\\", "/"))
    if path.startswith("../"):
        return posixpath.normpath(posixpath.join(posixpath.dirname(source), path))
    if path.startswith("velri/"):
        return "include/" + path
    if path.startswith("velri_lib/"):
        return "velri-lib/include/" + path
    if source.startswith("velri-lib/") and path.startswith(("runtime/", "platform/")):
        return "velri-lib/src/" + path
    if path.startswith(("platform/", "util/", "blocks/", "runtime/", "config/", "models/",
                        "formats/", "json/", "tokenizer/")):
        return "src/" + path
    return path


def collect_core_private_headers(root: Path) -> set[str]:
    vl = root / "velri-lib"
    headers = set(CORE_PRIVATE_HEADERS)
    for sub in ("platform", "core", "ops", "graph", "plan", "runtime"):
        for h in iter_files(vl / "src" / sub, (".h",)):
            if h.name.endswith("_internal.h"):
                headers.add(h.name)
    return headers


C_TOKEN_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|/\*.*?\*/|//[^\n]*',
    re.DOTALL,
)


def strip_c_comments(text: str) -> str:
    def _replace(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok[0] in ('"', "'"):
            return tok
        return "\n" * tok.count("\n") if "\n" in tok else " "

    return C_TOKEN_RE.sub(_replace, text)


def strip_c_comments_and_strings(text: str) -> str:
    def _replace(m: re.Match[str]) -> str:
        tok = m.group(0)
        return "\n" * tok.count("\n") if "\n" in tok else " "

    return C_TOKEN_RE.sub(_replace, text)


def find_char_param_builder_decls(code: str) -> list[str]:
    """Return names of `velri_b_*` / `velri_region_*` decls that take a `char`-typed parameter."""
    hits: list[str] = []
    n = len(code)
    for m in BUILDER_REGION_DECL_RE.finditer(code):
        fn_name = m.group(1)
        # Walk balanced parentheses from the opening '(' of the parameter list.
        i = m.end()
        depth = 1
        while i < n and depth > 0:
            ch = code[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            i += 1
        if depth != 0:
            continue
        params = code[m.end() : i - 1]
        # Skip whitespace after ')' and check for declaration/definition terminator (';' or '{').
        j = i
        while j < n and code[j].isspace():
            j += 1
        if j < n and code[j] in (";", "{") and CHAR_PARAM_RE.search(params):
            hits.append(fn_name)
    return hits


def _strip_outer_parens(expr: str) -> str:
    expr = expr.strip()
    while len(expr) >= 2 and expr[0] == "(" and expr[-1] == ")":
        depth = 0
        in_quote: str | None = None
        wraps_all = True
        i = 0
        n = len(expr)
        while i < n:
            ch = expr[i]
            if in_quote is not None:
                if ch == "\\":
                    i += 2
                    continue
                if ch == in_quote:
                    in_quote = None
            elif ch in ('"', "'"):
                in_quote = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < n - 1:
                    wraps_all = False
                    break
            i += 1
        if not wraps_all or depth != 0:
            break
        expr = expr[1:-1].strip()
    return expr


def extract_has_include_guards(expr: str) -> set[tuple[str, str]]:
    """Return `(delim, header)` pairs guaranteed true by a C `#if`/`#elif` expression."""
    expr = _strip_outer_parens(expr)
    if not expr:
        return set()
    depth = 0
    in_quote: str | None = None
    and_splits: list[int] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if in_quote is not None:
            if ch == "\\":
                i += 2
                continue
            if ch == in_quote:
                in_quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_quote = ch
            i += 1
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0:
            # Any operator with lower precedence than `&&` (`||`, `?:`, `,`) means a
            # conjunct is not guaranteed to have evaluated true.
            if expr[i : i + 2] == "||" or ch in ("?", ","):
                return set()
            if expr[i : i + 2] == "&&":
                and_splits.append(i)
                i += 2
                continue
        i += 1
    if and_splits:
        guards: set[tuple[str, str]] = set()
        start = 0
        for pos in and_splits:
            guards.update(extract_has_include_guards(expr[start:pos]))
            start = pos + 2
        guards.update(extract_has_include_guards(expr[start:]))
        return guards
    m = HAS_INCLUDE_ATOM_RE.fullmatch(expr)
    if m and _DELIM_CLOSE[m.group(1)] == m.group(3):
        return {(m.group(1), m.group(2))}
    return set()


def iter_includes_with_guards(raw_text: str) -> list[tuple[str, str, frozenset[tuple[str, str]]]]:
    """Yield `(delim, header, active_has_include_guards)` for every `#include` directive."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    spliced = re.sub(r"\\\n", "", normalized)
    code = strip_c_comments(spliced)
    stack: list[set[tuple[str, str]]] = []
    results: list[tuple[str, str, frozenset[tuple[str, str]]]] = []
    for line in code.split("\n"):
        m = PP_DIRECTIVE_RE.match(line)
        if not m:
            continue
        directive, rest = m.group(1), m.group(2)
        if directive == "if":
            stack.append(extract_has_include_guards(rest))
        elif directive in ("ifdef", "ifndef"):
            stack.append(set())
        elif directive == "elif":
            if stack:
                stack[-1] = extract_has_include_guards(rest)
            else:
                stack.append(set())
        elif directive in ("elifdef", "elifndef", "else"):
            if stack:
                stack[-1] = set()
        elif directive == "endif":
            if stack:
                stack.pop()
        elif directive == "include":
            im = INCLUDE_REST_RE.match(rest)
            if im and _DELIM_CLOSE[im.group(1)] == im.group(3):
                active = frozenset().union(*stack) if stack else frozenset()
                results.append((im.group(1), im.group(2), active))
    return results


def has_filename_ref(text: str, filename: str) -> bool:
    pat = rf"(?:^|[/\s\"'(]){re.escape(filename)}(?:$|[\s\"')|])"
    return re.search(pat, text, re.MULTILINE) is not None


def rel(path: Path, root: Path = ROOT) -> str:
    return path.relative_to(root).as_posix()


def iter_files(base: Path, exts: tuple[str, ...]) -> list[Path]:
    if not base.exists():
        return []
    return sorted(p for p in base.rglob("*") if p.is_file() and p.suffix in exts)


def check_velri_lib_boundaries(errors: list[str], root: Path = ROOT) -> None:
    vl = root / "velri-lib"

    # 0. velri-lib is graph + backends only: allow only canonical src/* subdirs and forbid legacy blocks.h.
    vl_src = vl / "src"
    if vl_src.is_dir():
        for entry in sorted(vl_src.iterdir()):
            if entry.is_dir() and entry.name not in ALLOWED_VELRI_LIB_SRC_DIRS:
                errors.append(
                    f"[forbidden-lib-layer] {rel(entry, root)}: unexpected velri-lib/src/ "
                    f"subdirectory '{entry.name}' (allowed: {sorted(ALLOWED_VELRI_LIB_SRC_DIRS)})"
                )
    legacy_blocks_h = vl / "include" / "velri_lib" / "blocks.h"
    if legacy_blocks_h.exists():
        errors.append(
            f"[forbidden-lib-layer] {rel(legacy_blocks_h, root)}: legacy velri_lib/blocks.h "
            f"must not exist (use velri_lib/builder.h; blocks belong in engine src/blocks/blocks.h)"
        )

    # 1. Public headers and core/ops/graph/plan/runtime must have zero backend leaks;
    #    public headers must have zero `char`-typed params in `velri_b_*` / `velri_region_*` decls;
    #    and all velri-lib generic dirs, tests, and tools must have zero model identifiers.
    pub_dir = vl / "include" / "velri_lib"
    generic_dirs = [
        pub_dir,
        vl / "src" / "platform",
        vl / "src" / "core",
        vl / "src" / "ops",
        vl / "src" / "graph",
        vl / "src" / "plan",
        vl / "src" / "runtime",
    ]
    for d in generic_dirs:
        for f in iter_files(d, (".c", ".h")):
            raw_text = f.read_text(encoding="utf-8")
            code = strip_c_comments(raw_text)
            for pat, desc in BACKEND_LEAK_PATTERNS:
                if pat.search(code):
                    errors.append(f"[backend-leak] {rel(f, root)}: {desc}")
            if d == pub_dir:
                ident_code = strip_c_comments_and_strings(raw_text)
                for fn_name in find_char_param_builder_decls(ident_code):
                    errors.append(
                        f"[lib-model-leak] {rel(f, root)}: '{fn_name}' declaration takes a "
                        f"`char`-typed parameter in velri-lib public API"
                    )
            for inc in INCLUDE_RE.findall(code):
                target = project_include(rel(f, root), inc)
                if target.startswith(("src/", "include/velri/", "apps/")):
                    errors.append(f"[lib-engine] {rel(f, root)}: includes engine/app header '{inc}'")
                inc_base = include_basename(inc)
                if (
                    "backend/" in inc
                    or inc.startswith("vulkan/")
                    or "/vulkan/" in inc
                    or inc == "backend.h"
                    or inc_base in BACKEND_PRIVATE_BASENAMES
                    or BACKEND_EXT_HEADER_RE.search(inc) is not None
                ):
                    errors.append(f"[illegal-include] {rel(f, root)}: includes '{inc}'")

    model_leak_dirs = [
        pub_dir,
        vl / "src" / "platform",
        vl / "src" / "core",
        vl / "src" / "ops",
        vl / "src" / "graph",
        vl / "src" / "plan",
        vl / "src" / "runtime",
        vl / "src" / "math",
        vl / "tests",
        vl / "tools",
    ]
    for d in model_leak_dirs:
        for f in iter_files(d, (".c", ".h", ".comp", ".glsl")):
            ident_code = strip_c_comments_and_strings(f.read_text(encoding="utf-8"))
            for pat, desc in VELRI_LIB_MODEL_LEAK_PATTERNS:
                if pat.search(ident_code):
                    errors.append(f"[lib-model-leak] {rel(f, root)}: {desc}")

    # 2. Pure MatOps + VELRI_OP_CUSTOM allowlist in velri_op_kind.
    backend_h = vl / "include" / "velri_lib" / "backend.h"
    if backend_h.exists():
        code = strip_c_comments(backend_h.read_text(encoding="utf-8"))
        m = OP_KIND_ENUM_RE.search(code)
        if not m:
            errors.append(f"[impure-ops] {rel(backend_h, root)}: could not locate 'typedef enum {{ ... }} velri_op_kind;'")
        else:
            found_ops = set(OP_KIND_ITEM_RE.findall(m.group(1)))
            for bad_op in sorted(found_ops - ALLOWED_OP_KINDS):
                errors.append(
                    f"[impure-ops] {rel(backend_h, root)}: disallowed op '{bad_op}' in velri_op_kind "
                    f"(not in the 20 pure MatOps + VELRI_OP_CUSTOM allowlist)"
                )
            if not found_ops:
                errors.append(f"[impure-ops] {rel(backend_h, root)}: velri_op_kind enum is empty")

    # 3. Shared math location, purity, and zero legacy Slang files.
    old_slang_dir = vl / "src" / "kernels" / "slang"
    if old_slang_dir.exists():
        errors.append(f"[legacy-layout] {rel(old_slang_dir, root)}: legacy slang directory still exists")
    old_math_slang_dir = vl / "src" / "math" / "slang"
    if old_math_slang_dir.exists():
        errors.append(
            f"[legacy-layout] {rel(old_math_slang_dir, root)}: legacy velri-lib/src/math/slang/ directory still exists (use velri-lib/src/math/)"
        )
    for sf in iter_files(vl / "src", (".slang",)):
        errors.append(f"[legacy-shader] {rel(sf, root)}: leftover .slang file is forbidden")

    math_dir = vl / "src" / "math"
    math_constants = math_dir / "math_constants.h"
    if not math_constants.is_file():
        errors.append(f"[missing-layer] {rel(math_constants, root)}: shared cross-language math header missing")
    else:
        for f in iter_files(math_dir, (".h", ".c", ".comp", ".glsl")):
            code = strip_c_comments(f.read_text(encoding="utf-8"))
            for pat, desc in SHARED_MATH_FORBIDDEN:
                if pat.search(code):
                    errors.append(f"[impure-math] {rel(f, root)}: {desc}")

    # 4. Canonical symmetric backend brick structure + zero cross-backend includes.
    core_private_headers = collect_core_private_headers(root)
    be_root = vl / "src" / "backend"
    backends = sorted(p for p in be_root.iterdir() if p.is_dir()) if be_root.exists() else []
    backend_names = [b.name for b in backends]
    for bdir in backends:
        for req in CANONICAL_BACKEND_FILES:
            if not (bdir / req).is_file():
                errors.append(f"[backend-layout] {rel(bdir, root)}: missing canonical file '{req}'")
        if not (bdir / "kernels").is_dir():
            errors.append(f"[backend-layout] {rel(bdir, root)}: missing canonical directory 'kernels/'")
        other_names = [n for n in backend_names if n != bdir.name]
        for f in iter_files(bdir, (".c", ".h", ".comp", ".glsl")):
            code = strip_c_comments(f.read_text(encoding="utf-8"))
            for inc in INCLUDE_RE.findall(code):
                target = project_include(rel(f, root), inc)
                if target.startswith(("src/", "include/velri/", "apps/")):
                    errors.append(f"[lib-engine] {rel(f, root)}: includes engine/app header '{inc}'")
                inc_base = include_basename(inc)
                if inc_base in core_private_headers:
                    errors.append(f"[backend-private-inc] {rel(f, root)}: backend brick includes core-private header '{inc}'")
                ext_m = BACKEND_EXT_HEADER_RE.search(inc)
                if ext_m and ext_m.group(1) != bdir.name:
                    errors.append(
                        f"[cross-backend] {rel(f, root)}: includes extension header '{inc}' belonging to backend '{ext_m.group(1)}'"
                    )
                for other in other_names:
                    if (
                        f"backend/{other}" in inc
                        or f"../{other}/" in inc
                        or inc.startswith(f"{other}/")
                        or inc_base.startswith(f"{other}_")
                    ):
                        errors.append(f"[cross-backend] {rel(f, root)}: includes '{inc}' from backend '{other}'")

    # 5. Zero orphan .c / .comp / .glsl files inside velri-lib/src/.
    cmake_files = sorted(vl.rglob("CMakeLists.txt"))
    if (vl / "cmake").exists():
        cmake_files += sorted((vl / "cmake").rglob("*.cmake"))
    if (vl / "src").exists():
        cmake_files += sorted((vl / "src").rglob("*.cmake"))
    cmake_texts = ""
    for cm in cmake_files:
        cmake_texts += "\n" + cm.read_text(encoding="utf-8")

    shader_files = iter_files(vl / "src", (".comp", ".glsl"))
    included_shaders: set[str] = set()
    for sf in shader_files:
        code = strip_c_comments(sf.read_text(encoding="utf-8"))
        for inc in INCLUDE_RE.findall(code):
            inc_base = include_basename(inc)
            if inc_base != sf.name:
                included_shaders.add(inc_base)

    for cf in iter_files(vl / "src", (".c",)):
        if not has_filename_ref(cmake_texts, cf.name):
            errors.append(f"[orphan-source] {rel(cf, root)}: not referenced in any velri-lib CMakeLists.txt / .cmake")
    for sf in shader_files:
        if not has_filename_ref(cmake_texts, sf.name) and sf.name not in included_shaders:
            errors.append(f"[orphan-shader] {rel(sf, root)}: not referenced by CMake or included by another shader")


OS_LEAK_HEADERS = (
    "sys/mman.h",
    "sys/stat.h",
    "sys/sysinfo.h",
    "sys/sysctl.h",
    "unistd.h",
    "fcntl.h",
    "windows.h",
    "dlfcn.h",
    "pthread.h",
    "malloc.h",
    "cpuid.h",
    "intrin.h",
)

OS_LEAK_PATTERNS = [
    (re.compile(r"\b_WIN32\b"), "OS macro _WIN32 outside velri-lib/src/platform/"),
    (re.compile(r"\b__linux__\b"), "OS macro __linux__ outside velri-lib/src/platform/"),
    (re.compile(r"\b__APPLE__\b"), "OS macro __APPLE__ outside velri-lib/src/platform/"),
]


def check_velri_engine_boundaries(errors: list[str], root: Path = ROOT) -> None:
    # 1. Public engine header & engine src must not hardcode backend names or private velri-lib internals.
    #    OS-specific headers and platform macros are restricted strictly to velri-lib/src/platform/.
    core_private_headers = collect_core_private_headers(root)
    engine_dirs = [root / "include" / "velri", root / "src"]
    for d in engine_dirs:
        for f in iter_files(d, (".c", ".h")):
            rpath = rel(f, root)
            in_formats = rpath.startswith("src/formats/")
            in_blocks = rpath.startswith("src/blocks/")
            in_tokenizer = rpath.startswith("src/tokenizer/")
            raw_text = f.read_text(encoding="utf-8")
            code = strip_c_comments(raw_text)
            for pat, desc in BACKEND_LEAK_PATTERNS:
                if pat.search(code):
                    errors.append(f"[engine-leak] {rpath}: {desc}")
            for delim, inc, active_guards in iter_includes_with_guards(raw_text):
                inc_base = include_basename(inc)
                target = project_include(rpath, inc)
                if target.startswith("src/runtime/") and not rpath.startswith("src/runtime/"):
                    errors.append(f"[runtime-private] {rpath}: includes runtime detail '{inc}'")
                if target.startswith("src/formats/") and target.count("/") >= 3:
                    owner = target.split("/", 3)[2]
                    if not rpath.startswith(f"src/formats/{owner}/"):
                        errors.append(f"[format-private] {rpath}: includes private format header '{inc}'")
                is_engine_runtime_hdr = target == "src/runtime/runtime_internal.h"
                if (
                    target.startswith("velri-lib/src/") or "velri-lib/src/" in inc
                    or inc == "backend.h"
                    or inc_base in BACKEND_PRIVATE_BASENAMES
                    or (inc_base in core_private_headers and not is_engine_runtime_hdr)
                ):
                    errors.append(f"[engine-private-inc] {rpath}: includes private velri-lib header '{inc}'")
                if BACKEND_EXT_HEADER_RE.search(inc) is not None:
                    if not in_formats or (delim, inc) not in active_guards:
                        errors.append(f"[engine-private-inc] {rpath}: includes brick extension header '{inc}'")
                if inc in OS_LEAK_HEADERS:
                    errors.append(f"[os-leak] {rpath}: OS header '<{inc}>' must live in velri-lib/src/platform/")
                if in_tokenizer:
                    norm_inc = inc.replace("\\", "/")
                    norm_parts = norm_inc.split("/")
                    if (
                        norm_inc.startswith("formats/")
                        or norm_inc == "formats.h"
                        or norm_inc.startswith("runtime/")
                        or (".." in norm_parts and ("formats" in norm_parts or "runtime" in norm_parts))
                    ):
                        errors.append(
                            f"[tokenizer-boundary] {rpath}: tokenizer must not include format "
                            f"header '{inc}' (dependency direction is formats -> tokenizer)"
                        )
                if in_blocks:
                    norm_parts = inc.replace("\\", "/").split("/")
                    has_parent_ref = ".." in norm_parts
                    is_own_hdr = not has_parent_ref and (
                        inc.startswith("blocks/") or inc in ("blocks.h", "internal.h")
                    )
                    is_public_lib_hdr = not has_parent_ref and inc.startswith("velri_lib/")
                    is_stdlib_hdr = (
                        delim == "<"
                        and "/" not in inc
                        and inc not in OS_LEAK_HEADERS
                        and inc != "backend.h"
                        and inc_base not in core_private_headers
                        and inc_base not in BACKEND_PRIVATE_BASENAMES
                    )
                    if not (is_own_hdr or is_public_lib_hdr or is_stdlib_hdr):
                        errors.append(
                            f"[blocks-boundary] {rpath}: engine blocks may only include own headers, "
                            f"C stdlib, or public velri_lib/* headers (got '{inc}')"
                        )
            for pat, desc in OS_LEAK_PATTERNS:
                if pat.search(code):
                    errors.append(f"[os-leak] {rpath}: {desc}")

    # 2. Expected clean engine module layout: src/{util,json,blocks,config,formats,models,runtime}/.
    for req_dir in ("util", "json", "blocks", "config", "formats", "models", "runtime"):
        p = root / "src" / req_dir
        if not p.is_dir():
            errors.append(f"[engine-layout] {rel(p, root)}: missing canonical engine module directory")
    for legacy_dir in ("format", "model"):
        p = root / "src" / legacy_dir
        if p.exists():
            errors.append(f"[engine-layout] {rel(p, root)}: legacy directory still exists")

    # 3. Apps (if present) must only include public include/velri/ headers.
    apps_dir = root / "apps"
    if apps_dir.exists():
        for f in iter_files(apps_dir, (".c", ".h")):
            code = strip_c_comments(f.read_text(encoding="utf-8"))
            for inc in INCLUDE_RE.findall(code):
                if (
                    (target := project_include(rel(f, root), inc)).startswith(("src/", "velri-lib/"))
                    or (target.startswith("include/velri/") and target != "include/velri/velri.h")
                    or BACKEND_EXT_HEADER_RE.search(inc) is not None
                ):
                    errors.append(f"[app-boundary] {rel(f, root)}: app includes internal/lib header '{inc}'")

    # 4. Zero legacy .slang files and zero orphan .c / .comp / .glsl files in src/
    #    (excluding arch/*.c and auto-globbed top-level non-test src/formats/<name>/*.c
    #    when no format.cmake is present). Accept references from per-format tests.cmake
    #    for format tests, and flag any test source (`test_*.c` or under `tests/`)
    #    compiled into the engine.
    for sf in iter_files(root / "src", (".slang",)):
        errors.append(f"[legacy-shader] {rel(sf, root)}: leftover .slang file is forbidden")

    root_cmake = (root / "CMakeLists.txt").read_text(encoding="utf-8")
    format_cmake_cache: dict[Path, tuple[str | None, str | None, set[str]]] = {}
    formats_root = root / "src" / "formats"
    engine_included_shaders: set[str] = set()
    for sf in iter_files(root / "src", (".comp", ".glsl")):
        if not rel(sf, root).startswith("src/formats/"):
            code = strip_c_comments(sf.read_text(encoding="utf-8"))
            for inc in INCLUDE_RE.findall(code):
                inc_base = include_basename(inc)
                if inc_base != sf.name:
                    engine_included_shaders.add(inc_base)

    for cf in iter_files(root / "src", (".c", ".comp", ".glsl")):
        rpath = rel(cf, root)
        if cf.suffix == ".c" and ("models/arch/" in rpath or "model/arch/" in rpath):
            continue
        if rpath.startswith("src/formats/"):
            fmt_rel = cf.relative_to(formats_root)
            if len(fmt_rel.parts) >= 2:
                fmt_dir = formats_root / fmt_rel.parts[0]
                if fmt_dir not in format_cmake_cache:
                    fcmake = fmt_dir / "format.cmake"
                    tcmake = fmt_dir / "tests.cmake"
                    fmt_inc_shaders: set[str] = set()
                    for sf in iter_files(fmt_dir, (".comp", ".glsl")):
                        code = strip_c_comments(sf.read_text(encoding="utf-8"))
                        for inc in INCLUDE_RE.findall(code):
                            inc_base = include_basename(inc)
                            if inc_base != sf.name:
                                fmt_inc_shaders.add(inc_base)
                    format_cmake_cache[fmt_dir] = (
                        fcmake.read_text(encoding="utf-8") if fcmake.is_file() else None,
                        tcmake.read_text(encoding="utf-8") if tcmake.is_file() else None,
                        fmt_inc_shaders,
                    )
                fcmake_text, tcmake_text, fmt_inc_shaders = format_cmake_cache[fmt_dir]
                is_test_src = cf.suffix == ".c" and (
                    cf.name.startswith("test_") or "tests" in fmt_rel.parts[1:-1]
                )
                in_fcmake = fcmake_text is not None and has_filename_ref(fcmake_text, cf.name)
                in_tcmake = tcmake_text is not None and has_filename_ref(tcmake_text, cf.name)
                in_shader_inc = cf.suffix in (".comp", ".glsl") and cf.name in fmt_inc_shaders
                if is_test_src:
                    if in_fcmake:
                        errors.append(
                            f"[test-in-engine] {rpath}: test source must not be referenced in "
                            f"{rel(fmt_dir / 'format.cmake', root)} (reference only from tests.cmake)"
                        )
                    elif not in_tcmake:
                        errors.append(
                            f"[orphan-engine-source] {rpath}: test source not referenced in "
                            f"{rel(fmt_dir / 'tests.cmake', root)}"
                        )
                    continue
                if fcmake_text is not None:
                    if not in_fcmake and not in_tcmake and not in_shader_inc:
                        errors.append(
                            f"[orphan-engine-source] {rpath}: not referenced in "
                            f"{rel(fmt_dir / 'format.cmake', root)} or tests.cmake"
                        )
                    continue
                if cf.suffix == ".c" and len(fmt_rel.parts) == 2:
                    continue
                if in_tcmake:
                    continue
                errors.append(
                    f"[orphan-engine-source] {rpath}: nested source/shader requires "
                    f"{rel(fmt_dir / 'format.cmake', root)}"
                )
                continue
        if cf.suffix == ".c":
            if cf.name.startswith("test_"):
                errors.append(
                    f"[test-in-engine] {rpath}: test source must not live in engine src/ (move under tests/)"
                )
            elif not has_filename_ref(root_cmake, cf.name):
                errors.append(f"[orphan-engine-source] {rpath}: not referenced in root CMakeLists.txt")
        elif cf.suffix in (".comp", ".glsl"):
            if not has_filename_ref(root_cmake, cf.name) and cf.name not in engine_included_shaders:
                errors.append(f"[orphan-engine-source] {rpath}: shader not referenced in root CMakeLists.txt or included by another shader")

    # 5. Test-only format bricks under tests/formats/<name>/ must not add test_*.c to format.cmake.
    test_formats_root = root / "tests" / "formats"
    if test_formats_root.is_dir():
        for fmt_dir in sorted(p for p in test_formats_root.iterdir() if p.is_dir()):
            fcmake = fmt_dir / "format.cmake"
            if not fcmake.is_file():
                continue
            fcmake_text = fcmake.read_text(encoding="utf-8")
            for cf in iter_files(fmt_dir, (".c",)):
                if cf.name.startswith("test_") and has_filename_ref(fcmake_text, cf.name):
                    errors.append(
                        f"[test-in-engine] {rel(cf, root)}: test source must not be referenced in "
                        f"{rel(fcmake, root)}"
                    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Velri & Velri-lib architectural boundaries.")
    parser.add_argument("--scope", choices=("all", "velri-lib", "velri"), default="all")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()

    errors: list[str] = []
    if args.scope in ("all", "velri-lib"):
        check_velri_lib_boundaries(errors, args.root)
    if args.scope in ("all", "velri"):
        check_velri_engine_boundaries(errors, args.root)

    if errors:
        print(f"Architecture check FAILED ({len(errors)} violation(s)):")
        for e in errors:
            print(f"  - {e}")
        return 1

    print(f"Structural checks passed (scope={args.scope}). Module responsibilities require review.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
