#!/usr/bin/env python3
"""Automated architectural boundary verifier for Velri and Velri-lib.

Enforces the invariants documented in AGENTS.md:
  1. Strict layer include / import DAG (no upward or cross-backend includes).
  2. Zero concrete backend leaks (vulkan / cpu / vk_ / device_hooks / allow_f16_matmul)
     in public headers, velri-lib core/ops/graph/blocks/layers/plan/runtime, or Velri engine.
  3. Pure MatOps only in `velri_op_kind` (no ATTENTION / FLASH_ATTENTION / GATED_MLP / FUSED_ADD_RMSNORM).
  4. Shared math (`velri-lib/src/math/slang/`) stays hardware-agnostic.
  5. Canonical symmetric file layout for every backend brick in `velri-lib/src/backend/<name>/`.
  6. Zero orphaned `.c` / `.slang` files under `velri-lib/src/` and `src/`.
"""

from __future__ import annotations

import argparse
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

FORBIDDEN_OP_KINDS = [
    "VELRI_OP_ATTENTION",
    "VELRI_OP_FLASH_ATTENTION",
    "VELRI_OP_SDPA",
    "VELRI_OP_FLASH_SDPA",
    "VELRI_OP_GATED_MLP",
    "VELRI_OP_FUSED_ADD_RMSNORM",
]

BACKEND_LEAK_PATTERNS = [
    (re.compile(r"\bVELRI_CORE_HAS_VULKAN\b"), "hardcoded VELRI_CORE_HAS_VULKAN macro"),
    (re.compile(r"\bvelri_device_hooks\b"), "hidden velri_device_hooks backdoor"),
    (re.compile(r"\bvelri_(?:cpu|vulkan)_device_hooks\b"), "hardcoded backend device_hooks"),
    (re.compile(r"\bvelri_(?:cpu|vulkan)_backend_vtable\b"), "direct backend vtable reference"),
    (re.compile(r"\bVELRI_PLAN_PACK_CPU_WEIGHTS\b"), "CPU-specific weight pack flag"),
    (re.compile(r"\ballow_f16(?:_attention)?_matmul\b"), "Vulkan precision flag in generic layer"),
    (re.compile(r"\bvulkan_requested\b"), "hardcoded vulkan_requested field"),
    (re.compile(r"\bvelri_(?:cpu|vulkan)_backend_cfg\b"), "hardcoded backend config struct"),
    (re.compile(r"\benable_vulkan\b"), "hardcoded enable_vulkan field"),
    (re.compile(r"\bcpu_threads\b|\bcpu_workers\b|\bcpu_reserve_cores\b|\bcpu_variant\b"), "hardcoded CPU config field"),
    (re.compile(r"\bvelri_cpu_(?:info|variant|resolve_variant|variant_supported)\b"), "CPU-specific symbol in generic API/core"),
    (re.compile(r'"vulkan"|"cpu"'), "hardcoded backend name literal"),
]

SHARED_MATH_FORBIDDEN = [
    (re.compile(r"\bCoopMat\b|\bspvCooperativeMatrix"), "GPU CoopMat intrinsic in shared math"),
    (re.compile(r"\bgroupshared\b"), "GPU groupshared in shared math"),
    (re.compile(r"\bWaveActive|\bWaveGetLane|\bWaveReadLane"), "GPU subgroup intrinsic in shared math"),
    (re.compile(r"\bvk_[a-z0-9_]+\b"), "Vulkan identifier in shared math"),
    (re.compile(r"\b_cpu\b"), "CPU identifier in shared math"),
]

INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.MULTILINE)
SLANG_IMPORT_RE = re.compile(r'^\s*import\s+([A-Za-z0-9_./]+)\s*;', re.MULTILINE)


C_TOKEN_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|/\*.*?\*/|//[^\n]*',
    re.DOTALL,
)


def strip_c_comments(text: str) -> str:
    def _replace(m: re.Match[str]) -> str:
        tok = m.group(0)
        return tok if tok[0] in ('"', "'") else ""

    return C_TOKEN_RE.sub(_replace, text)


def has_filename_ref(text: str, filename: str) -> bool:
    pat = rf"(?:^|[/\s\"'(]){re.escape(filename)}(?:$|[\s\"')|])"
    return re.search(pat, text, re.MULTILINE) is not None


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def iter_files(base: Path, exts: tuple[str, ...]) -> list[Path]:
    if not base.exists():
        return []
    return sorted(p for p in base.rglob("*") if p.is_file() and p.suffix in exts)


def check_velri_lib_boundaries(errors: list[str]) -> None:
    vl = ROOT / "velri-lib"

    # 1. Public headers and core/ops/graph/blocks/layers/plan/runtime must have zero backend leaks.
    generic_dirs = [
        vl / "include" / "velri_lib",
        vl / "src" / "platform",
        vl / "src" / "core",
        vl / "src" / "ops",
        vl / "src" / "graph",
        vl / "src" / "blocks",
        vl / "src" / "layers",
        vl / "src" / "plan",
        vl / "src" / "runtime",
    ]
    for d in generic_dirs:
        for f in iter_files(d, (".c", ".h")):
            code = strip_c_comments(f.read_text(encoding="utf-8"))
            for pat, desc in BACKEND_LEAK_PATTERNS:
                if pat.search(code):
                    errors.append(f"[backend-leak] {rel(f)}: {desc}")
            for inc in INCLUDE_RE.findall(code):
                if "backend/" in inc or inc.startswith("vulkan/") or inc in ("backend.h", "vk_internal.h", "cpu_internal.h"):
                    errors.append(f"[illegal-include] {rel(f)}: includes '{inc}'")

    # 2. Pure MatOps only in velri_op_kind.
    backend_h = vl / "include" / "velri_lib" / "backend.h"
    if backend_h.exists():
        code = strip_c_comments(backend_h.read_text(encoding="utf-8"))
        for bad_op in FORBIDDEN_OP_KINDS:
            if re.search(rf"\b{bad_op}\b", code):
                errors.append(f"[impure-ops] {rel(backend_h)}: forbidden composite op '{bad_op}' in velri_op_kind")

    # 3. Shared math location & purity.
    old_slang_dir = vl / "src" / "kernels" / "slang"
    if old_slang_dir.exists() and any(old_slang_dir.rglob("*.slang")):
        errors.append(f"[legacy-layout] {rel(old_slang_dir)}: legacy mixed slang directory still exists (move shared math to src/math/slang/ and backend kernels to src/backend/<name>/kernels/)")

    math_dir = vl / "src" / "math" / "slang"
    if not math_dir.exists():
        errors.append(f"[missing-layer] {rel(math_dir)}: shared portable Slang math directory missing")
    else:
        for f in iter_files(math_dir, (".slang",)):
            code = strip_c_comments(f.read_text(encoding="utf-8"))
            for pat, desc in SHARED_MATH_FORBIDDEN:
                if pat.search(code):
                    errors.append(f"[impure-math] {rel(f)}: {desc}")

    # 4. Canonical symmetric backend brick structure + zero cross-backend includes.
    be_root = vl / "src" / "backend"
    backends = sorted(p for p in be_root.iterdir() if p.is_dir()) if be_root.exists() else []
    backend_names = [b.name for b in backends]
    for bdir in backends:
        for req in CANONICAL_BACKEND_FILES:
            if not (bdir / req).is_file():
                errors.append(f"[backend-layout] {rel(bdir)}: missing canonical file '{req}'")
        if not (bdir / "kernels").is_dir():
            errors.append(f"[backend-layout] {rel(bdir)}: missing canonical directory 'kernels/'")
        other_names = [n for n in backend_names if n != bdir.name]
        for f in iter_files(bdir, (".c", ".h", ".slang")):
            code = strip_c_comments(f.read_text(encoding="utf-8"))
            for inc in INCLUDE_RE.findall(code):
                for other in other_names:
                    if f"backend/{other}" in inc or inc.startswith(f"{other}_"):
                        errors.append(f"[cross-backend] {rel(f)}: includes '{inc}' from backend '{other}'")

    # 5. Zero orphan .c / .slang files inside velri-lib/src/.
    cmake_texts = ""
    for cm in sorted(vl.rglob("CMakeLists.txt")) + sorted((vl / "cmake").rglob("*.cmake") if (vl / "cmake").exists() else []):
        cmake_texts += "\n" + cm.read_text(encoding="utf-8")
    all_slang_code = ""
    for sf in iter_files(vl / "src", (".slang",)):
        all_slang_code += "\n" + strip_c_comments(sf.read_text(encoding="utf-8"))
    imported_modules = set(SLANG_IMPORT_RE.findall(all_slang_code))

    for cf in iter_files(vl / "src", (".c",)):
        if not has_filename_ref(cmake_texts, cf.name):
            errors.append(f"[orphan-source] {rel(cf)}: not referenced in any velri-lib CMakeLists.txt / .cmake")
    for sf in iter_files(vl / "src", (".slang",)):
        stem = sf.stem
        if not has_filename_ref(cmake_texts, sf.name) and stem not in imported_modules:
            errors.append(f"[orphan-shader] {rel(sf)}: not referenced by CMake or any Slang import")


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
    (re.compile(r"\b_WIN32\b"), "OS macro _WIN32 outside src/platform/"),
    (re.compile(r"\b__linux__\b"), "OS macro __linux__ outside src/platform/"),
    (re.compile(r"\b__APPLE__\b"), "OS macro __APPLE__ outside src/platform/"),
]


def check_velri_engine_boundaries(errors: list[str]) -> None:
    # 1. Public engine header & engine src must not hardcode backend names or private velri-lib internals.
    #    OS-specific headers and platform macros are restricted strictly to src/platform/.
    engine_dirs = [ROOT / "include" / "velri", ROOT / "src"]
    for d in engine_dirs:
        for f in iter_files(d, (".c", ".h")):
            rpath = rel(f)
            in_platform = rpath.startswith("src/platform/")
            code = strip_c_comments(f.read_text(encoding="utf-8"))
            for pat, desc in BACKEND_LEAK_PATTERNS:
                if pat.search(code):
                    errors.append(f"[engine-leak] {rpath}: {desc}")
            for inc in INCLUDE_RE.findall(code):
                if "velri-lib/src/" in inc or inc in ("core_internal.h", "backend.h", "vk_internal.h", "cpu_internal.h"):
                    errors.append(f"[engine-private-inc] {rpath}: includes private velri-lib header '{inc}'")
                if not in_platform and inc in OS_LEAK_HEADERS:
                    errors.append(f"[os-leak] {rpath}: OS header '<{inc}>' must live in src/platform/")
            if not in_platform:
                for pat, desc in OS_LEAK_PATTERNS:
                    if pat.search(code):
                        errors.append(f"[os-leak] {rpath}: {desc}")

    # 2. Expected clean engine module layout: src/platform/, src/util/, src/json/, src/config/, src/formats/, src/models/, src/runtime/.
    for req_dir in ("platform", "util", "json", "config", "formats", "models", "runtime"):
        p = ROOT / "src" / req_dir
        if not p.is_dir():
            errors.append(f"[engine-layout] {rel(p)}: missing canonical engine module directory")
    for legacy_dir in ("format", "model"):
        p = ROOT / "src" / legacy_dir
        if p.exists():
            errors.append(f"[engine-layout] {rel(p)}: legacy directory still exists")

    # 3. Apps (if present) must only include public include/velri/ headers.
    apps_dir = ROOT / "apps"
    if apps_dir.exists():
        for f in iter_files(apps_dir, (".c", ".h")):
            code = strip_c_comments(f.read_text(encoding="utf-8"))
            for inc in INCLUDE_RE.findall(code):
                if inc.startswith(("velri_lib/", "platform/", "util/", "runtime/", "config/", "models/", "formats/", "json/")):
                    errors.append(f"[app-boundary] {rel(f)}: app includes internal/lib header '{inc}'")

    # 4. Zero orphan .c files in src/ (excluding arch/*.c which are globbed).
    root_cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    for cf in iter_files(ROOT / "src", (".c",)):
        if "models/arch/" in rel(cf) or "model/arch/" in rel(cf):
            continue
        if not has_filename_ref(root_cmake, cf.name):
            errors.append(f"[orphan-engine-source] {rel(cf)}: not referenced in root CMakeLists.txt")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Velri & Velri-lib architectural boundaries.")
    parser.add_argument("--scope", choices=("all", "velri-lib", "velri"), default="all")
    args = parser.parse_args()

    errors: list[str] = []
    if args.scope in ("all", "velri-lib"):
        check_velri_lib_boundaries(errors)
    if args.scope in ("all", "velri"):
        check_velri_engine_boundaries(errors)

    if errors:
        print(f"Architecture check FAILED ({len(errors)} violation(s)):")
        for e in errors:
            print(f"  - {e}")
        return 1

    print(f"Architecture check PASSED (scope={args.scope}, 0 violations).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
