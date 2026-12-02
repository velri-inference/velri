#!/usr/bin/env python3
"""Convert a HuggingFace safetensors directory into a `.vtq` v2 container.

Supports native / F32 / F16 / BF16 dense conversion as well as per-row symmetric
INT8 W8A8 quantization (`--dtype w8a8`, keeping embeddings, norms, and biases in
FP32 and emitting `<proj>.weight` as `i8` + `<proj>.weight_scale` as `f32`).
Bundles `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`,
`preprocessor_config.json`, `video_preprocessor_config.json`, `chat_template`, and
64-byte-aligned tensor payloads matching Velri's `.vtq` v2 container specification
(`MAGIC = b"VTQ\\0"`, `VERSION = 2`, UTF-8 JSON footer).
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np

MAGIC = b"VTQ\0"
VERSION = 2
PREFIX_BYTES = 64

SAFETENSORS_DTYPE = {
    "F32": ("<f4", "f32", 4),
    "F16": ("<f2", "f16", 2),
    "BF16": ("<u2", "bf16", 2),
    "I32": ("<i4", "i32", 4),
    "I8": ("<i1", "i8", 1),
    "U8": ("<u1", "u8", 1),
}

TARGET_DTYPE = {
    "f32": ("<f4", 4),
    "f16": ("<f2", 2),
    "bf16": ("<u2", 2),
}


def source_metadata(model_dir: Path) -> dict:
    out: dict = {}
    for key, fn in (
        ("config", "config.json"),
        ("generation_config", "generation_config.json"),
        ("tokenizer", "tokenizer.json"),
        ("tokenizer_config", "tokenizer_config.json"),
        ("processor_config", "preprocessor_config.json"),
        ("video_processor_config", "video_preprocessor_config.json"),
    ):
        p = model_dir / fn
        if p.exists():
            out[key] = json.loads(p.read_text(encoding="utf-8"))
    ct = model_dir / "chat_template.jinja"
    tok_cfg = out.get("tokenizer_config")
    if ct.exists():
        out["chat_template"] = ct.read_text(encoding="utf-8")
    elif isinstance(tok_cfg, dict) and isinstance(tok_cfg.get("chat_template"), str):
        out["chat_template"] = tok_cfg["chat_template"]
    return out


def align64(n: int) -> int:
    return (n + 63) & ~63


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = arr.astype("<f4", copy=False).view("<u4")
    # Round-to-nearest-even matching IEEE BF16 conversion.
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2")


def bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    return (arr.astype("<u4") << np.uint32(16)).view("<f4")


def convert_array(arr: np.ndarray, src_vtq_dt: str, target: str) -> tuple[np.ndarray, str]:
    if target == "native" or target == src_vtq_dt:
        return np.ascontiguousarray(arr), src_vtq_dt
    if src_vtq_dt == "bf16":
        f32 = bf16_u16_to_f32(arr)
    else:
        f32 = arr.astype("<f4", copy=False)
    if target == "f32":
        return np.ascontiguousarray(f32), "f32"
    if target == "f16":
        return np.ascontiguousarray(f32.astype("<f2")), "f16"
    if target == "bf16":
        return np.ascontiguousarray(f32_to_bf16_u16(f32)), "bf16"
    raise ValueError(f"unsupported target dtype: {target}")


def normalize_tensor_name(model_type: str, raw_name: str) -> tuple[str | None, bool]:
    """Return `(canonical_name, transpose_2d)` or `(None, False)` to skip non-weight buffers."""
    if raw_name.endswith((".rotary_emb.inv_freq", ".self_attn.rotary_emb.inv_freq")):
        return None, False
    if model_type == "gpt2":
        if raw_name.endswith((".attn.bias", ".attn.masked_bias")):
            return None, False
        name = raw_name if raw_name.startswith(("transformer.", "lm_head.")) else f"transformer.{raw_name}"
        transpose = name.endswith(
            (".attn.c_attn.weight", ".attn.c_proj.weight", ".mlp.c_fc.weight", ".mlp.c_proj.weight")
        )
        return name, transpose
    return raw_name, False


def iter_safetensors(model_dir: Path):
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shard_files = sorted(set(weight_map.values()))
        files = [model_dir / sf for sf in shard_files]
    else:
        files = [model_dir / "model.safetensors"]
        if not files[0].exists():
            raise FileNotFoundError(f"neither model.safetensors nor model.safetensors.index.json in {model_dir}")

    for sf in files:
        with sf.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            if hdr_len > 256_000_000:
                raise ValueError(f"safetensors header too large in {sf}: {hdr_len}")
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            data_base = 8 + hdr_len
            for name, info in hdr.items():
                if name == "__metadata__":
                    continue
                yield sf, data_base, name, info


def parse_byte_size(spec: str) -> int:
    s = spec.strip().upper()
    if not s or s == "0":
        return 0
    mults = {"K": 1024, "M": 1024**2, "G": 1024**3}
    mult = 1
    if s[-1] in mults:
        mult = mults[s[-1]]
        s = s[:-1]
    val = int(s)
    if val < 0:
        raise argparse.ArgumentTypeError(f"invalid non-negative size: {spec}")
    return val * mult


def shard_output_paths(out_path: Path, count: int) -> list[Path]:
    if count <= 1:
        return [out_path]
    name = out_path.name
    stem = name[:-4] if name.endswith(".vtq") else name
    width = max(5, len(str(count)))
    return [out_path.parent / f"{stem}-{i:0{width}d}-of-{count:0{width}d}.vtq" for i in range(1, count + 1)]


def is_w8a8_projection(canon_name: str, shape: list[int]) -> bool:
    if len(shape) != 2:
        return False
    if canon_name.endswith((".embed_tokens.weight", ".wte.weight", ".wpe.weight")):
        return False
    return (
        canon_name.endswith(("_proj.weight", ".c_attn.weight", ".c_proj.weight", ".c_fc.weight"))
        or canon_name == "lm_head.weight"
    )


def write_w8a8_tensor(out_f, rel_pos: int, arr: np.ndarray, src_vtq_dt: str,
                      canon_name: str, tensors_meta: dict[str, dict]) -> int:
    rows, cols = int(arr.shape[0]), int(arr.shape[1])
    pad = align64(rel_pos) - rel_pos
    if pad:
        out_f.write(b"\0" * pad)
        rel_pos += pad
    tensors_meta[canon_name] = {
        "dtype": "i8",
        "shape": [rows, cols],
        "offset": rel_pos,
    }
    scales = np.empty(rows, dtype="<f4")
    for begin in range(0, rows, 512):
        block = arr[begin:begin + 512]
        f = bf16_u16_to_f32(block) if src_vtq_dt == "bf16" else block.astype("<f4", copy=False)
        if not np.isfinite(f).all():
            raise ValueError(f"nonfinite weight in {canon_name}")
        scale = np.abs(f).max(axis=1) / np.float32(127.0)
        scale[scale == 0] = np.float32(1.0)
        scales[begin:begin + len(f)] = scale
        q = np.rint(f / scale[:, None]).clip(-127, 127).astype("<i1")
        raw = q.tobytes()
        out_f.write(raw)
        rel_pos += len(raw)

    pad = align64(rel_pos) - rel_pos
    if pad:
        out_f.write(b"\0" * pad)
        rel_pos += pad
    scale_name = f"{canon_name}_scale"
    tensors_meta[scale_name] = {
        "dtype": "f32",
        "shape": [rows],
        "offset": rel_pos,
    }
    raw_scales = scales.tobytes()
    out_f.write(raw_scales)
    rel_pos += len(raw_scales)
    return rel_pos


def write_single_shard(items: list[tuple[Path, int, str, dict, str, bool]], out_path: Path,
                       target_dtype: str, footer_extra: dict) -> None:
    tensors_meta: dict[str, dict] = {}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    try:
        with tmp_path.open("wb") as out_f:
            out_f.write(b"\0" * PREFIX_BYTES)
            rel_pos = 0

            for sf, data_base, raw_name, info, canon_name, transpose in items:
                np_dt, vtq_dt, elem_bytes = SAFETENSORS_DTYPE[info["dtype"]]
                start, end = info["data_offsets"]
                shape = [int(x) for x in info["shape"]]
                elems = math.prod(shape)
                if end - start != elems * elem_bytes:
                    raise ValueError(f"size mismatch on {raw_name} in {sf}")

                mm = np.memmap(sf, mode="r", dtype=np_dt, offset=data_base + start, shape=tuple(shape))
                arr = np.ascontiguousarray(mm.T) if (transpose and len(shape) == 2) else mm

                if target_dtype == "w8a8" and is_w8a8_projection(canon_name, shape):
                    if vtq_dt not in ("f32", "f16", "bf16"):
                        raise ValueError(f"cannot quantize non-float projection {canon_name} ({vtq_dt})")
                    rel_pos = write_w8a8_tensor(out_f, rel_pos, arr, vtq_dt, canon_name, tensors_meta)
                    del mm
                    continue

                eff_target = ("f32" if vtq_dt in ("f32", "f16", "bf16") else "native") if target_dtype == "w8a8" else target_dtype
                out_arr, out_dt = convert_array(arr, vtq_dt, eff_target)
                del mm
                if target_dtype == "w8a8" and out_dt == "f32" and not np.isfinite(out_arr).all():
                    raise ValueError(f"nonfinite weight in {canon_name}")

                pad = align64(rel_pos) - rel_pos
                if pad:
                    out_f.write(b"\0" * pad)
                    rel_pos += pad

                tensors_meta[canon_name] = {
                    "dtype": out_dt,
                    "shape": [int(x) for x in out_arr.shape],
                    "offset": rel_pos,
                }
                raw_bytes = out_arr.tobytes()
                out_f.write(raw_bytes)
                rel_pos += len(raw_bytes)

            pad = align64(rel_pos) - rel_pos
            if pad:
                out_f.write(b"\0" * pad)
                rel_pos += pad

            header_offset = PREFIX_BYTES + rel_pos
            footer_obj = {**footer_extra, "tensors": tensors_meta}
            footer_bytes = json.dumps(footer_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            out_f.write(footer_bytes)

            out_f.seek(0)
            out_f.write(
                MAGIC
                + struct.pack("<IQQQ", VERSION, header_offset, len(footer_bytes), PREFIX_BYTES)
                + b"\0" * (PREFIX_BYTES - 32)
            )
        tmp_path.replace(out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def convert_to_vtq(model_dir: Path, out_path: Path, target_dtype: str, max_shard_size: int = 0) -> list[Path]:
    meta = source_metadata(model_dir)
    if "config" not in meta:
        raise FileNotFoundError(f"missing config.json in {model_dir}")
    cfg = meta["config"]
    model_type = cfg.get("model_type", "")
    if not model_type and isinstance(cfg.get("text_config"), dict):
        model_type = cfg["text_config"].get("model_type", "")

    entries = []
    for sf, data_base, raw_name, info in iter_safetensors(model_dir):
        canon_name, transpose = normalize_tensor_name(model_type, raw_name)
        if canon_name is None:
            continue
        if info["dtype"] not in SAFETENSORS_DTYPE:
            raise ValueError(f"unsupported safetensors dtype {info['dtype']!r} for tensor {raw_name!r}")
        entries.append((sf, data_base, raw_name, info, canon_name, transpose))

    buckets: list[list[tuple]] = [[]]
    cur_bytes = PREFIX_BYTES
    for entry in entries:
        _, _, _, info, canon_name, transpose = entry
        _, vtq_dt, elem_bytes = SAFETENSORS_DTYPE[info["dtype"]]
        shape = [int(x) for x in info["shape"]]
        elems = math.prod(shape)
        if target_dtype == "w8a8":
            if is_w8a8_projection(canon_name, shape):
                rows = shape[1] if (transpose and len(shape) == 2) else shape[0]
                t_bytes = align64(elems) + align64(rows * 4)
            else:
                out_item_bytes = 4 if vtq_dt in ("f32", "f16", "bf16") else elem_bytes
                t_bytes = align64(elems * out_item_bytes)
        else:
            out_dt = vtq_dt if target_dtype == "native" else target_dtype
            out_item_bytes = TARGET_DTYPE[out_dt][1] if out_dt in TARGET_DTYPE else elem_bytes
            t_bytes = align64(elems * out_item_bytes)
        if max_shard_size > 0 and buckets[-1] and (cur_bytes + t_bytes) > max_shard_size:
            buckets.append([])
            cur_bytes = PREFIX_BYTES
        buckets[-1].append(entry)
        cur_bytes += t_bytes

    n_shards = len(buckets)
    out_paths = shard_output_paths(out_path, n_shards)
    for idx, (shard_items, shard_path) in enumerate(zip(buckets, out_paths), start=1):
        extra = dict(meta) if idx == 1 else {}
        if n_shards > 1:
            extra["shard"] = {"index": idx, "count": n_shards}
        write_single_shard(shard_items, shard_path, target_dtype, extra)
    return out_paths


def verify_vtq(paths: list[Path] | Path) -> None:
    if isinstance(paths, Path):
        paths = [paths]
    seen_tensors: set[str] = set()
    has_config = False
    n_shards = len(paths)
    for idx, path in enumerate(paths, start=1):
        file_size = path.stat().st_size
        with path.open("rb") as f:
            prefix = f.read(PREFIX_BYTES)
            assert len(prefix) == PREFIX_BYTES, "truncated prefix"
            assert prefix[:4] == MAGIC, f"bad magic: {prefix[:4]!r}"
            ver, hdr_off, hdr_len, data_off = struct.unpack("<IQQQ", prefix[4:32])
            assert ver == VERSION, f"bad version: {ver}"
            assert prefix[32:64] == b"\0" * 32, "non-zero reserved bytes"
            assert data_off >= PREFIX_BYTES and data_off % 64 == 0
            assert hdr_off >= data_off and hdr_len > 0 and hdr_off + hdr_len <= file_size
            f.seek(hdr_off)
            footer = json.loads(f.read(hdr_len).decode("utf-8"))
            assert "tensors" in footer
            if idx == 1:
                assert "config" in footer, "shard 1 missing config"
                has_config = True
            if n_shards > 1:
                assert footer.get("shard") == {"index": idx, "count": n_shards}, f"bad shard meta in {path}"
            for name, td in footer["tensors"].items():
                assert name not in seen_tensors, f"duplicate tensor {name}"
                seen_tensors.add(name)
                dt = td["dtype"]
                assert dt in TARGET_DTYPE or dt in ("i32", "i8", "u8"), f"bad dtype {dt} on {name}"
                item_sz = TARGET_DTYPE[dt][1] if dt in TARGET_DTYPE else (4 if dt == "i32" else 1)
                nbytes = math.prod(td["shape"]) * item_sz
                off = td["offset"]
                assert off >= 0 and (off % 64) == 0, f"unaligned tensor {name}"
                assert data_off + off + nbytes <= hdr_off, f"overflow on {name}"
            print(f"Verified {path}: {len(footer['tensors'])} tensors, {file_size / 1e6:.2f} MB, footer={hdr_len} B")
    assert has_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="HuggingFace model directory (config.json + safetensors)")
    parser.add_argument("output", type=Path, help="Output .vtq v2 file path")
    parser.add_argument("--dtype", choices=("native", "f32", "f16", "bf16", "w8a8"), default="native")
    parser.add_argument("--max-shard-size", type=parse_byte_size, default=0,
                        help="Split into N-of-M .vtq shards when > 0 (e.g. 100M, 4G)")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    out_paths = convert_to_vtq(args.model_dir, args.output, args.dtype, args.max_shard_size)
    if args.verify:
        verify_vtq(out_paths)


if __name__ == "__main__":
    main()
