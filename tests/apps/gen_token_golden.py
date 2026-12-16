#!/usr/bin/env python3
"""Generate compact real-HF subset tokenizers and committed HF token-ID goldens.

Reads the real HF `tokenizer.json` files from `--hf-cache` (default:
`/home/daniil/projects/velri-work/oai/hf-tokenizers`, downloading pinned revisions from
`tests/apps/templates/fixtures_meta.json` if missing), verifies each compact subset
tokenizer produces 100% bit-identical token IDs to the full HF tokenizer across every
golden conversation render and targeted edge case (Gemma 3 code sample, Qwen3
tools-with-system), and writes:
  - `tests/apps/templates/tokenizers/<fixture>.json`
  - `tests/apps/templates/golden/tokens.json`

Not executed by ctest; committed artifacts are verified by `test_oai_server`.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parent / "templates"
DEFAULT_CACHE = Path("/home/daniil/projects/velri-work/oai/hf-tokenizers")
RAW_TOKEN_SAMPLES: list[dict[str, object]] = [
    {"fixture": "gemma3", "name": "gemma3_code", "text": "def f():\n    return 1", "parse_special": False},
    {"fixture": "deepseek_r1", "name": "ds_spaces_digits", "text": "  123456", "parse_special": False},
    {"fixture": "deepseek_r1", "name": "ds_newlines_cjk", "text": "\n\n  日本", "parse_special": False},
    {"fixture": "deepseek_r1", "name": "ds_mixed_digits_cjk", "text": "foo  1234\n\n  日本bar", "parse_special": False},
    {"fixture": "deepseek_r1", "name": "ds_embedded_digits", "text": "abc123456def", "parse_special": False},
    {"fixture": "mistral", "name": "mistral_inst_hello", "text": "[INST]Hello", "parse_special": True},
    {"fixture": "mistral", "name": "mistral_bos_inst_hello", "text": "<s>[INST]Hello", "parse_special": True},
    {"fixture": "mistral", "name": "mistral_hello", "text": "Hello", "parse_special": False},
    {"fixture": "mistral", "name": "mistral_inst_sp_hello", "text": "[INST] Hello", "parse_special": True},
    {"fixture": "mistral", "name": "mistral_bos_sp_hello", "text": "<s> Hello", "parse_special": True},
]


def ensure_hf_tokenizer(cache_dir: Path, name: str, info: dict) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / f"{name}.tokenizer.json"
    if not dst.exists():
        url = f"https://huggingface.co/{info['repo']}/resolve/{info['revision']}/tokenizer.json"
        print(f"Downloading {name} tokenizer.json from {url} ...")
        dst.write_bytes(urllib.request.urlopen(url, timeout=60).read())
    return dst


def build_subset_tokenizer_json(raw: dict, texts: list[str], full_tok: Tokenizer) -> dict:
    """Build a compact subset tokenizer.json preserving exact real HF IDs, config, and BPE closure."""
    model = raw["model"]
    full_vocab: dict[str, int] = model["vocab"]
    full_merges = model.get("merges", [])

    # Normalize merges to (a, b) tuples regardless of list-of-str or list-of-2-lists format.
    norm_merges: list[tuple[str, str]] = []
    merges_by_prod: dict[str, list[tuple[str, str]]] = {}
    for entry in full_merges:
        if isinstance(entry, str):
            sp = entry.find(" ")
            a, b = entry[:sp], entry[sp + 1 :]
        else:
            a, b = entry[0], entry[1]
        norm_merges.append((a, b))
        prod = a + b
        merges_by_prod.setdefault(prod, []).append((a, b))

    # 1. Collect all emitted tokens + all single-char/byte-fallback base symbols needed.
    needed_tokens: set[str] = set()
    needed_ids: set[int] = set()

    for t in texts:
        enc = full_tok.encode(t, add_special_tokens=False)
        for tid, tok_str in zip(enc.ids, enc.tokens):
            needed_ids.add(tid)
            if tok_str in full_vocab:
                needed_tokens.add(tok_str)

    # Keep all 1-char vocab entries in ASCII + common byte-level / metaspace + <0xHH> byte-fallback
    # symbols so injection tests with arbitrary special-token literal spellings also tokenize cleanly.
    for tok_str, tid in full_vocab.items():
        if len(tok_str) == 1 and ord(tok_str) < 0x0200:
            needed_tokens.add(tok_str)
        elif tok_str == "\u2581":
            needed_tokens.add(tok_str)
        elif tok_str.startswith("<0x") and tok_str.endswith(">") and len(tok_str) == 6:
            needed_tokens.add(tok_str)

    unk = model.get("unk_token")
    if isinstance(unk, str) and unk in full_vocab:
        needed_tokens.add(unk)

    # 2. Keep all special added_tokens + any non-special added_tokens that appear in texts or emitted IDs.
    joined_texts = "\n".join(texts)
    kept_added = []
    for at in raw.get("added_tokens", []):
        content = at.get("content", "")
        is_sp = bool(at.get("special", False))
        tid = int(at["id"])
        # Keep special tokens used by templates/tests (cap reserved placeholders to avoid bloat while
        # keeping all semantic specials + all specials listed in fixtures_meta).
        if is_sp or tid in needed_ids or (content and content in joined_texts):
            if is_sp and ("reserved_" in content or "unused" in content or "extra_id" in content):
                if tid not in needed_ids and content not in joined_texts:
                    continue
            kept_added.append(at)
            if content in full_vocab:
                needed_tokens.add(content)

    # 3. Recursively close needed_tokens under all producing merges.
    stack = list(needed_tokens)
    while stack:
        tok_str = stack.pop()
        for a, b in merges_by_prod.get(tok_str, ()):
            if a in full_vocab and a not in needed_tokens:
                needed_tokens.add(a)
                stack.append(a)
            if b in full_vocab and b not in needed_tokens:
                needed_tokens.add(b)
                stack.append(b)

    # 4. Also keep any merge (a, b) whose a, b, and a+b are all in needed_tokens (preserving exact order).
    kept_added.sort(key=lambda at: (int(at["id"]), str(at.get("content", ""))))
    sub_vocab_map: dict[str, int] = {k: full_vocab[k] for k in needed_tokens if k in full_vocab}
    for at in kept_added:
        c = at.get("content", "")
        if c and c not in sub_vocab_map:
            sub_vocab_map[c] = int(at["id"])
    sub_vocab = dict(sorted(sub_vocab_map.items(), key=lambda kv: (kv[1], kv[0])))
    sub_merges: list[str] = []
    for a, b in norm_merges:
        if a in sub_vocab and b in sub_vocab and (a + b) in sub_vocab:
            sub_merges.append(f"{a} {b}")

    sub_model = {
        "type": model["type"],
        "vocab": sub_vocab,
        "merges": sub_merges,
    }
    for k in ("unk_token", "byte_fallback", "fuse_unk", "ignore_merges", "dropout",
              "continuing_subword_prefix", "end_of_word_suffix"):
        if k in model and model[k] is not None:
            sub_model[k] = model[k]

    sub = {
        "version": raw.get("version", "1.0"),
        "truncation": None,
        "padding": None,
        "added_tokens": kept_added,
        "normalizer": raw.get("normalizer"),
        "pre_tokenizer": raw.get("pre_tokenizer"),
        "post_processor": None,
        "decoder": raw.get("decoder"),
        "model": sub_model,
    }
    return sub


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-cache", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args()

    meta = json.loads((ROOT / "fixtures_meta.json").read_bytes().decode("utf-8"))
    tok_out_dir = ROOT / "tokenizers"
    tok_out_dir.mkdir(parents=True, exist_ok=True)
    golden_dir = ROOT / "golden"

    token_goldens: dict[str, object] = {
        "raw_samples": [],
        "fixtures": {},
    }

    for fix_name, fix_info in meta.items():
        hf_path = ensure_hf_tokenizer(args.hf_cache, fix_name, fix_info)
        raw = json.loads(hf_path.read_bytes().decode("utf-8"))
        full_tok = Tokenizer.from_file(str(hf_path))

        fix_golden_dir = golden_dir / fix_name
        conv_texts: dict[str, str] = {}
        for txt_path in sorted(fix_golden_dir.glob("*.txt")):
            conv_texts[txt_path.stem] = txt_path.read_bytes().decode("utf-8")

        fix_samples = [s for s in RAW_TOKEN_SAMPLES if s["fixture"] == fix_name]
        all_texts = list(conv_texts.values()) + [str(s["text"]) for s in fix_samples]
        # Also include all special token strings so their literal BPE subwords are present.
        for sp in fix_info.get("special_tokens", []):
            all_texts.append(sp["content"])

        sub_dict = build_subset_tokenizer_json(raw, all_texts, full_tok)
        sub_json = json.dumps(sub_dict, ensure_ascii=False, separators=(",", ":"))
        sub_tok = Tokenizer.from_str(sub_json)

        # Verify 100% exact ID parity between full HF tokenizer and subset tokenizer!
        fix_ids: dict[str, list[int]] = {}
        for cname, text in conv_texts.items():
            full_ids = full_tok.encode(text, add_special_tokens=False).ids
            sub_ids = sub_tok.encode(text, add_special_tokens=False).ids
            if full_ids != sub_ids:
                raise RuntimeError(
                    f"Subset mismatch for {fix_name}/{cname}: full={full_ids[:20]} sub={sub_ids[:20]}"
                )
            fix_ids[cname] = full_ids

        for s in fix_samples:
            stext = str(s["text"])
            full_s = full_tok.encode(stext, add_special_tokens=False).ids
            sub_s = sub_tok.encode(stext, add_special_tokens=False).ids
            if full_s != sub_s:
                raise RuntimeError(f"Subset mismatch for sample {s['name']}: {full_s} != {sub_s}")
            token_goldens["raw_samples"].append({
                "fixture": fix_name,
                "name": s["name"],
                "text": stext,
                "parse_special": bool(s["parse_special"]),
                "ids": full_s,
            })

        (tok_out_dir / f"{fix_name}.json").write_bytes(sub_json.encode("utf-8"))
        token_goldens["fixtures"][fix_name] = fix_ids
        print(
            f"  [OK] {fix_name}: subset={len(sub_json)/1024:.1f} KB "
            f"(vocab={len(sub_dict['model']['vocab'])}, merges={len(sub_dict['model']['merges'])}, "
            f"added={len(sub_dict['added_tokens'])}), {len(fix_ids)} convs verified 100% exact vs full HF"
        )

    out_path = golden_dir / "tokens.json"
    out_path.write_bytes(
        (json.dumps(token_goldens, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    )
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
