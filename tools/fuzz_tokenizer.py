#!/usr/bin/env python3
"""Differential fuzzer for Velri's spec-compliant pure-C23 tokenizer vs HuggingFace `tokenizers`.

Runs against all HuggingFace `tokenizer.json` models under `--models-dir` PLUS auto-generated
synthetic HF fixtures covering every remaining component type, comparing:
  1. `encode(text, add_special_tokens=False)`
  2. `encode(text, add_special_tokens=True)`
  3. `decode(ids, skip_special_tokens=False)`
  4. `decode(ids, skip_special_tokens=True)`
  5. Handwritten fastpath ON vs `--no-fastpath` (Oniguruma-only) exact equivalence.

Exits non-zero if ANY mismatch or loader error occurs.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer


FIXED_CORPUS: list[str] = [
    "",
    " ",
    "  ",
    "   \t\r\n  ",
    "\r\n\r\n",
    "\t\v\f\u00a0\u2028\u2029\u3000",
    "Hello, world!",
    " Hello,   world! ",
    "I'm don't WE'RE they'll it'S you'VE she'd I'M",
    "0 1 12 123 1234 12345 1234567890 3.14159 -42 +99 2026-12-07",
    "... --- !?.,;:'\"()[]{}<>/@#$%^&*_+=~|\\",
    "café CAFÉ cafe\u0301 CAFE\u0301 naïve résumé",
    "\u0130stanbul İSTANBUL ß ẞ ﬁ ﬂ ① ② ③ ＡＢＣ１２３",
    "Привет, мир! Ёжик в тумане — 2026.",
    "你好世界！日本語のテスト、한국어 테스트입니다.",
    "مرحبا بالعالم ١٢٣ שלום עולם नमस्ते दुनिया สวัสดีชาวโลก",
    "🚀🔥✨ 👨‍👩‍👧‍👦 🇺🇸 🏳️‍🌈 👍🏽 𐐷 𝄞",
    "a\x00b\x01c\x07d\x7fe\ufffdf\u200bg",
    "foo_bar baz-qux camelCase PascalCase SCREAMING_SNAKE_CASE",
    "def fib(n: int) -> int:\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
    "https://example.com/a/b?x=1&y=2#frag user@domain.org",
    "▁hello▁world ▁▁▁▁ ĠhelloĠworld",
    "a" * 300,
    " " * 80,
    "▁" * 40,
    "😀" * 50,
    "1234567890" * 20,
    "   \n\n  \t  hello\r\n\tworld   \n",
    "A\u0301\u0308\u0327e\u0302o\u0303u\u030a",
    "##hello ##world </w> word</w> <0x00> <0xFF> <0xE2><0x9C><0x93>",
]

UNICODE_POOLS: list[str] = [
    "abcdefghijklmnopqrstuvwxyz",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "0123456789",
    " \t\r\n\u00a0\u3000\u200b",
    ".,!?;:'\"-_/\\()[]{}@#$%^&*+=<>~|`",
    "éèêëàâäîïôöùûüçñÉÈÊÇÑİßﬁ①ＡＢ",
    "\u0300\u0301\u0302\u0303\u0307\u0308\u0327",
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁ",
    "你好世界中文测试日本語ひらがなカタカナ한국어",
    "مرحباשלוםनमस्तेสวัสดีαβγδεΩ",
    "😀🚀🔥✨👍𐐷▁ĠĊ",
]


def build_synthetic_fixtures(tmp_dir: Path) -> list[tuple[str, Path]]:
    """Generate HF `tokenizer.json` fixtures covering every remaining component type."""
    fixtures: list[tuple[str, dict[str, Any]]] = []

    # 1. WordLevel + NFD + Strip normalizer + Whitespace pre-tokenizer
    fixtures.append((
        "synth_wordlevel_nfd_strip_ws",
        {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [
                {"id": 0, "content": "[UNK]", "single_word": False, "lstrip": False,
                 "rstrip": False, "normalized": False, "special": True},
                {"id": 1, "content": "[CLS]", "single_word": False, "lstrip": False,
                 "rstrip": False, "normalized": False, "special": True},
                {"id": 2, "content": "[SEP]", "single_word": False, "lstrip": False,
                 "rstrip": False, "normalized": False, "special": True},
            ],
            "normalizer": {
                "type": "Sequence",
                "normalizers": [
                    {"type": "NFD"},
                    {"type": "Strip", "strip_left": True, "strip_right": True},
                    {"type": "Lowercase"},
                ],
            },
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": {
                "type": "BertProcessing",
                "sep": ["[SEP]", 2],
                "cls": ["[CLS]", 1],
            },
            "decoder": None,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "[UNK]": 0, "[CLS]": 1, "[SEP]": 2,
                    "hello": 3, "world": 4, ",": 5, "!": 6, "cafe": 7, "123": 8,
                },
                "unk_token": "[UNK]",
            },
        },
    ))

    # 2. NFKC + StripAccents + Replace (regex & literal) + Prepend + CharDelimiterSplit + FixedLength
    fixtures.append((
        "synth_nfkc_replace_delim_fixed",
        {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [
                {"id": 0, "content": "<unk>", "single_word": False, "lstrip": False,
                 "rstrip": False, "normalized": False, "special": True},
            ],
            "normalizer": {
                "type": "Sequence",
                "normalizers": [
                    {"type": "NFKC"},
                    {"type": "StripAccents"},
                    {"type": "Replace", "pattern": {"Regex": "\\s+"}, "content": "|"},
                    {"type": "Replace", "pattern": {"String": "||"}, "content": "|"},
                    {"type": "Prepend", "prepend": ">"},
                ],
            },
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "CharDelimiterSplit", "delimiter": "|"},
                    {"type": "FixedLength", "length": 4},
                ],
            },
            "post_processor": None,
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Fuse"},
                    {"type": "Replace", "pattern": {"String": ">"}, "content": ""},
                ],
            },
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>": 0, ">Hel": 1, "lo,": 2, "worl": 3, "d!": 4, ">": 5},
                "unk_token": "<unk>",
            },
        },
    ))

    # 3. UnicodeScripts + Unigram with byte_fallback=True
    uni_vocab: list[list[Any]] = [
        ["<unk>", 0.0],
        ["▁", -1.0],
        ["▁Hello", -2.0],
        ["Hello", -2.5],
        ["world", -2.2],
        ["▁world", -1.8],
        ["你好", -2.0],
        ["世界", -2.1],
        ["Привет", -2.3],
        ["a", -3.0],
        ["b", -3.1],
        ["ab", -2.0],
    ]
    for b in range(256):
        uni_vocab.append([f"<0x{b:02X}>", -15.0])
    fixtures.append((
        "synth_unicode_scripts_unigram_bf",
        {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [
                {"id": 0, "content": "<unk>", "single_word": False, "lstrip": False,
                 "rstrip": False, "normalized": False, "special": True},
            ],
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "UnicodeScripts"},
                    {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": False},
                ],
            },
            "post_processor": None,
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                    {"type": "ByteFallback"},
                    {"type": "Fuse"},
                    {"type": "Strip", "content": " ", "start": 1, "stop": 0},
                ],
            },
            "model": {
                "type": "Unigram",
                "unk_id": 0,
                "vocab": uni_vocab,
                "byte_fallback": True,
            },
        },
    ))

    # 4. BPE with end_of_word_suffix + BPEDecoder
    fixtures.append((
        "synth_bpe_eow_decoder",
        {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [
                {"id": 0, "content": "<unk>", "single_word": False, "lstrip": False,
                 "rstrip": False, "normalized": False, "special": True},
            ],
            "normalizer": {"type": "Lowercase"},
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": None,
            "decoder": {"type": "BPEDecoder", "suffix": "</w>"},
            "model": {
                "type": "BPE",
                "dropout": None,
                "unk_token": "<unk>",
                "continuing_subword_prefix": None,
                "end_of_word_suffix": "</w>",
                "fuse_unk": True,
                "byte_fallback": False,
                "ignore_merges": False,
                "vocab": {
                    "<unk>": 0, "h": 1, "e": 2, "l": 3, "o": 4, "o</w>": 5,
                    "he": 6, "ll": 7, "hell": 8, "hello</w>": 9,
                    "w": 10, "r": 11, "d</w>": 12, "wo": 13, "rl": 14, "worl": 15, "world</w>": 16,
                    "a": 17, "a</w>": 18,
                },
                "merges": [
                    ["h", "e"], ["l", "l"], ["he", "ll"], ["hell", "o</w>"],
                    ["w", "o"], ["r", "l"], ["wo", "rl"], ["worl", "d</w>"],
                ],
            },
        },
    ))

    # 5. BPE with continuing_subword_prefix + ignore_merges + byte_fallback
    bpe_bf_vocab: dict[str, int] = {
        "<unk>": 0, "h": 1, "@@e": 2, "@@l": 3, "@@o": 4,
        "he": 5, "hel": 6, "hello": 7, "specialwhole": 8,
    }
    nxt = 9
    for b in range(256):
        bpe_bf_vocab[f"<0x{b:02X}>"] = nxt
        nxt += 1
    fixtures.append((
        "synth_bpe_prefix_ignore_bf",
        {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [],
            "normalizer": None,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Digits", "individual_digits": False},
                    {"type": "Punctuation", "behavior": "MergedWithPrevious"},
                ],
            },
            "post_processor": None,
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "ByteFallback"},
                    {"type": "WordPiece", "prefix": "@@", "cleanup": False},
                ],
            },
            "model": {
                "type": "BPE",
                "dropout": None,
                "unk_token": "<unk>",
                "continuing_subword_prefix": "@@",
                "end_of_word_suffix": None,
                "fuse_unk": False,
                "byte_fallback": True,
                "ignore_merges": True,
                "vocab": bpe_bf_vocab,
                "merges": [["h", "@@e"], ["he", "@@l"]],
            },
        },
    ))

    # 6. CTC Decoder (cleanup=True) + Split behaviors matrix
    fixtures.append((
        "synth_ctc_and_split_behaviors",
        {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [
                {"id": 0, "content": "<pad>", "single_word": False, "lstrip": False,
                 "rstrip": False, "normalized": False, "special": False},
            ],
            "normalizer": None,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"String": "-"}, "behavior": "MergedWithNext", "invert": False},
                    {"type": "Split", "pattern": {"Regex": "[ ,]+"}, "behavior": "Contiguous", "invert": False},
                    {"type": "Split", "pattern": {"String": "."}, "behavior": "Removed", "invert": False},
                    {"type": "Split", "pattern": {"Regex": "[A-Za-z]+"}, "behavior": "Isolated", "invert": True},
                ],
            },
            "post_processor": None,
            "decoder": {
                "type": "CTC",
                "pad_token": "<pad>",
                "word_delimiter_token": "|",
                "cleanup": True,
            },
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<pad>": 0, "|": 1, "a": 2, "b": 3, "hello": 4, "world": 5, ",": 6, "!": 7,
                },
                "unk_token": "<pad>",
            },
        },
    ))

    # 7. Added tokens flag matrix (lstrip, rstrip, single_word, normalized=True/False, overlapping)
    fixtures.append((
        "synth_added_tokens_matrix",
        {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [
                {"id": 7, "content": "<|sys|>", "single_word": False, "lstrip": True,
                 "rstrip": True, "normalized": False, "special": True},
                {"id": 8, "content": "<|sys|>ext", "single_word": False, "lstrip": False,
                 "rstrip": False, "normalized": False, "special": True},
                {"id": 9, "content": "MASK", "single_word": True, "lstrip": False,
                 "rstrip": False, "normalized": False, "special": False},
                {"id": 10, "content": "café", "single_word": False, "lstrip": False,
                 "rstrip": False, "normalized": True, "special": False},
                {"id": 11, "content": "LONLY", "single_word": False, "lstrip": True,
                 "rstrip": False, "normalized": False, "special": False},
                {"id": 12, "content": "RONLY", "single_word": False, "lstrip": False,
                 "rstrip": True, "normalized": False, "special": False},
            ],
            "normalizer": {
                "type": "Sequence",
                "normalizers": [
                    {"type": "NFC"},
                    {"type": "Lowercase"},
                ],
            },
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": None,
            "decoder": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "never"},
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0, "hello": 1, "world": 2, "mask": 3, "masked": 4, "a": 5, "b": 6,
                },
                "unk_token": "<unk>",
            },
        },
    ))

    # 8. ByteLevel normalizer + ByteLevel pre_tokenizer + ByteLevel post_processor + ByteLevel decoder
    bl_vocab: dict[str, int] = {}
    # Standard GPT-2 byte-to-unicode single-byte alphabet
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    for i, c in enumerate(cs):
        bl_vocab[chr(c)] = i
    fixtures.append((
        "synth_bytelevel_normalizer",
        {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [],
            "normalizer": {"type": "ByteLevel"},
            "pre_tokenizer": None,
            "post_processor": {
                "type": "ByteLevel",
                "add_prefix_space": False,
                "trim_offsets": True,
                "use_regex": True,
            },
            "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
            "model": {
                "type": "BPE",
                "dropout": None,
                "unk_token": None,
                "continuing_subword_prefix": None,
                "end_of_word_suffix": None,
                "fuse_unk": False,
                "byte_fallback": False,
                "ignore_merges": False,
                "vocab": bl_vocab,
                "merges": [],
            },
        },
    ))

    # 9. Metaspace prepend_scheme="never" + split=False + BertNormalizer(lowercase=False, strip_accents=False)
    fixtures.append((
        "synth_bert_norm_cased_metaspace_never",
        {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [
                {"id": 0, "content": "[UNK]", "single_word": False, "lstrip": False,
                 "rstrip": False, "normalized": False, "special": True},
            ],
            "normalizer": {
                "type": "BertNormalizer",
                "clean_text": True,
                "handle_chinese_chars": True,
                "strip_accents": False,
                "lowercase": False,
            },
            "pre_tokenizer": {
                "type": "Metaspace",
                "replacement": "_",
                "prepend_scheme": "never",
                "split": False,
            },
            "post_processor": None,
            "decoder": {
                "type": "Metaspace",
                "replacement": "_",
                "prepend_scheme": "never",
            },
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 50,
                "vocab": {
                    "[UNK]": 0, "Hello": 1, "_world": 2, "CAFÉ": 3, "你": 4, "好": 5, "##o": 6,
                },
            },
        },
    ))

    # 10. Zero-length regex Split + Digits(individual=True) + WordPiece(cleanup=True)
    fixtures.append((
        "synth_zerolen_regex_digits",
        {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [
                {"id": 0, "content": "[UNK]", "single_word": False, "lstrip": False,
                 "rstrip": False, "normalized": False, "special": True},
            ],
            "normalizer": {"type": "NFKD"},
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": "(?=[A-Z])"}, "behavior": "Isolated", "invert": False},
                    {"type": "Digits", "individual_digits": True},
                ],
            },
            "post_processor": None,
            "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": True},
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {
                    "[UNK]": 0, "Hello": 1, "World": 2, "1": 3, "2": 4, "3": 5, "a": 6, "##b": 7,
                    ".": 8, ",": 9, "!": 10, "'": 11, "s": 12,
                },
            },
        },
    ))

    out: list[tuple[str, Path]] = []
    for name, obj in fixtures:
        p = tmp_dir / f"{name}.json"
        p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
        out.append((name, p))
    return out


def generate_corpus(tok_path: Path, rng: random.Random, num_cases: int) -> list[str]:
    """Build deterministic + seeded-random inputs tailored with the tokenizer's own added tokens."""
    corpus: list[str] = list(FIXED_CORPUS)

    # Pluck up to 16 added_tokens directly from the tokenizer JSON to stress added_tokens matching!
    try:
        raw = json.loads(tok_path.read_text(encoding="utf-8"))
        added = [a["content"] for a in raw.get("added_tokens", []) if a.get("content")]
    except Exception:
        added = []

    if added:
        sample_added = added[:12]
        if len(added) > 12:
            sample_added += rng.sample(added[12:], min(8, len(added) - 12))
        for tok_str in sample_added:
            corpus.append(tok_str)
            corpus.append(f"  {tok_str}  ")
            corpus.append(f"hello{tok_str}world")
            corpus.append(f"hello {tok_str} world")
        # Multi-added-token combinations
        for _ in range(min(15, max(1, len(sample_added)))):
            k = rng.randint(1, min(4, len(sample_added)))
            parts = []
            for tok_str in rng.choices(sample_added, k=k):
                sep = rng.choice(["", " ", "  ", "\n", "abc", "."])
                parts.append(sep + tok_str)
            corpus.append("".join(parts) + rng.choice(["", " ", "xyz"]))

    while len(corpus) < num_cases:
        mode = rng.randrange(5)
        if mode == 0:
            # Mixed Unicode random chunk
            n_chars = rng.randint(1, 60)
            pools = rng.sample(UNICODE_POOLS, k=rng.randint(1, 4))
            chars = [rng.choice(rng.choice(pools)) for _ in range(n_chars)]
            s = "".join(chars)
        elif mode == 1:
            # Whitespace + punctuation + contractions + digits
            frags = [
                " ", "  ", "\t", "\n", "\r\n", "\u00a0", "\u3000",
                "hello", "WORLD", "Café", "café", "e\u0301", "İ", "ß",
                "'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "'RE",
                "0", "42", "2026", "99999", ".", ",", "!", "?", "-", "_", "▁",
                "你好", "Привет", "🚀", "a", "Z",
            ]
            if added:
                frags.append(rng.choice(added))
            s = "".join(rng.choices(frags, k=rng.randint(1, 18)))
        elif mode == 2:
            # Combining marks stress
            base = rng.choice(["a", "e", "i", "o", "u", "A", "E", "I", "O", "U", "n", "c", "İ", "й"])
            marks = "".join(rng.choices(["\u0300", "\u0301", "\u0302", "\u0307", "\u0308", "\u0327"],
                                        k=rng.randint(1, 4)))
            s = rng.choice(["", " ", "x"]) + base + marks + rng.choice(["", " ", "y", "!"])
        elif mode == 3:
            # Repeated delimiter / edge whitespace
            c = rng.choice([" ", "\t", "\n", "-", ".", "|", "▁", "_", "#", "<", ">", "0", "9"])
            s = c * rng.randint(1, 20) + rng.choice(["", "abc", "ABC", "你好"]) + c * rng.randint(0, 10)
        else:
            # Mixed scripts transitions (stress UnicodeScripts & regex boundaries)
            segs = [
                "abc", "XYZ", "1234", "Привет", "你好", "にほんご", "한국어",
                "العربية", "עברית", "हिन्दी", "ไทย", "Ελληνικά", "🚀✨", "   ", "...",
            ]
            s = "".join(rng.choices(segs, k=rng.randint(2, 10)))
        corpus.append(s)

    return corpus[:num_cases]


def run_cli_batch(cli_path: str, tok_path: Path, cmds: list[str],
                  no_fastpath: bool = False) -> list[str]:
    argv = [cli_path, str(tok_path)]
    if no_fastpath:
        argv.append("--no-fastpath")
    payload = ("\n".join(cmds) + "\nQ\n").encode("ascii")
    proc = subprocess.run(argv, input=payload, capture_output=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(
            f"CLI failed (rc={proc.returncode}) on {tok_path} (no_fastpath={no_fastpath}): "
            f"{proc.stderr.decode('utf-8', 'replace').strip()}"
        )
    lines = proc.stdout.decode("ascii").splitlines()
    if len(lines) != len(cmds):
        raise RuntimeError(
            f"CLI output count mismatch on {tok_path}: expected {len(cmds)}, got {len(lines)}"
        )
    return lines


def parse_cli_ids(line: str) -> list[int]:
    if not line.startswith("OK "):
        raise RuntimeError(f"CLI error response: {line}")
    rest = line[3:]
    if not rest:
        return []
    return [int(x) for x in rest.split(",")]


def parse_cli_bytes(line: str) -> str:
    if not line.startswith("OK "):
        raise RuntimeError(f"CLI error response: {line}")
    return bytes.fromhex(line[3:]).decode("utf-8", errors="surrogatepass")


def fuzz_one(name: str, tok_path: Path, cli_path: str, seed: int, num_cases: int,
             max_mismatches: int) -> tuple[int, int, list[str]]:
    """Run full differential fuzz on one tokenizer. Returns (checks, mismatches, details)."""
    rng = random.Random(seed)
    corpus = generate_corpus(tok_path, rng, num_cases)

    hf_tok = Tokenizer.from_file(str(tok_path))

    # Build batch commands: for each text -> E0, E1, D0(hf_e0_ids), D1(hf_e1_ids)
    hf_e0: list[list[int]] = []
    hf_e1: list[list[int]] = []
    hf_d0: list[str] = []
    hf_d1: list[str] = []
    cmds: list[str] = []

    for text in corpus:
        hx = text.encode("utf-8").hex()
        e0 = hf_tok.encode(text, add_special_tokens=False).ids
        e1 = hf_tok.encode(text, add_special_tokens=True).ids
        d0 = hf_tok.decode(e0, skip_special_tokens=False)
        d1 = hf_tok.decode(e1, skip_special_tokens=True)

        hf_e0.append(e0)
        hf_e1.append(e1)
        hf_d0.append(d0)
        hf_d1.append(d1)

        cmds.append(f"E0 {hx}")
        cmds.append(f"E1 {hx}")
        cmds.append("D0 " + ",".join(str(x) for x in e0))
        cmds.append("D1 " + ",".join(str(x) for x in e1))

    out_fast = run_cli_batch(cli_path, tok_path, cmds, no_fastpath=False)
    out_onig = run_cli_batch(cli_path, tok_path, cmds, no_fastpath=True)

    checks = 0
    mismatches = 0
    details: list[str] = []

    for idx, text in enumerate(corpus):
        base = idx * 4
        # Check fastpath == Oniguruma-only
        for off, op_name in enumerate(("E0", "E1", "D0", "D1")):
            checks += 1
            if out_fast[base + off] != out_onig[base + off]:
                mismatches += 1
                if len(details) < max_mismatches:
                    details.append(
                        f"[{name}] FASTPATH!=ONIG {op_name} case={idx} text={text!r}\n"
                        f"  fast: {out_fast[base + off]}\n"
                        f"  onig: {out_onig[base + off]}"
                    )

        # Check E0
        checks += 1
        got_e0 = parse_cli_ids(out_fast[base + 0])
        if got_e0 != hf_e0[idx]:
            mismatches += 1
            if len(details) < max_mismatches:
                details.append(
                    f"[{name}] MISMATCH encode(add_special=False) case={idx} text={text!r}\n"
                    f"  HF   : {hf_e0[idx]} tokens={[hf_tok.id_to_token(i) for i in hf_e0[idx]]}\n"
                    f"  Velri: {got_e0} tokens={[hf_tok.id_to_token(i) for i in got_e0]}"
                )

        # Check E1
        checks += 1
        got_e1 = parse_cli_ids(out_fast[base + 1])
        if got_e1 != hf_e1[idx]:
            mismatches += 1
            if len(details) < max_mismatches:
                details.append(
                    f"[{name}] MISMATCH encode(add_special=True) case={idx} text={text!r}\n"
                    f"  HF   : {hf_e1[idx]} tokens={[hf_tok.id_to_token(i) for i in hf_e1[idx]]}\n"
                    f"  Velri: {got_e1} tokens={[hf_tok.id_to_token(i) for i in got_e1]}"
                )

        # Check D0
        checks += 1
        got_d0 = parse_cli_bytes(out_fast[base + 2])
        if got_d0 != hf_d0[idx]:
            mismatches += 1
            if len(details) < max_mismatches:
                details.append(
                    f"[{name}] MISMATCH decode(skip_special=False) case={idx} ids={hf_e0[idx]} "
                    f"tokens={[hf_tok.id_to_token(i) for i in hf_e0[idx]]}\n"
                    f"  HF   : {hf_d0[idx]!r}\n"
                    f"  Velri: {got_d0!r}"
                )

        # Check D1
        checks += 1
        got_d1 = parse_cli_bytes(out_fast[base + 3])
        if got_d1 != hf_d1[idx]:
            mismatches += 1
            if len(details) < max_mismatches:
                details.append(
                    f"[{name}] MISMATCH decode(skip_special=True) case={idx} ids={hf_e1[idx]} "
                    f"tokens={[hf_tok.id_to_token(i) for i in hf_e1[idx]]}\n"
                    f"  HF   : {hf_d1[idx]!r}\n"
                    f"  Velri: {got_d1!r}"
                )

    return checks, mismatches, details


def main() -> int:
    ap = argparse.ArgumentParser(description="Differential fuzzer for Velri tokenizer vs HF tokenizers.")
    ap.add_argument("--cli", required=True, help="Path to velri_tok_fuzz_cli binary")
    ap.add_argument("--models-dir", default=".fuzz-cache/models",
                    help="Directory containing HF model subdirs with tokenizer.json")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--cases", type=int, default=250, help="Inputs per tokenizer")
    ap.add_argument("--max-mismatches", type=int, default=10,
                    help="Max detailed mismatches to print per tokenizer")
    ap.add_argument("--filter", default="", help="Optional substring filter on tokenizer name")
    args = ap.parse_args()

    targets: list[tuple[str, Path]] = []
    models_root = Path(args.models_dir)
    if models_root.is_dir():
        for p in sorted(models_root.glob("*/tokenizer.json")):
            targets.append((p.parent.name, p))

    with tempfile.TemporaryDirectory(prefix="velri_tok_synth_") as tmp:
        synth = build_synthetic_fixtures(Path(tmp))
        targets.extend(synth)

        if args.filter:
            targets = [(n, p) for (n, p) in targets if args.filter in n]

        if not targets:
            print("ERROR: no tokenizers found to fuzz", file=sys.stderr)
            return 2

        total_checks = 0
        total_mismatches = 0
        failed_models: list[str] = []

        for idx, (name, path) in enumerate(targets):
            try:
                checks, mismatches, details = fuzz_one(
                    name, path, args.cli, args.seed + idx * 1009, args.cases, args.max_mismatches
                )
            except Exception as exc:
                print(f"FAIL  {name}: {exc}", file=sys.stderr)
                failed_models.append(name)
                total_mismatches += 1
                continue

            total_checks += checks
            total_mismatches += mismatches
            status = "PASS" if mismatches == 0 else f"FAIL ({mismatches} mismatches)"
            print(f"{status:24s} {name:46s} ({checks} checks)")
            if mismatches > 0:
                failed_models.append(name)
                for d in details:
                    print(d)

        print("-" * 80)
        print(
            f"Summary: {len(targets)} tokenizers, {total_checks} differential checks, "
            f"{total_mismatches} mismatches"
        )
        if total_mismatches > 0:
            print(f"Failed tokenizers ({len(failed_models)}): {', '.join(failed_models)}")
            return 1
        return 0


if __name__ == "__main__":
    sys.exit(main())
