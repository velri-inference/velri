#!/usr/bin/env python3
"""Generate golden chat-template render outputs using Python jinja2 3.x configured like HF apply_chat_template.

Not executed by ctest; committed golden files under `tests/apps/templates/golden/` are verified
byte-for-byte by `test_oai_server`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

from jinja2 import exceptions as j2_exc
from jinja2.sandbox import ImmutableSandboxedEnvironment


ROOT = Path(__file__).resolve().parent / "templates"


def make_hf_env(fixed_ts: int) -> ImmutableSandboxedEnvironment:
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=["jinja2.ext.loopcontrols"],
    )

    def raise_exception(message: str) -> None:
        raise j2_exc.TemplateError(message)

    def strftime_now(fmt: str) -> str:
        return datetime.fromtimestamp(fixed_ts, tz=timezone.utc).strftime(fmt)

    def tojson_hf(
        x: object,
        ensure_ascii: bool = False,
        indent: int | None = None,
        separators: tuple[str, str] | None = None,
        sort_keys: bool = False,
    ) -> str:
        return json.dumps(
            x,
            ensure_ascii=ensure_ascii,
            indent=indent,
            separators=separators,
            sort_keys=sort_keys,
        )

    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = strftime_now
    env.filters["tojson"] = tojson_hf
    return env


def main() -> None:
    meta = json.loads((ROOT / "fixtures_meta.json").read_text(encoding="utf-8"))
    conv_doc = json.loads((ROOT / "conversations.json").read_text(encoding="utf-8"))
    fixed_ts = int(conv_doc["now_unix_sec"])
    env = make_hf_env(fixed_ts)

    golden_dir = ROOT / "golden"
    golden_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    errors = 0
    for fix_name, fix_info in meta.items():
        tpl_src = (ROOT / f"{fix_name}.jinja").read_text(encoding="utf-8")
        tpl = env.from_string(tpl_src)
        fix_out = golden_dir / fix_name
        fix_out.mkdir(parents=True, exist_ok=True)

        for conv in conv_doc["conversations"]:
            cname = conv["name"]
            kwargs: dict[str, object] = {
                "messages": conv["messages"],
                "tools": conv.get("tools", None),
                "add_generation_prompt": bool(conv["add_generation_prompt"]),
                "enable_thinking": bool(conv["enable_thinking"]),
                "bos_token": fix_info["bos_token"],
                "eos_token": fix_info["eos_token"],
            }

            out_path = fix_out / f"{cname}.txt"
            err_path = fix_out / f"{cname}.err"
            if out_path.exists():
                out_path.unlink()
            if err_path.exists():
                err_path.unlink()

            try:
                rendered = tpl.render(**kwargs)
                out_path.write_bytes(rendered.encode("utf-8"))
                total += 1
            except j2_exc.TemplateError as exc:
                err_path.write_text(f"TEMPLATE_ERROR:{exc}", encoding="utf-8")
                errors += 1
            except Exception as exc:
                err_path.write_text(f"RUNTIME_ERROR:{type(exc).__name__}:{exc}", encoding="utf-8")
                errors += 1

    print(f"Generated {total} golden renders and {errors} expected-error fixtures across {len(meta)} templates.")


if __name__ == "__main__":
    main()
