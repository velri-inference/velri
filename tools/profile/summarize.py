#!/usr/bin/env python3
"""Aggregate in-session dispatch traces (decode, prefill, CPU, Vulkan, hybrid, custom VTQ ops)."""
import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

# GB/s, INT8 TOPS, FP32 TFLOPS; independent sustained calibrations, not fitted to these traces.
REFERENCE = {
    "avx2": (69.40, 4.779, 2.760),
    "avx512": (70.50, 22.193, 5.540),
    "vulkan": (838.196, 393.425, 47.410),
}


@dataclass
class Work:
    calls: int = 0
    bytes: int = 0
    f32: int = 0
    int8: int = 0
    ns: float = 0.0


def parse_op_term(term):
    """Parse one '+'-separated op descriptor into (kind, dims_list)."""
    parts = term.split(":")
    if len(parts) >= 3 and parts[0] == "custom":
        kind = f"custom:{parts[1]}"
        dim_str = parts[2]
    elif len(parts) >= 2:
        kind = parts[0]
        dim_str = parts[1]
    else:
        return term, []
    dims = []
    for tok in dim_str.split("x"):
        try:
            dims.append(int(tok))
        except ValueError:
            return kind, []
    return kind, dims


def op_kind_signature(operations):
    """Collapse per-shape dimensions into an op-kind signature while keeping custom op names."""
    kinds = []
    for term in operations.split("+"):
        kind, _ = parse_op_term(term)
        kinds.append(kind)
    return "+".join(kinds)


def account(operations, pipe, position):
    """Minimum logical tensor bytes and useful arithmetic where a closed-form model exists."""
    ops = [parse_op_term(s) for s in operations.split("+")]
    b = f = i = 0
    for name, dims in ops:
        if not dims:
            return 0, 0, 0
        d = dims[0]
        if name == "W8A8" and len(dims) == 2:
            m, k = dims
            b += m * k + k + 8 * m + 4
            i += 2 * m * k
        elif name == "linear" and len(dims) == 2:
            m, k = dims
            b += 4 * (m * k + k + m)
            f += 2 * m * k
        elif name == "quant":
            b += 5 * d + 4
            f += d + 2
        elif name == "rms":
            b += 12 * d
            f += 4 * d + 3
        elif name in ("residual-rms", "add_rmsnorm"):
            b += 20 * d
            f += 5 * d + 3
        elif name in ("gated", "gated_act"):
            b += 12 * d
            f += 3 * d
        elif name == "act":
            b += 8 * d
            f += 2 * d
        elif name == "mul":
            b += 12 * d
            f += d
        elif name == "rope" and len(dims) == 3:
            h, hd, rot = dims
            b += 8 * h * hd + 4 * rot
            f += 3 * h * rot
        elif name == "residual":
            b += 12 * d
            f += d
        elif name in ("embedding", "gather"):
            b += 8 * d + 4
        elif name in ("last", "slice-read", "slice-write"):
            b += 8 * d
        elif name in ("attention", "sdpa") and len(dims) == 5:
            h, g, dk, dv, item = dims
            append = (4 + item) * g * (dk + dv)
            if pipe in ("KV_APPEND_F32", "KV_APPEND_F16KV"):
                b += append
            else:
                f += 2 * h * (dk + dv) * (position + 1)
                b += 4 * h * (dk + dv) + item * g * (dk + dv) * (position + 1)
                if pipe in ("cpu", "CPU", "ATTENTION_DECODE_F32_INLINE_APPEND"):
                    b += append
        elif name == "delta_rule" and len(dims) == 3:
            hv, dk, dv = dims
            b += 8 * hv * dk * dv  # state R+W (F32)
            f += 6 * hv * dk * dv
        elif name == "sampler":
            b += 4 * d + 4
        elif name == "readback":
            b += d
        elif name == "empty":
            pass
        else:
            return 0, 0, 0

    names = [name for name, _ in ops]
    if len(ops) > 1 and names[-1] == "residual" and ("W8A8" in names or "linear" in names):
        b -= 4 * ops[-1][1][0]
        names = names[:-1]
        ops = ops[:-1]
    if len(ops) > 1:
        if names == ["rms", "quant"]:
            b -= 4 * ops[0][1][0]
        elif names == ["residual", "rms"]:
            b -= 4 * ops[0][1][0]
        elif names == ["residual", "rms", "quant"]:
            b -= 8 * ops[0][1][0]
        elif names == ["act", "mul"]:
            b -= 8 * ops[0][1][0]
        elif names == ["act", "mul", "quant"]:
            b -= 12 * ops[0][1][0]
        elif names == ["quant", "W8A8"]:
            b -= ops[0][1][0] + 4
        elif names == ["W8A8", "W8A8", "gated"]:
            m, k = ops[0][1]
            b -= k + 4 + 12 * m
        elif names == ["W8A8", "W8A8", "act", "mul"]:
            m, k = ops[0][1]
            b -= k + 4 + 20 * m
        elif names == ["linear", "linear", "act", "mul"]:
            m, k = ops[0][1]
            b -= 4 * k + 20 * m
        elif names == ["rms", "quant", "W8A8", "W8A8", "gated"]:
            m, k = ops[2][1]
            b -= 4 * k + 2 * (k + 4) + 12 * m
        elif names == ["rms", "quant", "W8A8", "W8A8", "act", "mul"]:
            m, k = ops[2][1]
            b -= 4 * k + 2 * (k + 4) + 20 * m
        elif names == ["rms", "linear", "linear", "act", "mul"]:
            m, k = ops[1][1]
            b -= 8 * k + 20 * m
        elif names == ["W8A8", "W8A8", "W8A8", "rope", "rope"]:
            q, k = ops[0][1]
            kv = ops[1][1][0]
            b -= 2 * (k + 4) + 8 * (q + kv) + 4 * ops[3][1][-1]
        elif names == ["rms", "quant", "W8A8", "W8A8", "W8A8", "rope", "rope"]:
            q, k = ops[2][1]
            kv = ops[3][1][0]
            b -= 4 * k + 3 * (k + 4) + 8 * (q + kv) + 4 * ops[5][1][-1]
        elif names == ["linear", "linear", "linear", "rope", "rope"]:
            q, k = ops[0][1]
            kv = ops[1][1][0]
            b -= 8 * k + 8 * (q + kv) + 4 * ops[3][1][-1]
        elif names == ["rms", "linear", "linear", "linear", "rope", "rope"]:
            q, k = ops[1][1]
            kv = ops[2][1][0]
            b -= 12 * k + 8 * (q + kv) + 4 * ops[4][1][-1]
        elif len(names) >= 6 and names[-1] in ("attention", "sdpa") and names[-3:-1] == ["rope", "rope"]:
            if names[:-1] == ["linear", "linear", "linear", "rope", "rope"]:
                q, k = ops[0][1]
                kv = ops[1][1][0]
                b -= 8 * k + 8 * (q + kv) + 4 * ops[3][1][-1]
            elif names[:-1] == ["rms", "linear", "linear", "linear", "rope", "rope"]:
                q, k = ops[1][1]
                kv = ops[2][1][0]
                b -= 12 * k + 8 * (q + kv) + 4 * ops[4][1][-1]
            elif names[:-1] == ["W8A8", "W8A8", "W8A8", "rope", "rope"]:
                q, k = ops[0][1]
                kv = ops[1][1][0]
                b -= 2 * (k + 4) + 8 * (q + kv) + 4 * ops[3][1][-1]
            elif names[:-1] == ["rms", "quant", "W8A8", "W8A8", "W8A8", "rope", "rope"]:
                q, k = ops[2][1]
                kv = ops[3][1][0]
                b -= 4 * k + 3 * (k + 4) + 8 * (q + kv) + 4 * ops[5][1][-1]
            else:
                return 0, 0, 0
        elif all(n == "W8A8" for n in names):
            b -= (len(ops) - 1) * (ops[0][1][1] + 4)
        elif all(n == "linear" for n in names):
            b -= (len(ops) - 1) * (4 * ops[0][1][1])
        else:
            return 0, 0, 0
    return max(0, b), max(0, f), max(0, i)


def parse_cmake_pipelines(text):
    """Parse velri_vk_pipe / velri_vk_pipe_f16kv_pair declarations from vulkan CMakeLists.txt."""
    names = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("function("):
            while i < len(lines) and not lines[i].strip().startswith("endfunction"):
                i += 1
            i += 1
            continue
        m_fe = re.match(r"^foreach\(\s*(\w+)\s+([^)]+)\)", line)
        if m_fe:
            var, vals = m_fe.group(1), m_fe.group(2).split()
            body = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("endforeach"):
                body.append(lines[i])
                i += 1
            body_text = "\n".join(body)
            for v in vals:
                expanded = body_text.replace(f"${{{var}}}", v)
                names.extend(parse_cmake_pipelines(expanded))
            i += 1
            continue
        m_pair = re.match(r"^velri_vk_pipe_f16kv_pair\(\s*([A-Za-z0-9_]+)\b", line)
        if m_pair:
            base = m_pair.group(1)
            names.append(f"{base}_F32")
            names.append(f"{base}_F16KV")
            i += 1
            continue
        m_one = re.match(r"^velri_vk_pipe\(\s*([A-Za-z0-9_]+)\b", line)
        if m_one:
            names.append(m_one.group(1))
        i += 1
    return names


def load_pipeline_names(vk_header):
    """Extract Vulkan pipeline names from generated velri_vk_pipelines.h, backend.h, or CMakeLists.txt."""
    repo_root = Path(__file__).resolve().parents[2]
    candidates = []
    if vk_header is not None:
        candidates.append(vk_header)
    candidates.extend([
        repo_root / "build/velri-lib/generated/vulkan/velri_vk_pipelines.h",
        repo_root / "velri-lib/src/backend/vulkan/backend.h",
        repo_root / "velri-lib/src/backend/vulkan/CMakeLists.txt",
    ])
    for cand in candidates:
        if not cand.is_file():
            continue
        text = cand.read_text(encoding="utf-8", errors="replace")
        names = re.findall(r"^\s*X\((\w+),", text, re.M)
        if names:
            return dict(enumerate(names))
        names = re.findall(r"^    PIPE_(\w+)(?: = 0)?,", text, re.M)
        if names:
            return dict(enumerate(names))
        if cand.name == "CMakeLists.txt":
            names = parse_cmake_pipelines(text)
            if names:
                return dict(enumerate(names))
    return {}


def resolve_pipe_name(pid, ops, pipelines):
    if pid == -4 and ops.startswith("sampler:"):
        return "host_sampler"
    if pid in pipelines:
        return pipelines[pid]
    return f"PIPE_{pid}"


def summarize_file(path, table, pipelines, group_by):
    counts = Counter()
    with path.open(encoding="utf-8") as fd:
        records = list(csv.DictReader(fd))
    for n, row in enumerate(records):
        pos = int(row["position"])
        seq = int(row["sequence"])
        counts[seq, pos] += 1
        pid = int(row["pipeline"])
        ops_str = row["ops"]
        pipe = resolve_pipe_name(pid, ops_str, pipelines)
        if pipe == "ATTENTION_DECODE_F32" and int(row["gy"]) > 1:
            prev = records[n - 1] if n else None
            if prev is None or "KV_APPEND" not in resolve_pipe_name(
                int(prev["pipeline"]), prev["ops"], pipelines
            ):
                if ops_str.startswith(("attention:", "sdpa:")):
                    pipe += "_INLINE_APPEND"
        label = op_kind_signature(ops_str) if group_by == "kind" else ops_str
        key = (pipe, label)
        b, f, i = account(ops_str, pipe, pos)
        w = table[key]
        w.ns += float(row["ns"])
        w.bytes += b
        w.int8 += i
        w.f32 += f
        w.calls += 1
    return len(counts)


def percentage(measured, reference):
    return 100 * (measured / reference - 1) if reference else ""


def metrics(w, device, kernel):
    bw, int_peak, fp_peak = REFERENCE[device]
    if kernel == "host_sampler":
        bw = REFERENCE["avx2"][0]
    if kernel == "logit_readback":
        bw = 57.8066
    amount = w.int8 or w.f32
    throughput = (amount / w.ns / 1e3) if amount else (w.bytes / w.ns if w.ns > 0.0 else 0.0)
    peak = int_peak if w.int8 else fp_peak if w.f32 else None
    roof = min(peak, bw * amount / w.bytes / 1e3) if (peak and w.bytes) else bw
    return (
        "TOPS" if w.int8 else "TFLOPS" if w.f32 else "GB/s",
        throughput,
        peak,
        percentage(throughput, peak),
        roof,
        percentage(throughput, roof),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=REFERENCE)
    parser.add_argument("traces", nargs="+", type=Path, help="one or more profiler CSV traces")
    parser.add_argument("--vk-header", type=Path, default=None,
                        help="path to velri_vk_pipelines.h or backend.h")
    parser.add_argument("--group-by", choices=("shape", "kind"), default="shape",
                        help="group by exact op+shape or collapsed op kind")
    parser.add_argument("--tokens", type=int, default=0,
                        help="tokens per trace for ms/tok (default: unique steps in trace; set to prompt_len for prefill)")
    parser.add_argument("--table", action="store_true",
                        help="print aligned human-readable summary table instead of CSV")
    args = parser.parse_args()

    pipelines = load_pipeline_names(args.vk_header)
    pipelines.update({
        -1: "cpu",
        -2: "empty_bracket",
        -3: "logit_readback",
        -4: "custom",
        -5: "host_sampler",
    })

    totals = defaultdict(Work)
    step_counts = []
    for path in args.traces:
        step_counts.append(summarize_file(path, totals, pipelines, args.group_by))

    rep = len(args.traces)
    avg_steps = sum(step_counts) / rep if rep else 1.0
    toks_per_trace = float(args.tokens) if args.tokens > 0 else max(avg_steps, 1.0)
    grand_ns = sum(w.ns for w in totals.values())
    grand_ms = grand_ns / rep / 1e6 if rep else 0.0

    rows_sorted = sorted(totals.items(), key=lambda pair: -pair[1].ns)
    if args.table:
        print(
            f"# device={args.device} traces={rep} steps/trace={avg_steps:.1f} "
            f"tokens/trace={toks_per_trace:.0f} total_ms={grand_ms:.3f} "
            f"ms/tok={grand_ms / toks_per_trace:.4f}"
        )
        print(
            f"{'kernel':<28} {'operations_and_shape':<46} {'calls':>7} "
            f"{'total_ms':>10} {'pct':>7} {'ms/tok':>10} {'us/call':>10}"
        )
        print("-" * 124)
        for (kernel, operations), w in rows_sorted:
            t_ms = w.ns / rep / 1e6
            pct = (100.0 * w.ns / grand_ns) if grand_ns > 0.0 else 0.0
            ms_tok = t_ms / toks_per_trace
            us_call = (w.ns / w.calls / 1000.0) if w.calls else 0.0
            print(
                f"{kernel:<28} {operations:<46} {w.calls / rep:7.1f} "
                f"{t_ms:10.3f} {pct:6.2f}% {ms_tok:10.4f} {us_call:10.2f}"
            )
        return

    is_multi_token = toks_per_trace > avg_steps
    out = csv.writer(sys.stdout)
    out.writerow((
        "kernel", "operations_and_shape", "calls", "us_per_call", "total_ms",
        "pct", "ms_per_tok", "unit", "rate", "compute_peak", "delta_compute_pct",
        "streaming_roof", "delta_roof_pct", "logical_GB_s", "logical_bytes_per_call",
        "int8_ops_per_call", "fp32_ops_per_call",
    ))
    for (kernel, operations), w in rows_sorted:
        t_ms = w.ns / rep / 1e6
        pct = (100.0 * w.ns / grand_ns) if grand_ns > 0.0 else 0.0
        ms_tok = t_ms / toks_per_trace
        us_call = (w.ns / w.calls / 1000.0) if w.calls else 0.0
        prefix = [kernel, operations, w.calls / rep, us_call, t_ms, pct, ms_tok]
        if is_multi_token:
            # Analytic cost model in account() assumes T=1 per step; suppress on multi-token prefill.
            fields = prefix + ["", "", "", "", "", "", "", "", "", ""]
        else:
            rates = metrics(w, args.device, kernel) if (w.bytes and w.ns > 0.0) else ("", "", "", "", "", "")
            gb_s = (w.bytes / w.ns) if (w.bytes and w.ns > 0.0) else 0.0
            fields = prefix + list(rates) + [gb_s, w.bytes / w.calls, w.int8 / w.calls, w.f32 / w.calls]
        out.writerow([round(v, 6) if isinstance(v, float) else v for v in fields])


if __name__ == "__main__":
    main()
