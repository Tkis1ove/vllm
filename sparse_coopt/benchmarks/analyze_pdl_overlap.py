#!/usr/bin/env python3
"""Per-layer Chrome Trace timestamp forensics for Blackwell SM103 PDL overlap analysis.

Reads Rank-0 PyTorch Profiler Chrome Traces (`*rank0*.pt.trace.json.gz`) across COOPT=0..4
and separates the 38 sparse layers (L2..L39) into:
  - 8 index-source layers: L2, L8, L14, L20, L24, L28, L32, L36
  - 30 consumer layers: all remaining sparse layers where Opt-1a removes the slot kernel

Outputs:
  1. pdl_overlap_forensics.json (structured per-level / per-trace summary)
  2. pdl_overlap_forensics.csv  (flat tabular summary for independent verification)

Also supports `--export-csv-only` to regenerate `pdl_overlap_forensics.csv` directly from
an existing `pdl_overlap_forensics.json` without needing the large compressed traces locally.
"""
import argparse
import csv
import glob
import gzip
import json
import os
import statistics
from pathlib import Path

LEVELS = [
    ("COOPT0_Vanilla", "coopt0_vanilla"),
    ("COOPT1_Opt1", "coopt1_opt1"),
    ("COOPT2_Opt1_2", "coopt2_opt1_2"),
    ("COOPT3_Opt1_2_3", "coopt3_opt1_2_3"),
    ("COOPT4_Opt1_2_3_4", "coopt4_opt1_2_3_4"),
]
TRACE_LABELS = [
    "Prefill_64K_C1",
    "PureDecode_64K_C16",
    "PureDecode_64K_C32",
    "PureDecode_112K_C8",
]
SOURCE_LAYERS = {2, 8, 14, 20, 24, 28, 32, 36}
SOURCE_IDX = {layer - 2 for layer in SOURCE_LAYERS}  # {0, 6, 12, 18, 22, 26, 30, 34}


def is_swapab(name: str) -> bool:
    n = name.lower()
    return (
        "tensorptrbf16gmemalign16o5125121_tensorptri8gmemalign16o325285281_tensorptri32" in n
        or "swapab" in n
    )


def is_qnorm(name: str) -> bool:
    return "fusedDeepseekV4QNormRopeKVRopeQuantInsertKernel" in name


def is_slot_kern(name: str) -> bool:
    n = name.lower()
    return (
        "_compute_global_topk_indices_and_lens" in n
        or "bishe_compute_global_topk_slots" in n
        or "bishe_fused_remap_and_kv_slots" in n
    )


def analyze_trace_pdl(path: str) -> dict:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        evts = [
            e
            for e in json.load(f).get("traceEvents", [])
            if e.get("ph") == "X" and e.get("cat") == "kernel" and "ts" in e and "dur" in e
        ]
    evts.sort(key=lambda e: (e["ts"], e["dur"]))
    sw_indices = [i for i, e in enumerate(evts) if is_swapab(e["name"])]
    steps = len(sw_indices) // 38

    src_durs, cons_durs = [], []
    src_gaps, cons_gaps = [], []
    cons_prev_slot_durs = []
    cons_wall_spans, src_wall_spans = [], []
    prev_names_cons = {}

    for st in range(steps):
        for k in range(38):
            idx = sw_indices[st * 38 + k]
            sw = evts[idx]
            sw_start = float(sw["ts"])
            sw_dur = float(sw["dur"])
            sw_end = sw_start + sw_dur
            tid = sw.get("tid")

            prev_same = None
            qnorm_ev = None
            slot_ev = None
            for j in range(idx - 1, max(-1, idx - 15), -1):
                ej = evts[j]
                if ej.get("tid") != tid:
                    continue
                if prev_same is None:
                    prev_same = ej
                if slot_ev is None and is_slot_kern(ej["name"]):
                    slot_ev = ej
                if is_qnorm(ej["name"]):
                    qnorm_ev = ej
                    break
            if qnorm_ev is None:
                continue

            qn_end = float(qnorm_ev["ts"]) + float(qnorm_ev["dur"])
            wall_after_qn = sw_end - qn_end
            gap_from_prev = (
                sw_start - (float(prev_same["ts"]) + float(prev_same["dur"]))
                if prev_same
                else 0.0
            )

            if k in SOURCE_IDX:
                src_durs.append(sw_dur)
                src_gaps.append(gap_from_prev)
                src_wall_spans.append(wall_after_qn)
            else:
                cons_durs.append(sw_dur)
                cons_gaps.append(gap_from_prev)
                cons_wall_spans.append(wall_after_qn)
                if slot_ev is not None:
                    cons_prev_slot_durs.append(float(slot_ev["dur"]))
                if prev_same:
                    pn = prev_same["name"][:55]
                    prev_names_cons[pn] = prev_names_cons.get(pn, 0) + 1

    return {
        "steps": steps,
        "source_8_layers": {
            "swapab_dur_us": round(statistics.mean(src_durs), 3) if src_durs else 0.0,
            "prev_to_swapab_gap_us": round(statistics.mean(src_gaps), 3) if src_gaps else 0.0,
            "qnorm_end_to_swapab_end_us": round(statistics.mean(src_wall_spans), 3) if src_wall_spans else 0.0,
        },
        "consumer_30_layers": {
            "swapab_dur_us": round(statistics.mean(cons_durs), 3) if cons_durs else 0.0,
            "prev_to_swapab_gap_us": round(statistics.mean(cons_gaps), 3) if cons_gaps else 0.0,
            "slot_kern_dur_us": round(statistics.mean(cons_prev_slot_durs), 3) if cons_prev_slot_durs else 0.0,
            "qnorm_end_to_swapab_end_us": round(statistics.mean(cons_wall_spans), 3) if cons_wall_spans else 0.0,
            "top_prev_kernel": sorted(prev_names_cons.items(), key=lambda x: -x[1])[:2],
        },
        "step_30_consumer_wall_total_us": (
            round(30.0 * statistics.mean(cons_wall_spans), 2) if cons_wall_spans else 0.0
        ),
        "step_38_swapab_self_total_us": (
            round(8.0 * statistics.mean(src_durs) + 30.0 * statistics.mean(cons_durs), 2)
            if (src_durs and cons_durs)
            else 0.0
        ),
    }


def export_csv(data: dict, csv_path: Path) -> None:
    fieldnames = [
        "level",
        "trace_workload",
        "steps",
        "src8_swapab_dur_us",
        "src8_prev_gap_us",
        "src8_qnorm_end_to_swapab_end_us",
        "cons30_swapab_dur_us",
        "cons30_prev_gap_us",
        "cons30_slot_kern_dur_us",
        "cons30_qnorm_end_to_swapab_end_us",
        "cons30_top_prev_kernel",
        "step_30_consumer_wall_total_us",
        "step_38_swapab_self_total_us",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for lvl, _ in LEVELS:
            if lvl not in data:
                continue
            for tname in ("PureDecode_64K_C16", "PureDecode_64K_C32", "PureDecode_112K_C8"):
                r = data[lvl].get(tname)
                if not r:
                    continue
                s8 = r["source_8_layers"]
                c30 = r["consumer_30_layers"]
                top_prev = c30.get("top_prev_kernel", [])
                top_prev_name = top_prev[0][0] if top_prev else ""
                writer.writerow(
                    {
                        "level": lvl,
                        "trace_workload": tname,
                        "steps": r["steps"],
                        "src8_swapab_dur_us": s8["swapab_dur_us"],
                        "src8_prev_gap_us": s8["prev_to_swapab_gap_us"],
                        "src8_qnorm_end_to_swapab_end_us": s8["qnorm_end_to_swapab_end_us"],
                        "cons30_swapab_dur_us": c30["swapab_dur_us"],
                        "cons30_prev_gap_us": c30["prev_to_swapab_gap_us"],
                        "cons30_slot_kern_dur_us": c30["slot_kern_dur_us"],
                        "cons30_qnorm_end_to_swapab_end_us": c30["qnorm_end_to_swapab_end_us"],
                        "cons30_top_prev_kernel": top_prev_name,
                        "step_30_consumer_wall_total_us": r["step_30_consumer_wall_total_us"],
                        "step_38_swapab_self_total_us": r["step_38_swapab_self_total_us"],
                    }
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Chrome Traces for Blackwell PDL overlap forensics.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results_v4",
        help="Path to results_v4 directory containing per-level trace/ folders or pdl_overlap_forensics.json",
    )
    parser.add_argument(
        "--export-csv-only",
        action="store_true",
        help="Read existing pdl_overlap_forensics.json and write pdl_overlap_forensics.csv",
    )
    args = parser.parse_args()

    json_path = args.results_dir / "pdl_overlap_forensics.json"
    csv_path = args.results_dir / "pdl_overlap_forensics.csv"

    if args.export_csv_only:
        with open(json_path, encoding="utf-8") as f:
            out = json.load(f)
        export_csv(out, csv_path)
        print(f"Exported CSV from existing JSON -> {csv_path}")
        return

    out = {}
    for label, subdir in LEVELS:
        traces = sorted(
            glob.glob(str(args.results_dir / subdir / "trace" / "*rank0*.pt.trace.json.gz"))
        )
        out[label] = {}
        for idx, tp in enumerate(traces):
            tlabel = TRACE_LABELS[idx] if idx < len(TRACE_LABELS) else f"Trace_{idx}"
            if not tlabel.startswith("PureDecode_"):
                continue
            out[label][tlabel] = analyze_trace_pdl(tp)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    export_csv(out, csv_path)
    print(f"Saved PDL forensics JSON -> {json_path}")
    print(f"Saved PDL forensics CSV  -> {csv_path}")


if __name__ == "__main__":
    main()
