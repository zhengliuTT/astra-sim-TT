"""Build per-op utilization timelines for the eight TZR6 AICLK state scenarios."""
import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.table import Table, TableStyleInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ep192_prefetch_timeline as T  # noqa: E402
import tzr6_aiclk_state_prefill as PF  # noqa: E402
import tzr6_aiclk_state_sfpu_noc as S  # noqa: E402
import tzr6_aiclk_state_util as U  # noqa: E402


HEADERS = [
    "OP NAME", "OP CODE", "MODEL", "CORE COUNT", "START [ns]", "END [ns]",
    "DEVICE KERNEL DURATION [ns]", "Avg SFPU Util on full grid(%)",
    "Avg FPU Util on full grid(%)", "Noc UTIL(%)", "Average L1 Util / 3 (%)",
    "DRAM BW UTIL(%)", "TTSIM COMPUTE [ns]", "NOC/DRAM [ns]",
    "DRAM BYTES", "COMM BYTES", "GROUP",
]
SCENARIOS = [
    dict(tab="S0 Ladder PF", state="S0", scenario="Ladder layer prefill", kind="prefill",
         model="pf_layer", cycle_model="pf_layer_ix", cycle_file="cycles_pf_ix_m43g_l1x8.csv",
         sample=42, layers=2, mhz=1550, noc=("prefill", 342)),
    dict(tab="S0 EP24 CP24", state="S0", scenario="EP24+CP24 prefill", kind="prefill",
         model="pf_ep24cp", cycle_model="pf_ep24cp", cycle_file="cycles_pf_ep24_m43g_l1x8.csv",
         sample=49152, layers=61, mhz=1550, noc=("ep24", 2048)),
    dict(tab="S1 Ladder u1", state="S1", scenario="Ladder layer, 1 user per SiP", kind="decode",
         model="v4pro_layer", users=1, mhz=1550, noc=("layer", 1)),
    dict(tab="S1 Ladder u4", state="S1", scenario="Ladder layer, 4 users per SiP", kind="decode",
         model="v4pro_layer", users=4, mhz=1550, noc=("layer", 4)),
    dict(tab="S2A Tray u32", state="S2A", scenario="Ladder tray, 32 users per SiP", kind="decode",
         model="v4pro_tray", users=32, mhz=1550, noc=("tray", 32)),
    dict(tab="S2A EP192 u32", state="S2A", scenario="EP192 no-prefetch, 32 users per SiP", kind="decode",
         model="v4pro", users=32, mhz=1550, noc=("ep192", 32)),
    dict(tab="S2B EP192 u64", state="S2B", scenario="EP192 flat, 64 users per SiP", kind="decode",
         model="v4pro", users=64, mhz=1000, noc=("ep192", 64)),
    dict(tab="S2B EP192 u128", state="S2B", scenario="EP192 flat, 128 users per SiP", kind="decode",
         model="v4pro", users=128, mhz=1000, noc=("ep192", 128)),
]


def number(x):
    return float(x or 0)


def cycle_util(row, duration_ns, mhz):
    if not row or duration_ns <= 0:
        return 0.0, 0.0, 0.0, 0.0
    scale = number(row.get("scale")) or 1.0
    cycles = duration_ns * mhz / 1000
    fpu = 100 * number(row.get("math_busy")) * scale / cycles
    l1_bytes = (number(row.get("l1_bytes")) + number(row.get("l1_3d_bytes"))) * scale
    l1 = 100 * l1_bytes / (cycles * U.PORT_B_PER_CLK * 3)
    dram_bytes = number(row.get("hbm_bytes")) * scale * T.CORES
    dram = 100 * dram_bytes / (duration_ns * T.HBM_PEAK / 1e9)
    return min(fpu, 100.0), min(l1, 100.0), min(dram, 100.0), dram_bytes


def op_code(name, cls=""):
    if cls in ("attention", "indexer", "kv_cache", "indexer_kv", "shared_expert", "routed_expert", "lm_head"):
        return "MatMul"
    if cls == "router":
        return "Router MatMul"
    if "norm" in name:
        return "Norm"
    if "rope" in name:
        return "RoPE"
    if "softmax" in name or "scores" in name:
        return "Softmax"
    if "add" in name or "res" in name:
        return "Add"
    return cls or "Compute"


def raw_noc_bytes(work):
    out = {}
    for row in csv.DictReader(open(work / "results.csv")):
        if row.get("error"):
            continue
        out[(row["workload"], int(row["users"]), row["phase"])] = (
            number(row["bytes_in"]) + number(row["bytes_out"]) + number(row["bytes_onpkg"])
        )
    for (wl, users, phase), value in list(out.items()):
        if wl == "ep24" and phase == "dispatch":
            out.setdefault((wl, users, "combine"), value)
    return out


def noc_row(name, start, phase, noc_key, noc, noc_bytes):
    wl, users = noc_key
    data = noc.get((wl, users, phase))
    if data is None and wl == "ep24" and phase == "combine":
        data = noc.get((wl, users, "dispatch"))
    if data is None:
        return None
    duration = data["drain_ns"]
    active_cycles = duration * S.NOC_GHZ
    util = 100 * sum(data["links"].values()) / (S.MESH_LINKS * active_cycles) if active_cycles else 0.0
    return [
        name, phase.replace("_", " ").title(), "tt-nocsim", 0, start, start + duration, duration,
        0.0, 0.0, util, 0.0, 0.0, 0.0, duration, 0.0,
        noc_bytes.get((wl, users, phase), 0.0), phase,
    ]


def sfpu_rows_for_layers(pt, layers, ends, mhz, kc, cpc):
    rows = []
    for layer in layers:
        seq = pt["types"][pt["layers"][str(layer)]]
        cycles = S.layer_sfpu(pt["ops"], seq, kc, cpc, True)
        cursor = ends.get(layer, 0.0)
        for cls, value in cycles.items():
            if cls == "idx_sfpu_variant" or value <= 0:
                continue
            duration = value / S.ENGINES / mhz * 1000
            rows.append([
                f"dsv4_l{layer}_{cls}_sfpu", cls.upper(), "ttsim_sfpu", S.ENGINES,
                cursor, cursor + duration, duration, 100.0, 0.0, 0.0, 0.0, 0.0,
                duration, 0.0, 0.0, 0.0, f"layer {layer}",
            ])
            cursor += duration
    return rows


def decode_rows(sc, noc, noc_bytes, kc, cpc):
    model, users, mhz = sc["model"], sc["users"], sc["mhz"]
    T.use_sip("tzr6", U.CLOCKS[mhz])
    T.CYC_MHZ = mhz
    cycle_rows, spec = T.load_cycles()
    ops, _, _, _ = T.load_point("128k", users, model)
    effective, _ = T.apply_cycles(ops, model, users, cycle_rows, spec, False)
    result = T.simulate(effective, T.Cfg(prefetch=False), return_timeline=True)
    pt = spec[model][str(users)]
    tab = {(r["op"], r["case"]): r for r in cycle_rows
           if r["model"] == model and int(r["u"]) == users and r["kind"] == "op"}
    rows, layer_ends = [], defaultdict(float)
    for item in result["timeline"]:
        op = item["op"]
        start, end, duration = item["start_ns"], item["end_ns"], item["duration_ns"]
        if op.comm:
            match = re.match(r"dsv4_(?:l\d+_)?(\w+)$", op.name)
            phase = S.COMM.get(match.group(1)) if match else None
            row = noc_row(op.name, start, phase, sc["noc"], noc, noc_bytes) if phase else None
            if row is None:
                row = [op.name, "Communication", "HTSim", 0, start, end, duration,
                       0.0, 0.0, 0.0, 0.0, 0.0, 0.0, duration, 0.0, 0.0, op.chan]
            else:
                row[5], row[6], row[13] = end, duration, duration
            rows.append(row)
            continue
        match = re.match(r"dsv4_l(\d+)_(.+)", op.name)
        key = None
        if match:
            layer = int(match.group(1))
            typ = pt["layers"][str(layer)]
            key = next((k for k in pt["types"][typ] if k.split("@")[0] == match.group(2)), None)
            layer_ends[layer] = max(layer_ends[layer], end)
        elif op.name == "dsv4_lm_head":
            key = "lm_head"
        stat = tab.get((key, "base")) if key else None
        fpu, l1, dram, dram_bytes = cycle_util(stat, duration, mhz)
        cls = stat["cls"] if stat else op.wclass
        rows.append([
            op.name, op_code(op.name, cls), "trizor_mach", T.CORES, start, end, duration,
            0.0, fpu, 0.0, l1, dram, duration, 0.0, dram_bytes, 0.0,
            f"layer {op.layer}" if op.layer >= 0 else "",
        ])
    layers = sorted({o.layer for o in ops.values() if o.layer >= 0})
    rows.extend(sfpu_rows_for_layers(pt, layers, layer_ends, mhz, kc, cpc))
    rows.sort(key=lambda row: (row[4], row[5], row[0]))
    return rows


def prefill_rows(sc, noc, noc_bytes, kc, cpc):
    mhz, sample = sc["mhz"], sc["sample"]
    T.use_sip("tzr6")
    T.CYC_MHZ = mhz
    cycle_path = PF.CYC / sc["cycle_file"]
    all_rows = list(csv.DictReader(open(cycle_path)))
    tab = {(r["op"], r["case"]): r for r in all_rows
           if r["model"] == sc["cycle_model"] and int(r["u"]) == sample and r["kind"] == "op"}
    spec_file = PF.CYC / ("ops_pf_ep24.json" if sc["model"] == "pf_ep24cp" else "ops_pf.json")
    pt = json.load(open(spec_file))[sc["model"]][str(sample)]
    layers = sorted(map(int, pt["layers"]))[:sc["layers"]]
    rows, layer_ends = [], {}
    now = 0.0
    if sc["model"] == "pf_layer":
        row = noc_row("dsv4_pp_recv", now, "pp_recv", sc["noc"], noc, noc_bytes)
        if row:
            rows.append(row)
            now = row[5]
    for layer in layers:
        row = noc_row(f"dsv4_l{layer}_moe_a2a_dispatch", now, "dispatch", sc["noc"], noc, noc_bytes)
        if row:
            rows.append(row)
            now = row[5]
        typ = pt["layers"][str(layer)]
        for key in pt["types"][typ]:
            base = tab.get((key, "base"))
            if base is None:
                continue
            pref = tab.get((key, "pref"), base)
            scale = number(pref.get("scale")) or 1.0
            weight = number(base.get("w_bytes_core")) * (number(base.get("scale")) or 1.0) if pref is not base else 0.0
            duration_us = max(number(pref["cycles"]) / mhz, weight / PF.HBM_CORE * 1e6)
            duration = duration_us * 1000
            fpu, l1, dram, dram_bytes = cycle_util(pref, duration, mhz)
            dram_bytes += weight * T.CORES
            dram = min(100.0, 100 * dram_bytes / (duration * T.HBM_PEAK / 1e9)) if duration else 0.0
            rows.append([
                f"dsv4_l{layer}_{key}", op_code(key, pref["cls"]), "trizor_mach+prefetch",
                T.CORES, now, now + duration, duration, 0.0, fpu, 0.0, l1, dram,
                duration, 0.0, dram_bytes, 0.0, f"layer {layer}",
            ])
            now += duration
        layer_ends[layer] = now
        rows.extend(sfpu_rows_for_layers(pt, [layer], layer_ends, mhz, kc, cpc))
        sfpu_end = max((r[5] for r in rows if r[16] == f"layer {layer}" and r[2] == "ttsim_sfpu"), default=now)
        now = max(now, sfpu_end)
        row = noc_row(f"dsv4_l{layer}_moe_a2a_combine", now, "combine", sc["noc"], noc, noc_bytes)
        if row:
            rows.append(row)
            now = row[5]
    if sc["model"] == "pf_layer":
        row = noc_row("dsv4_pp_send", now, "pp_send", sc["noc"], noc, noc_bytes)
        if row:
            rows.append(row)
    return rows


def style_sheet(ws, table_name):
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:Q{ws.max_row}"
    ws.row_dimensions[1].height = 38
    fill = PatternFill("solid", fgColor="1F4E78")
    for cell in ws[1]:
        cell.fill = fill
        cell.font = Font(color="FFFFFF", bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    widths = [48, 18, 20, 12, 15, 15, 19, 18, 18, 14, 16, 16, 18, 16, 16, 16, 16]
    for i, width in enumerate(widths, 1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = width
    for row in ws.iter_rows(min_row=2, min_col=5, max_col=17):
        for cell in row:
            if cell.column in range(5, 17):
                cell.number_format = "0.00"
    for col in range(8, 13):
        letter = ws.cell(1, col).column_letter
        ws.conditional_formatting.add(
            f"{letter}2:{letter}{ws.max_row}",
            ColorScaleRule(start_type="num", start_value=0, start_color="E2F0D9",
                           mid_type="num", mid_value=50, mid_color="FFE699",
                           end_type="num", end_value=100, end_color="F8696B"),
        )
    tab = Table(displayName=table_name, ref=f"A1:Q{ws.max_row}")
    tab.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True, showColumnStripes=False)
    ws.add_table(tab)


def summary_sheet(wb, summary_rows):
    ws = wb.active
    ws.title = "Summary"
    headers = ["State", "Scenario", "AICLK [GHz]", "HBM %", "L1 / 3 %", "FPU %", "SFPU %", "NoC %", "Timeline tab"]
    ws.append(headers)
    for row in summary_rows:
        ws.append(row)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:I{ws.max_row}"
    fill = PatternFill("solid", fgColor="1F4E78")
    for cell in ws[1]:
        cell.fill = fill
        cell.font = Font(color="FFFFFF", bold=True)
        cell.alignment = Alignment(horizontal="center", wrap_text=True)
    for row in range(2, ws.max_row + 1):
        tab = ws.cell(row, 9).value
        ws.cell(row, 9).hyperlink = f"#'{tab}'!A1"
        ws.cell(row, 9).style = "Hyperlink"
    for col, width in enumerate([10, 40, 14, 12, 12, 12, 12, 12, 22], 1):
        ws.column_dimensions[ws.cell(1, col).column_letter].width = width
    ws.append([])
    ws.append(["Method notes"])
    ws.append(["Decode timelines", "ASTRA/HTSim dependency replay with trizor_mach op durations; S2A uses no prefetch."])
    ws.append(["Prefill timelines", "Representative per-op stage sequence; Ladder uses two layers, EP24+CP24 uses 61 layers."])
    ws.append(["L1 %", "Model average across UNP0, UNP1 and PCK0, divided by 3 again for this report as requested."])
    ws.append(["SFPU rows", "Synthetic TTSim vector-kernel rows preserve the modeled per-layer SFPU work."])
    ws.append(["NoC rows", "tt-nocsim phase drain time and active mean-link utilization."])


def step_comm_noc(name, dur, noc_key, noc, noc_bytes):
    """(NoC util %, bytes) of a replayed communication op: its phase's tt-nocsim link flits over the op's own duration
    (decode's is longer than the phase's drain), so that the rows add up to the summary's NoC %."""
    m = re.match(r"dsv4_(?:l\d+_)?(\w+)$", name)
    phase = S.COMM.get(m.group(1)) if m else None
    row = noc_row(name, 0.0, phase, noc_key, noc, noc_bytes) if phase and dur > 0 else None
    return (min(100.0, row[9] * row[6] / dur), row[15]) if row else (0.0, 0.0)


def step_ops_rows(sc, ops_path, mhz, noc, noc_bytes):
    """Per-op timeline from step_util.py ops.csv (tt-cosim whole-step run)."""
    rows = []
    for o in csv.DictReader(open(ops_path)):
        start, end = number(o["start_ns"]), number(o["end_ns"])
        dur = end - start
        k = o["kind"]
        clocks = max(number(o["clocks"]), 1)
        busy = number(o["busy"])
        hbm_b = number(o["hbm_bytes"]) * T.CORES
        l1_b = number(o["l1_bytes"])
        fpu = min(100.0, 100 * busy / clocks) if k == "matmul" else 0.0
        sfpu = min(100.0, 100 * busy / clocks) if k in ("sfpu", "topk") else 0.0
        mem = k in ("matmul", "dma")
        dram = min(100.0, 100 * hbm_b / (dur * T.HBM_PEAK / 1e9)) if dur and mem else 0.0
        l1 = min(100.0, 100 * l1_b / (dur * mhz / 1000 * U.PORT_B_PER_CLK)) if dur else 0.0
        m = re.match(r"dsv4_l(\d+)_", o["name"])
        grp = f"layer {m.group(1)}" if m else ""
        code = op_code(o["name"], "MatMul" if k == "matmul" else o["name"].split("_")[-2] if k == "sfpu" else "")
        if k == "comm":
            code = o["name"].replace("dsv4_", "").replace("_", " ").title()[:20]
        elif k == "dma":
            code = "Weight DMA"
        cores = T.CORES if mem else (S.ENGINES if k in ("sfpu", "topk") else 0)
        noc_util, comm_b = step_comm_noc(o["name"], dur, sc["noc"], noc, noc_bytes) if k == "comm" else (0.0, 0.0)
        rows.append([
            o["name"], code, "tt-cosim", cores, start, end, dur, sfpu, fpu, noc_util, l1 / 3, dram,
            dur if k not in ("comm", "dma") else 0, dur if k in ("comm", "dma") else 0, hbm_b if mem else 0, comm_b, grp,
        ])
    rows.sort(key=lambda r: (r[4], r[5], r[0]))
    return rows


def merged_rows(rows):
    """Timeline rows merged where they overlap (transitively: a group runs from its earliest start to its latest
    end); utilizations are the members' averaged over the group's duration (util x duration / group duration),
    durations and bytes summed."""
    groups = []
    for r in sorted(rows, key=lambda r: (r[4], r[5])):
        if groups and r[4] < groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], r[5])
            groups[-1][2].append(r)
        else:
            groups.append([r[4], r[5], [r]])
    out = []
    for i, (start, end, members) in enumerate(groups, 1):
        dur = end - start
        avg = lambda c: sum((m[c] or 0) * m[6] for m in members) / dur if dur else 0.0  # noqa: E731
        names = ", ".join(m[0] for m in members)
        codes = " + ".join(dict.fromkeys(m[1] for m in members if m[1]))
        layers = ", ".join(dict.fromkeys(m[16] for m in members if m[16]))
        out.append([
            f"group {i} ({len(members)} ops): {names}"[:250], codes[:120], "tt-cosim merged",
            max(m[3] for m in members), start, end, dur, avg(7), avg(8), avg(9), avg(10), avg(11),
            sum(m[12] for m in members), sum(m[13] for m in members), sum(m[14] for m in members),
            sum(m[15] for m in members), layers,
        ])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--noc", type=Path, default=Path("/tmp/zl_state_noc/work"))
    parser.add_argument("--template", type=Path)
    parser.add_argument("--util", type=Path,
                        default=T.RES / "cosim_stage5" / "state_util" / "state_table_no_prefetch.csv")
    parser.add_argument("--step-dir", type=Path,
                        help="step_util.py output dir: per-tab ops.csv replaces analytic timelines")
    parser.add_argument("--merged", action="store_true",
                        help="add a '<tab> merged' sheet after each timeline: overlapping ops as one group")
    args = parser.parse_args()

    noc = S.load_noc(args.noc)
    noc_bytes = raw_noc_bytes(args.noc)
    kc, cpc = S.kernel_cycles(), S.topk_cpc()
    util_rows = {(r["state"], r["scenario"]): r for r in csv.DictReader(open(args.util))}

    wb = Workbook()
    summary = []
    for index, sc in enumerate(SCENARIOS, 1):
        if args.step_dir:
            ops_path = args.step_dir / sc["tab"].replace(" ", "_") / "ops.csv"
            if not ops_path.exists():
                raise RuntimeError(f"missing {ops_path}")
            rows = step_ops_rows(sc, ops_path, sc["mhz"], noc, noc_bytes)
        elif sc["kind"] == "decode":
            rows = decode_rows(sc, noc, noc_bytes, kc, cpc)
        else:
            rows = prefill_rows(sc, noc, noc_bytes, kc, cpc)
        ws = wb.create_sheet(sc["tab"])
        ws.append(HEADERS)
        for row in rows:
            ws.append(row)
        style_sheet(ws, f"Timeline{index}")
        if args.merged:
            wm = wb.create_sheet(f"{sc['tab']} merged")
            wm.append(HEADERS)
            for row in merged_rows(rows):
                wm.append(row)
            style_sheet(wm, f"Merged{index}")
        match = next((r for (state, point), r in util_rows.items()
                      if state == sc["state"] and (point == sc["scenario"] or
                      ("EP192" in point and "EP192" in sc["scenario"] and
                       str(sc.get("users", "")) in point))), None)
        if match is None:
            match = next(r for (state, point), r in util_rows.items()
                         if state == sc["state"] and point.split(",")[0] in sc["scenario"])
        summary.append([
            sc["state"], sc["scenario"], sc["mhz"] / 1000,
            number(match["hbm_pct"]), number(match["l1_pct"]) / 3, number(match["fpu_pct"]),
            number(match["sfpu_pct"]), number(match["noc_pct"]), sc["tab"],
        ])
    summary_sheet(wb, summary)
    wb.remove(wb["Sheet"]) if "Sheet" in wb.sheetnames else None
    tabs = [t for sc in SCENARIOS for t in ([sc["tab"], f"{sc['tab']} merged"] if args.merged else [sc["tab"]])]
    wb._sheets = [wb["Summary"]] + [wb[t] for t in tabs]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(args.out)

    check = load_workbook(args.out, read_only=False, data_only=False)
    if check.sheetnames != ["Summary"] + tabs:
        raise RuntimeError("workbook tab verification failed")
    for sc in SCENARIOS:
        ws = check[sc["tab"]]
        if ws.max_row < 2 or [c.value for c in ws[1]] != HEADERS:
            raise RuntimeError(f"{sc['tab']}: timeline verification failed")
    print(args.out)
    for ws in check.worksheets:
        print(ws.title, ws.max_row, ws.max_column)


if __name__ == "__main__":
    main()
