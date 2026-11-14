#!/usr/bin/env python3
"""Side-by-side: our three H100 configs on a dedicated Modal 1x H100 vs our Lambda H100 runs.

  compare_modal.py --results results > results/MODAL_SIDE_BY_SIDE.md

Modal runs: results/provider_modal_{baseline,pc,pcmtp}_<stamp>/provider_modal_{full,lcb32k}/...
Lambda:     results/h100/h100_full_{baseline,pc,final}, 32k accuracy from results/h100pcie*/ (H100 PCIe box)
"""
import argparse, glob, json, os, re, statistics

CFGS = [("baseline", "h100_full_baseline", "h100pcie2/h100pcie_base_lcb32k"),
        ("pc", "h100_full_pc", None),
        ("pcmtp", "h100_full_final", "h100pcie/h100pcie_final_lcb32k")]
NAMES = {"baseline": "Baseline", "pc": "Prefix caching", "pcmtp": "Prefix caching + MTP k=3"}


def summ(d):
    rows = {}
    for p in glob.glob(os.path.join(d, "summary.jsonl")):
        for r in map(json.loads, open(p)):
            rows[(r["trace"], r["concurrency"])] = r
    return rows


def modal_dir(results, cfg):
    runs = sorted(glob.glob(os.path.join(results, f"provider_modal_{cfg}_2*")))
    return runs[-1] if runs else None


def grade(p):
    return json.load(open(p)) if p and os.path.exists(p) else None


def f(v, nd=0, s=""):
    return "-" if v is None else f"{v:.{nd}f}{s}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results"); a = ap.parse_args()
    R = a.results
    modal = {c: summ(os.path.join(modal_dir(R, c) or "", "provider_modal_full")) for c, _, _ in CFGS}
    lam = {c: summ(os.path.join(R, "h100", l)) for c, l, _ in CFGS}
    rtts = []
    for c, _, _ in CFGS:
        d = modal_dir(R, c)
        if d and os.path.exists(os.path.join(d, "rtt.txt")):
            rtts += [float(x) for x in re.findall(r"connect=([0-9.]+)", open(os.path.join(d, "rtt.txt")).read())]
    out = ["### Side-by-side on a second provider: dedicated Modal 1× H100 80 GB vs our Lambda 1× H100 80 GB", "",
           "Same NVFP4 checkpoint (same revision), same engine (vLLM 0.33.0), same flags, same traces and client. "
           "Each Modal config ran on its own dedicated, pinned H100 (`gpu=\"H100!\"`, one fixed replica).",
           f"Network: the client reached Modal over the internet (median TCP connect {f(statistics.median(rtts) * 1000 if rtts else None, 0, ' ms')}); "
           "on Lambda the client ran on the GPU host. So **cross-provider TTFT includes a network/proxy overhead that varied by "
           "deployment (~0.15–0.5 s)**. Decode speed, throughput and accuracy are unaffected by it.", ""]
    def block(trace, concs, title):
        out.extend([f"#### {title}", "",
                    "| Config | Users | Aggregate tok/s (Modal / Lambda) | Per-user decode tok/s (Modal / Lambda) | "
                    "TTFT p50 s (Modal / Lambda) | Speedup vs own baseline, aggregate (Modal / Lambda) |",
                    "|---|---|---|---|---|---|"])
        for c, _, _ in CFGS:
            for n in concs:
                m, l = modal[c].get((trace, n)), lam[c].get((trace, n))
                mb, lb = modal["baseline"].get((trace, n)), lam["baseline"].get((trace, n))
                if not (m or l):
                    continue
                g = lambda r, k: r.get(k) if r else None
                sp = lambda r, b: (r["output_tps_aggregate"] / b["output_tps_aggregate"]) if (r and b and b.get("output_tps_aggregate")) else None
                out.append(f"| {NAMES[c]} | {n} | {f(g(m, 'output_tps_aggregate'))} / {f(g(l, 'output_tps_aggregate'))} | "
                           f"{f(g(m, 'decode_tps_per_user_p50'))} / {f(g(l, 'decode_tps_per_user_p50'))} | "
                           f"{f(g(m, 'ttft_p50'), 2)} / {f(g(l, 'ttft_p50'), 2)} | {f(sp(m, mb), 2, '×')} / {f(sp(l, lb), 2, '×')} |")
        out.append("")
    block("agentic", (1, 8, 32), "Agent trace (32 sessions × 5 turns, ~22k-token prompts)")
    block("lcb", (1, 8), "LiveCodeBench speed (code generation)")
    out += ["#### LiveCodeBench accuracy, 32k reasoning budget (60 problems, temperature 1.0, 1 sample)", "",
            "| Config | Modal pass@1 | Lambda pass@1 | Modal easy · medium · hard | Same pass/fail, Modal vs Lambda |", "|---|---|---|---|---|"]
    for c, _, lam_acc in CFGS:
        d = modal_dir(R, c)
        gm = grade(os.path.join(d, "provider_modal_lcb32k", "lcb_grade.json")) if d else None
        gl = grade(os.path.join(R, lam_acc, "lcb_grade.json")) if lam_acc else None
        agree = "-"
        if gm and gl:
            ids = set(gm["per_problem"]) & set(gl["per_problem"])
            agree = f"{sum(gm['per_problem'][i] == gl['per_problem'][i] for i in ids)}/{len(ids)}"
        bd = (gm or {}).get("by_difficulty", {})
        out.append(f"| {NAMES[c]} | {f(100 * gm['pass@1'], 1, '%') if gm else '-'} | {f(100 * gl['pass@1'], 1, '%') if gl else '(not run)'} | "
                   f"{bd.get('easy', '-')} · {bd.get('medium', '-')} · {bd.get('hard', '-')} | {agree} |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
