"""t07 training-seed reruns (6604, 1-5) and probe-seed 6605 resample, tune probe.

Usage: python -I seeds_all.py <run dir>
Same conventions as analyze.py / seed1.py: prompts scored in every run,
per-sample fix rate, paired difference vs local SFT, prompt-level bootstrap
(5000 resamples, 95% interval).
"""
import json
import random
import statistics
import sys

root = sys.argv[1]
FAIL = ("sql_error", "timeout", "too_many_rows", "missing_sql")
MODES = {"T=1.0": "", "eval": "_evalsampling"}
TRAIN_SEEDS = ["6604", "1", "2", "3", "4", "5"]


def load(path):
    rows = [json.loads(l) for l in open(root + "/" + path, encoding="utf-8")]
    return {r["id"]: r for r in rows if r["samples"][0]["reward"] is not None}


def grpo_path(seed, mode, ps=""):
    name = "grpo_t07_local" if seed == "6604" else f"grpo_t07_s{seed}_local"
    return f"outputs/{name}/probe_tune{MODES[mode]}{ps}.jsonl"


def sft_path(mode, ps=""):
    return f"outputs/sft/grpo/probe_tune_sft_local{MODES[mode]}{ps}.jsonl"


data = {}
for mode in MODES:
    data["SFT", mode] = load(sft_path(mode))
    data["SFT/ps6605", mode] = load(sft_path(mode, "_ps6605"))
    data["6604/ps6605", mode] = load(grpo_path("6604", mode, "_ps6605"))
    data["default", mode] = load(f"outputs/grpo_default_local/probe_tune{MODES[mode]}.jsonl")
    for s in TRAIN_SEEDS:
        data[s, mode] = load(grpo_path(s, mode))

old_keys = [(a, m) for a in ("SFT", "default", "6604") for m in MODES]
old_common = set.intersection(*[set(data[k]) for k in old_keys])
common = set.intersection(*[set(d) for d in data.values()])
ids = sorted(common)
print("scored per run:", {f"{a} {m}": len(d) for (a, m), d in data.items()})
print("common to the 6 original runs:", len(old_common), "| common to all runs:", len(ids))
if old_common - common:
    print("dropped from the original 348:", sorted(old_common - common))


def fixes(key, i):
    return sum(x["status"] == "correct" for x in data[key][i]["samples"])


def summary(key):
    s = [x for i in ids for x in data[key][i]["samples"]]
    n = len(s)
    fix = sum(x["status"] == "correct" for x in s)
    fail = sum(x["status"] in FAIL for x in s)
    copy = sum(x["copied"] for x in s)
    anyfix = sum(fixes(key, i) > 0 for i in ids)
    out = f"fix {fix}/{n} = {100*fix/n:.2f}%  fail {100*fail/n:.1f}%  copy {100*copy/n:.2f}%  any-fix {100*anyfix/len(ids):.1f}%"
    for st in ("wrong_result", "sql_error"):
        sub = [i for i in ids if data[key][i]["y1_status"] == st]
        ss = [x for i in sub for x in data[key][i]["samples"]]
        out += f"  {st}({len(sub)}) {100*sum(x['status']=='correct' for x in ss)/len(ss):.2f}%"
    return out


rng = random.Random(0)


def boot(diffs, denom=8):
    n = len(diffs)
    pt = 100 * sum(diffs) / (denom * n)
    bs = []
    for _ in range(5000):
        bs.append(100 * sum(diffs[rng.randrange(n)] for _ in range(n)) / (denom * n))
    bs.sort()
    return pt, bs[124], bs[4874]


def paired(a, b, mode):
    diffs = [fixes((a, mode), i) - fixes((b, mode), i) for i in ids]
    pt, lo, hi = boot(diffs)
    up = sum(d > 0 for d in diffs)
    dn = sum(d < 0 for d in diffs)
    return pt, lo, hi, up, dn


for mode in MODES:
    print(f"\n===== {mode} =====")
    for arm in ["SFT", "SFT/ps6605", "default"] + TRAIN_SEEDS + ["6604/ps6605"]:
        print(f"{arm:>12}: {summary((arm, mode))}")

    print("-- training seeds vs SFT (probe seed 6604) --")
    pts = []
    for s in TRAIN_SEEDS:
        pt, lo, hi, up, dn = paired(s, "SFT", mode)
        pts.append(pt)
        print(f"seed {s:>4} - SFT: {pt:+.2f} pp [{lo:+.2f}, {hi:+.2f}]  prompts better {up} / worse {dn}")
    print(f"mean over 6 seeds {statistics.mean(pts):+.2f} pp, sd {statistics.stdev(pts):.2f} pp, "
          f"min {min(pts):+.2f}, max {max(pts):+.2f}, positive {sum(p > 0 for p in pts)}/6")
    rerun = pts[1:]
    print(f"mean over seeds 1-5 only {statistics.mean(rerun):+.2f} pp, sd {statistics.stdev(rerun):.2f} pp")

    pooled = [sum(fixes((s, mode), i) for s in TRAIN_SEEDS) - 6 * fixes(("SFT", mode), i) for i in ids]
    pt, lo, hi = boot(pooled, denom=8 * 6)
    print(f"seed-averaged GRPO - SFT (bootstrap over prompts): {pt:+.2f} pp [{lo:+.2f}, {hi:+.2f}]")
    pooled5 = [sum(fixes((s, mode), i) for s in TRAIN_SEEDS[1:]) - 5 * fixes(("SFT", mode), i) for i in ids]
    pt, lo, hi = boot(pooled5, denom=8 * 5)
    print(f"seeds 1-5 averaged GRPO - SFT: {pt:+.2f} pp [{lo:+.2f}, {hi:+.2f}]")

    print("-- sampling noise: same checkpoint, probe seed 6605 vs 6604 --")
    for a, b in (("SFT/ps6605", "SFT"), ("6604/ps6605", "6604")):
        pt, lo, hi, up, dn = paired(a, b, mode)
        print(f"{a} - {b}: {pt:+.2f} pp [{lo:+.2f}, {hi:+.2f}]  prompts better {up} / worse {dn}")
    pt, lo, hi, up, dn = paired("6604/ps6605", "SFT/ps6605", mode)
    print(f"t07_local - SFT under probe seed 6605: {pt:+.2f} pp [{lo:+.2f}, {hi:+.2f}]  better {up} / worse {dn}")
    both = [fixes(("6604", mode), i) + fixes(("6604/ps6605", mode), i)
            - fixes(("SFT", mode), i) - fixes(("SFT/ps6605", mode), i) for i in ids]
    pt, lo, hi = boot(both, denom=16)
    print(f"t07_local - SFT, both probe seeds pooled (16 samples/prompt): {pt:+.2f} pp [{lo:+.2f}, {hi:+.2f}]")
    sft2 = [sum(fixes((s, mode), i) for s in TRAIN_SEEDS) / 6
            - (fixes(("SFT", mode), i) + fixes(("SFT/ps6605", mode), i)) / 2 for i in ids]
    pt, lo, hi = boot(sft2)
    print(f"seed-averaged GRPO (ps6604) - SFT averaged over both probe seeds: {pt:+.2f} pp [{lo:+.2f}, {hi:+.2f}]")
