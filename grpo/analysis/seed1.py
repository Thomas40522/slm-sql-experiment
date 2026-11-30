import json, random, sys
root = sys.argv[1]
runs = {
 "SFT T=1.0": "outputs/sft/grpo/probe_tune_sft_local.jsonl",
 "SFT eval": "outputs/sft/grpo/probe_tune_sft_local_evalsampling.jsonl",
 "t07 T=1.0": "outputs/grpo_t07_local/probe_tune.jsonl",
 "t07 eval": "outputs/grpo_t07_local/probe_tune_evalsampling.jsonl",
 "s1 T=1.0": "outputs/grpo_t07_s1_local/probe_tune.jsonl",
 "s1 eval": "outputs/grpo_t07_s1_local/probe_tune_evalsampling.jsonl",
}
old = ["outputs/sft/grpo/probe_tune_sft_local.jsonl","outputs/sft/grpo/probe_tune_sft_local_evalsampling.jsonl",
 "outputs/grpo_default_local/probe_tune.jsonl","outputs/grpo_default_local/probe_tune_evalsampling.jsonl",
 "outputs/grpo_t07_local/probe_tune.jsonl","outputs/grpo_t07_local/probe_tune_evalsampling.jsonl"]
def load(p):
    rows = [json.loads(l) for l in open(root + "/" + p, encoding="utf-8")]
    return {r["id"]: r for r in rows if r["samples"][0]["reward"] is not None}
common = set.intersection(*[set(load(p)) for p in old])
data = {k: load(v) for k, v in runs.items()}
ids = sorted(common & set(data["s1 T=1.0"]) & set(data["s1 eval"]))
print("common", len(common), "with s1", len(ids))
def fx(d, i): return sum(x["status"] == "correct" for x in d[i]["samples"])
def rate(d): 
    s = [x for i in ids for x in d[i]["samples"]]
    return sum(x["status"]=="correct" for x in s), len(s), 100*sum(x["copied"] for x in s)/len(s)
for k, d in data.items():
    f, n, c = rate(d); print(f"{k}: fix {f}/{n} = {100*f/n:.2f}%  copy {c:.2f}%")
rng = random.Random(0)
for mode in ("T=1.0", "eval"):
    base = data["SFT " + mode]
    for arm in ("t07", "s1"):
        d = data[arm + " " + mode]
        diffs = [fx(d, i) - fx(base, i) for i in ids]
        pt = 100*sum(diffs)/(8*len(ids))
        bs = []
        for _ in range(5000):
            s = [diffs[rng.randrange(len(ids))] for _ in ids]
            bs.append(100*sum(s)/(8*len(ids)))
        bs.sort()
        print(f"{arm} vs SFT {mode}: {pt:+.2f} pp [{bs[124]:+.2f}, {bs[4874]:+.2f}]")
