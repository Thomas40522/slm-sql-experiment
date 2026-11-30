import json, random, sys
from collections import Counter
root = sys.argv[1]
runs = [
    ("SFT T=1.0", "outputs/sft/grpo/probe_tune_sft_local.jsonl"),
    ("SFT eval", "outputs/sft/grpo/probe_tune_sft_local_evalsampling.jsonl"),
    ("default T=1.0", "outputs/grpo_default_local/probe_tune.jsonl"),
    ("default eval", "outputs/grpo_default_local/probe_tune_evalsampling.jsonl"),
    ("t07 T=1.0", "outputs/grpo_t07_local/probe_tune.jsonl"),
    ("t07 eval", "outputs/grpo_t07_local/probe_tune_evalsampling.jsonl"),
]
FAIL = ("sql_error", "timeout", "too_many_rows", "missing_sql")
data = {}
for name, path in runs:
    rows = [json.loads(l) for l in open(root + "/" + path, encoding="utf-8")]
    data[name] = {r["id"]: r for r in rows if r["samples"][0]["reward"] is not None}
common = set.intersection(*[set(d) for d in data.values()])
print("scored per run:", {k: len(v) for k, v in data.items()}, "common:", len(common))
def stats(d, ids):
    s = [x for i in ids for x in d[i]["samples"]]
    n = len(s)
    fix = sum(x["status"] == "correct" for x in s)
    out = dict(n_prompts=len(ids), fix=f"{fix}/{n}={100*fix/n:.2f}%",
               fail=f"{100*sum(x['status'] in FAIL for x in s)/n:.1f}%",
               nosql=f"{100*sum(x['status']=='missing_sql' for x in s)/n:.2f}%",
               copy=f"{100*sum(x['copied'] for x in s)/n:.2f}%",
               hitlim=f"{100*sum(x.get('hit_token_limit',False) for x in s)/n:.2f}%",
               any_fix=f"{100*sum(any(x['status']=='correct' for x in d[i]['samples']) for i in ids)/len(ids):.1f}%",
               all_fix=sum(all(x['status']=='correct' for x in d[i]['samples']) for i in ids),
               mixed=f"{100*sum(len({x['reward'] for x in d[i]['samples']})>1 for i in ids)/len(ids):.1f}%",
               mixed_nofix=f"{100*sum(len({x['reward'] for x in d[i]['samples']})>1 and not any(x['status']=='correct' for x in d[i]['samples']) for i in ids)/len(ids):.1f}%")
    for st in ("wrong_result", "sql_error"):
        sub = [i for i in ids if d[i]["y1_status"] == st]
        ss = [x for i in sub for x in d[i]["samples"]]
        out[st] = f"n={len(sub)} fix={100*sum(x['status']=='correct' for x in ss)/len(ss):.2f}% any={100*sum(any(x['status']=='correct' for x in d[i]['samples']) for i in sub)/len(sub):.1f}%"
    return out
ids = sorted(common)
for name in data:
    print(name, stats(data[name], ids))
def fixes(name, i):
    return sum(x["status"] == "correct" for x in data[name][i]["samples"])
rng = random.Random(0)
for mode in ("T=1.0", "eval"):
    base = f"SFT {mode}"
    for g in ("default", "t07"):
        other = f"{g} {mode}"
        diffs = [fixes(other, i) - fixes(base, i) for i in ids]
        mean = sum(diffs) / len(diffs) / 8
        boots = []
        for _ in range(5000):
            b = [diffs[rng.randrange(len(diffs))] for _ in diffs]
            boots.append(sum(b) / len(b) / 8)
        boots.sort()
        up = sum(d > 0 for d in diffs); dn = sum(d < 0 for d in diffs)
        print(f"{other} - {base}: {100*mean:+.2f} pp, 95% CI [{100*boots[125]:+.2f}, {100*boots[4875]:+.2f}], prompts better {up} / worse {dn}")
