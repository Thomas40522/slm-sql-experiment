"""Study 1 statistics: fixes, copy rate, paired bootstrap CI and McNemar p."""
import json
import math
import random

D = "outputs/experiment1/"
ARMS = {
    "Fresh": "fresh",
    "R0": "repair",
    "R1": "r1",
    "R5 force": "r5_force",
    "R5 verdict": "r5_verdict",
    "R5 oracle": "r5_oracle",
    "R5 control": "r5_control",
}


def correct(path):
    ev = json.load(open(path))
    return {str(d["id"]): bool(d["correct"]) for d in ev["details"]}


def sqls(path):
    return {str(r["id"]): r.get("predicted_sql") for r in map(json.loads, open(path))}


def norm(s):
    return " ".join((s or "").lower().split()).rstrip(";")


orig = correct(D + "evaluation_full.json")
orig_sql = sqls(D + "bird_dev_full.jsonl")
ids = sorted(orig)
wrong = [i for i in ids if not orig[i]]
N, W = len(ids), len(wrong)

comb = {}
print(f"Questions {N}, wrong first queries {W}\n")
print(f"{'arm':12s} {'fixed':>5s} {'fix%':>6s} {'final%':>7s} {'copy%':>6s}")
for name, key in ARMS.items():
    new = correct(D + f"evaluation_full_{key}.json")
    new_sql = sqls(D + f"bird_dev_full_{key}.jsonl")
    comb[name] = [orig[i] or new.get(i, False) for i in ids]
    fixed = sum(new.get(i, False) for i in wrong)
    copied = sum(norm(new_sql.get(i)) == norm(orig_sql.get(i)) for i in wrong)
    print(f"{name:12s} {fixed:5d} {100*fixed/W:6.2f} {100*sum(comb[name])/N:7.2f} {100*copied/W:6.2f}")


def compare(a, b, B=10000, seed=0):
    x, y = comb[a], comb[b]
    diff = [int(p) - int(q) for p, q in zip(x, y)]
    rng = random.Random(seed)
    boots = sorted(sum(diff[rng.randrange(N)] for _ in range(N)) / N for _ in range(B))
    lo, hi = boots[int(0.025 * B)], boots[int(0.975 * B) - 1]
    n01 = sum(1 for p, q in zip(x, y) if p and not q)
    n10 = sum(1 for p, q in zip(x, y) if q and not p)
    n, k = n01 + n10, min(n01, n10)
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0
    print(f"{a} vs {b}: {100*sum(diff)/N:+.1f} pp, 95% CI [{100*lo:+.1f}, {100*hi:+.1f}], "
          f"McNemar p = {p:.3g} (discordant {n01} vs {n10})")


print()
compare("R5 force", "R0")
compare("R5 force", "Fresh")
compare("R1", "R0")
compare("R5 oracle", "Fresh")
compare("R5 control", "Fresh")
compare("R5 control", "R5 force")
