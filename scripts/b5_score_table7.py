"""UniSRec against Decision4Rec-Full on exactly the users of the confirmation table (Table 6): F1 (10,000 reserved users
per domain), F2 (reserved users with a target after the time cut) and F3 (10,000 reserved users of each of the nine unseen scenarios) and family M (ML-1M plain and enriched, 3,040 users).
Full and the reference are those of scripts/r1_score.py (same weights, same seeds); UniSRec is the fine-tuned model of the
plan, ranking the same users (scripts/b5_unisrec.py fit --score-npz). The scratch and inductive controls are scored on the F3
users. Holm inside each block (paired randomization, 10,000 permutations; bootstrap 95% interval of the relative change).

    python scripts/b5_score_table7.py out.json            (from the repository root, on .34)
"""
import json
import os
import sys

import numpy as np

import r1_score as R
from fusion_table import FOUR, SIX
from decision4rec.eval import metrics as M
from decision4rec.experiments.asc import _ndcg

COLD = R.COLD
F3 = R.F3NINE   # docs/11 amendment 2026-11-25
BLOCKS = {"f1": (FOUR, R.SEEDS, "dev", SIX), "f2": (COLD, ("kev-9b-rtm_cold",), "dev", COLD), "f3": (F3, R.SEEDS, "own", None),
          "m": (("ml1m", "ml1m_plus"), R.SEEDS, "own", None)}   # family M, 3,040 users outside development
VARIANTS = {"ft": "unisrec_transductive_ft_reserved", "scratch": "unisrec_transductive_ft_scratch_reserved",
            "inductive": "unisrec_inductive_ft_reserved"}


def nd(r):
    r = np.asarray(r, dtype=float)
    return np.where(r <= 10, 1.0 / np.log2(r + 1.0), 0.0)


def cmp(a, b):
    return {"rel": float(100 * (a.mean() / b.mean() - 1)), "ci95": R.boot(a, b), "p": float(M.paired_randomization(a, b))}


out = {}
for fam, (doms, seeds, wmode, wdoms) in BLOCKS.items():
    res, tests = {}, []
    for d in doms:
        base = f"runs/small/{d}/baselines"
        if not os.path.exists(f"{base}/{VARIANTS['ft']}/test_ranks.json"):
            print(f"{fam} {d}: UniSRec ranks missing, skipped", flush=True)
            continue
        per, T = [], None
        for tag in seeds:
            X = R.load(d, "r1rtm", tag, min_valid=0 if fam in ("f2", "m") else 200)
            if X is None:
                continue
            cases, Z = X
            if wmode == "own":
                V = R.load(d, "rtm", tag)
                w = R.weights(SIX, "rtm", tag, {d: R.choice_data(V[0]["valid"], V[1]["valid"])})
            else:
                w = R.weights(wdoms, "rtm", tag)
            T = cases["test"]
            per.append(dict(zip(sorted(T), _ndcg({c: Z["test"][c] @ w[d] for c in T}, T))))
        uni = {v: json.load(open(f"{base}/{p}/test_ranks.json")) for v, p in VARIANTS.items()
               if os.path.exists(f"{base}/{p}/test_ranks.json") and (fam == "f3" or v == "ft")}
        k = sorted(set.intersection(*(set(p) for p in per)) & {int(c) for c in uni["ft"]})
        assert len(k) == len(uni["ft"]) == len(T), (d, len(k), len(uni["ft"]), len(T))
        F = np.array([np.mean([p[c] for p in per]) for c in k])
        rc, rn, path = R.ref_ndcg(d, "r1rtm", {c: T[c] for c in k})
        assert rc == k
        U = {v: nd([u[str(c)] for c in k]) for v, u in uni.items()}
        r = {"users": len(k), "seeds": len(per), "full": float(F.mean()), "ref": R.REF[d], "ref_ndcg": float(rn.mean()),
             "unisrec": float(U["ft"].mean()), "full_vs_unisrec": cmp(F, U["ft"]), "unisrec_vs_ref": cmp(U["ft"], rn)}
        for v in U:
            r[f"unisrec_{v}"] = float(U[v].mean())
            r[f"full_vs_{v}"] = cmp(F, U[v])
        res[d] = r
        tests.append((d, r["full_vs_unisrec"]["p"]))
    for (d, _), h in zip(tests, M.holm([t[1] for t in tests])):
        res[d]["full_vs_unisrec"]["holm"] = float(h)
    for d, r in res.items():
        f = r["full_vs_unisrec"]
        print(f"{fam} {d:11s} users {r['users']} | UniSRec {r['unisrec']:.4f} ref {r['ref']} {r['ref_ndcg']:.4f} | Full {r['full']:.4f} "
              f"vs UniSRec {f['rel']:+.1f}% [{f['ci95'][0]:+.1f}, {f['ci95'][1]:+.1f}] p={f['p']:.4f} Holm {f['holm']:.4f}", flush=True)
    out[fam] = res
json.dump({"blocks": out}, open(sys.argv[1], "w"), indent=1, default=float)
