"""SASRecF+ (the reference of Table 6) on the 5,000 test users of the five forecast scenarios, for Table 8.
    python scripts/b5_ref_extra.py out.json      (from the repository root, on .34)"""
import json
import sys

import r1_score as R

R.REF.update({d: "sasrecf+" for d in ("baby", "pet", "groc", "arts", "mind")})
out = {}
for d in ("baby", "pet", "groc", "arts", "mind"):
    cases, _ = R.load(d, "rtm", R.SEEDS[0])
    T = cases["test"]
    cid, rn, path = R.ref_ndcg(d, "rtm", T)
    out[d] = {"users": len(cid), "ref": "sasrecf+", "ref_ndcg": float(rn.mean()), "path": path}
    print(d, out[d], flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
