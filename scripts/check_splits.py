"""Check the files of splits/: every list against its digest in MANIFEST.json, the reservations against the digests that
were frozen before the confirmation, and the reserved users against the development users and the first plan.

    python scripts/check_splits.py
"""
import hashlib
import json
import os
import sys

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "splits")


def digest(users):
    return hashlib.sha256(",".join(str(int(u)) for u in sorted(users)).encode()).hexdigest()


man = json.load(open(os.path.join(D, "MANIFEST.json")))
bad = 0
for name, m in man.items():
    f = json.load(open(os.path.join(D, name)))
    ok = (digest(f["test_users"]) == m["test_sha256"] and digest(f["valid_users"]) == m["valid_sha256"]
          and len(f["test_users"]) == m["n_test"] and len(f["valid_users"]) == m["n_valid"])
    bad += not ok
    print(("ok   " if ok else "FAIL ") + name)
frozen = json.load(open(os.path.join(D, "RESERVED_DIGESTS.json")))
for d, k in (("video_games", "vg"), ("musical_instruments", "mi"), ("steam", "steam"), ("industrial_scientific", "ind")):
    r = json.load(open(os.path.join(D, f"reserved_{k}.json")))
    dev = json.load(open(os.path.join(D, f"development_{k}.json")))
    allres = set(r["test_users"]) | set(r["valid_users"])
    ok = digest(allres) == frozen[d] and not (allres & (set(dev["test_users"]) | set(dev["valid_users"])))
    bad += not ok
    print(("ok   " if ok else "FAIL ") + f"reservation {d}: digest and no overlap with development users")
# Held-out scenarios: the 11,000 reserved users never overlap the 6,000 users of the first plan (heldout_<d>.json).
for k in ("cds", "toys", "sw", "ml32m", "baby", "pet", "groc", "arts", "mind"):
    r = json.load(open(os.path.join(D, f"reserved_{k}.json")))
    first = json.load(open(os.path.join(D, f"heldout_{k}.json")))
    allres = set(r["test_users"]) | set(r["valid_users"])
    ok = digest(allres) == frozen[r["dataset"]] and not (allres & (set(first["test_users"]) | set(first["valid_users"])))
    bad += not ok
    print(("ok   " if ok else "FAIL ") + f"reservation {r['dataset']}: digest and no overlap with the first plan")
# MovieLens-1M: the 3,040 tested users are all users outside development; the ranker learned only from development users.
rk = json.load(open(os.path.join(D, "ranker_ml1m.json")))
for k in ("ml1m", "ml1m_plus"):
    r = json.load(open(os.path.join(D, f"reserved_{k}.json")))
    dev = json.load(open(os.path.join(D, f"development_{k}.json")))
    devu = set(dev["test_users"]) | set(dev["valid_users"])
    ok = (digest(r["test_users"]) == frozen[k] and set(rk["users"]) == devu
          and not (set(r["test_users"]) & devu))
    bad += not ok
    print(("ok   " if ok else "FAIL ") + f"reservation {k}: digest, ranker users are the development users, no overlap")
sys.exit(1 if bad else 0)
