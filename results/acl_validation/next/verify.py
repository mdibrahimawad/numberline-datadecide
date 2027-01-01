# Run from extracted ACL-next with PYTHONPATH=. and this script next to output/
import json, gzip, sys
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from next import mechanism as M, warp as W, ordering as O, check_output
from contextlib import redirect_stdout

if not __debug__:
    raise RuntimeError("Run without -O so assertions are enabled")
root = Path(__file__).resolve().parent
tok = Tokenizer.from_str(
    gzip.decompress(Path("next/tokenizer.json.gz").read_bytes()).decode()
)


def read(f):
    return json.loads(f.read_text(), parse_constant=lambda x: sys.exit("invalid " + x))


def lists(v):
    return json.loads(json.dumps(v))


def eq(a, b):
    np.testing.assert_allclose(a, b, atol=1e-8, rtol=1e-8)


def arr(d):
    return {k: np.array(x) for k, x in d.items()}


for phase in ["pilot", "full"]:
    with open(root / (phase + ".txt"), "w") as f, redirect_stdout(f):
        check_output.main(root / "output", phase)
totals = {}
for p in sorted((root / "output/full").iterdir()):
    w, m, o, c = [
        read(p / k)
        for k in [
            "warp/warp.json",
            "mechanism/mechanism.json",
            "ordering/plain.json",
            "ordering/comparison.json",
        ]
    ]
    print(p.name, flush=True)
    for f in p.glob("*/done.json"):
        t = read(f)
        k = f.parent.name
        totals[k] = totals.get(k, 0) + t["seconds"]
        assert t["identity"]["revision"] == t["model"]["revision"]
    assert not w["pilot"] and not m["pilot"]
    assert [
        w[k] for k in ("train", "validation", "task", "donors", "controls")
    ] == lists(W.design(tok, False))
    assert len(w["task"]) == 112 and len(w["train"]) == 768
    g = w["geometry"]
    avg = {}
    assert set(g["raw"]) == {"45", "46", "47"}
    for seed, b in g["raw"].items():
        assert b["rows"] == lists(W.panel(int(seed), False)) and len(b["rows"]) == 1000
        assert min(b["calibration"].values()) > 0
    for a in ["base", "up", "down", "s1up", "s1down"]:
        for b in g["raw"].values():
            assert all(
                r["converged"]
                and min(r["bound_distance"], r["gap"]) > 0.01
                and r["span"] > 0
                and r["r2"] > 0.5
                for r in b[a]
            )
        avg[a] = {
            k: np.median([np.mean([r[k] for r in b[a]]) for b in g["raw"].values()])
            for k in ["beta", "p3"]
        }
        for k, v in avg[a].items():
            eq(v, g["aggregate"][a][k])
    assert (
        avg["up"]["beta"] < avg["base"]["beta"] < avg["down"]["beta"]
        and avg["up"]["p3"] > avg["base"]["p3"] > avg["down"]["p3"]
    )
    for k in ["beta", "p3"]:
        assert abs(avg["up"][k] - avg["down"][k]) > abs(
            avg["s1up"][k] - avg["s1down"][k]
        )
    raw = {k: np.array(v["logp"]) for k, v in w["scores"].items()}
    for k, v in raw.items():
        assert v.shape == (112, 2) and np.isfinite(v).all()
    for k in ["noop", "rescuedown", "rescueup", "swap_restore"]:
        np.testing.assert_allclose(raw[k], raw["base"], rtol=1e-4, atol=2e-4)
    assert W.contrasts(raw) == w["effects"]
    odds = {k: v[:, 1] - v[:, 0] for k, v in raw.items()}
    assert (
        bool(
            np.all(
                np.diff(
                    [
                        odds[k].mean()
                        for k in ["down", "halfdown", "base", "halfup", "up"]
                    ]
                )
                > 0
            )
        )
        == w["gates"]["dose"]
    )
    delta = (odds["up"] - odds["down"]).reshape(56, 2)
    eq(delta.mean(0), w["effects"]["direction"]["by_role"])
    assert delta.mean(0)[0] < 0 and not w["gates"]["direction"]
    print("P3 role means", delta.mean(0), "dose", w["gates"]["dose"])
    assert lists(M.design(tok, False)) == m["items"] and len(m["items"]) == 120
    gate = M.controls(np.array(m["plain"]), np.array(m["base"]))
    for k in gate:
        eq(gate[k], m["gate"][k])
    assert gate["eligible"]
    for route, r in m["routes"].items():
        n, l = arr(r["numbers"]), arr(r["letters"])
        for h in (n, l):
            np.testing.assert_allclose(h["identity"], h["clean"], rtol=1e-5, atol=2e-5)
            assert all(np.isfinite(v).all() for v in h.values())
        s = M.analyze(n, l, [i["n"] for i in m["items"]])
        if route != "residual":
            s["diagnostic_only"] = s.pop("passed")
        assert s == r["summary"]
        d = {k: v[:, :, 0] - v[:, :, 1] for k, v in n.items()}
        closer = abs(d["swap"] - d["clean"]) - abs(d["restore"] - d["clean"])
        eq(closer.mean(0), s["effects"]["closer"]["mean"])
        print(
            "P4",
            route,
            "pass",
            s.get("passed", s.get("diagnostic_only")),
            "closer",
            closer.mean(0),
            "overshoot",
            s["overshoot"],
        )
    assert len(m["routes"]) == (
        3 if m["routes"]["residual"]["summary"]["passed"] else 1
    )
    if "attention" in m["routes"]:
        eq(
            m["routes"]["attention"]["numbers"]["restore"],
            m["routes"]["residual"]["numbers"]["restore"],
        )
    assert len(o["rows"]) == 1536 and not c["rows"]
    for r, b in zip(
        o["rows"], (b for b in O.design(False) if b["style"] == "plain"), strict=True
    ):
        assert all(r[k] == v for k, v in b.items())
        assert (r["start"], r["input_ids"]) == O.encode(tok, b)
        a, z = r["lp"]
        assert r["win"] == int(z > a if b["op"] == "max" else a > z)
        eq(np.exp(a) + np.exp(z), r["mass"])
    for key, s in c["summary"].items():
        wins = (
            np.array(
                [r["win"] for r in o["rows"] if str(r["width"]) + "-" + r["op"] == key]
            )
            .reshape(192, 2)
            .mean(0)
        )
        eq(wins, s["accuracy"]["plain"])
        assert min(wins) < 0.70 and not s["eligible"]
        print("P6", key, wins)
print("verified", totals, sum(totals.values()))
