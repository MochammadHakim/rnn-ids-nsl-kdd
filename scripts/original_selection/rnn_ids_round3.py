"""Round three (binary): optimisation on top of the closest replication setting (lr 0.5).

Candidates are fixed below and selected on held-out-subtype validation (KDDTrain+ only). Note for the report: the base
(lr 0.5) was found by looking at Test+, and this is the third selection round, so results are test-informed.
"""
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import rnn_ids_final as m
import rnn_ids_holdout as h

OUT = m.RES / "round3"
BASE = dict(classes=2, hidden=80, lr=0.5, epochs=100)
CANDIDATES = {"base": {}, "cosine": dict(sched="cosine"), "wd1e-4": dict(wd=1e-4), "h120": dict(hidden=120),
              "e50": dict(epochs=50), "w0.5": dict(wpow=0.5)}


def one(job):
    name, k = job
    torch.set_num_threads(1)
    path = OUT / f"{name}_f{k}.npz"  # names contain dots: never use with_suffix
    if path.exists():
        return
    D = m.get_data()
    fit, val, _ = h.split(D, k)
    df = D.raw["train"][0]
    pre = m.fit_preprocessing(df.iloc[fit])
    xv, y = m.transform(df.iloc[val], pre), D.Y["train"]
    fold = SimpleNamespace(X={"train": m.transform(df.iloc[fit], pre), "test": xv, "test21": xv},
                           Y={"train": y[fit], "test": y[val], "test21": y[val]})
    result, probs = m.train_one(m.Cfg(tag=f"round3:{name}", **(BASE | CANDIDATES[name])), fold)
    np.savez_compressed(path, p=probs["test_stream"])
    s = result["scores"]["stream"]["test"]
    print(f"{name} fold{k}: val acc {100 * s['acc']:.2f} dr {100 * s['dr']:.2f} fpr {100 * s['fpr']:.2f}", flush=True)


def select():
    D = m.get_data()
    rows, pooled = [], {}
    for name in CANDIDATES:
        probs, ys = [], []
        for k in range(len(h.GROUPS)):
            _, val, _ = h.split(D, k)
            with np.load(OUT / f"{name}_f{k}.npz") as z:
                assert z["p"].shape == (len(val), 2), (name, k, z["p"].shape)
                probs.append(z["p"])
            ys.append(m.label_ids(D.Y["train"][val], 2))
        p, y = np.concatenate(probs), np.concatenate(ys)
        s = m.detailed_metrics(m.confusion(y, p.argmax(-1), 2))
        pooled[name] = (p, y)
        rows.append({"candidate": name, "acc": 100 * s["acc"], "dr": 100 * s["dr"], "fpr": 100 * s["fpr"],
                     "gain": 100 * (s["dr"] - s["fpr"])})
    table = pd.DataFrame(rows)
    best = table.sort_values(["gain", "acc"], ascending=False).iloc[0]["candidate"]
    threshold = m.youden_threshold(pooled[best][0][:, 1], pooled[best][1])
    (OUT / "selection.json").write_text(json.dumps({"candidate": best, "cfg": BASE | CANDIDATES[best],
                                                     "threshold": threshold, "table": rows}, indent=1))
    print(table.round(2).to_string(index=False))
    print("selected:", best, "| threshold:", threshold, flush=True)
    return best, threshold


def report(best, threshold):
    D = m.get_data()
    tag = "repl2" if best == "base" else f"final3:{best}"  # base = the lr 0.5 runs already trained
    cfgs = [m.Cfg(seed=s, tag=tag, **(BASE | CANDIDATES[best])) for s in range(5)]
    m.run_many(cfgs, 5)
    runs = [m.run(c, D) for c in cfgs]
    rows = []
    for mode in ("stream", "record"):
        for part in ("test", "test21"):
            y = m.label_ids(D.Y[part], 2)
            avg = np.mean([p[f"{part}_{mode}"] for _, p in runs], axis=0)
            single = {k: 100 * float(np.mean([r["scores"][mode][part][k] for r, _ in runs])) for k in ("acc", "dr", "fpr")}
            rows.append({"mode": mode, "split": part, "variant": "seed mean", **single})
            variants = {"ensemble": avg.argmax(-1)}
            if mode == "stream":  # the threshold was fitted on stream probabilities
                variants["ensemble + threshold"] = (avg[:, 1] >= threshold).astype(int)
            for variant, pred in variants.items():
                s = m.detailed_metrics(m.confusion(y, pred, 2))
                rows.append({"mode": mode, "split": part, "variant": variant,
                             **{k: 100 * s[k] for k in ("acc", "dr", "fpr")}})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "summary.csv", index=False)
    print(table.round(2).to_string(index=False))
    print(m.PAPER[2])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(n, k) for n in CANDIDATES for k in range(len(h.GROUPS))]
    with ProcessPoolExecutor(max_workers=5, mp_context=mp.get_context("spawn")) as ex:
        list(ex.map(one, jobs))
    report(*select())


if __name__ == "__main__":
    main()
