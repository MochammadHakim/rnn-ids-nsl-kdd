"""Second selection round: validation that holds out whole attack subtypes (KDDTrain+ only).

Motivation (disclose in the report): ordinary block CV scored about 99% while KDDTest+ scored about 80%, because
Test+ contains unseen subtypes. This design was chosen after seeing that gap. Candidates are fixed below; Test+ and
Test-21 never select. Reuses rnn_ids_final.train_one unchanged.

    python rnn_ids_holdout.py cv --workers 5
    python rnn_ids_holdout.py select
    python rnn_ids_holdout.py final --workers 5
    python rnn_ids_holdout.py report
"""
import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import rnn_ids_final as m

OUT = m.RES / "holdout"
# neptune (41k of the DoS records) always stays in the fit data.
GROUPS = [
    "smurf satan guess_passwd buffer_overflow",
    "back ipsweep warezclient rootkit",
    "teardrop portsweep warezmaster imap loadmodule",
    "pod nmap land ftp_write multihop phf spy perl",
]
SGD2 = dict(hidden=80, opt="sgd", lr=0.1, epochs=100)
ADAM = dict(hidden=80, opt="adam", lr=3e-3, epochs=40, sched="cosine")
SGD5 = dict(hidden=80, opt="sgd", lr=0.5, epochs=80)
CANDIDATES = {
    2: {"paper_sgd": SGD2, "adam": ADAM, "adam_e10": ADAM | dict(epochs=10), "adam_h20": ADAM | dict(hidden=20),
        "adam_h160": ADAM | dict(hidden=160), "adam_wd": ADAM | dict(wd=1e-4), "adam_w1": ADAM | dict(wpow=1.0)},
    5: {"paper_sgd": SGD5, "sgd_w0.5": SGD5 | dict(wpow=0.5), "sgd_w1.0": SGD5 | dict(wpow=1.0), "adam": ADAM,
        "adam_e10_w0.5": ADAM | dict(epochs=10, wpow=0.5), "adam_wd_w0.5": ADAM | dict(wd=1e-4, wpow=0.5),
        "adam_h20_w0.5": ADAM | dict(hidden=20, wpow=0.5)},
}


def split(D, k):
    """Indices for fold k: fit drops the held-out subtypes; validation = block k plus every held-out record."""
    attack = D.raw["train"][0]["attack"]
    held = attack.isin(GROUPS[k].split()).to_numpy()
    n = len(held)
    b = np.linspace(0, n, len(GROUPS) + 1).astype(int)
    block = np.zeros(n, bool)
    block[b[k]:b[k + 1]] = True
    fit, val = np.flatnonzero(~block & ~held), np.flatnonzero(block | held)
    assert not set(attack.iloc[fit]) & set(GROUPS[k].split())
    assert np.bincount(D.Y["train"][fit], minlength=5).min() > 0
    return fit, val, held


def fold_file(classes, name, k, ext):
    return OUT / f"c{classes}_{name}_f{k}{ext}"  # no with_suffix: candidate names contain dots


def one_fold(job):
    classes, name, k = job
    torch.set_num_threads(1)
    npz, meta = fold_file(classes, name, k, ".npz"), fold_file(classes, name, k, ".json")
    cfg = m.Cfg(classes=classes, tag=f"holdout:{name}", **CANDIDATES[classes][name])
    if npz.exists() and meta.exists():
        if json.loads(meta.read_text())["cfg"] == asdict(cfg):
            return
    D = m.get_data()
    fit, val, _ = split(D, k)
    df = D.raw["train"][0]
    pre = m.fit_preprocessing(df.iloc[fit])
    xv = m.transform(df.iloc[val], pre)
    y = D.Y["train"]
    fold = SimpleNamespace(X={"train": m.transform(df.iloc[fit], pre), "test": xv, "test21": xv},
                           Y={"train": y[fit], "test": y[val], "test21": y[val]})
    result, probs = m.train_one(cfg, fold)  # "test" here is the train-only validation set
    np.savez_compressed(npz, p=probs["test_stream"])
    meta.write_text(json.dumps({"cfg": asdict(cfg), "seconds": result["train_seconds"]}))
    s = result["scores"]["stream"]["test"]
    print(f"c{classes} {name} fold{k}: val acc {100 * s['acc']:.2f} dr {100 * s['dr']:.2f} "
          f"fpr {100 * s['fpr']:.2f} ({result['train_seconds']:.0f}s)", flush=True)


def select():
    D = m.get_data()
    for classes in (2, 5):
        rows, pooled = [], {}
        for name in CANDIDATES[classes]:
            probs, ys, unseen = [], [], []
            for k in range(len(GROUPS)):
                _, val, held = split(D, k)
                with np.load(fold_file(classes, name, k, ".npz")) as z:
                    probs.append(z["p"])
                ys.append(m.label_ids(D.Y["train"][val], classes))
                unseen.append(held[val])
            p, y, u = np.concatenate(probs), np.concatenate(ys), np.concatenate(unseen)
            pred = p.argmax(-1)
            s = m.detailed_metrics(m.confusion(y, pred, classes))
            pooled[name] = (p, y)
            rows.append({"candidate": name, **{k: 100 * s[k] for k in ("acc", "dr", "fpr", "macro_f1")},
                         "unseen_dr": 100 * float((pred[u] > 0).mean()), "gain": 100 * (s["dr"] - s["fpr"])})
        table = pd.DataFrame(rows)
        key = "gain" if classes == 2 else "macro_f1"  # same criteria as round one
        best = table.sort_values([key, "acc"], ascending=False).iloc[0]["candidate"]
        out = {"candidate": best, "criterion": key, "cfg": CANDIDATES[classes][best],
               "table": table.round(3).to_dict("records")}
        if classes == 2:
            out["threshold"] = m.youden_threshold(pooled[best][0][:, 1], pooled[best][1])
        (OUT / f"selection_{classes}.json").write_text(json.dumps(out, indent=1))
        print(table.round(2).to_string(index=False))
        print("selected:", best, "| threshold:", out.get("threshold"), flush=True)


def final_cfgs():
    out = []
    for classes in (2, 5):
        sel = json.loads((OUT / f"selection_{classes}.json").read_text())
        out += [m.Cfg(classes=classes, seed=s, tag=f"final2:{sel['candidate']}", **sel["cfg"]) for s in range(5)]
    return out


def report():
    D = m.get_data()
    rows = []
    for classes in (2, 5):
        sel = json.loads((OUT / f"selection_{classes}.json").read_text())
        runs = [m.run(c, D) for c in final_cfgs() if c.classes == classes]  # cached
        for mode in ("stream", "record"):
            for part in ("test", "test21"):
                y = m.label_ids(D.Y[part], classes)
                avg = np.mean([p[f"{part}_{mode}"] for _, p in runs], axis=0)
                variants = {"seed mean": None, "ensemble": avg.argmax(-1)}
                if classes == 2:
                    variants["ensemble + threshold"] = (avg[:, 1] >= sel["threshold"]).astype(int)
                for variant, pred in variants.items():
                    scores = ([r["scores"][mode][part] for r, _ in runs] if pred is None
                              else [m.detailed_metrics(m.confusion(y, pred, classes))])
                    keys = ["acc", "dr", "fpr", "macro_f1"] + (["dr_R2L", "dr_U2R"] if classes == 5 else [])
                    rows.append({"task": classes, "variant": variant, "mode": mode, "split": part,
                                 **{k: 100 * float(np.mean([s[k] for s in scores])) for k in keys},
                                 **({f"{k}_std": 100 * float(np.std([s[k] for s in scores])) for k in keys}
                                    if pred is None else {})})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "summary.csv", index=False)
    print(table[table.split == "test"][["task", "variant", "mode", "acc", "dr", "fpr", "macro_f1"]]
          .round(2).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["cv", "select", "final", "report"])
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.command == "cv":
        jobs = [(c, n, k) for c in (2, 5) for n in CANDIDATES[c] for k in range(len(GROUPS))]
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn")) as ex:
            list(ex.map(one_fold, jobs))
    elif a.command == "select":
        select()
    elif a.command == "final":
        m.run_many(final_cfgs(), a.workers)
    else:
        report()


if __name__ == "__main__":
    main()
