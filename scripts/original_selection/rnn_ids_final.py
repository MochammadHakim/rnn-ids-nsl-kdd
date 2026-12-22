"""RNN-IDS (Yin et al., IEEE Access 2017) on NSL-KDD: stateful replication plus validation-selected optimisation.

Built on the teammate's Colab notebook (RNN_IDS_Replikasi_NSL_KDD_Colab.ipynb): same data loading, preprocessing,
stateful sigmoid RNN (16 streams, BPTT 8), BCE-on-softmax loss and metrics. Additions: optimiser/schedule/class-weight
options, block cross-validation on KDDTrain+ for model selection (test sets are never used to choose a configuration),
per-record (state-reset) evaluation next to the stream evaluation, cached runs, and a small CLI.

Usage (from this folder):
    python rnn_ids_final.py smoke                       # 2-epoch pipeline check and timing
    python rnn_ids_final.py baseline --workers 5        # paper configs, seeds 0-4
    python rnn_ids_final.py cv --classes 2 --workers 6  # block-CV over the candidate list
    python rnn_ids_final.py select --classes 2          # pick the candidate (and binary threshold) from CV only
    python rnn_ids_final.py final --classes 2 --workers 5
    python rnn_ids_final.py report                      # tables in results_final/
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import multiprocessing as mp
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
RES = Path(os.environ.get("RNNIDS_RESULTS", HERE / "results_final"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SPLITS = {"train": "KDDTrain+.txt", "test": "KDDTest+.txt", "test21": "KDDTest-21.txt"}

COLS = ["duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
        "hot", "num_failed_logins", "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
        "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
        "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
        "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
        "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
        "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
        "dst_host_srv_rerror_rate"]
CLASSES = ["Normal", "DoS", "R2L", "U2R", "Probe"]  # order of Yin Table 7
ATTACKS = {
    "Normal": "normal",
    "DoS": "back land neptune pod smurf teardrop apache2 udpstorm processtable mailbomb",
    "Probe": "satan ipsweep nmap portsweep mscan saint",
    "R2L": "guess_passwd ftp_write imap phf multihop warezmaster warezclient spy xlock xsnoop snmpguess "
           "snmpgetattack sendmail named worm",
    "U2R": "buffer_overflow loadmodule rootkit perl sqlattack xterm ps httptunnel",
}
NAME2CLASS = {name: CLASSES.index(c) for c, names in ATTACKS.items() for name in names.split()}
TABLE1 = {"train": [67343, 45927, 995, 52, 11656], "test": [9711, 7458, 2754, 200, 2421],
          "test21": [2152, 4342, 2754, 200, 2402]}
SYM = ["protocol_type", "service", "flag"]
NUM = [c for c in COLS if c not in SYM]
LOG_COLS = ["duration", "src_bytes", "dst_bytes"]
# Yin et al. 2017 on KDDTest+ (accuracy Table 4/6; DR/FPR from Tables 5 and 7). Test-21 accuracy from Tables 4/6.
PAPER = {2: {"acc": 83.28, "dr": 72.95, "fpr": 3.07, "test21_acc": 68.55},
         5: {"acc": 81.29, "dr": 73.12, "fpr": 3.44, "test21_acc": 64.67}}
PAPER_CFG = {2: dict(hidden=80, lr=0.1, epochs=100), 5: dict(hidden=80, lr=0.5, epochs=80)}


# ----------------------------------------------------------------------------------------------- data
def _find_data() -> Path:
    env = os.environ.get("NSLKDD_DATA", "")
    candidates = [Path(env)] if env else []
    candidates += [HERE.parent / "Dataset" / "nsl-kdd", HERE / "nsl-kdd", Path("nsl-kdd")]
    candidates += sorted(HERE.glob("nsl-kdd*.zip")) + sorted(Path(".").glob("nsl-kdd*.zip"))
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("Place nsl-kdd*.zip or the nsl-kdd folder beside this file, or set NSLKDD_DATA.")


def load_frame(blob: bytes):
    frame = pd.read_csv(BytesIO(blob), header=None)
    if frame.shape[1] != len(COLS) + 2:
        raise ValueError(f"Expected 43 columns, got {frame.shape[1]}")
    frame.columns = COLS + ["attack", "difficulty"]
    if frame.isna().any().any():
        raise ValueError("Unparsed or missing dataset values")
    y = frame["attack"].map(NAME2CLASS)
    if y.isna().any():
        raise ValueError(f"Unmapped attacks: {set(frame.attack[y.isna()])}")
    return frame, y.to_numpy(dtype=np.int64)


def numeric_inputs(df):
    num = df[NUM].astype("float64").copy()
    for c in LOG_COLS:
        num[c] = np.log10(num[c] + 1)
    return num.to_numpy()


def fit_preprocessing(df):
    num = numeric_inputs(df)
    lo, hi = num.min(0), num.max(0)
    span = hi - lo
    span[span == 0] = 1.0
    vocab = {c: sorted(df[c].unique().tolist()) for c in SYM}
    return lo, span, vocab


def transform(df, fitted):
    lo, span, vocab = fitted
    num = np.clip((numeric_inputs(df) - lo) / span, 0, 1)
    onehot = [(df[c].to_numpy()[:, None] == np.array(vocab[c])) for c in SYM]  # unseen category -> all-zero block
    return np.concatenate([num, *onehot], axis=1).astype("float32")


class Data:
    """Official splits, labels and train-fitted features."""

    def __init__(self):
        src = _find_data()
        if src.is_dir():
            blobs = {k: (src / n).read_bytes() for k, n in SPLITS.items()}
        else:
            with ZipFile(src) as z:
                blobs = {}
                for k, base in SPLITS.items():
                    names = [n for n in z.namelist() if Path(n).name == base]
                    if len(names) != 1:
                        raise ValueError(f"Expected one {base} in {src}, got {names}")
                    blobs[k] = z.read(names[0])
        self.hashes = {k: hashlib.sha256(b).hexdigest() for k, b in blobs.items()}
        self.raw = {k: load_frame(b) for k, b in blobs.items()}
        self.Y = {k: y for k, (_, y) in self.raw.items()}
        for k, y in self.Y.items():
            assert np.bincount(y, minlength=5).tolist() == TABLE1[k], k
        self.full_fit = fit_preprocessing(self.raw["train"][0])
        self.X = {k: transform(df, self.full_fit) for k, (df, _) in self.raw.items()}
        assert [len(self.full_fit[2][c]) for c in SYM] == [3, 70, 11]
        assert all(a.shape[1] == 122 and np.isfinite(a).all() for a in self.X.values())


_DATA: Data | None = None


def get_data() -> Data:
    global _DATA
    if _DATA is None:
        _DATA = Data()
    return _DATA


# --------------------------------------------------------------------------------------------- metrics
def confusion(y_true, y_pred, n):
    return np.bincount(n * y_true + y_pred, minlength=n * n).reshape(n, n)  # rows = actual


def metrics(cm):
    """Class 0 is Normal. Aggregate DR/FPR treat every non-zero class as anomaly (detection, not exact family)."""
    m = {"acc": np.trace(cm) / cm.sum(), "dr": cm[1:, 1:].sum() / cm[1:].sum(), "fpr": cm[0, 1:].sum() / cm[0].sum()}
    if len(cm) == 5:
        for i, c in enumerate(CLASSES[1:], 1):
            tp, fp = cm[i, i], cm[:, i].sum() - cm[i, i]
            tn = cm.sum() - cm[i].sum() - fp
            m[f"dr_{c}"] = tp / cm[i].sum()
            m[f"fpr_{c}"] = fp / (fp + tn)
    return m


def detailed_metrics(cm):
    m = metrics(cm)
    tp, support, pred = np.diag(cm), cm.sum(1), cm.sum(0)
    f1 = np.divide(2 * tp, support + pred, out=np.zeros(len(tp), float), where=support + pred > 0)
    m["macro_f1"] = f1.mean()
    return {k: float(v) for k, v in m.items()}


def label_ids(y, classes):
    return y if classes == 5 else (y > 0).astype(np.int64)


# ----------------------------------------------------------------------------------------------- model
@torch.jit.script
def sigmoid_scan(points: torch.Tensor, state: torch.Tensor, weights: torch.Tensor):
    """Yin Algorithm 1 forward equations after projecting each input into hidden space."""
    history = torch.jit.annotate(list[torch.Tensor], [])
    for t in range(points.size(0)):
        state = torch.sigmoid(points[t] + F.linear(state, weights))
        history.append(state)
    return torch.stack(history), state


class StatefulRNNIDS(nn.Module):
    def __init__(self, input_size, hidden_size, class_count):
        super().__init__()
        self.xh = nn.Linear(input_size, hidden_size)
        self.hh = nn.Linear(hidden_size, hidden_size, bias=False)
        self.hy = nn.Linear(hidden_size, class_count)

    def forward(self, features, state):  # features (T, B, D), state (B, H)
        hidden, state = sigmoid_scan(self.xh(features), state, self.hh.weight)
        return self.hy(hidden), state


def bce_softmax(logits, targets, rec_w=None):
    """Softmax + elementwise BCE, summed over classes, averaged over records (Yin Algorithm 2 reading)."""
    p = logits.softmax(dim=-1)
    one_hot = F.one_hot(targets, logits.size(-1)).to(p.dtype)
    per = F.binary_cross_entropy(p, one_hot, reduction="none").sum(-1)
    if rec_w is not None:
        per = per * rec_w[targets]
    return per.mean()


def make_lanes(features, labels, streams):
    n, d = features.shape
    length = (n + streams - 1) // streams
    pad = streams * length - n
    x = F.pad(torch.as_tensor(features, device=DEVICE), (0, 0, 0, pad))
    y = F.pad(torch.as_tensor(labels, device=DEVICE), (0, pad), value=-1)
    return x.reshape(streams, length, d).transpose(0, 1).contiguous(), y.reshape(streams, length).T.contiguous()


def predict_probs(model, features, hidden, mode):
    """mode 'stream': one stream over the file, state carried (as the notebook). 'record': state reset per record."""
    model.eval()
    with torch.inference_mode():
        x = torch.as_tensor(features, device=DEVICE)
        if mode == "record":
            logits, _ = model(x.unsqueeze(0), torch.zeros(len(x), hidden, device=DEVICE))
            return logits[0].softmax(-1).cpu().numpy()
        state = torch.zeros(1, hidden, device=DEVICE)
        out = []
        for chunk in x.unsqueeze(1).split(512):
            logits, state = model(chunk, state)
            out.append(logits[:, 0].softmax(-1).cpu().numpy())
        return np.concatenate(out)


# --------------------------------------------------------------------------------------------- training
@dataclass(frozen=True)
class Cfg:
    classes: int = 2
    hidden: int = 80
    lr: float = 0.1
    epochs: int = 100
    seed: int = 0
    opt: str = "sgd"          # sgd | momentum | adam
    momentum: float = 0.0
    wd: float = 0.0
    sched: str = "const"      # const | cosine
    wpow: float = 0.0         # class-weight exponent, 0 = unweighted
    clip: float = 0.0         # gradient-norm clip, 0 = off
    streams: int = 16
    bptt: int = 8
    fold: int = -1            # -1 = fit on all of KDDTrain+; k >= 0 = hold out contiguous block k of nfolds
    nfolds: int = 0
    curve: int = 0            # validation curve every N epochs (fold runs only)
    tag: str = ""


def train_one(cfg: Cfg, D: Data):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    C = cfg.classes
    y_all = label_ids(D.Y["train"], C)
    if cfg.fold >= 0:
        n = len(y_all)
        b = np.linspace(0, n, cfg.nfolds + 1).astype(int)
        val = np.arange(b[cfg.fold], b[cfg.fold + 1])
        fit = np.setdiff1d(np.arange(n), val)
        df = D.raw["train"][0]
        pre = fit_preprocessing(df.iloc[fit])  # scaling/vocabulary fitted on the fit part only
        x_fit, y_fit = transform(df.iloc[fit], pre), y_all[fit]
        evals = {"val": (transform(df.iloc[val], pre), y_all[val])}
    else:
        x_fit, y_fit = D.X["train"], y_all
        evals = {s: (D.X[s], label_ids(D.Y[s], C)) for s in SPLITS}

    model = StatefulRNNIDS(x_fit.shape[1], cfg.hidden, C).to(DEVICE)
    if cfg.opt == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum if cfg.opt == "momentum" else 0.0,
                              weight_decay=cfg.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs) if cfg.sched == "cosine" else None
    rec_w = None
    if cfg.wpow > 0:
        cnt = np.bincount(y_fit, minlength=C).astype(float)
        w = (len(y_fit) / (C * cnt)) ** cfg.wpow
        w = w / w[y_fit].mean()  # mean record weight 1 keeps the loss scale comparable
        rec_w = torch.as_tensor(w, dtype=torch.float32, device=DEVICE)

    x, y = make_lanes(x_fit, y_fit, cfg.streams)
    chunks = []
    for f, t in zip(x.split(cfg.bptt), y.split(cfg.bptt)):
        valid = t.ge(0).reshape(-1)
        ids = None if valid.all().item() else valid.nonzero(as_tuple=True)[0]
        tt = t.reshape(-1) if ids is None else t.reshape(-1).index_select(0, ids)
        chunks.append((f, tt, ids))

    start = time.perf_counter()
    history, curve, first_grad = [], [], None
    w0 = model.hh.weight.detach().clone()
    for epoch in range(cfg.epochs):
        model.train()
        state = torch.zeros(cfg.streams, cfg.hidden, device=DEVICE)
        total = torch.zeros((), device=DEVICE)
        for f, tt, ids in chunks:
            opt.zero_grad(set_to_none=True)
            logits, nxt = model(f, state)
            logits = logits.reshape(-1, C)
            if ids is not None:
                logits = logits.index_select(0, ids)
            loss = bce_softmax(logits, tt, rec_w)
            loss.backward()
            if first_grad is None:
                first_grad = float(model.hh.weight.grad.norm().cpu())
                assert np.isfinite(first_grad) and first_grad > 0, first_grad
            if cfg.clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            opt.step()
            total += loss.detach() * tt.numel()
            state = nxt.detach()
        if sched is not None:
            sched.step()
        mean_loss = float(total.cpu()) / len(y_fit)
        if not np.isfinite(mean_loss):
            raise FloatingPointError(f"Non-finite loss: {cfg}")
        history.append(mean_loss)
        if cfg.curve and cfg.fold >= 0 and (epoch + 1) % cfg.curve == 0:
            xv, yv = evals["val"]
            pv = predict_probs(model, xv, cfg.hidden, "stream").argmax(-1)
            curve.append({"epoch": epoch + 1, **detailed_metrics(confusion(yv, pv, C))})
    seconds = time.perf_counter() - start
    change = float((model.hh.weight.detach() - w0).norm().cpu())
    assert np.isfinite(change) and change > 0

    probs, cms, scores = {}, {}, {}
    for mode in ("stream", "record"):
        scores[mode], cms[mode] = {}, {}
        for split, (xe, ye) in evals.items():
            p = predict_probs(model, xe, cfg.hidden, mode)
            probs[f"{split}_{mode}"] = p.astype(np.float32)
            cm = confusion(ye, p.argmax(-1), C)
            assert cm.sum() == len(ye) and np.array_equal(cm.sum(1), np.bincount(ye, minlength=C))
            cms[mode][split] = cm.tolist()
            scores[mode][split] = detailed_metrics(cm)
    return {"loss": history, "curve": curve, "first_recurrent_gradient_l2": first_grad,
            "recurrent_weight_change_l2": change, "train_seconds": seconds, "scores": scores, "cm": cms}, probs


def fingerprint(D: Data) -> str:
    parts = [train_one, StatefulRNNIDS.forward, bce_softmax, make_lanes, predict_probs, load_frame, numeric_inputs,
             fit_preprocessing, transform, detailed_metrics, metrics]
    payload = {"data": D.hashes, "scan": sigmoid_scan.code, "src": [inspect.getsource(p) for p in parts],
               "map": NAME2CLASS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def run(cfg: Cfg, D: Data | None = None):
    """Train (or load from cache) one configuration. Returns (result, probs)."""
    D = D or get_data()
    fp = fingerprint(D)
    key = hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()[:16]
    (RES / "runs").mkdir(parents=True, exist_ok=True)
    jpath, npath = RES / "runs" / f"{key}.json", RES / "runs" / f"{key}.npz"
    if jpath.exists() and npath.exists():
        saved = json.loads(jpath.read_text())
        if saved["fingerprint"] == fp and saved["cfg"] == asdict(cfg):
            with np.load(npath) as z:
                return saved, {k: z[k] for k in z.files}
    result, probs = train_one(cfg, D)
    result.update({"cfg": asdict(cfg), "key": key, "fingerprint": fp,
                   "runtime": {"torch": torch.__version__, "device": str(DEVICE), "python": platform.python_version(),
                               "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else None}})
    tmp_n = RES / "runs" / f"{key}.tmp.npz"
    np.savez_compressed(tmp_n, **probs)
    tmp_n.replace(npath)
    tmp_j = RES / "runs" / f"{key}.tmp.json"
    tmp_j.write_text(json.dumps(result, indent=1))
    tmp_j.replace(jpath)
    tag = cfg.tag or "-"
    head = "val" if cfg.fold >= 0 else "test"
    s = result["scores"]["stream"][head]
    print(f"[{tag}] c{cfg.classes} h{cfg.hidden} {cfg.opt} lr{cfg.lr:g} e{cfg.epochs} s{cfg.seed} fold{cfg.fold}: "
          f"{head} acc {100 * s['acc']:.2f} dr {100 * s['dr']:.2f} fpr {100 * s['fpr']:.2f} "
          f"({result['train_seconds']:.0f}s)", flush=True)
    return result, probs


def _worker(cfg_dict):
    torch.set_num_threads(1)
    cfg = Cfg(**cfg_dict)
    run(cfg, get_data())
    return cfg_dict["tag"]


def run_many(cfgs, workers=1):
    cfgs = list(cfgs)
    if workers <= 1:
        for c in cfgs:
            run(c)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        list(ex.map(_worker, [asdict(c) for c in cfgs]))


# ------------------------------------------------------------------------------------ experiment sets
def baseline_cfgs(seeds=(0, 1, 2, 3, 4)):
    return [Cfg(classes=c, seed=s, tag="baseline", **PAPER_CFG[c]) for c in (2, 5) for s in seeds]


# Candidate list for validation-based selection. The first entry of each task is the paper configuration.
CANDIDATES = {
    2: {
        "paper_sgd": dict(hidden=80, opt="sgd", lr=0.1, epochs=100),
        "sgd_lr0.5": dict(hidden=80, opt="sgd", lr=0.5, epochs=100),
        "momentum": dict(hidden=80, opt="momentum", momentum=0.9, lr=0.02, epochs=60, sched="cosine"),
        "adam_1e-3": dict(hidden=80, opt="adam", lr=1e-3, epochs=40, sched="cosine"),
        "adam_3e-3": dict(hidden=80, opt="adam", lr=3e-3, epochs=40, sched="cosine"),
    },
    5: {
        "paper_sgd": dict(hidden=80, opt="sgd", lr=0.5, epochs=80),
        "sgd_w0.5": dict(hidden=80, opt="sgd", lr=0.5, epochs=80, wpow=0.5),
        "adam_1e-3": dict(hidden=80, opt="adam", lr=1e-3, epochs=40, sched="cosine"),
        "adam_w0.5": dict(hidden=80, opt="adam", lr=1e-3, epochs=40, sched="cosine", wpow=0.5),
        "adam_w1.0": dict(hidden=80, opt="adam", lr=1e-3, epochs=40, sched="cosine", wpow=1.0),
    },
}
NFOLDS = 4


def cv_cfgs(classes, nfolds=NFOLDS, seed=0):
    return [Cfg(classes=classes, seed=seed, fold=k, nfolds=nfolds, tag=f"cv:{name}", **kw)
            for name, kw in CANDIDATES[classes].items() for k in range(nfolds)]


def _load_runs(match):
    out = []
    fp = fingerprint(get_data())  # never mix in cached runs produced by older code or data
    for p in sorted((RES / "runs").glob("*.json")):
        if p.name.endswith(".tmp.json"):
            continue
        r = json.loads(p.read_text())
        if r["fingerprint"] == fp and match(r["cfg"]):
            with np.load(p.with_suffix(".npz")) as z:
                out.append((r, {k: z[k] for k in z.files}))
    return out


def oof(classes, name, nfolds=NFOLDS):
    """Pooled out-of-fold probabilities (file order) and labels for one candidate."""
    runs = _load_runs(lambda c: c["tag"] == f"cv:{name}" and c["classes"] == classes and c["nfolds"] == nfolds)
    runs.sort(key=lambda t: t[0]["cfg"]["fold"])
    if len(runs) != nfolds:
        raise RuntimeError(f"{name}: found {len(runs)} of {nfolds} folds; run the cv command first")
    y = label_ids(get_data().Y["train"], classes)
    return np.concatenate([p["val_stream"] for _, p in runs]), y


def youden_threshold(p_attack, y_bin):
    """Threshold on P(anomaly) maximising DR - FPR on out-of-fold predictions."""
    best = (-1.0, 0.5)
    for t in np.linspace(0.05, 0.95, 91):
        pred = p_attack >= t
        dr = pred[y_bin == 1].mean()
        fpr = pred[y_bin == 0].mean()
        if dr - fpr > best[0] + 1e-12:
            best = (dr - fpr, float(t))
    return best[1]


def select(classes):
    rows = []
    for name in CANDIDATES[classes]:
        p, y = oof(classes, name)
        cm = confusion(y, p.argmax(-1), classes)
        m = detailed_metrics(cm)
        rows.append({"candidate": name, **{k: 100 * m[k] for k in ("acc", "dr", "fpr", "macro_f1")},
                     "balanced_gain": 100 * (m["dr"] - m["fpr"]),
                     **({"dr_R2L": 100 * m["dr_R2L"], "dr_U2R": 100 * m["dr_U2R"]} if classes == 5 else {})})
    table = pd.DataFrame(rows)
    key = "balanced_gain" if classes == 2 else "macro_f1"  # validation-only criteria
    best = table.sort_values([key, "acc"], ascending=False).iloc[0]["candidate"]
    out = {"classes": classes, "criterion": key, "candidate": best, "nfolds": NFOLDS,
           "cfg": CANDIDATES[classes][best], "table": table.round(3).to_dict("records")}
    if classes == 2:
        p, y = oof(2, best)
        out["threshold"] = youden_threshold(p[:, 1], y)
    (RES / f"selection_{classes}.json").write_text(json.dumps(out, indent=1))
    print(table.round(2).to_string(index=False))
    print("selected:", best, "| threshold:", out.get("threshold"))
    return out


def final_cfgs(classes, seeds=(0, 1, 2, 3, 4)):
    sel = json.loads((RES / f"selection_{classes}.json").read_text())
    return [Cfg(classes=classes, seed=s, tag=f"final:{sel['candidate']}", **sel["cfg"]) for s in seeds]


# ----------------------------------------------------------------------------------------------- report
def _agg(rows, keys=("acc", "dr", "fpr", "macro_f1")):
    df = pd.DataFrame(rows)
    return {f"{k}_mean": 100 * df[k].mean() for k in keys} | {f"{k}_std": 100 * df[k].std(ddof=0) for k in keys}


def report():
    D = get_data()
    out = []
    for classes in (2, 5):
        groups = {"baseline": lambda c, k=classes: c["tag"] == "baseline" and c["classes"] == k and c["fold"] < 0,
                  "final": lambda c, k=classes: c["tag"].startswith("final:") and c["classes"] == k and c["fold"] < 0}
        for gname, match in groups.items():
            runs = _load_runs(match)
            if not runs:
                continue
            sel = json.loads((RES / f"selection_{classes}.json").read_text()) if gname == "final" else None
            for mode in ("stream", "record"):
                for split in ("test", "test21"):
                    rows = [r["scores"][mode][split] for r, _ in runs]
                    out.append({"task": classes, "group": gname, "variant": "single seeds", "mode": mode,
                                "split": split, "n_seeds": len(runs), **_agg(rows)})
                    avg = np.mean([p[f"{split}_{mode}"] for _, p in runs], axis=0)  # ensemble: mean softmax over seeds
                    y = label_ids(D.Y[split], classes)
                    m = detailed_metrics(confusion(y, avg.argmax(-1), classes))
                    out.append({"task": classes, "group": gname, "variant": "seed ensemble", "mode": mode,
                                "split": split, "n_seeds": len(runs),
                                **{f"{k}_mean": 100 * m[k] for k in ("acc", "dr", "fpr", "macro_f1")}})
                    if classes == 2 and sel is not None:  # threshold chosen on out-of-fold train predictions only
                        pred = (avg[:, 1] >= sel["threshold"]).astype(int)
                        m = detailed_metrics(confusion(y, pred, 2))
                        out.append({"task": classes, "group": gname,
                                    "variant": f"ensemble + threshold {sel['threshold']:.2f}", "mode": mode,
                                    "split": split, "n_seeds": len(runs),
                                    **{f"{k}_mean": 100 * m[k] for k in ("acc", "dr", "fpr", "macro_f1")}})
    table = pd.DataFrame(out)
    table.to_csv(RES / "summary.csv", index=False)
    per_class, best = [], []
    for classes in (2, 5):
        runs = [r for r, _ in _load_runs(lambda c, k=classes: c["classes"] == k and c["fold"] < 0
                                          and (c["tag"] == "baseline" or c["tag"].startswith("final:")))]
        for mode in ("stream", "record"):
            for split in ("test", "test21"):
                top = max(runs, key=lambda r: r["scores"][mode][split]["acc"])
                best.append({"task": classes, "mode": mode, "split": split, "tag": top["cfg"]["tag"],
                             "seed": top["cfg"]["seed"],
                             **{k: 100 * top["scores"][mode][split][k] for k in ("acc", "dr", "fpr")},
                             "note": "picked on this test split: optimistic, not a result"})
                if classes == 5:
                    for group in ("baseline", "final"):
                        rows = [r["scores"][mode][split] for r in runs if r["cfg"]["tag"].startswith(group)]
                        per_class.append({"group": group, "mode": mode, "split": split, "n_seeds": len(rows),
                                          **_agg(rows, ("dr_DoS", "dr_R2L", "dr_U2R", "dr_Probe"))})
    pd.DataFrame(per_class).to_csv(RES / "per_class_dr.csv", index=False)
    pd.DataFrame(best).to_csv(RES / "best_single_run_on_test.csv", index=False)
    paper = pd.DataFrame([{"task": c, **v} for c, v in PAPER.items()])
    paper.to_csv(RES / "paper_reference.csv", index=False)
    pd.set_option("display.width", 250)
    print(table.round(2).to_string(index=False))
    print(paper.to_string(index=False))
    return table


# -------------------------------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["smoke", "baseline", "cv", "select", "final", "report"])
    ap.add_argument("--classes", type=int, choices=[2, 5], default=2)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    print("device", DEVICE, "| results", RES, flush=True)
    if a.command == "smoke":
        for c in (2, 5):
            run(Cfg(classes=c, epochs=2, tag="smoke", **{k: v for k, v in PAPER_CFG[c].items() if k != "epochs"}))
        run(Cfg(classes=2, epochs=2, opt="adam", lr=1e-3, sched="cosine", fold=0, nfolds=NFOLDS, curve=1, tag="smoke"))
    elif a.command == "baseline":
        run_many(baseline_cfgs(a.seeds), a.workers)
    elif a.command == "cv":
        run_many(cv_cfgs(a.classes), a.workers)
    elif a.command == "select":
        select(a.classes)
    elif a.command == "final":
        run_many(final_cfgs(a.classes, a.seeds), a.workers)
    elif a.command == "report":
        report()


if __name__ == "__main__":
    main()
