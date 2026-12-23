"""Independent reconstruction of subtype-held-out RNN model selection.
Only KDDTrain+ is opened. No claim of reproducing the historical selection.
Run from repository root; --plan-only does not require PyTorch.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd

COLS = ["duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
        "hot", "num_failed_logins", "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
        "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
        "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
        "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
        "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
        "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
        "dst_host_srv_rerror_rate"]
CLASSES = ["Normal", "DoS", "R2L", "U2R", "Probe"]          # urutan Tabel 7 paper
FAMILY = {
    "Normal": "normal",
    "DoS": "back land neptune pod smurf teardrop apache2 udpstorm processtable mailbomb",
    "Probe": "satan ipsweep nmap portsweep mscan saint",
    "R2L": "guess_passwd ftp_write imap phf multihop warezmaster warezclient spy xlock xsnoop snmpguess "
           "snmpgetattack sendmail named worm",
    "U2R": "buffer_overflow loadmodule rootkit perl sqlattack xterm ps httptunnel",
}
NAME2CLASS = {name: CLASSES.index(c) for c, names in FAMILY.items() for name in names.split()}

SYM = ["protocol_type", "service", "flag"]
NUM = [c for c in COLS if c not in SYM]
LOG_COLS = ["duration", "src_bytes", "dst_bytes"]

def numeric_inputs(df):
    num = df[NUM].astype("float64").copy()
    for c in LOG_COLS:
        num[c] = np.log10(num[c] + 1)
    return num.to_numpy()


# Where original details were absent, these choices are explicit NEW assumptions.
FOLD_SEED = 41
FOLDS = 4
THRESHOLDS = [0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
BINARY = dict(classes=2, hidden=80, lr=0.5, epochs=100, opt="sgd", wd=0.0, sched="const", wpow=0.0, streams=16, bptt=8)
FIVE = BINARY | dict(classes=5, epochs=80)
ADAM = FIVE | dict(opt="adam", lr=0.003, epochs=40, sched="cosine")
CANDIDATES = {
    2: {
        "base": BINARY,
        "cosine": BINARY | dict(sched="cosine"),
        "wd1e-4": BINARY | dict(wd=1e-4),
        "h120": BINARY | dict(hidden=120),
        "e50": BINARY | dict(epochs=50),
        "w0.5": BINARY | dict(wpow=0.5),
    },
    5: {
        "paper_sgd": FIVE,
        "sgd_w0.5": FIVE | dict(wpow=0.5),
        "sgd_w1.0": FIVE | dict(wpow=1.0),
        "adam": ADAM,
        "adam_e10_w0.5": ADAM | dict(epochs=10, wpow=0.5),
        "adam_wd_w0.5": ADAM | dict(wd=1e-4, wpow=0.5),
        "adam_h20_w0.5": ADAM | dict(hidden=20, wpow=0.5),
    },
}

def split_plan(frame, y):
    """Hold each attack subtype out in exactly one fold; balance per-family counts greedily.
    Normal traffic is shuffled then partitioned disjointly; original row order is retained.
    """
    rng = np.random.default_rng(FOLD_SEED)
    assigned = np.full(len(frame), -1, dtype=np.int64)
    normal = rng.permutation(np.flatnonzero(y == 0))
    for f, idx in enumerate(np.array_split(normal, FOLDS)):
        assigned[idx] = f
    attacks = frame["attack"].to_numpy()
    for family in range(1, 5):
        counts = frame.loc[y == family, "attack"].value_counts().to_dict()
        ordered = sorted(counts, key=lambda k: (-counts[k], k))
        totals = np.zeros(FOLDS, dtype=int)
        for subtype in ordered:
            f = int(np.argmin(totals))
            assigned[(y == family) & (attacks == subtype)] = f
            totals[f] += counts[subtype]
    assert (assigned >= 0).all()
    plan = []
    for f in range(FOLDS):
        fit, val = np.flatnonzero(assigned != f), np.flatnonzero(assigned == f)
        held = sorted(set(attacks[val]) - {"normal"})
        assert not set(held) & set(attacks[fit]), f"subtype leakage in fold {f}"
        assert set(y[fit]) == set(y[val]) == set(range(5)), f"missing class in fold {f}"
        plan.append({"fold": f, "held_subtypes": held,
                     "train_counts": np.bincount(y[fit], minlength=5).tolist(),
                     "validation_counts": np.bincount(y[val], minlength=5).tolist()})
    return assigned, plan

def preprocess(fit, val):
    """Fit min-max and vocabulary on the fit subset only; unseen categories are zero."""
    x_fit = numeric_inputs(fit)
    lo, span = x_fit.min(0), np.ptp(x_fit, axis=0)
    span[span == 0] = 1
    vocab = {c: sorted(fit[c].unique()) for c in SYM}
    def transform(frame):
        num = np.clip((numeric_inputs(frame) - lo) / span, 0, 1)
        cat = [frame[c].to_numpy()[:, None] == np.asarray(vocab[c]) for c in SYM]
        return np.concatenate([num, *cat], axis=1).astype("float32")
    return transform(fit), transform(val), vocab

def metrics(y, pred, n):
    cm = np.bincount(n*y + pred, minlength=n*n).reshape(n,n)
    tn, fp, fn, tp = cm[0,0], cm[0,1:].sum(), cm[1:,0].sum(), cm[1:,1:].sum()
    support = cm.sum(0)+cm.sum(1)
    f1 = np.divide(2*np.diag(cm), support, out=np.zeros(n), where=support>0)
    dr, fpr = 100*tp/(tp+fn), 100*fp/(fp+tn)
    return dict(acc=100*np.trace(cm)/cm.sum(), DR=dr, FPR=fpr, gain=dr-fpr, macro_F1=100*f1.mean())

def train_predict(x_fit, y_fit, x_val, cfg, seed, device, smoke):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.manual_seed(seed); np.random.seed(seed)
    n, h, s = cfg["classes"], cfg["hidden"], cfg["streams"]
    epochs = 2 if smoke else cfg["epochs"]

    class RNNIDS(nn.Module):
        def __init__(self):
            super().__init__()
            self.xh, self.hh, self.hy = nn.Linear(x_fit.shape[1],h), nn.Linear(h,h,bias=False), nn.Linear(h,n)
        def forward(self,x,state):
            points = self.xh(x); history = []
            for point in points:
                state = torch.sigmoid(point + F.linear(state,self.hh.weight))
                history.append(state)
            return self.hy(torch.stack(history)), state

    model = RNNIDS().to(device)
    optimizer = (torch.optim.Adam if cfg["opt"]=="adam" else torch.optim.SGD)(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs) if cfg["sched"]=="cosine" else None
    weight = None
    if cfg["wpow"] > 0:
        w = (len(y_fit)/(n*np.bincount(y_fit,minlength=n)))**cfg["wpow"]
        weight = torch.as_tensor(w/w[y_fit].mean(), dtype=torch.float32, device=device)
    length = -(-len(y_fit)//s); pad=s*length-len(y_fit)
    x = F.pad(torch.as_tensor(x_fit,device=device),(0,0,0,pad)).reshape(s,length,x_fit.shape[1]).transpose(0,1).contiguous()
    y = F.pad(torch.as_tensor(y_fit,device=device),(0,pad),value=-1).reshape(s,length).T.contiguous()
    chunks = []
    for xc,yc in zip(x.split(cfg["bptt"]),y.split(cfg["bptt"])):
        yc=yc.reshape(-1); valid=yc>=0
        chunks.append((xc,yc[valid],None if valid.all() else valid))
    for _ in range(epochs):
        model.train(); state=torch.zeros(s,h,device=device)
        for xc,yc,valid in chunks:
            if not len(yc): continue
            optimizer.zero_grad(set_to_none=True)
            logits,state=model(xc,state)
            logits=logits.reshape(-1,n)
            if valid is not None: logits=logits[valid]
            loss=F.binary_cross_entropy(logits.softmax(-1),F.one_hot(yc,n).float(),reduction="none").sum(-1)
            if weight is not None: loss=loss*weight[yc]
            loss=loss.mean()
            if not torch.isfinite(loss): raise RuntimeError("Non-finite training loss")
            loss.backward(); optimizer.step(); state=state.detach()
        if scheduler: scheduler.step()
    model.eval()
    with torch.inference_mode():
        state=torch.zeros(1,h,device=device); out=[]
        for chunk in torch.as_tensor(x_val,device=device).unsqueeze(1).split(512):
            logits,state=model(chunk,state)
            out.append(logits[:,0].softmax(-1).cpu().numpy())
    return np.concatenate(out)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path(__file__).resolve().parents[1]/"data"/"KDDTrain+.txt")
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parents[1]/"results"/"selection_reconstruction")
    parser.add_argument("--plan-only",action="store_true",help="Verify split/preprocessing and save fold plan without training")
    parser.add_argument("--smoke",action="store_true",help="Two epochs only; not reportable. Use a separate output directory.")
    parser.add_argument("--seeds",type=int,nargs="+",default=[0],help="Seeds trained per candidate and fold; probabilities averaged")
    args=parser.parse_args()
    if args.data.name != "KDDTrain+.txt": parser.error("Only the official training file may be used")
    if len(set(args.seeds)) != len(args.seeds): parser.error("Seeds must be unique")
    if args.smoke and args.out.name == "selection_reconstruction": args.out=args.out.with_name("selection_reconstruction_smoke")
    if (args.out/"selected.json").exists() or (args.out/"metrics_by_fold.csv").exists():
        parser.error("Output already contains training results. Use a new --out directory.")
    args.out.mkdir(parents=True,exist_ok=True)
    frame=pd.read_csv(args.data,header=None,names=COLS+["attack","difficulty"])
    raw_y=frame["attack"].map(NAME2CLASS)
    assert raw_y.notna().all(), "Unknown training label"
    y=raw_y.to_numpy(dtype=np.int64)
    assert np.bincount(y,minlength=5).tolist()==[67343,45927,995,52,11656], "Unexpected training file"
    assigned, folds=split_plan(frame,y)
    for item in folds:
        f=item["fold"]; fit=assigned!=f; val=~fit
        x_fit,x_val,vocab=preprocess(frame.loc[fit],frame.loc[val])
        assert np.isfinite(x_fit).all() and np.isfinite(x_val).all()
        assert x_fit.shape[1] == x_val.shape[1]
        item["features"]=x_fit.shape[1]; item["fit_vocabulary_sizes"]={k:len(v) for k,v in vocab.items()}
    manifest=dict(status="plan-only" if args.plan_only else "training_pending", historical_reproduction=False,
                  dataset_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(), fold_seed=FOLD_SEED,
                  classes=CLASSES, folds=folds, candidates=CANDIDATES, threshold_grid=THRESHOLDS,
                  criterion_binary="mean DR-FPR", criterion_five="mean macro-F1",
                  aggregation="equal fold mean; probability ensemble across specified seeds", seeds=args.seeds,
                  smoke=args.smoke, notes="New assumptions; prior historical fold memberships, grid and candidate details unavailable; lr=0.5 is historically test-informed.")
    (args.out/"protocol.json").write_text(json.dumps(manifest,indent=2))
    pd.DataFrame({"row_index":np.arange(len(frame)), "subtype":frame.attack, "validation_fold":assigned}).to_csv(args.out/"fold_assignments.csv",index=False)
    print(json.dumps(folds,indent=2))
    if args.plan_only:
        print("Plan/preprocessing verified; NO training run, NO candidate selected.")
        return
    try:
        import torch
    except ImportError as e:
        raise SystemExit("PyTorch required; install repository dependencies before training") from e
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows=[]
    for f in range(FOLDS):
        fit=assigned!=f; val=~fit
        x_fit,x_val,_=preprocess(frame.loc[fit],frame.loc[val])
        for n, candidates in CANDIDATES.items():
            fold_y=(y>0).astype(np.int64) if n==2 else y
            for name,cfg in candidates.items():
                t0=time.perf_counter()
                prob=np.mean([train_predict(x_fit,fold_y[fit],x_val,cfg,seed,device,args.smoke) for seed in args.seeds],axis=0)
                for threshold in THRESHOLDS if n==2 else [None]:
                    pred=(prob[:,1]>=threshold).astype(np.int64) if n==2 else prob.argmax(1)
                    rows.append(dict(fold=f,classes=n,candidate=name,threshold=threshold if n==2 else -1,
                                     **metrics(fold_y[val],pred,n)))
                pd.DataFrame(rows).to_csv(args.out/"metrics_by_fold.csv",index=False)
                print(f"fold {f} {n} classes {name}: {time.perf_counter()-t0:.1f}s",flush=True)
    summary=pd.DataFrame(rows).groupby(["classes","candidate","threshold"],as_index=False)[["acc","DR","FPR","gain","macro_F1"]].mean()
    summary.to_csv(args.out/"mean_metrics.csv",index=False)
    selected={}
    for n, criterion in [(2,"gain"),(5,"macro_F1")]:
        best=summary[summary.classes==n].sort_values([criterion,"FPR","candidate","threshold"],ascending=[False,True,True,True]).iloc[0].to_dict()
        if n==5: best["threshold"]=None
        best["config"]=CANDIDATES[n][best["candidate"]]
        selected[str(n)]=best
    (args.out/"selected.json").write_text(json.dumps({"status":"smoke_not_reportable" if args.smoke else "new_validation_completed","historical_reproduction":False,"selected":selected},indent=2))
    manifest.update(status="smoke_not_reportable" if args.smoke else "completed", torch_version=torch.__version__,device=str(device))
    (args.out/"protocol.json").write_text(json.dumps(manifest,indent=2))
    print(json.dumps(selected,indent=2))

if __name__=="__main__":
    main()
