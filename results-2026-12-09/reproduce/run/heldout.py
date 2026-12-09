"""Nested leave-one-text-out evaluation. Only authors with another work can supply a test case."""

import json, itertools, sys
from collections import Counter, defaultdict
import numpy as np
from features import out, target, read
from method1 import rosters


def raw_matrix(family, roster):
    labels = []
    files = []
    maps = []
    presence = Counter()
    for a, fs in roster.items():
        present = set()
        for n in fs:
            m = read(target(family, a, n))
            maps.append(m)
            present.update(m)
            labels.append(a)
            files.append(n)
        presence.update(present)
    names = sorted(k for k, v in presence.items() if v >= len(roster) - 1)
    return (
        names,
        np.array([[m.get(k, 0.0) for k in names] for m in maps]),
        labels,
        files,
    )


def run(model):
    for label, roster in rosters().items():
        cp = out / ("unscreened-" + label + ".npz")
        if model == "classical":
            ns, x, l, fs = raw_matrix(model, roster)
            np.savez_compressed(cp, names=ns, x=x, labels=l, files=fs)
            continue
        ms, mx, labels, fs = raw_matrix(model, roster)
        with np.load(cp) as c:
            assert c["labels"].tolist() == labels and c["files"].tolist() == fs
            names = np.array(c["names"].tolist() + ms)
            x = np.concatenate((c["x"], mx), axis=1)
        inds = np.argsort(names)
        names = names[inds]
        x = x[:, inds]
        authors = list(roster)
        idx = np.array([authors.index(a) for a in labels])
        n = len(x)
        folds = []
        for t in range(n):
            if len(roster[labels[t]]) == 1:
                continue
            train = np.arange(n) != t
            groups = [x[train & (idx == i)] for i in range(len(authors))]
            means = np.stack([g.mean(axis=0) for g in groups])
            ok = (np.diff(np.sort(means, axis=0), axis=0) > 0).all(axis=0)
            mean = means[:, ok]
            std = []
            for g in groups:
                v = g[:, ok]
                s = v.std(axis=0, ddof=1) if len(v) > 1 else np.zeros(v.shape[1])
                s[np.ptp(v, axis=0) == 0] = 0
                std.append(s)
            sd = np.array(std)
            nz = (sd > 0) & (np.abs(mean) > 1e-6)
            cvs = np.sort(sd[nz] / abs(mean[nz]))
            floor = cvs[len(cvs) // 2]
            scale = np.maximum(
                np.maximum(sd, floor * np.maximum(abs(mean), 1e-3)), 1e-4
            )
            tx = x[:, ok]
            fn = names[ok]
            best = -1
            selected = None
            predicted = None
            for j in range(0, len(fn), 128):
                cols = slice(j, j + 128)
                d = (
                    (tx[:, None, cols] - mean[None, :, cols])
                    / (scale[None, :, cols] + 1e-9)
                ) ** 2
                pred = d.argmin(axis=1)
                amb = (abs(d - d.min(axis=1)[:, None, :]) <= 1e-9).sum(axis=1) > 1
                pred[amb] = -1
                hits = (pred[train] == idx[train, None]).sum(axis=0)
                k = int(hits.argmax())
                if int(hits[k]) > best:
                    best = int(hits[k])
                    selected = str(fn[j + k])
                    predicted = int(pred[t, k])
            majority = int(np.bincount(idx[train]).argmax())
            folds.append(
                dict(
                    author=labels[t],
                    text=fs[t],
                    selected=selected,
                    train_correct=best,
                    prediction=authors[predicted]
                    if predicted is not None and predicted >= 0
                    else None,
                    correct=predicted == idx[t],
                    majority_correct=majority == idx[t],
                )
            )
        for f in folds:
            f["correct"] = bool(f["correct"])
            f["majority_correct"] = bool(f["majority_correct"])
        (out / f"heldout-{label}-{model.replace('/', '_')}.json").write_text(
            json.dumps(folds, ensure_ascii=False)
        )
        print(model, label, sum(f["correct"] for f in folds), len(folds), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
