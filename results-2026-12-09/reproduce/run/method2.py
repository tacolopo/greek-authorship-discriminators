"""Score the cached text measurements separately in each predeclared reference roster."""

import sys, os, json, statistics, itertools
from collections import Counter, defaultdict
import numpy as np
from features import out, target, read, root
from method1 import rosters


def scores(dist, truth):
    # A tie gives no attribution, as in the original classifier.
    idx = dist.argmin(axis=1)
    mins = dist.min(axis=1)
    tied = (np.abs(dist - mins[:, None]) <= 1e-9).sum(axis=1) > 1
    return (~tied) & (idx == truth)


def prepare(vectors, counts):
    # Distinct author averages require presence in all but at most one author's texts.
    names = sorted(k for k, v in counts.items() if v >= len(vectors) - 1)
    authors = list(vectors)
    truth = np.repeat(np.arange(len(authors)), [len(vectors[a]) for a in authors])
    data = np.array(
        [[float(m.get(k, 0.0)) for k in names] for a in authors for m in vectors[a]]
    )
    means = np.array([data[truth == i].mean(axis=0) for i in range(len(authors))])
    keep = (np.diff(np.sort(means, axis=0), axis=0) > 0).all(axis=0)
    return [k for k, i in zip(names, keep) if i], data[:, keep], truth


def build(roster, model):
    vv = {a: [] for a in roster}
    counts = Counter()
    for a, fs in roster.items():
        present = set()
        for n in fs:
            m = read(target(model, a, n))
            present.update(m)
            vv[a].append(m)
        counts.update(present)
    return prepare(vv, counts)


def run(model):
    for label, roster in rosters().items():
        names, x, truth = build(roster, model)
        cdir = out / f"classical-{label}.npz"
        if model == "classical":
            np.savez_compressed(cdir, names=np.array(names), x=x, truth=truth)
            continue
        with np.load(cdir) as c:
            assert np.array_equal(truth, c["truth"])
            x = np.concatenate((c["x"], x), axis=1)
            names = c["names"].tolist() + names
        assert len(names) == len(set(names))
        authors = list(roster)
        ns = np.bincount(truth)
        means = np.array([x[truth == i].mean(axis=0) for i in range(len(authors))])
        sd = np.array(
            [
                x[truth == i].std(axis=0, ddof=1) if n > 1 else np.zeros(x.shape[1])
                for i, n in enumerate(ns)
            ]
        )
        # Eliminate roundoff artefacts for columns that are constant for an author.
        for i in range(len(authors)):
            sd[i, np.ptp(x[truth == i], axis=0) == 0] = 0.0
        valid = (sd > 0) & (np.abs(means) > 1e-6)
        cvs = np.sort(sd[valid] / np.abs(means[valid]))
        floor = float(cvs[len(cvs) // 2])
        scale = np.maximum(
            np.maximum(sd, floor * np.maximum(np.abs(means), 1e-3)), 1e-4
        )

        def dist(i):
            return (
                (x[:, i, None] - means[None, :, i]) / (scale[None, :, i] + 1e-9)
            ) ** 2

        correct = [int(scores(dist(i), truth).sum()) for i in range(len(names))]
        order = sorted(range(len(names)), key=lambda i: (-correct[i], names[i]))
        passing = [i for i in order if correct[i] * 2 >= len(x)]
        pool = (passing or order)[:25]
        matrix = [dist(i) for i in pool]
        perfect = []
        frontier = [((), np.zeros((len(x), len(authors))))]
        for size in range(1, len(pool) + 1):
            choices = []
            for indices, m in frontier:
                for j in range(indices[-1] + 1 if indices else 0, len(pool)):
                    ids = indices + (j,)
                    d = m + matrix[j]
                    hits = int(scores(d, truth).sum())
                    if hits == len(x) and size >= 2:
                        perfect.append([names[pool[k]] for k in ids])
                        if len(perfect) >= 10:
                            break
                    choices.append((hits, ids, d))
                if len(perfect) >= 10:
                    break
            if len(perfect) >= 10:
                break
            choices.sort(key=lambda y: (-y[0], y[1]))
            frontier = [(ids, d) for _, ids, d in choices[:50]]
            if not frontier:
                break
        target_files = sorted(
            (root / "Paul versus all authors/pauline_letters").glob("*.txt")
        )
        detail = []
        classical_keys = set_classical(cdir)
        paul_maps = {
            family: [read(target(family, "Paul", p.name)) for p in target_files]
            for family in ("classical", model)
        }
        for i in passing:
            fam = model if names[i] not in classical_keys else "classical"
            pv = [m.get(names[i], 0.0) for m in paul_maps[fam]]
            flags = scores(dist(i), truth)
            pvar = float(np.var(pv, ddof=1))
            comparisons = {
                a: float(sd[j, i] ** 2) for j, a in enumerate(authors) if ns[j] > 1
            }
            detail.append(
                dict(
                    feature=names[i],
                    hits=correct[i],
                    per_author={
                        a: int(flags[truth == j].sum()) for j, a in enumerate(authors)
                    },
                    paul_variance=pvar,
                    reference_variances=comparisons,
                )
            )
        results = dict(
            model=model,
            floor=floor,
            labels=len(authors),
            texts=len(truth),
            candidates=len(names),
            best=max(correct),
            features=detail,
            perfect_combinations=perfect,
            top=[dict(feature=names[i], correct=correct[i]) for i in order[:10]],
        )
        p = out / f"m2-{label}-{model.replace('/', '_')}.json"
        p.write_text(json.dumps(results, ensure_ascii=False))
        print(label, model, len(passing), max(correct), flush=True)


def set_classical(path):
    with np.load(path) as f:
        return set(f["names"].tolist())


if __name__ == "__main__":
    run(sys.argv[1])
