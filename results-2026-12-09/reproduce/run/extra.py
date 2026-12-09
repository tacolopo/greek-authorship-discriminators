"""Apply the selected Method 2 measurements to Plato and the lemmatised variance check."""

import json, sys
from pathlib import Path
import features
from features import out, root, read, target
from method1 import rosters
import numpy as np


def compute(model):
    cohorts = rosters()

    def load(label):
        path = out / f"m2-{label}-{model.replace('/', '_')}.json"
        return json.loads(path.read_text()) if model != "classical" else None

    lemma_files = sorted((out / "cache/lemma/Plato").glob("*.json.gz"))
    plato = [
        (
            p.name.removesuffix(".json.gz"),
            root / "Plato" / p.name.removesuffix(".json.gz"),
        )
        for p in lemma_files
    ]
    assert len(plato) == 22
    authors = {}
    for roster in cohorts.values():
        for author, files in roster.items():
            if len(files) > 1:
                authors.setdefault(author, set()).update(files)
    authors["Paul"] = {
        p.name for p in (root / "Paul versus all authors/pauline_letters").glob("*.txt")
    }
    assert len(authors["Paul"]) == 14
    if model != "classical":
        all_selected = {
            e["feature"] for label in cohorts for e in load(label)["features"]
        }
        n = next(iter(authors["Paul"]))
        extra_keys = set(read(target(model, "Paul", n)))
        # Tagger keys are sparse. Identify conventional keys from the complete classical candidate matrix.
        with (
            np.load(out / "classical-core.npz") as c1,
            np.load(out / "classical-expanded.npz") as c2,
        ):
            classical = set(c1["names"].tolist()) | set(c2["names"].tolist())
        need = bool(all_selected - classical)
    else:
        need = True
    if need:

        def samples():
            for n, p in plato:
                yield "Plato", n, p
            for a, files in authors.items():
                for n in sorted(files):
                    yield "Lemma__" + a, n, target("lemma", a, n)

        features.texts = samples
        features.run(model)
    if model == "classical":
        return
    for label, r in cohorts.items():
        m = load(label)
        with np.load(out / f"classical-{label}.npz") as c:
            classical = set(c["names"].tolist())
        detail = []
        relevant = {f["feature"] for f in m["features"]}
        measured = {}

        def val(family, a, n, feat):
            key = (family, a, n)
            if key not in measured:
                record = read(target(family, a, n))
                measured[key] = {k: record.get(k, 0.0) for k in relevant}
            return measured[key][feat]

        for entry in m["features"]:
            feat = entry["feature"]
            family = "classical" if feat in classical else model
            means = [
                np.mean([val(family, a, n, feat) for n in fs]) for a, fs in r.items()
            ]
            plato_mean = float(
                np.mean([val(family, "Plato", n, feat) for n, _ in plato])
            )

            def variance(a, fs):
                v = [val(family, "Lemma__" + a, n, feat) for n in sorted(fs)]
                return float(np.var(v, ddof=1)) if len(set(v)) > 1 else 0.0

            pv = variance("Paul", authors["Paul"])
            rv = {a: variance(a, fs) for a, fs in r.items() if len(fs) > 1}
            detail.append(
                dict(
                    feature=feat,
                    distinct_plato=plato_mean not in means,
                    plato_mean=plato_mean,
                    reference_means=[float(v) for v in means],
                    paul_lemma_variance=pv,
                    reference_lemma_variances=rv,
                )
            )
        dest = out / f"extra-{label}-{model.replace('/', '_')}.json"
        tmp = dest.with_suffix(".part")
        tmp.write_text(json.dumps(detail, ensure_ascii=False))
        tmp.replace(dest)


if __name__ == "__main__":
    compute(sys.argv[1])
