"""Run the pooled-feature and within-collection analyses on Google Compute Engine."""

import json, re, statistics as st, sys, hashlib
from collections import Counter, defaultdict
from features import out, root, texts, clean, save, read, target
from pathlib import Path
import numpy as np
import feature_utils as fu


def rosters():
    rows = json.loads((out / "roster.json").read_text())
    result = {}
    for name, states in [("core", {"core"}), ("expanded", {"core", "expanded"})]:
        files = defaultdict(list)
        for r in rows:
            if r["status"] in states:
                files[r["author"]].append(r["file"])
        kept = {}
        for a, names in files.items():
            if (
                sum(len(clean((root / a / n).read_text()).split()) for n in names)
                >= 1000
            ):
                kept[a] = names
        hashes = [
            hashlib.sha256((root / a / n).read_bytes()).hexdigest()
            for a, names in kept.items()
            for n in names
        ]
        assert len(set(hashes)) == len(hashes), name
        result[name] = kept
    return result


def prepare():
    import spacy
    from cltk.alphabet.grc.grc import normalize_grc

    nlp = spacy.load("grc_odycy_joint_sm")
    plato = [
        "Apology",
        "Charmides",
        "Cratylus",
        "Crito",
        "Euthydemus",
        "Euthyphro",
        "Gorgias",
        "Ion",
        "Laches",
        "Lysis",
        "Meno",
        "Parmenides",
        "Phaedo",
        "Phaedrus",
        "Philebus",
        "Protagoras",
        "Republic",
        "Sophist",
        "Statesman",
        "Symposium",
        "Theaetetus",
        "Timaeus",
    ]
    for a, n, f in list(texts()) + [
        ("Plato", s + ".txt", root / "Plato" / (s + ".txt")) for s in plato
    ]:
        if target("lemma", a, n).exists():
            continue
        w = normalize_grc(clean(f.read_text())).split()
        chunks = (" ".join(w[i : i + 400]) for i in range(0, len(w), 400))
        val = " ".join(
            t.lemma_ or t.text
            for doc in nlp.pipe(chunks, batch_size=8)
            for t in doc
            if not t.is_space
        )
        assert val
        save(target("lemma", a, n), val)
        print("lemma", a, n, flush=True)


def measurements(s, restricted=None):
    words = s.split()
    wc = Counter(words)
    raw = "".join(words)

    def subset(group, x):
        if restricted is None:
            return x
        return {k: v for k, v in x.items() if (group, k) in restricted}

    result = {}
    for k, fun, args in [
        ("morphological", fu._compute_morphological_features, (words, len(words))),
        ("phonetic", fu._compute_phonetic_features, (s, len(raw))),
        ("word_lengths", fu._compute_word_length_features, (words, len(words))),
        ("vocabulary", fu._compute_vocabulary_features, (words, len(words), wc)),
    ]:
        result[k] = subset(k, fun(*args))
    result["word_frequencies"] = subset(
        "word_frequencies", {k: v / len(words) for k, v in wc.items()}
    )
    for size in (2, 3, 4):
        k = f"char_{size}grams"
        den = len(raw) - size + 1
        c = Counter(raw[i : i + size] for i in range(den))
        result[k] = {
            n: v / den
            for n, v in c.items()
            if restricted is None or (k, n) in restricted
        }
    for size in (2, 3):
        k = f"word_{size}grams"
        den = len(words) - size + 1
        c = Counter(" ".join(words[i : i + size]) for i in range(den))
        result[k] = {
            n: v / den
            for n, v in c.items()
            if (v >= 3 if restricted is None else (k, n) in restricted)
        }
    return result


def lookup(d, k, n):
    return d[k].get(n, 0.0)


def m1(name, roster):
    reference = {}
    for a, files in roster.items():
        combined = " ".join(read(target("lemma", a, f)) for f in files)
        reference[a] = measurements(combined)
    features = []
    for k in next(iter(reference.values())):
        counts = Counter()
        for d in reference.values():
            counts.update(d[k].keys())
        for n, num in counts.items():
            if num < len(roster) - 1:
                continue
            values = np.sort([lookup(d, k, n) for d in reference.values()])
            gaps = np.diff(values)
            if values[-1] <= values[0] or min(gaps) <= 0.001 * (values[-1] - values[0]):
                continue
            m = len(gaps)
            g = np.sort(gaps)
            gini = float(np.sum((2 * np.arange(1, m + 1) - m - 1) * g) / (m * sum(g)))
            score = np.std(values, ddof=1) / abs(np.mean(values)) + 1 - gini
            features.append(
                dict(group=k, feature=n, score=float(score), values=values.tolist())
            )
    features.sort(key=lambda x: (-x["score"], x["group"], x["feature"]))
    keys = {(x["group"], x["feature"]) for x in features}
    # Always apply the same minimum-count rule for word n-grams in the pooled Plato check.
    plato = measurements(
        " ".join(read(p) for p in sorted((out / "cache/lemma/Plato").glob("*.gz")))
    )
    for f in features:
        v = lookup(plato, f["group"], f["feature"])
        f["plato"] = v
        f["distinct_with_plato"] = v not in f["values"]
    del reference, plato
    pdfiles = sorted(
        p.name for p in (root / "Paul versus all authors/pauline_letters").glob("*.txt")
    )
    measurements_by_run = {}
    for mode in ("surface", "lemma"):
        arrays = {}
        for a, files in {
            **{a: v for a, v in roster.items() if len(v) > 1},
            "Paul": pdfiles,
        }.items():
            rows = []
            for n in files:
                raw = (
                    root
                    / (a if a != "Paul" else "Paul versus all authors/pauline_letters")
                    / n
                )
                d = measurements(
                    read(target("lemma", a, n))
                    if mode == "lemma"
                    else clean(raw.read_text()),
                    keys,
                )
                rows.append([lookup(d, f["group"], f["feature"]) for f in features])
            arrays[a] = np.array(rows)
        np.savez_compressed(out / f"m1-measurements-{name}-{mode}.npz", **arrays)
        results = {}
        for sample, omit in [("with", set()), ("without", {"Hebrews.txt"})]:
            target_array = arrays["Paul"][[n not in omit for n in pdfiles], :]
            vp = target_array.var(axis=0, ddof=1)
            vp[np.ptp(target_array, axis=0) == 0] = 0.0
            reference_vars = []
            comp = {}
            for a, mat in arrays.items():
                if a == "Paul":
                    continue
                vs = mat.var(axis=0, ddof=1)
                vs[np.ptp(mat, axis=0) == 0] = 0.0
                valid = np.isfinite(vs)
                reference_vars.append(vs)
                n = int(valid.sum())
                higher = int((vp[valid] > vs[valid]).sum())
                comp[a] = dict(
                    n=n,
                    higher=higher,
                    consistency=(n - higher) / n,
                    positive_reference=int((vs > 0).sum()),
                    positive_higher=int(((vs > 0) & (vp > vs)).sum()),
                )
            cmp = np.array(reference_vars)
            eligible = np.isfinite(cmp).any(axis=0)
            cmp = cmp[:, eligible]
            high = vp[eligible] > np.nanmax(cmp, axis=0)
            low = vp[eligible] < np.nanmin(cmp, axis=0)
            results[sample] = dict(
                authors=comp,
                consistency=st.mean(x["consistency"] for x in comp.values()),
                eligible=int(eligible.sum()),
                above=int(high.sum()),
                below=int(low.sum()),
                inside=int((~(high | low)).sum()),
            )
        measurements_by_run[mode] = results
    res = dict(
        roster=roster,
        features=features,
        results=measurements_by_run,
        raw_words=sum(
            len(clean((root / a / f).read_text()).split())
            for a, fs in roster.items()
            for f in fs
        ),
        lemmas=sum(
            len(read(target("lemma", a, f)).split())
            for a, fs in roster.items()
            for f in fs
        ),
    )
    (out / f"m1-{name}.json").write_text(json.dumps(res, ensure_ascii=False))
    print(name, len(features), flush=True)


if __name__ == "__main__":
    prepare()
    for name, r in rosters().items():
        m1(name, r)
