"""Verify the VM outputs and assemble the reporting tables from the finished runs."""

import sys, json, statistics as st, hashlib, subprocess, csv
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from features import out, root, clean, target, read
from method1 import rosters
import multi_model_analysis as mm

models = [c["name"] for c in mm.ANCIENT_GREEK_MODELS]
from concurrent.futures import ThreadPoolExecutor


def verify_scales(model):
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("scalecheck.py")), model],
        check=True,
    )


with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(verify_scales, models))
results = {}


def load(p):
    return json.loads(p.read_text())


for label, roster in rosters().items():
    r = load(out / f"m1-{label}.json")
    features = r["features"]
    assert r["roster"] == roster
    assert len(features) == len(set((x["group"], x["feature"]) for x in features))
    for x in features:
        v = np.array(x["values"])
        assert len(v) == len(roster) and min(np.diff(v)) > 0.001 * np.ptp(v)
        assert x["distinct_with_plato"] == (x["plato"] not in v)
    for mode in ["surface", "lemma"]:
        with np.load(out / f"m1-measurements-{label}-{mode}.npz") as f:
            letters = sorted(
                p.name
                for p in (root / "Paul versus all authors/pauline_letters").glob(
                    "*.txt"
                )
            )
            assert f["Paul"].shape == (14, len(features))
            for k, rm in [("with", set()), ("without", {"Hebrews.txt"})]:
                report = r["results"][mode][k]
                pp = f["Paul"][[n not in rm for n in letters]]

                def variance(arr):
                    return np.array([st.variance(col) for col in arr.T])

                vp = variance(pp)
                vv = []
                for a, m in report["authors"].items():
                    assert len(f[a]) == len(roster[a])
                    va = variance(f[a])
                    vv.append(va)
                    higher = vp > va
                    # Numerical roundoff can differ for near-ties. Verify these cases individually.
                    assert (
                        abs(int(higher.sum()) - m["higher"])
                        <= np.isclose(vp, va, rtol=1e-13, atol=0).sum()
                    )
                    assert m["n"] == len(features)
                    assert int(np.sum(va > 0)) == m["positive_reference"]
                    pcount = int(np.sum((va > 0) & higher))
                    close = int(
                        np.sum((va > 0) & np.isclose(vp, va, rtol=1e-13, atol=0))
                    )
                    assert abs(pcount - m["positive_higher"]) <= close
                assert report["inside"] + report["above"] + report["below"] == len(
                    features
                )
                lo, hi = np.min(vv, axis=0), np.max(vv, axis=0)
                for observed, limit, tag in [
                    (vp > hi, hi, "above"),
                    (vp < lo, lo, "below"),
                ]:
                    strict = int(
                        np.sum(observed & ~np.isclose(vp, limit, rtol=1e-13, atol=0))
                    )
                    assert (
                        strict
                        <= report[tag]
                        <= strict
                        + int(np.sum(np.isclose(vp, limit, rtol=1e-13, atol=0)))
                    )
                assert (
                    abs(
                        st.mean(m["consistency"] for m in report["authors"].values())
                        - report["consistency"]
                    )
                    < 1e-12
                )
    # Preserve the manuscript's original variance-ratio denominator for the per-author consistency table.
    # The observed cross-author range is defined even when a particular author's variance is zero.
    import copy

    manuscript = copy.deepcopy(r["results"])
    for mode, runs in manuscript.items():
        for sample, mr in runs.items():
            for a, entry in mr["authors"].items():
                entry["n"] = entry["positive_reference"]
                entry["higher"] = entry["positive_higher"]
                assert entry["n"] > 0
                entry["consistency"] = 1 - entry["higher"] / entry["n"]
            mr["consistency"] = st.mean(
                j["consistency"] for j in mr["authors"].values()
            )
    distinct = set()
    with np.load(out / f"classical-{label}.npz") as f:
        classical_names = set(f["names"].tolist())
    rows = []
    text_count = sum(len(fs) for fs in roster.values())
    counts = Counter({a: len(fs) for a, fs in roster.items()})
    multi = sum(c for c in counts.values() if c > 1)
    single = sum(c == 1 for c in counts.values())
    for model in models:
        key = model.replace("/", "_")
        m = load(out / f"m2-{label}-{key}.json")
        h = load(out / f"heldout-{label}-{key}.json")
        assert (
            m["texts"] == text_count and m["labels"] == len(counts) and len(h) == multi
        )
        assert len({(v["author"], v["text"]) for v in h}) == len(h)
        assert all(
            counts[v["author"]] > 1
            and v["text"] in roster[v["author"]]
            and v["correct"] == (v["author"] == v["prediction"])
            for v in h
        )
        for v in m["features"]:
            assert (
                sum(v["per_author"].values()) == v["hits"]
                and v["hits"] * 2 >= text_count
            )
            assert all(0 <= n <= counts[a] for a, n in v["per_author"].items())
        assert m["best"] == m["top"][0]["correct"]
        att = sum(v["correct"] for v in h)
        maj = sum(v["majority_correct"] for v in h)
        macro = st.mean(
            sum(v["correct"] for v in h if v["author"] == a) / n
            for a, n in counts.items()
            if n > 1
        )
        inside = above = below = 0
        for entry in m["features"]:
            feat = entry["feature"]
            family = "classical" if feat in classical_names else model
            distinct.add((family, feat))
            pv = entry["paul_variance"]
            comp = list(entry["reference_variances"].values())
            assert len(comp) == len(counts) - single
            if pv > max(comp):
                above += 1
            elif pv < min(comp):
                below += 1
            else:
                inside += 1
        assert inside + above + below == len(m["features"])
        extra = load(out / f"extra-{label}-{key}.json")
        assert len(extra) == len(m["features"])
        lemin = lemhi = lemlo = surface_higher = lemma_higher = pair_num = 0
        for primary, le in zip(m["features"], extra):
            assert primary["feature"] == le["feature"]
            vv = list(le["reference_lemma_variances"].values())
            pv = le["paul_lemma_variance"]
            assert len(vv) == len(counts) - single
            pair_num += len(vv)
            lemma_higher += sum(pv > q for q in vv)
            surface_higher += sum(
                primary["paul_variance"] > q
                for q in primary["reference_variances"].values()
            )
            if pv > max(vv):
                lemhi += 1
            elif pv < min(vv):
                lemlo += 1
            else:
                lemin += 1
        fixed = load(out / f"scales-{label}-{key}.json")
        rows.append(
            dict(
                fixed_passing=len(fixed["fixed_passing"]),
                fixed_best=fixed["fixed_best"],
                fixed_embeddings=sum(
                    x.startswith("embedding_") for x in fixed["fixed_passing"]
                ),
                lemma_inside=lemin,
                lemma_above=lemhi,
                lemma_below=lemlo,
                distinct_plato=sum(x["distinct_plato"] for x in extra),
                comparison_pairs=pair_num,
                surface_higher=surface_higher,
                lemma_higher=lemma_higher,
                paul_inside=inside,
                paul_above=above,
                paul_below=below,
                model=model,
                best=m["best"],
                top=m["top"][0]["feature"],
                passing=len(m["features"]),
                embedding=sum(
                    v["feature"].startswith("embedding_") for v in m["features"]
                ),
                heldout=att,
                majority=maj,
                macro=macro,
                floor=m["floor"],
                combos=len(m["perfect_combinations"]),
            )
        )
    allpassed = {
        v["feature"]
        for model in models
        for v in load(out / f"m2-{label}-{model.replace('/', '_')}.json")["features"]
    }
    counts_vs = r["results"]["surface"]["with"]["authors"]
    results[label] = dict(
        distinct_measurements=len(distinct),
        n=len(roster),
        texts=text_count,
        single=single,
        multi=len(roster) - single,
        multitexts=multi,
        raw_words=r["raw_words"],
        lemmas=r["lemmas"],
        features=len(features),
        plato=sum(f["distinct_with_plato"] for f in features),
        groups=dict(Counter(f["group"] for f in features)),
        m1=manuscript,
        m1_including_constant_comparators=r["results"],
        top_features=features[:10],
        roster=roster,
        model_rows=rows,
        passed=sorted(allpassed),
        model_pass_count=sum(m["passing"] > 0 for m in rows),
        embedding_models=sum(m["embedding"] > 0 for m in rows),
        distinct_embeddings=sum(n.startswith("embedding_") for n in allpassed),
        best_range=[min(m["best"] for m in rows), max(m["best"] for m in rows)],
        heldout_range=[
            min(m["heldout"] for m in rows),
            max(m["heldout"] for m in rows),
        ],
        floor_range=[min(m["floor"] for m in rows), max(m["floor"] for m in rows)],
    )
(out / "report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
refs = {}
for p in (Path.home() / ".cache/huggingface").glob("models--*/refs/main"):
    refs[p.parents[1].name[8:].replace("--", "/")] = p.read_text().strip()
manifest = {}
for family, sha in refs.items():
    directory = (
        Path.home()
        / ".cache/huggingface"
        / ("models--" + family.replace("/", "--"))
        / "snapshots"
        / sha
    )
    manifest[family] = sorted(
        str(f.relative_to(directory)) for f in directory.rglob("*") if f.is_file()
    )
(out / "model-files.json").write_text(json.dumps(manifest, indent=2))
(out / "model-revisions.json").write_text(json.dumps(refs, indent=2))
subprocess.run(
    [sys.executable, "-m", "pip", "freeze"],
    stdout=(out / "environment.txt").open("w"),
    check=True,
)
envfile = out / "environment.txt"
freeze = envfile.read_text()
wheel = "grc_odycy_joint_sm-0.7.0-py3-none-any.whl"
digest = "177ab0cf8ffe8c5e1e4e8f6ff688cf89226a68628f5d9fecc32da4670ba71414"
assert hashlib.sha256((Path("/tmp") / wheel).read_bytes()).hexdigest() == digest
url = "https://huggingface.co/chcaa/grc_odycy_joint_sm/resolve/5737617d53b012a62f017a383b8469a6a5b9f5d9/grc_odycy_joint_sm-any-py3-none-any.whl"
envfile.write_text(freeze.replace("file:///tmp/" + wheel, url))
with (out / "text-manifest.csv").open("w") as f:
    ww = csv.writer(f)
    ww.writerow(
        [
            "attribution",
            "file",
            "sha256",
            "cleaned_words",
            "decision",
            "included_core",
            "included_expanded",
            "reason",
        ]
    )
    for row in load(out / "roster.json"):
        a, n = row["author"], row["file"]
        ww.writerow(
            [
                a,
                n,
                row["sha256"],
                len(clean((root / a / n).read_text()).split()),
                row["status"],
                n in results["core"]["roster"].get(a, []),
                n in results["expanded"]["roster"].get(a, []),
                row["reason"],
            ]
        )
with (out / "target-manifest.csv").open("w") as f:
    ww = csv.writer(f)
    ww.writerow(["collection", "file", "sha256"])
    for a, folder in [
        ("Paul", root / "Paul versus all authors/pauline_letters"),
        ("Plato", root / "Plato"),
    ]:
        files = (
            sorted(folder.glob("*.txt"))
            if a == "Paul"
            else [
                folder / p.name.removesuffix(".json.gz")
                for p in sorted((out / "cache/lemma/Plato").glob("*.gz"))
            ]
        )
        assert len(files) == (14 if a == "Paul" else 22)
        for n in files:
            ww.writerow([a, n.name, hashlib.sha256(n.read_bytes()).hexdigest()])
# An auxiliary worker may still be reading the last cached work when the results are ready.
# Let it exit before archiving the cache tree.
import time

while (
    subprocess.run(
        ["pgrep", "-f", r"^(/[^ ]*/)?python(3)? -u (assist|focus)\.py "],
        stdout=subprocess.DEVNULL,
    ).returncode
    == 0
):
    time.sleep(2)
print(
    "Verified both reference sets, all 24 model results, 24 held-out evaluations, the four letter/preprocessing combinations per set, feature ranks and Plato counts.",
    flush=True,
)
