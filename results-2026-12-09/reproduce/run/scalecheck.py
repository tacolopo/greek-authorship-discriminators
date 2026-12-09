"""Repeat the manuscript's fixed-floor comparison on the same reference texts and models."""

import sys, json
import numpy as np
from features import out, read, target
from method1 import rosters
from method2 import build, scores


def run(model):
    for label, roster in rosters().items():
        names, x, truth = build(roster, model)
        with np.load(out / f"classical-{label}.npz") as c:
            names = c["names"].tolist() + names
            x = np.concatenate((c["x"], x), axis=1)
        counts = np.bincount(truth)
        means = np.array([x[truth == i].mean(axis=0) for i in range(len(counts))])
        sd = np.array(
            [
                x[truth == i].std(axis=0, ddof=1) if n > 1 else np.zeros(x.shape[1])
                for i, n in enumerate(counts)
            ]
        )
        for i in range(len(counts)):
            sd[i, np.ptp(x[truth == i], axis=0) == 0] = 0.0

        def score(floor):
            scale = np.maximum(
                np.maximum(sd, floor * np.maximum(abs(means), 0.001)), 0.0001
            )
            return [
                int(
                    scores(
                        (
                            (x[:, j, None] - means[None, :, j])
                            / (scale[None, :, j] + 1e-9)
                        )
                        ** 2,
                        truth,
                    ).sum()
                )
                for j in range(len(names))
            ]

        key = model.replace("/", "_")
        m = json.loads((out / f"m2-{label}-{key}.json").read_text())
        fixed = score(0.05)
        emp = score(m["floor"])
        assert {n: s for n, s in zip(names, emp) if s * 2 >= len(x)} == {
            e["feature"]: e["hits"] for e in m["features"]
        }
        bigram = names.index("char_2gram::ςἀ")
        result = {
            "fixed_bigram": fixed[bigram],
            "empirical_bigram": emp[bigram],
            "fixed_floor": 0.05,
            "empirical_floor": m["floor"],
            "fixed_best": max(fixed),
            "fixed_passing": {n: s for n, s in zip(names, fixed) if s * 2 >= len(x)},
            "empirical_best": max(emp),
            "empirical_passing": {n: s for n, s in zip(names, emp) if s * 2 >= len(x)},
        }
        (out / f"scales-{label}-{key}.json").write_text(
            json.dumps(result, ensure_ascii=False)
        )


if __name__ == "__main__":
    run(sys.argv[1])
