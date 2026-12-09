"""Cache deterministic features once on Compute Engine. Each output is committed atomically."""

import os, sys, json, hashlib, gzip, re, unicodedata, statistics
from collections import Counter
from pathlib import Path
from roster import root, out

sys.path.insert(0, str(root))


def clean(s):
    s = unicodedata.normalize("NFD", s)
    return unicodedata.normalize(
        "NFC",
        " ".join(
            re.sub(r"[^\u0370-\u03ff\u1f00-\u1fff\u0300-\u036f\s]", "", s)
            .lower()
            .split()
        ),
    )


def texts():
    rows = json.loads((out / "roster.json").read_text())
    for row in rows:
        if row["status"] != "excluded":
            yield row["author"], row["file"], root / row["author"] / row["file"]
    for p in sorted(
        (root / "Paul versus all authors" / "pauline_letters").glob("*.txt")
    ):
        yield "Paul", p.name, p


def target(family, a, n):
    return out / "cache" / family.replace("/", "_") / a / (n + ".json.gz")


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".{os.getpid()}.part")
    with gzip.open(tmp, "wt", compresslevel=2) as f:
        json.dump(x, f, ensure_ascii=False, allow_nan=False)
    tmp.replace(p)


def read(p):
    with gzip.open(p, "rt") as f:
        return json.load(f)


def run(family):
    import torch, numpy as np
    import multi_model_analysis as mm
    from pos_particle_features import compute_particle_pos_features

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    analyzer = mm.MultiModelAnalyzer(root)
    cfg = next((m for m in mm.ANCIENT_GREEK_MODELS if m["name"] == family), None)
    if cfg and cfg["run_mode"] == "embedding":
        model = mm.ModelFeatureExtractor(family, cfg["type"], cfg["max_length"])
        assert model.load_model(), family
    elif family == "cltk_odycy":
        import spacy

        model = spacy.load("grc_odycy_joint_sm")
    elif family == "stanza_grc_proiel":
        model = (
            mm.StanzaTagger(family)
            if hasattr(mm, "StanzaTagger")
            else mm.StanzaTaggerFeatureExtractor(family)
        )
        assert model.load_model(), family
    for a, n, p in texts():
        if target(family, a, n).exists():
            continue
        s = clean(read(p) if a.startswith("Lemma__") else p.read_text())
        if family == "classical":
            x = analyzer.compute_classical_features(s)
        elif family == "cltk_odycy" or family == "stanza_grc_proiel":
            # Bound parser memory. Accumulate raw token annotations before calculating frequencies.
            tags = {}
            words = s.split()
            for i in range(0, len(words), 400):
                chunk = " ".join(words[i : i + 400])
                if family == "cltk_odycy":
                    tok = model(chunk)
                    tmp = {
                        "tokens": [t.text for t in tok],
                        "tags": [t.pos_ for t in tok],
                        "deps": [t.dep_ for t in tok],
                        "head_lemmas": [t.head.lemma_ for t in tok],
                        "head_pos": [t.head.pos_ for t in tok],
                        "cases": [next(iter(t.morph.get("Case")), "UNK") for t in tok],
                        "morphs": [t.morph.to_dict() for t in tok],
                        "head_morphs": [t.head.morph.to_dict() for t in tok],
                    }
                else:
                    tmp = model.predict_tags(chunk)
                assert tmp, (a, n, i)
                for k, v in tmp.items():
                    tags.setdefault(k, []).extend(v)
            x = compute_particle_pos_features(
                tags["tokens"],
                tags["tags"],
                dep_labels=tags["deps"],
                head_lemmas=tags["head_lemmas"],
                head_pos=tags["head_pos"],
                cases=tags["cases"],
                morphs=tags["morphs"],
                head_morphs=tags["head_morphs"],
            )
        else:
            # Use the deposited chunk selection and tokenisation; batch chunks and mask padding before pooling.
            words = model.preprocess_with_model(s).split()
            stride = max(50, (model.max_length - 50) // 2)
            chunks = [
                " ".join(words[j : j + stride]) for j in range(0, len(words), stride)
            ]
            values = []
            for j in range(0, len(chunks), 6):
                part = chunks[j : j + 6]
                if model.tokenizer.pad_token_id is None:
                    model.tokenizer.pad_token = (
                        model.tokenizer.eos_token or model.tokenizer.unk_token
                    )
                enc = model.tokenizer(
                    part,
                    return_tensors="pt",
                    truncation=True,
                    max_length=model.max_length,
                    padding=True,
                )
                with torch.inference_mode():
                    h = model.model(
                        input_ids=enc.input_ids, attention_mask=enc.attention_mask
                    )[0]
                    mask = enc.attention_mask.unsqueeze(-1)
                    v = (h * mask).sum(dim=1) / mask.sum(dim=1)
                values.extend(v.numpy())
            x = model.extract_features_from_embeddings(np.mean(values, axis=0))
        assert x, (family, a, n)
        save(target(family, a, n), x)
        print(family, a, n, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
