"""Populate the same Hugging Face cache layout used by the deposited classifier."""

from pathlib import Path
import json
from huggingface_hub import hf_hub_download

here = Path(__file__).parent
pins = json.loads((here / "model-revisions.json").read_text())
files = json.loads((here / "model-files.json").read_text())
cache = Path.home() / ".cache/huggingface"
assert len(pins) == len(files) == 10
for model, sha in pins.items():
    for name in files[model]:
        hf_hub_download(model, name, revision=sha, cache_dir=str(cache))
    ref = cache / ("models--" + model.replace("/", "--")) / "refs" / "main"
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(sha)
