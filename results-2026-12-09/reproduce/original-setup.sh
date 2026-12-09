#!/bin/bash
set -euo pipefail
cd "$HOME"
sudo apt-get update -qq
sudo apt-get install -y -qq git unzip python3-venv python3-dev build-essential
git clone --depth=1 https://github.com/tacolopo/greek-authorship-discriminators repo
test "$(git -C repo rev-parse HEAD)" = 277e65d897b772002266cf5d9323f9a54e62f0ae
python3 -m venv venv
venv/bin/pip install -q --upgrade pip wheel
venv/bin/pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
venv/bin/pip install -q 'cltk==1.5.0' 'transformers==4.52.4' 'stanza==1.10.1' 'seaborn<0.14' 'psutil' 'sentencepiece' 'accelerate' 'protobuf<6'
venv/bin/pip freeze > environment.txt
