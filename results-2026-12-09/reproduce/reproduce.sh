#!/bin/bash
# Run on a fresh Google Compute Engine Debian 12 VM under an ordinary sudo-enabled user.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
curl -fsS --max-time 4 -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/id >/dev/null
for directory in "$HOME/repo" "$HOME/run" "$HOME/study" "$HOME/venv";do
 if [ -e "$directory" ];then echo "Please use a fresh VM home. Already exists: $directory" >&2;exit 1;fi
done
sudo apt-get update -qq
sudo apt-get install -y -qq git curl python3-venv python3-dev build-essential
cd "$HOME"
git init -q repo
git -C repo remote add origin https://github.com/tacolopo/greek-authorship-discriminators
git -C repo fetch --quiet --depth=1 origin 277e65d897b772002266cf5d9323f9a54e62f0ae
git -C repo checkout --quiet --detach FETCH_HEAD
test "$(git -C repo rev-parse HEAD)" = 277e65d897b772002266cf5d9323f9a54e62f0ae
python3 -m venv venv
export PATH="$HOME/venv/bin:$PATH"
python -m pip install -q --upgrade pip wheel
python -m pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -q -r "$here/requirements-pypi.txt"
wheel=/tmp/grc_odycy_joint_sm-0.7.0-py3-none-any.whl
curl --retry 4 -LfSs https://huggingface.co/chcaa/grc_odycy_joint_sm/resolve/5737617d53b012a62f017a383b8469a6a5b9f5d9/grc_odycy_joint_sm-any-py3-none-any.whl -o "$wheel"
echo "177ab0cf8ffe8c5e1e4e8f6ff688cf89226a68628f5d9fecc32da4670ba71414  $wheel" | sha256sum -c -
python -m pip install -q --no-deps "$wheel"
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python "$here/pin_models.py"
python -c "import stanza;stanza.download('grc', package='proiel', processors='tokenize,pos',verbose=False)"
(cd "$HOME/stanza_resources";sha256sum -c "$here/stanza.sha256")
mkdir -p "$HOME/run" "$HOME/study/logs"
cp "$here"/run/*.py "$here"/run/*.sh "$HOME/run/"
cp "$here/original-setup.sh" "$HOME/setup.sh"
cd "$HOME/run"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python roster.py
python audit_roster.py
python -u method1.py > "$HOME/study/logs/method1.log" 2>&1 &
m1=$!
models=(classical cltk_odycy stanza_grc_proiel bowphs/GreBerta bowphs/PhilBerta bowphs/SPhilBerta lgessler/greek_mpt lgessler/microbert-ancient-greek-m lgessler/microbert-ancient-greek-mx lgessler/microbert-ancient-greek-mxp nlpaueb/bert-base-greek-uncased-v1 pranaydeeps/Ancient-Greek-BERT wantuta/roberta_classifier_menander2)
extract(){
 local model=$1
 python -u features.py "$model" > "$HOME/study/logs/${model//\//_}.log" 2>&1
}
export -f extract
printf '%s\n' "${models[@]}" | xargs -r -P 7 -I '{}' bash -e -c 'extract "$1"' _ '{}'
wait "$m1"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python method2.py classical
python heldout.py classical
for m in "${models[@]:1}";do python method2.py "$m";python heldout.py "$m";done
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python extra.py classical
printf '%s\n' "${models[@]:1}" | xargs -r -P 7 -I '{}' bash -e -c 'python extra.py "$1" > "$HOME/study/logs/extra-${1//\//_}.log" 2>&1' _ '{}'
bash finish.sh
cd "$HOME"
sha256sum -c openth-results.sha256
