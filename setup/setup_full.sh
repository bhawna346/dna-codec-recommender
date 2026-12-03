#!/bin/bash
# One-time setup for the full DNA-storage codec study (CPU only, no GPU needed).
# Tested on Debian/Ubuntu. Works on Google Colab and on Linux / WSL2 laptops.
# Usage:  bash setup_full.sh  [install_dir]      (default: ~/dt4dds-benchmark)
set -e
DIR="${1:-$HOME/dt4dds-benchmark}"
SUDO=""; [ "$(id -u)" != "0" ] && SUDO="sudo"

echo "==> system packages (cmake, boost, compilers)"
$SUDO apt-get update -qq
$SUDO apt-get install -y -qq git cmake build-essential libboost-program-options-dev libboost-random-dev zlib1g-dev > /dev/null

echo "==> python 3.11 (needed by DNA Fountain, Yin-Yang and DNA-Aeon)"
if ! command -v python3.11 > /dev/null; then
  pip install -q uv
  uv python install 3.11
  $SUDO ln -sf "$(uv python find 3.11)" /usr/local/bin/python3.11
fi
python3.11 --version

echo "==> dt4dds-benchmark"
[ -d "$DIR" ] || git clone -q https://github.com/fml-ethz/dt4dds-benchmark "$DIR"
cd "$DIR"
PIP="python3 -m pip install -q"
python3 -m pip --version > /dev/null
$PIP dt4dds Cython biopython rich ruamel.yaml psutil h5py statsmodels xgboost shap scikit-learn pandas matplotlib 2>/dev/null || \
$PIP --break-system-packages dt4dds Cython biopython rich ruamel.yaml psutil h5py statsmodels xgboost shap scikit-learn pandas matplotlib
SETUPTOOLS_SCM_PRETEND_VERSION=1.0.0 $PIP --no-deps -e . 2>/dev/null || SETUPTOOLS_SCM_PRETEND_VERSION=1.0.0 $PIP --break-system-packages --no-deps -e .
# the package pins an old statsmodels that breaks with current scipy; upgrade it last
$PIP -U statsmodels 2>/dev/null || $PIP --break-system-packages -U statsmodels
find dt4dds_benchmark -name "*.sh" -exec chmod +x {} \;

C=dt4dds_benchmark/codecs/bin
K=dt4dds_benchmark/clustering/bin
W=dt4dds_benchmark/workflows/bin

echo "==> patches for current Python/Biopython versions"
for c in codec_fountain codec_yinyang; do
  sed -i 's/python3 -m venv venv/python3.11 -m venv venv/' $C/$c/install.sh
done
# Fountain: build its Cython extension without build isolation
sed -i 's/pip install -e \./pip install --no-build-isolation -e ./' $C/codec_fountain/install.sh
# DNA-Aeon: own install script (unpins old numpy/scipy pins that no longer build)
cat > $C/codec_aeon/install.sh <<'EOS'
#!/bin/bash
set -e
cd "$(dirname "$0")"
rm -rf code venv
git clone -q https://github.com/MW55/DNA-Aeon --recurse-submodules code
python3.11 -m venv venv
source venv/bin/activate
ln -s ../../venv code/NOREC4DNA/venv
cp codebooks.fasta code/codewords/codebooks.fasta
cp codebooks.json code/codewords/codebooks.json
cp motif_codebooks.fasta code/codewords/motif_codebooks.fasta
cp motif_codebooks.json code/codewords/motif_codebooks.json
cp encode.py code/encode.py
cd code
sed -E -i 's/^(numpy|scipy|requests|Pillow|pycryptodomex|setuptools|bitarray|cycler|pybloomfiltermmap3)[=~]=[^ ]*/\1/' NOREC_requirements.txt
pip install -q -r NOREC_requirements.txt
cmake . > /dev/null
cmake --build . > /dev/null
EOS
chmod +x $C/codec_aeon/install.sh
# Kalign: clone the tag instead of downloading the release tarball
cat > $K/tool_kalign/install.sh <<'EOS'
#!/bin/bash
set -e
cd "$(dirname "$0")"
rm -rf code venv
git clone -q --depth 1 --branch v3.4.0 https://github.com/TimoLassmann/kalign code
python3 -m venv venv
./venv/bin/pip install -q Biopython
cd code && mkdir -p build && cd build && cmake .. > /dev/null && make -j"$(nproc)" > /dev/null
EOS
chmod +x $K/tool_kalign/install.sh
# Kalign 3.4 prints a banner on stdout; strip it before Biopython parses the alignment
F=$K/tool_kalign/cluster2consensus.py
grep -q 'out.find(">")' $F || sed -i 's|return Bio.AlignIO.read(io.StringIO(process.stdout), "fasta")|out = process.stdout; out = out[out.find(">"):]\n        return Bio.AlignIO.read(io.StringIO(out), "fasta")|' $F

echo "==> building tools and codecs (takes ~10-20 min)"
mkdir -p "$DIR/install_logs"
for t in $W/tool_ngmerge $K/tool_kalign $K/clustering_cdhit $C/codec_rs $C/codec_fountain $C/codec_yinyang $C/codec_aeon; do
  n=$(basename $t)
  if (cd "$DIR/$t" && bash ./install.sh) > "$DIR/install_logs/$n.log" 2>&1; then echo "   OK   $n"; else echo "   FAIL $n  (see install_logs/$n.log)"; fi
done
# Fountain: make sure the package itself is installed in its venv
(cd $C/codec_fountain/code && ../venv/bin/python -m pip install -q --no-build-isolation -e . > /dev/null 2>&1 || true)
# DNA-Aeon: install any requirement that failed in the batch install
(cd $C/codec_aeon/code && grep -v '^#' NOREC_requirements.txt | sed 's/#.*//' | xargs -n1 ../venv/bin/pip install -q > /dev/null 2>&1 || true)

echo "==> setup finished. Next: python3 smoke_test.py $DIR"
