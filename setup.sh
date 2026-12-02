#!/usr/bin/env sh
# Create the virtual environment and install everything.
#   ./setup.sh               default PyTorch (uses your NVIDIA GPU if the driver is installed)
#   ./setup.sh cpu           CPU-only PyTorch (smaller download)
#   PYTHON=python3.12 ./setup.sh     pick another Python (Arch ships the newest one; if pip finds no wheel, use 3.11-3.13)
set -e
PY="${PYTHON:-python}"
"$PY" -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
if [ "$1" = "cpu" ]; then
  pip install torch --index-url https://download.pytorch.org/whl/cpu
fi
pip install -r requirements.txt
python -c "import torch, rdkit, deepsmiles; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())"
echo "Done. Next:  . .venv/bin/activate && ./download_data.sh && pytest -q"
