#!/usr/bin/env bash
# Download the RAVDESS speech subset (~200 MB, CC BY-NC-SA 4.0) from Zenodo.
# Livingstone & Russo (2018), https://doi.org/10.5281/zenodo.1188976
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
if [ -s data/raw/ravdess.zip ]; then
  echo "data/raw/ravdess.zip already present"
  exit 0
fi
curl -L --fail -o data/raw/ravdess.zip \
  "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"
