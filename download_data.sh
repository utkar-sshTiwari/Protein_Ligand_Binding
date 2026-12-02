#!/usr/bin/env sh
# Download the Davis dataset (as distributed with DeepDTA by Ozturk et al.) into data/davis
set -e
if [ -f data/davis/Y ]; then echo "data/davis already present"; exit 0; fi
rm -rf /tmp/DeepDTA_download
git clone --depth 1 https://github.com/hkmztrk/DeepDTA.git /tmp/DeepDTA_download
mkdir -p data
cp -r /tmp/DeepDTA_download/data/davis data/davis
rm -rf /tmp/DeepDTA_download
ls data/davis
echo "Davis data ready in data/davis"
