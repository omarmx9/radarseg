#!/usr/bin/env bash
# Downloads RadarScenes dataset (~5.1 GB) from Zenodo
# DOI: 10.5281/zenodo.4559821
# Official page: https://radar-scenes.com
set -euo pipefail

ROOT="${RADAR_DATA:-$HOME/Autonomy/radarseg/data/radarscenes}"
ZENODO_URL="https://zenodo.org/record/4559821/files/RadarScenes.zip"
ZIPFILE="$ROOT/RadarScenes.zip"

mkdir -p "$ROOT"

if [ -d "$ROOT/data" ]; then
    echo "Already downloaded and extracted: $ROOT/data"
    ls "$ROOT/data" | head -5
    exit 0
fi

echo "Downloading RadarScenes (~5.1 GB) from Zenodo to $ROOT ..."
echo "(This may take ~30 min on a typical connection)"
wget -c --progress=bar:force -O "$ZIPFILE" "$ZENODO_URL"

echo "Extracting ..."
cd "$ROOT" && unzip -q "$ZIPFILE" && rm "$ZIPFILE"
echo "Done: $(du -sh $ROOT/data)"
echo ""
echo "Next: make prepare"
