#!/bin/sh
# Copy what the Hugging Face Space needs into a clone of the Space repo, then commit and push it from there.
#   git clone https://huggingface.co/spaces/<user>/<space> ../hf-space
#   sh server/make_space.sh ../hf-space
set -eu
DEST=${1:?usage: sh server/make_space.sh <path to cloned Space repo>}
cd "$(dirname "$0")/.."
mkdir -p "$DEST/server"
cp server/Dockerfile "$DEST/Dockerfile"
cp server/space/README.md "$DEST/README.md"
cp config.yaml "$DEST/"
rm -rf "$DEST/neuroroute" && cp -r neuroroute "$DEST/neuroroute"
cp server/__init__.py server/app.py server/start.sh server/requirements.txt "$DEST/server/"
mkdir -p "$DEST/server/assets" && cp server/assets/* "$DEST/server/assets/"
find "$DEST" -name __pycache__ -type d -prune -exec rm -rf {} +
printf '*.npz filter=lfs diff=lfs merge=lfs -text\n*.pkl filter=lfs diff=lfs merge=lfs -text\n' > "$DEST/.gitattributes"
echo "Space files ready in $DEST: review, then git add -A && git commit && git push there."
