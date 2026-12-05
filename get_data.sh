#!/bin/bash
# Download and unpack the data and checkpoints of the v1.0 release.
set -e
URL=https://github.com/angshuman311/gorkha-cs230/releases/download/v1.0/gorkha-cs230-data.zip
curl -L -o gorkha-cs230-data.zip "$URL"
python -c "import zipfile; zipfile.ZipFile('gorkha-cs230-data.zip').extractall('.')"
echo "data ready"
