set -euo pipefail
source threads.sh
mkdir -p cache bank results
sha256sum -c raw.sha256
python prep.py --val
xargs -P 3 -n1 bash -c 'bash fit.sh "$1"_val && python methods.py "$1"_val' _ <sites.txt
sha256sum results/*_val.csv > selection.sha256
python prep.py
xargs -P 3 -n1 bash fit.sh <sites.txt
