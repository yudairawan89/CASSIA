set -euo pipefail
source threads.sh
sha256sum -c design.sha256
sha256sum -c selection.sha256
sha256sum -c lock.sha256
xargs -P 3 -n1 bash -c 'python methods.py "$1" && python horizon.py "$1"' _ <sites.txt
