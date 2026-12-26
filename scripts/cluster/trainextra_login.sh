#!/bin/bash
# Run by the Cityscapes account's owner, in their own terminal on the gateway:
#   bash ~/avrh-ws24/scripts/cluster/trainextra_login.sh
# Asks for the name and the password, stores neither; only the site's session goes to ~/.avrh_cityscapes_session.
set -euo pipefail
module purge
module load python/3.12.3
unset PYTHONPATH
source ~/avrh-venv/bin/activate
cd "$(dirname "$0")/../.."
python -m scripts.get_trainextra login
