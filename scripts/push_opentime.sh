#!/usr/bin/env bash
# Send the scheduling data of this server (lyman) to the public server that runs the Schedule viewer.
#   scripts/push_opentime.sh            -> Opentime/2612 (request files, schedule.json, program notes, simulation cache, backups)
#   scripts/push_opentime.sh --keys     -> also data/projects.json (project keys, admin key)
# The data is git-ignored (PI e-mails, keys), so `git pull` on the public server does not bring it.
# Run it after "Save schedule" or after editing a programme note on lyman. Overwrites the copy on the server.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE="${REMOTE:-dtak@147.46.40.62}"
REMOTE_DIR="${REMOTE_DIR:-/home/dtak/7DT_calculator}"
SSH_PORT="${SSH_PORT:-7777}"
PERIOD="${PERIOD:-2612}"

ssh -p "$SSH_PORT" "$REMOTE" "mkdir -p '$REMOTE_DIR/Opentime'"
scp -P "$SSH_PORT" -rp "$HERE/Opentime/$PERIOD" "$REMOTE:$REMOTE_DIR/Opentime/"
echo "sent Opentime/$PERIOD -> $REMOTE:$REMOTE_DIR/Opentime/$PERIOD"
if [ "${1:-}" = "--keys" ]; then
    scp -P "$SSH_PORT" -p "$HERE/data/projects.json" "$REMOTE:$REMOTE_DIR/data/projects.json"
    ssh -p "$SSH_PORT" "$REMOTE" "chmod 600 '$REMOTE_DIR/data/projects.json'"
    echo "sent data/projects.json"
fi
