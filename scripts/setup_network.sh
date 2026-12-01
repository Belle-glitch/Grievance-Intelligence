#!/usr/bin/env sh
set -eu
exec "${PYTHON:-python}" "$(dirname "$0")/setup_network.py" "$@"
