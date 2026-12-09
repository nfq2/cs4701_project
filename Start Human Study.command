#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    echo "Set up the project's Python environment using the README before starting the study."
    exit 1
fi
exec .venv/bin/python -m leduc.ui --study --open-browser "$@"
