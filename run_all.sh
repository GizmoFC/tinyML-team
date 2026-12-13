#!/bin/sh
# Push the button: export the models, compress them, score them, and draw the graphs.
# Needs a Mac, with the setup from the README done and the venv active.
#
#   ./run_all.sh           everything, about 4.5 hours
#   ./run_all.sh --quick   the same steps on 20 photos, about 15 minutes, kept in results/quick
#
# A step that fails is noted and the rest still runs. The list of steps is in
# scripts/overnight_queue.py (plan "all"). Timing on an iPhone needs Xcode and is in the README.
cd "$(dirname "$0")" || exit 1
exec caffeinate -ims python scripts/overnight_queue.py --plan all "$@"
