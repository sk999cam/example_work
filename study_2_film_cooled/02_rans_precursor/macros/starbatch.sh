#!/bin/bash
# Run STAR-CCM+ in batch with the same Power-on-Demand licence the GUI uses.
# The key is read from the user's STAR settings and scrubbed from the output
# (STAR echoes its server command line), so logs are safe to commit.
# Usage: macros/starbatch.sh <starccm+ args...>
PROPS=~/.star-21.04.008/config/settings.props
KEY=$(sed -n 's/^PodKey=//p' "$PROPS")
LIC=$(sed -n 's/^PodLicPath=//p' "$PROPS")
starccm+ -power -podkey "$KEY" -licpath "$LIC" "$@" 2>&1 \
  | sed -u -E 's/(-podkey )[^ ]+/\1<hidden>/g'
exit "${PIPESTATUS[0]}"
