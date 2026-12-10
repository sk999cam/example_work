#!/bin/bash
# ARCHER2 version of dns/csd3/upload.sh: the same script, with the host and the remote DNS folder of ARCHER2
# (/work/PROJECT/PROJECT/USER/DNS/<case>; host = the ~/.ssh/config alias archer2,
# which carries the ARCHER2 key). Files go to/from /mnt/Elements/DNS/film_cooling
# (upload_archer2.sh there links here), with the same arguments as the CSD3 one, e.g.
#   ./upload_archer2.sh C193b_BR15 upload_smoke
# local folder: Elements (the C193b case moved there from Tank 2026-10-19), from wherever this is run
export DNS_HOST=archer2 DNS_REMOTE=${DNS_REMOTE:-/work/PROJECT/PROJECT/USER/DNS} DNS_MACH=ARCHER2 DNS_LOCAL=/mnt/Elements/DNS/film_cooling
exec "$(dirname "$(readlink -f "$0")")/../csd3/upload.sh" "$@"
