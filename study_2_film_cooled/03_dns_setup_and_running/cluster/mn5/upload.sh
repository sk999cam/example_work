#!/bin/bash
# MN5 version of dns/csd3/upload.sh: the same script, with the host and the remote DNS folder of MN5
# (/gpfs/scratch/PROJECT/USER/DNS/<case>; host = the ~/.ssh/config alias mn5-t,
# transfer1.bsc.es with the MN5 key, no password or TOTP). Files go to/from /mnt/Elements/DNS/film_cooling
# (upload_mn5.sh there links here; the C100b case moved there from Tank 2026-10-21), with the same arguments as the CSD3 one, e.g.
#   ./upload_mn5.sh C100b_BR15 upload_setup
# Run from Tank (/mnt/Tank/DNS/film_cooling, the C20bW_BR15 case, 2026-11-01) and the local folder is Tank.
case "$(pwd -P)" in /mnt/Tank/DNS/film_cooling) L=/mnt/Tank/DNS/film_cooling ;; *) L=/mnt/Elements/DNS/film_cooling ;; esac
export DNS_HOST=mn5-t DNS_REMOTE=${DNS_REMOTE:-/gpfs/scratch/PROJECT/USER/DNS} DNS_MACH=MN5 DNS_LOCAL=${DNS_LOCAL:-$L}
exec "$(dirname "$(readlink -f "$0")")/../csd3/upload.sh" "$@"
