#!/bin/bash
# MN5 version of dns/csd3/download.sh: the same script, with the host and the remote DNS folder of MN5
# (/gpfs/scratch/PROJECT/USER/DNS/<case>; host = the ~/.ssh/config alias mn5-t,
# transfer1.bsc.es with the MN5 key, no password or TOTP); --streams=N fetches over N parallel rsyncs,
# one per transfer node (aliases mn5-t1..t4), but a real rsync to Tank got 25 MB/s on one
# stream and only 32 MB/s on 4 (2026-10-26). Default 1; Elements writes ~10 MB/s (USB 2 link), so a
# download there gets ~5 MB/s: DNS_LOCAL=/mnt/Tank/DNS/film_cooling downloads to Tank instead. Files go to/from /mnt/Elements/DNS/film_cooling
# (download_mn5.sh there links here; the C100b case moved there from Tank 2026-10-21), with the same arguments as the CSD3 one, e.g.
#   ./download_mn5.sh --light C100b_BR15
# Run from Tank (/mnt/Tank/DNS/film_cooling: the C20bW_BR15 case) and the local folder is Tank.
case "$(pwd -P)" in /mnt/Tank/DNS/film_cooling) L=/mnt/Tank/DNS/film_cooling ;; *) L=/mnt/Elements/DNS/film_cooling ;; esac
export DNS_HOST=mn5-t DNS_HOSTS="mn5-t1 mn5-t2 mn5-t3 mn5-t4" DNS_STREAMS=1 DNS_REMOTE=${DNS_REMOTE:-/gpfs/scratch/PROJECT/USER/DNS} DNS_MACH=MN5 DNS_LOCAL=${DNS_LOCAL:-$L}
exec "$(dirname "$(readlink -f "$0")")/../csd3/download.sh" "$@"
