#!/bin/bash
# Upload files of a 4DNS case from Tank (/mnt/Tank/DNS/film_cooling/<case>/) to CSD3
# (/rds/user/USER/hpc-work/DNS/<case>/), the reverse of download.sh.
# Run from /mnt/Tank/DNS/film_cooling (upload.sh there links to dns/csd3/upload.sh):
#   ./upload.sh C50b_BR15 upload_job6                 # the folder's CONTENTS into the case directory
#   ./upload.sh C50b_BR15 input_cpu_job4.txt submit_sl2.sh
#   ./upload.sh --dry-run C50b_BR15 upload_job6
# Paths are relative to the local case folder:
#   upload_*/    a prepared folder: its contents go into the remote case directory itself
#   other dirs   go with their name (e.g. smoke/ -> <case>/smoke/)
#   files        go with their relative path
# Remote files that an upload replaces are not lost: they are moved into
# <case>/upload_backup_<date-time>/ on CSD3. Before sending, the script lists what is new (+) and
# what replaces a remote file (*) and asks to go on (-y skips the question).
# Nothing remote is ever deleted. One login (ControlMaster in ~/.ssh/config).
#
# usage: ./upload.sh [--dry-run] [-y] <case> <path> [<path> ...]
set -e
HOST=${DNS_HOST:-USER@login-icelake.hpc.cam.ac.uk}     # dns/archer2/*.sh set these for ARCHER2
REMOTE=${DNS_REMOTE:-/rds/user/USER/hpc-work/DNS}
MACH=${DNS_MACH:-CSD3}
LOCAL=${DNS_LOCAL:-/mnt/Tank/DNS/film_cooling}   # dns/archer2/upload.sh: Elements
DRY=0; YES=0; args=()
for a in "$@"; do
    case $a in
        --dry-run|-n) DRY=1 ;;
        -y|--yes) YES=1 ;;
        -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
        -*) echo "unknown option $a" >&2; exit 1 ;;
        *) args+=("${a%/}") ;;
    esac
done
[ ${#args[@]} -ge 2 ] || { echo "usage: ./upload.sh [--dry-run] [-y] <case> <path> [<path> ...]" >&2; exit 1; }
CASE=${args[0]}
[ -d "$LOCAL/$CASE" ] || { echo "no local case folder $LOCAL/$CASE" >&2; exit 1; }
DEST=${CSD3_DEST:-$HOST:$REMOTE}/$CASE/      # CSD3_DEST: a local directory, for testing only

# "/./" marks where the path kept on CSD3 starts (rsync -R)
src=()
for p in "${args[@]:1}"; do
    f=$LOCAL/$CASE/$p
    [ -e "$f" ] || { echo "missing $f" >&2; exit 1; }
    if [ -d "$f" ] && [[ $(basename "$p") == upload_* ]]; then
        src+=("$f/./")
    else
        src+=("$LOCAL/$CASE/./$p")
    fi
done
BK=upload_backup_$(date +%Y%m%d-%H%M%S)
# one login for the listing and the transfer (one password/TOTP prompt)
CM="$HOME/.ssh/cm-%r@%h:%p"
SSH=(ssh -o ControlMaster=auto -o ControlPath="$CM" -o ControlPersist=10m)
trap '"${SSH[@]}" -O exit "$HOST" 2>/dev/null || true' EXIT
opts=(-R -rlt -p --chmod=go-rwx --exclude=.rsync-partial/ --partial-dir=.rsync-partial -e "${SSH[*]}")

echo "to $DEST  (+ new, * replaces a remote file, kept in $CASE/$BK/)"
listing=$(rsync "${opts[@]}" -n --out-format='%i %l %n' "${src[@]}" "$DEST") || {
    echo "listing failed (rsync exit $?): see the message above; nothing sent" >&2; exit 1; }
plan=$(printf '%s\n' "$listing" | grep '^[<>]f' || true)
[ -n "$plan" ] || { echo "nothing to send: $MACH is up to date"; exit 0; }
printf '%s\n' "$plan" | while read -r it len name; do
    [[ $it == *'+++++++'* ]] && m='+' || m='*'
    printf '  %s %-40s %8s\n' "$m" "$name" "$(numfmt --to=iec "$len")"
done
[ $DRY = 1 ] && exit 0
if [ $YES = 0 ]; then
    read -r -p "upload? [y/N] " ok
    [[ $ok == [yY]* ]] || { echo "nothing sent"; exit 1; }
fi
rsync "${opts[@]}" --backup --backup-dir="$BK" --info=progress2,name1 -h "${src[@]}" "$DEST"
echo "done; on $MACH: cd $REMOTE/$CASE"
