#!/bin/bash
# Download 4DNS runs from CSD3 (/rds/user/USER/hpc-work/DNS/<case>/) into the local <case>/
# folder next to this script (created if missing). smoke*/ test directories are skipped
# (--smoke to include them).
# Run from /mnt/Tank/DNS/film_cooling (download.sh there links to dns/csd3/download.sh):
#   ./download.sh C50b_BR15
#   ./download.sh --light C50b_BR15 C100b_BR15
#
# Every run directory (one holding restart_latest.txt) gets:
#   - the latest restart set only (restart_latest.txt): flo2_<n>.S, nod2_<n>.S, time_S.txt,
#     cool_S.txt (+ stat3_<n>.S, stat3_time_S.txt only with --sets); the other set (and its time
#     files, so a local older set keeps its own) is skipped
#   - the outputs: 4dns_*.out/.err, monitor*.dat, slice_*, samp_*.bin/.time, regions.dat,
#     regions_info.txt, stat3 batches + stat3_batches.txt, istats 1 means (mean_*, mean2_*),
#     3-D snapshots (vol_*), the time files, the decks and input lists as they are now
# Never downloaded: the grid, the start field (flo2_<n> without a set), the inflow box,
# samp_points_*, tkeref_*, the solver source/binary and build_csd3.sh (all uploaded from Tank).
# Files that are unchanged since the last download (same size and time) are skipped; an
# interrupted file resumes on re-run. Nothing local is ever deleted, and a local file newer than
# the remote one (e.g. a deck edited on Tank but not uploaded yet) is never overwritten.
# A running job rewrites BOTH sets in place, alternately: the set in restart_latest.txt is the next
# but one it overwrites, so a set fetched while a job of that case runs can be a byte-level mix of
# versions (C193b set A, 2026-10-26: stat3 sums patched from 3 of job 8's writes). Statistics are
# therefore taken from the batches (stat3_<n>_bNNN, written once, safe any time); the stat3 set sums
# are not downloaded unless --sets, and restart fields (flo2/nod2) are only consistent when no job
# of the case is running.
#
# usage: ./download.sh [--light|--stats|--fields] [--sets] [--dry-run] <case> [<case> ...]
#   --light    skip the large files: restart sets, stat3_*, mean_*, vol_*, samp_*.bin
#   --stats    the small files + the stat3 batches (+ stat3_batches.txt): the statistics, safe during a job
#   --sets     also the stat3 sums of the latest set (rewritten in place by a running job: see above)
#   --fields   the latest flow set (flo2/nod2) and samp_*.bin, but no stat3_*, mean_* or vol_*.bin
#              (to look at a field: C193b's stat3 sums are 116 GB per set or batch)
#   --dry-run  list what would be transferred
#   --smoke    also download the smoke*/ test directories
#   --streams=N  with DNS_HOSTS set (dns/mn5/download.sh: 4 hosts, default DNS_STREAMS=1): fetch over the
#              first N hosts in parallel, 1 = one rsync. Only pays when the local disk takes more than one stream (~17 MB/s from BSC)
set -e
HOST=${DNS_HOST:-USER@login-icelake.hpc.cam.ac.uk}     # dns/archer2/*.sh set these for ARCHER2
REMOTE=${DNS_REMOTE:-/rds/user/USER/hpc-work/DNS}
MACH=${DNS_MACH:-CSD3}
LOCAL=$(cd "$(dirname "$0")" && pwd)   # the folder holding the link (Tank) ...
[ -L "$0" ] || LOCAL=/mnt/Tank/DNS/film_cooling   # ... or Tank when run from the repo
LOCAL=${DNS_LOCAL:-$LOCAL}              # dns/archer2/download.sh: Elements
LIGHT=0; FIELDS=0; DRY=(); SMOKE=0; STATS=0; SETS=0
cases=()
for a in "$@"; do
    case $a in
        --light) LIGHT=1 ;;
        --fields) FIELDS=1 ;;
        --stats) STATS=1 ;;
        --sets) SETS=1 ;;
        --dry-run|-n) DRY=(--dry-run) ;;
        --smoke) SMOKE=1 ;;
        --streams=[0-9]*) STREAMS=${a#--streams=} ;;
        -*) sed -n '2,37p' "$0"; exit 1 ;;
        *) cases+=("${a%/}") ;;
    esac
done

[ ${#cases[@]} -ge 1 ] || { echo "usage: ./download.sh [--light] [--dry-run] <case> [<case> ...]" >&2; exit 1; }
echo "downloading into $LOCAL" >&2

# one login for both ssh and rsync (CSD3 asks for the password/TOTP once)
CM="$HOME/.ssh/cm-%r@%h:%p"
SSH=(ssh -o ControlMaster=auto -o ControlPath="$CM" -o ControlPersist=10m)
trap '"${SSH[@]}" -O exit "$HOST" 2>/dev/null || true' EXIT

# run directories and their latest set, as "<dir relative to DNS/> <set>"
where="${cases[*]}"
list=$("${SSH[@]}" "$HOST" "cd $REMOTE && find $where $([ $SMOKE = 1 ] || echo "-name 'smoke*' -prune -o") -name restart_latest.txt -printf '%h\n' | sort |
    while read d; do echo \"\${d#./} \$(head -c1 \$d/restart_latest.txt)\"; done;
    echo '--- jobs'; squeue -u \$USER -h -o '%i %j %T %M %Z' 2>/dev/null")
runs=$(echo "$list" | sed '/^--- jobs/,$d')
echo "$list" | sed -n '/^--- jobs/,$p'
if [ -z "$runs" ]; then
    # a job that died before its first restart set: --light still fetches its out/err and monitors
    [ $LIGHT = 1 ] || { echo "no run directories (restart_latest.txt) under $REMOTE/${cases[*]}; --light fetches the small files anyway" >&2; exit 1; }
    echo "no restart_latest.txt under $REMOTE/${cases[*]} (no restart set written yet): small files only"
fi

# rsync filter, first match wins
# DNS_HOSTS (dns/mn5/download.sh): parallel rsyncs, one per host alias, each its own connection
HOSTS=(${DNS_HOSTS:-}); HOSTS=("${HOSTS[@]:0:${STREAMS:-${DNS_STREAMS:-${#HOSTS[@]}}}}")
F=$(mktemp); L=$(mktemp -d)
trap 'rm -rf "$F" "$L"; for h in "$HOST" "${HOSTS[@]}"; do "${SSH[@]}" -O exit "$h" 2>/dev/null || true; done' EXIT
{
    echo "- .rsync-partial/"
    [ $SMOKE = 1 ] || echo "- smoke*/"
    for x in 'grid_*' 'samp_points_*' 'tkeref_*' 'inflow_turb.dat' '4dns' '*.f90' '*.o' '*.mod' \
             'build_csd3.sh' 'build_archer2.sh' '*.tar.gz'; do echo "- $x"; done
    if [ $STATS = 1 ]; then
        for x in 'flo2_*' 'nod2_*' 'stat3_[0-9]*.[AB]' 'mean_[0-9]*' 'mean2_[0-9]*' 'vol_*.bin' \
                 'samp_*.bin'; do echo "- $x"; done
    elif [ $LIGHT = 1 ]; then
        for x in 'flo2_*' 'nod2_*' 'stat3_*_b[0-9][0-9][0-9]' 'stat3_[0-9]*.[AB]' 'mean_[0-9]*' \
                 'mean2_[0-9]*' 'vol_*.bin' 'samp_*.bin'; do echo "- $x"; done
    else
        if [ $FIELDS = 1 ]; then
            for x in 'stat3_[0-9]*' 'mean_[0-9]*' 'mean2_[0-9]*' 'vol_*.bin'; do echo "- $x"; done
        fi
        echo "$runs" | while read d s; do
            p=$([ "$d" = . ] && echo "" || echo "/$d")
            o=$([ "$s" = A ] && echo B || echo A)
            echo "+ $p/flo2_*.$s"; echo "+ $p/nod2_*.$s"
            [ $SETS = 1 ] && echo "+ $p/stat3_*.$s" || echo "- $p/stat3_[0-9]*.$s"
            echo "- $p/flo2_*.$o"; echo "- $p/nod2_*.$o"; echo "- $p/stat3_[0-9]*.$o"
            # the other set's time files stay with its (older) local fields
            echo "- $p/time_$o.txt"; echo "- $p/cool_$o.txt"; echo "- $p/stat3_time_$o.txt"
        done
        echo "- flo2_[0-9]*"; echo "- nod2_[0-9]*"   # start field and sets of other directories
    fi
    echo "+ */"
    echo "+ *"
} > "$F"

[ -z "$runs" ] || { echo "run directories (latest set):"; echo "$runs" | sed 's/^/  /'; }
mkdir -p "$LOCAL"
src=()
for c in "${cases[@]}"; do
    s="$REMOTE/./$c/"
    [ ${#src[@]} -eq 0 ] && src+=("$HOST:$s") || src+=(":$s")
done
rc=0
# --update: a local file newer than the remote one (a deck edited on Tank, not yet uploaded) is kept;
# without it the C193b job-1 deck edits were replaced by the uploaded smoke-era copies (2026-10-19)
if [ ${#HOSTS[@]} -le 1 ] || [ ${#DRY[@]} -gt 0 ]; then
rsync -rlt -R --update -e "${SSH[*]}" --filter="merge $F" --prune-empty-dirs --partial-dir=.rsync-partial \
    --info=progress2,name1,stats1 -h "${DRY[@]}" "${src[@]}" "$LOCAL/" || rc=$?
[ $rc -eq 0 ] || [ $rc -eq 24 ] || exit $rc       # 24: a file vanished (a running job)
else
# one rsync stream gets ~17 MB/s from BSC on any node, four in parallel ~60 MB/s (2026-10-26): list what
# the single rsync would fetch (same filter and --update), split it by size over the hosts, fetch in parallel
rsync -rlt -R --update -e "${SSH[*]}" --filter="merge $F" --prune-empty-dirs --dry-run -i --out-format='%i %l %n' \
    "${src[@]}" "$LOCAL/" | awk '$1 ~ /^>f/' | cut -d' ' -f2- > "$L/all" || rc=$?
[ $rc -eq 0 ] || [ $rc -eq 24 ] || exit $rc
sort -rn "$L/all" | awk -v n=${#HOSTS[@]} -v d="$L" '{ b = 0; for (i = 1; i < n; i++) if (s[i] < s[b]) b = i
    s[b] += $1; t += $1; sub(/^[0-9]+ /, ""); print > (d "/list" b) }
    END { printf "%d files, %.2f GB over %d streams\n", NR, t/1e9, n > "/dev/stderr"; print t > (d "/total") }'
t0=$SECONDS; pids=()
for i in "${!HOSTS[@]}"; do
    [ -s "$L/list$i" ] || continue
    h=${HOSTS[$i]}
    ( rsync -lt --update -e "${SSH[*]}" --files-from="$L/list$i" --partial-dir=.rsync-partial --info=name1 \
        "$h:$REMOTE/" "$LOCAL/" 2>&1 | sed -u "s/^/[$h] /"; exit ${PIPESTATUS[0]} ) &
    pids+=($!)
done
for p in "${pids[@]}"; do r=0; wait $p || r=$?; [ $r -eq 0 ] || [ $r -eq 24 ] || rc=$r; done
[ -s "$L/total" ] && awk -v t=$((SECONDS - t0)) '{ printf "%.2f GB in %d s: %.1f MB/s\n", $1/1e9, t, $1/1e6/(t>0?t:1) }' "$L/total"
[ $rc -eq 0 ] || exit $rc
fi
for c in "${cases[@]}"; do echo "into $LOCAL/$c"; done
