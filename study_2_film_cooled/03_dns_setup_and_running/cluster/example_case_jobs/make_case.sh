#!/bin/bash
# C50b_BR15: C50_BR15 on the patched mesh rans_50M_Lm25b (no interface spacing jumps, see
# meshing/patching/log.md), started from the STAR RANS
# rans_50M_Lm25b_BR15_FST_ZPG on the same mesh (/mnt/Tank/DNS/meshes/rans_50M_Lm25b.cgns).
# Solver: solver/4dns_cpu_eff_tke.f90 (statistics, samplers, regions, snapshots;
# solver/stats_design.md). Small set-up files are copied here (committed); grid, restart and
# run files live on Tank.
#
#   ./make_case.sh deck              1. deck + grid on Tank (5 CSD3 nodes, 344 ranks)
#   ./make_case.sh init  SIM.sim     2. vertex export from the converged sim (8 cores), then the
#                                       4DNS start field (flo2_<n>, nod2_<n>, time.txt) on Tank
#   ./make_case.sh tke               3. statistics inputs (samplers, regions, volumes, stat3.txt)
#                                       and the region reference mean from the start field
#   ./make_case.sh smoke             4. smoke/: 500 steps on the production decomposition with
#                                       every output on at short intervals
#   ./make_case.sh pack              5. C50b_BR15.tar.gz on Tank for CSD3
#
# Job sequence (master_plan.md stage 6): job 1 inflow + coolant turbulence off, istats 0
# (input_cpu.txt); job 2 on, the inflow box (input_cpu_job2.txt); coolant turbulence after that
# (amplitude to decide from job 1, Q-6a); istats 3 from the end of the 2-FT flush.
# p0_cool 80636.2 Pa abs = STAR 4040 Pa gauge + 76596.2 (the converged RANS value).
set -e
TANK=/mnt/Tank/DNS/film_cooling/C50b_BR15
MESH=/mnt/Tank/DNS/meshes/rans_50M_Lm25b.cgns
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
SOLVER=4dns_cpu_eff_tke.f90
DT=1.914e-8            # measured in the CSD3 smoke test (C50: 1.747e-8 locally, 1.90e-8 on CSD3)
case ${1:?deck|init|tke|smoke|pack} in
deck)
    mkdir -p "$TANK"
    python3 "$REPO/dns/python/make_dns_case.py" "$MESH" "$TANK" \
        --ranks 380 --machine csd3 --account YOUR_ACCOUNT --hours 12 \
        --p0-cool 80636.2 --irestart 1 \
        --nsteps 2000000 --nwrite 5000 --slice-interval 500 --binary ./4dns | tee "$HERE/make_case.log"
    for f in case_info.json freestream.txt inlet_bl.txt input_cpu.txt probe.txt slices.txt submit.sh tip_topology.txt; do
        cp "$TANK/$f" "$HERE/"
    done
    ;;
init)
    SIM=${2:?converged STAR sim}
    mkdir -p "$TANK/rans_init"
    "$REPO/starccm/macros/starbatch.sh" -batch "$REPO/starccm/macros/ExportVertices.java" -np 8 \
        -jvmargs "-Xmx24g -Dout=$TANK/rans_init/vertices.csv" "$SIM" > "$TANK/rans_init/export.log" 2>&1
    grep EXPORT "$TANK/rans_init/export.log" | tee "$HERE/init.log"
    python3 "$REPO/dns/python/rans_to_dns.py" "$TANK" "$TANK/rans_init/vertices.csv" | tee -a "$HERE/init.log"
    ;;
tke)
    # snapshots off until the final 4 flow-throughs (t_start set then, see README_UPLOAD)
    python3 "$REPO/dns/python/make_tke_inputs.py" "$TANK" --dt $DT --t-start 1e30 | tee "$HERE/tke_inputs.log"
    python3 "$REPO/dns/python/make_tke_ref.py" "$TANK" --init | tee -a "$HERE/tke_inputs.log"
    cp "$TANK"/{samplers.txt,regions.txt,volumes.txt,stat3.txt,tke_inputs.json} "$HERE/"
    ;;
smoke)
    S=$TANK/smoke
    rm -rf "$S"; mkdir -p "$S"
    cd "$S"
    for f in "$TANK"/grid_* "$TANK"/flo2_* "$TANK"/nod2_* "$TANK"/samp_points_*.bin "$TANK"/tkeref_* "$TANK"/inflow_turb.dat; do
        ln -s "../$(basename "$f")" .
    done
    cp "$TANK"/{case_info.json,freestream.txt,inlet_bl.txt,probe.txt,slices.txt,tip_topology.txt,time.txt} .
    # 500 steps, restart sets at 250 and 500, istats 3 every 10 steps
    sed '258s/.*/500 250 1000000000 0 0/; 263s/.*/1 3 10/' "$TANK/input_cpu.txt" > input_cpu.txt
    # every output at short intervals: probes 10, planes 50, snapshot 250 (from t = 0),
    # regions 20, a stat3 batch every 250 steps of sampled time
    awk 'NR==1{print; next} {$2 = ($1=="probes"||$1=="bl_m2p3") ? 10 : 50; print}' "$TANK/samplers.txt" > samplers.txt
    cp "$TANK/regions.txt" .
    awk 'NR==2{$2 = 250; $3 = "0.0"} {print}' "$TANK/volumes.txt" > volumes.txt
    python3 -c "print('%.10e' % (250 * $DT))" > stat3.txt
    sed 's/^#SBATCH -J 4dns$/#SBATCH -J 4dns_smoke/; s/^#SBATCH --time=12:00:00$/#SBATCH --time=01:00:00/;
         s/^export DNS_WALLTIME=41472$/export DNS_WALLTIME=3000/; s#^srun ./4dns$#srun ../4dns#' "$TANK/submit.sh" > submit.sh
    sed -i 's/^# stop cleanly .*/# smoke test: stop cleanly after 50 min at the latest/' submit.sh
    chmod +x submit.sh
    grep -n "^#SBATCH\|DNS_WALLTIME\|srun" submit.sh
    sed -n '258p;263p' input_cpu.txt
    ;;
pack)
    cp "$REPO/solver/$SOLVER" "$TANK/"
    sed "s/^SRC=\${1:-4dns_cpu.f90}$/SRC=\${1:-$SOLVER}/; s#uses 4dns_cpu.f90 next to this script#uses $SOLVER next to this script#" \
        "$REPO/dns/cases/C50_BR15/build_csd3.sh" > "$TANK/build_csd3.sh"
    chmod +x "$TANK/build_csd3.sh"
    cp "$HERE/README_UPLOAD.txt" "$TANK/"
    cd "$(dirname "$TANK")"
    N=$(basename "$TANK")
    FILES=$(cd "$N" && ls -d $SOLVER build_csd3.sh submit.sh README_UPLOAD.txt input_cpu.txt input_cpu_job2.txt \
        inflow_turb.dat grid_* flo2_[0-9]* nod2_[0-9]* time.txt case_info.json freestream.txt inlet_bl.txt \
        probe.txt slices.txt tip_topology.txt samplers.txt samp_points_*.bin regions.txt volumes.txt \
        stat3.txt tke_inputs.json tkeref_* smoke | sed "s#^#$N/#")
    tar cf - $FILES | pigz -p 8 > "$N.tar.gz"
    md5sum "$N.tar.gz" > "$N.tar.gz.md5"
    ls -la "$N.tar.gz"; cat "$N.tar.gz.md5"
    ;;
esac
