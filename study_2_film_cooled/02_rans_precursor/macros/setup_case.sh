#!/bin/bash
# Build a STAR-CCM+ case from scratch (setup doc steps 2-10), save it, do not run.
#
# Usage: macros/setup_case.sh <case> [maxSteps] [np]
#   case      rans_5M | rans_10M | rans_20M | rans_50M
#   maxSteps  default 5000 for rans_5M, 8000 otherwise
#   np        default 16
# Mesh:  meshing/coarsning/data/<case>.cgns
# Sim:   /mnt/Tank/STARCCM/film_cooling/<case>/<case>.sim   (overwritten)
# Notes: starccm/<case>/setup.log and the *.txt read-backs
set -e
CASE=${1:?usage: setup_case.sh <case> [maxSteps] [np]}
STEPS=${2:-$([ "$CASE" = rans_5M ] && echo 5000 || echo 8000)}
NP=${3:-16}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
MESH=$REPO/meshing/coarsning/data/$CASE.cgns
TANK=/mnt/Tank/STARCCM/film_cooling/$CASE
NOTES=$REPO/starccm/$CASE
mkdir -p "$TANK" "$NOTES"
"$HERE/check.sh" >/dev/null
M=$HERE
"$HERE/starbatch.sh" -batch \
  $M/Import.java,$M/JoinAndGroup.java,$M/Periodic.java,$M/Physics.java,$M/Boundaries.java,$M/Solver.java,$M/Reports.java,$M/MeshCheck.java,$M/Scenes.java,$M/Inspect.java \
  -new -np "$NP" \
  -jvmargs "-Dmesh=$MESH -Dsim=$TANK/$CASE.sim -DmaxSteps=$STEPS" \
  > "$NOTES/setup.log"
