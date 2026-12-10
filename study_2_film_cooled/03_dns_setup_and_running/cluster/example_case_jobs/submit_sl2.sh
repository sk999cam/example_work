#!/bin/bash
#SBATCH -J 4dns
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p icelake
#SBATCH --nodes=19
#SBATCH --ntasks=1380
#SBATCH --ntasks-per-node=76
#SBATCH --time=24:00:00
#SBATCH -o 4dns_%j.out
#SBATCH -e 4dns_%j.err

module purge
module load rhel8/default-icl
ulimit -s unlimited
# stop cleanly 5184 s before the limit (final restart + statistics)
export DNS_WALLTIME=81216
srun ./4dns
