#!/bin/bash
#SBATCH -J 4dns
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p icelake
#SBATCH --nodes=5
#SBATCH --ntasks=344
#SBATCH --ntasks-per-node=76
#SBATCH --time=12:00:00
#SBATCH -o 4dns_%j.out
#SBATCH -e 4dns_%j.err

module purge
module load rhel8/default-icl
ulimit -s unlimited
# stop cleanly 1728 s before the limit (final restart + statistics)
export DNS_WALLTIME=41472
srun ./4dns
