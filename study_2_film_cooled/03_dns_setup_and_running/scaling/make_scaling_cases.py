"""Generate MN5 scaling cases for 4dns_cpu_scaling.f90.

Each case is scaling_<niproc>_<k>: decomposition niproc x niproc/8 x niproc/8,
k^3 points per rank, global grid niproc*k x (niproc/8)*k x (niproc/8)*k. The
grid is built inside the solver, so a run needs only input_cpu.txt,
freestream.txt and the SLURM script. Each repeat runs in its own run<r>/
directory so the repeats can be averaged afterwards.

Usage:
    python3 make_scaling_cases.py --phase1            # Phase 1 shakedown set -> ../phase1
    python3 make_scaling_cases.py --nsteps 100        # full matrix -> ../cases
    python3 make_scaling_cases.py --nsteps 100 --cost 6e-6 --setup 90
                                                      # walltimes from Phase 1 numbers
    python3 make_scaling_cases.py --test              # small local case -> ../cases/test_local

Every mode prints the node-hour estimate for what it wrote.
"""
import argparse
import math
import os

# ---- matrix -----------------------------------------------------------------
NIPROC = [24, 48, 64, 80, 96, 104]
KERNELS = [32, 48, 64, 80, 96]
NREPEAT = 3

# Phase 1: (niproc, k, qos, nsteps, repeats)
PHASE1 = [(24, 32, 'gp_debug', 300, 1),
          (24, 96, 'gp_debug', 300, 1),
          (104, 32, 'gp_ehpc', 300, 1)]

# ---- MN5 GPP ----------------------------------------------------------------
CORES_PER_NODE = 112
ACCOUNT = 'YOUR_ACCOUNT'
QOS = 'gp_ehpc'
QOS_MAX_SEC = {'gp_debug': 2 * 3600, 'gp_ehpc': 72 * 3600}
ROOT_MN5 = '/gpfs/scratch/PROJECT/USER/scaling_4dns'
BINARY = ROOT_MN5 + '/bin/4dns_scaling'

# Walltime model: core-seconds per cell-step (default: ARCHER2 3DNS sheet,
# about 5.3e-6) times a safety factor, plus a start-up allowance. Pass the
# Phase 1 numbers with --cost and --setup.
DEFAULT_COST = 5.3e-6
DEFAULT_SETUP = 300.0
SAFETY = 2.0
MIN_SEC = 1800   # jobs are charged for time used, not the limit

# ---- flow (from the ARCHER2 3DNS flat-plate scaling case) ---------------------
TOIN, POIN, PEXIT, VREF = 300.0, 80000.0, 76596.22661856383, 86.28119403696513
ALPHA, CHORD, ATURB, LTURB, ILENGTH, IFRAD, OMEGA = 0.0, 1.0, -1.0, 0.019387983384116025, 500, 0, 0.0
GAM, CP, MU_REF, TREF, MU_S, PR = 1.4, 1005, 0.002, 273.0, 110.4, 0.72
SPAN, FEXPAN = 0.2326558006093923, 1.0
CFL, SF = 1.0, 0.05


def est_sec(k, nsteps, cost, setup):
    """Expected run time in seconds (no safety factor)."""
    return nsteps * cost * k ** 3 + setup


def walltime(k, nsteps, cost, setup, qos):
    sec = max(SAFETY * est_sec(k, nsteps, cost, setup), MIN_SEC)
    sec = min(int(math.ceil(sec / 60.0)) * 60, QOS_MAX_SEC[qos])
    return f'{sec // 3600:02d}:{(sec % 3600) // 60:02d}:00'


def write_input(path, ni, nj, nk, nip, njp, nkp, nsteps):
    with open(os.path.join(path, 'input_cpu.txt'), 'w', encoding='ascii') as f:
        f.write('1\n')                                   # blocks
        f.write(f'{ni} {nj} {nk}\n')
        f.write(f'{nip} {njp} {nkp}\n')
        f.write('1 2 3 6\n')                             # inlet, exit, wall, freestream; k periodic
        f.write('0\n')                                   # corners
        f.write(f'{nsteps} 1000000 1000000\n')          # no writes inside the timed loop
        f.write(f'{CFL} {SF} 1 0 0 0 0\n')               # cfl sf ifsplit ifsat if_LES if_imb if_tip
        f.write(f'{TOIN} {POIN} {PEXIT} {VREF} {ALPHA} {CHORD} {ATURB} {LTURB} {ILENGTH} {IFRAD} {OMEGA}\n')
        f.write(f'{GAM} {CP} {MU_REF} {TREF} {MU_S} {PR}\n')
        f.write(f'{SPAN} {FEXPAN}\n')
        f.write('0 0\n')                                 # irestart istats
        f.write('1\n1\n1\n')                             # one inlet group, block 1
        f.write('0 0 0 0.0 0.0\n')                       # no stability mode
        f.write('1 100000.0 -1.0\n')                     # ilam rex Twall (adiabatic)


def write_freestream(path):
    with open(os.path.join(path, 'freestream.txt'), 'w', encoding='ascii') as f:
        f.write('2\n')
        f.write(f'0.0 {VREF} {PEXIT}\n')
        f.write(f'{CHORD} {VREF} {PEXIT}\n')


def write_slurm(path, name, ntasks, wall, qos):
    nodes = math.ceil(ntasks / CORES_PER_NODE)
    with open(os.path.join(path, 'submit_mn5.slurm'), 'w', encoding='ascii', newline='\n') as f:
        f.write(f'''#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --account={ACCOUNT}
#SBATCH --qos={qos}
#SBATCH --nodes={nodes}
#SBATCH --ntasks={ntasks}
#SBATCH --ntasks-per-node={CORES_PER_NODE}
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --time={wall}
#SBATCH --output=4dns_%j.out
#SBATCH --error=4dns_%j.err

module purge
module load compenv-gpp/gnu12.3.0-ompi

export UCX_TLS=self,sm,dc_mlx5
export OMPI_MCA_io=romio321
export OMPI_MCA_pml=ucx
export OMP_NUM_THREADS=1
ulimit -s unlimited

cd "$SLURM_SUBMIT_DIR"
echo "job=$SLURM_JOB_ID nodes=$SLURM_JOB_NUM_NODES ntasks=$SLURM_NTASKS nodelist=$SLURM_JOB_NODELIST"
date
srun --distribution=block:block --cpu-bind=cores {BINARY}
date
''')


def make_case(root, nip, k, nrepeat, nsteps, cost, setup, qos):
    njp = nkp = nip // 8
    ni, nj, nk = nip * k, njp * k, nkp * k
    ntasks = nip * njp * nkp
    nodes = math.ceil(ntasks / CORES_PER_NODE)
    case = f'scaling_{nip}_{k}'
    wall = walltime(k, nsteps, cost, setup, qos)
    for r in range(1, nrepeat + 1):
        path = os.path.join(root, case, f'run{r}')
        os.makedirs(path, exist_ok=True)
        write_input(path, ni, nj, nk, nip, njp, nkp, nsteps)
        write_freestream(path)
        write_slurm(path, f'{case}_r{r}', ntasks, wall, qos)
    node_h = nodes * est_sec(k, nsteps, cost, setup) / 3600.0 * nrepeat
    return dict(case=case, ni=ni, nj=nj, nk=nk, ntasks=ntasks, nodes=nodes,
                wall=wall, qos=qos, nsteps=nsteps, nrepeat=nrepeat, node_h=node_h)


def write_tables(root, rows):
    with open(os.path.join(root, 'submit_all.sh'), 'w', encoding='ascii', newline='\n') as f:
        f.write('#!/bin/bash\n'
                '# Submit every repeat of every case below this directory.\n'
                '# Optional argument: a niproc, to submit one row only (e.g. ./submit_all.sh 48).\n'
                'cd "$(dirname "$0")"\n'
                'for d in scaling_${1:-*}_*/run*/; do\n'
                '    (cd "$d" && echo "$d $(sbatch --parsable submit_mn5.slurm)")\n'
                'done | tee -a submitted_jobs.txt\n')
    os.chmod(os.path.join(root, 'submit_all.sh'), 0o755)
    total = sum(r['node_h'] for r in rows)
    with open(os.path.join(root, 'case_table.txt'), 'w', encoding='ascii') as f:
        f.write('case ni nj nk nijk ntasks nodes qos nsteps repeats walltime est_node_h\n')
        for r in rows:
            f.write(f"{r['case']} {r['ni']} {r['nj']} {r['nk']} {r['ni'] * r['nj'] * r['nk']} "
                    f"{r['ntasks']} {r['nodes']} {r['qos']} {r['nsteps']} {r['nrepeat']} "
                    f"{r['wall']} {r['node_h']:.1f}\n")
        f.write(f'# total estimated node-hours: {total:.0f}\n')
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', action='store_true', help='one small local case')
    ap.add_argument('--phase1', action='store_true', help='Phase 1 shakedown set')
    ap.add_argument('--nsteps', type=int, help='steps per run for the full matrix')
    ap.add_argument('--cost', type=float, default=DEFAULT_COST,
                    help='core-seconds per cell-step for the walltime model')
    ap.add_argument('--setup', type=float, default=DEFAULT_SETUP,
                    help='start-up seconds per run for the walltime model')
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))

    if args.test:
        # Small shakedown case for the workstation. Each rank still gets more
        # than 10 points in k, which the k-derivatives need.
        path = os.path.join(here, '..', 'cases', 'test_local')
        os.makedirs(path, exist_ok=True)
        write_input(path, 256, 64, 32, 4, 2, 2, 50)
        write_freestream(path)
        print('wrote', os.path.normpath(path), '(256x64x32 on 4x2x2 = 16 ranks, 50 steps)')
        return

    if args.phase1:
        root = os.path.join(here, '..', 'phase1')
        rows = [make_case(root, nip, k, rep, ns, args.cost, args.setup, qos)
                for nip, k, qos, ns, rep in PHASE1]
    else:
        if args.nsteps is None:
            ap.error('--nsteps is required for the full matrix')
        root = os.path.join(here, '..', 'cases')
        rows = [make_case(root, nip, k, NREPEAT, args.nsteps, args.cost, args.setup, QOS)
                for nip in NIPROC for k in KERNELS]
    total = write_tables(root, rows)
    print(f'wrote {len(rows)} cases into {os.path.normpath(root)}; '
          f'estimated {total:.0f} node-hours (cost {args.cost:g}, set-up {args.setup:g} s)')


if __name__ == '__main__':
    main()
