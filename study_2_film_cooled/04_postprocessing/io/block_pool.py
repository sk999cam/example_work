#!/usr/bin/env python3
"""Per-block (or per-file) worker pool with a memory budget, for the *_p.py / *_pf.py scripts
(speed_up_postprocessing.md, sections 2 and 4).

    for key, res in block_pool.run(work, jobs, cost, nw=3):    # jobs: [(key, args)], cost(key) bytes
        ...                                                     # results in completion order

Integrity first, then speed:
  - every job runs in its own fresh (spawned) process: its memory goes back to the OS when it
    ends, so nothing (heap fragmentation, cached arrays, figures) carries over between blocks;
  - a job starts only if the memory available now covers the estimated peak of every running job
    (counted in full, as if each were already at its peak) plus its own, plus a reserve. Jobs
    already running are not credited with memory they have not used yet: conservative on purpose;
  - a job whose estimate cannot fit even alone waits for memory (other programs may finish) and
    then stops the run with a message, before it is started, rather than drive the machine into swap;
  - while jobs run, available memory below FLOOR kills the workers and stops the run (an estimate
    that was wrong must not take the machine down);
  - each job reports its peak RSS; a peak above its estimate is printed, so cost models stay honest.
Jobs start largest cost first (LPT), so the largest block does not start last and set the wall time.
Threads: each worker gets `threads` Numba threads (default: physical cores // nw), so nw x threads
does not oversubscribe the cores, and 1 BLAS thread (reproducible results, see run()).
"""
import ctypes, gc, os, resource, sys, time
import multiprocessing as mp
import multiprocessing.connection

# numpy asks the kernel for transparent huge pages on every large array (madvise). On this
# workstation (THP enabled=always, defrag=madvise, memory fragmented after weeks up) each such
# request can stall in memory compaction: a new 43 MB array took 144-756 ms instead of ~50 ms,
# and tke_budget's budget_block on C50b block 7 took 91 s with it on and 26 s off (section 7).
# Off here for this process (numpy may already be imported) and, by the env var, for the workers.
os.environ['NUMPY_MADVISE_HUGEPAGE'] = '0'
try:
    import numpy.core.multiarray as _ma
    _ma._set_madvise_hugepage(False)
except (ImportError, AttributeError):
    pass

GB = 1 << 30
RESERVE = 8 * GB          # left for the OS, page cache and other users (STAR-CCM+, other sessions)
FLOOR = 2 * GB            # below this while running: stop
WAIT_MAX = 1800.0         # s to wait for memory for a job that does not fit even alone


def mem_available():
    """MemAvailable of /proc/meminfo (bytes): what can be allocated without swapping."""
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('no MemAvailable in /proc/meminfo')


def free():
    """Release memory now: gc.collect() clears reference cycles (matplotlib figures, closures);
    malloc_trim hands freed heap pages back to the OS (numpy's large arrays are mmapped and go back
    at del already, small ones stay in glibc's heap otherwise). del of the arrays is what frees them."""
    gc.collect()
    try:
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except (OSError, AttributeError):
        pass


def physical_cores():
    try:
        import psutil
        return psutil.cpu_count(logical=False) or os.cpu_count()
    except ImportError:
        return os.cpu_count()


def default_nw(path):
    """Jobs at once by where path is stored (section 7): /mnt/Elements-like fuse/USB disks 1
    (~10 MB/s, parallel reads only seek); a rotating disk 3 (Tank, RAID1: 2 readers reach its
    ~430 MB/s, a third computes meanwhile); SSD / network / parallel file systems: the physical
    cores (the memory budget still limits them)."""
    try:
        import psutil
        path = os.path.realpath(path)
        mnt = max((p for p in psutil.disk_partitions(all=True) if path.startswith(p.mountpoint)),
                  key=lambda p: len(p.mountpoint))
        if mnt.fstype in ('fuseblk', 'ntfs', 'ntfs3', 'vfat', 'exfat'):
            return 1
        dev = os.path.basename(os.path.realpath(mnt.device))
        with open(f'/sys/class/block/{dev}/queue/rotational') as fh:
            if fh.read().strip() == '1':
                return 3
    except (OSError, ValueError, ImportError):
        return 1                                     # unknown: the safe choice
    return physical_cores()


def _init(threads):
    # BLAS takes its thread count from OPENBLAS_NUM_THREADS etc. (set in run() before the workers
    # start); threadpoolctl is not used: its version here fails on this numpy's openblas64_
    import numpy.core.multiarray as ma
    ma._set_madvise_hugepage(False)                  # as at the top (the env var already did it)
    import numba
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))


def peak_rss():
    """Peak RSS of this process (bytes): VmHWM of /proc/self/status. Not ru_maxrss: Linux keeps
    that across exec, so a spawned worker reported the main process's size at the fork (3.36 GB
    for every small C50b block, section 7) instead of its own."""
    for line in open('/proc/self/status'):
        if line.startswith('VmHWM:'):
            return int(line.split()[1]) * 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def _child(conn, func, args, threads):
    """One job in its own process: (True, result, peak, seconds) or (False, traceback text)."""
    try:
        _init(threads)
        t0 = time.time()
        res = func(*args)
        free()
        conn.send((True, res, peak_rss(), time.time() - t0))
    except BaseException:
        import traceback
        conn.send((False, traceback.format_exc()))
    finally:
        conn.close()


def run(func, jobs, cost, nw=1, threads=None, mem_gb=None, reserve=RESERVE, log=print):
    """Run func(*args) for each (key, args) of jobs, each in its own process; yield (key, result)
    as they finish. cost(key): estimated peak bytes of that job's process. nw: most jobs at once;
    mem_gb: cap on the summed estimates (default: what is available at the start minus the reserve).
    A job that raises, or a worker that dies (e.g. killed for memory), stops the run: the other
    workers are killed and the error is raised here."""
    jobs = sorted(jobs, key=lambda j: -cost(j[0]))
    threads = threads or max(1, physical_cores() // nw)
    budget = mem_available() - reserve
    if mem_gb:
        budget = min(budget, mem_gb * GB)
    log(f'block_pool: {len(jobs)} jobs, up to {nw} at once x {threads} threads, memory budget '
        f'{budget / GB:.1f} GB (available {mem_available() / GB:.1f} GB - reserve {reserve / GB:.0f} GB), '
        f'largest job {cost(jobs[0][0]) / GB:.1f} GB')
    # the worker env is fixed before the processes start: BLAS reads it when numpy is imported.
    # BLAS on ONE thread: OpenBLAS rounds a product differently with its thread count (the old
    # tke_budget.py gives different P, eps, PD... with 1, 5 and 32 threads, section 7), so this
    # makes the results the same whatever nw and threads are, and equal to the old scripts run
    # with OPENBLAS_NUM_THREADS=1. The parallel work is in Numba (NUMBA_NUM_THREADS = threads);
    # BLAS only does the small face-row tensordots of fd_ops / fd_ops_f.
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[v] = '1'
    os.environ['NUMBA_NUM_THREADS'] = str(threads)
    # one spawned process per job (not a pool: ProcessPoolExecutor with max_tasks_per_child left
    # workers alive after an error in Python 3.11, section 7); spawn, not fork: a fresh interpreter,
    # nothing of this process's memory or threads inherited
    ctx = mp.get_context('spawn')
    running = {}                                     # connection -> (key, cost, process)
    pending = list(jobs)
    waited = 0.0
    try:
        while pending or running:
            held = sum(c for _, c, _ in running.values())
            for job in list(pending):
                if len(running) >= nw:
                    break
                c = cost(job[0])
                if held + c <= budget and mem_available() - held - c >= reserve:
                    rc, sc = ctx.Pipe(duplex=False)
                    p = ctx.Process(target=_child, args=(sc, func, job[1], threads), daemon=True)
                    p.start()
                    sc.close()
                    running[rc] = (job[0], c, p)
                    pending.remove(job)
                    held += c
                    waited = 0.0
            if not running:
                c = cost(pending[0][0])
                if waited == 0.0:
                    log(f'block_pool: job {pending[0][0]} needs {c / GB:.1f} GB, available '
                        f'{mem_available() / GB:.1f} GB - reserve {reserve / GB:.0f} GB: waiting for memory')
                if waited >= WAIT_MAX:
                    raise MemoryError(f'job {pending[0][0]} needs {c / GB:.1f} GB and only '
                                      f'{(mem_available() - reserve) / GB:.1f} GB has been free for '
                                      f'{WAIT_MAX:.0f} s: not started (free memory, or lower --nw/--mem-gb)')
                time.sleep(10.0)
                waited += 10.0
                continue
            ready = mp.connection.wait(list(running), timeout=1.0)
            if mem_available() < FLOOR:
                raise MemoryError(f'available memory {mem_available() / GB:.1f} GB < {FLOOR / GB:.0f} GB '
                                  f'while running {[k for k, _, _ in running.values()]}: stopped')
            for rc in ready:
                key, c, p = running.pop(rc)
                try:
                    msg = rc.recv()                  # before join: a large result fills the pipe
                except EOFError:
                    p.join()
                    raise RuntimeError(f'block_pool: worker for {key} died without a result '
                                       f'(exit code {p.exitcode}; -9 = killed, e.g. out of memory)')
                rc.close()
                p.join()
                if not msg[0]:
                    raise RuntimeError(f'block_pool: job {key} failed:\n{msg[1]}')
                _, res, peak, dt = msg
                flag = '' if peak <= c else f'  ** above the estimate {c / GB:.2f} GB **'
                log(f'block_pool: {key} done in {dt:.1f} s, peak {peak / GB:.2f} GB{flag}')
                yield key, res
    finally:
        for rc, (_, _, p) in running.items():        # an error or an abandoned generator
            if p.is_alive():
                p.kill()
            p.join()
            rc.close()
