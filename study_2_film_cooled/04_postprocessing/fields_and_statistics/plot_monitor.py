#!/usr/bin/env python3
"""Time histories from a 4DNS run's monitor_dns.dat: inlet, coolant and exit mass flows,
blowing ratio, mass imbalance and time step against t U/D.

    python3 plot_monitor.py RUN_DIR [--out FILE.png] [--ref-br 1.495]

monitor_dns.dat columns: nstep, time, dt, mdot_in, mdot_cool, mdot_out, (in + cool - out)/out.
BR = mdot_cool / (rho_inf U_inf pi D^2 / 4) = mdot_cool / 3.664e-3 kg/s (C50_BR15 freestream).
"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D, U = 7.75e-3, 86.2812
MDOT_BR1 = 3.664e-3

ap = argparse.ArgumentParser()
ap.add_argument('run')
ap.add_argument('--out', default=None)
ap.add_argument('--ref-br', type=float, default=1.495, help='RANS blowing ratio for reference')
a = ap.parse_args()
m = np.loadtxt(os.path.join(a.run, 'monitor_dns.dat'))
step, t, dt, mi, mc, mo, imb = m.T
tu = t * U / D
out = a.out or os.path.join(a.run, 'monitor_dns.png')

fig, ax = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
ax[0, 0].plot(tu, mi, label='inlet')
ax[0, 0].plot(tu, mo, label='exit')
ax[0, 0].set_ylabel('mass flow (kg/s)')
ax[0, 0].legend()
ax[0, 1].plot(tu, mc / MDOT_BR1, 'C3')
ax[0, 1].axhline(a.ref_br, color='k', ls='--', lw=0.8, label='RANS %.3f' % a.ref_br)
ax[0, 1].set_ylabel('BR = mdot_cool / 3.664e-3')
ax[0, 1].legend()
ax[1, 0].plot(tu, 100 * imb, 'C2')
ax[1, 0].set_ylabel('(in + cool - out) / out (%)  [leaves via top]')
ax[1, 1].plot(tu, dt * 1e9, 'C4')
ax[1, 1].set_ylabel('dt (ns)')
for x in ax[1]:
    x.set_xlabel('t U / D')
for x in ax.flat:
    x.grid(alpha=0.3)
fig.suptitle('%s: step %d, t U/D = %.2f, BR %.3f' % (os.path.abspath(a.run), step[-1], tu[-1], mc[-1] / MDOT_BR1),
             fontsize=10)
fig.tight_layout()
fig.savefig(out, dpi=110)
print('wrote', out)
print('last: step %d  t U/D %.3f  dt %.4e  in %.5f  cool %.5e (BR %.4f)  out %.5f  imbalance %.2f %%' % (
    step[-1], tu[-1], dt[-1], mi[-1], mc[-1], mc[-1] / MDOT_BR1, mo[-1], 100 * imb[-1]))
