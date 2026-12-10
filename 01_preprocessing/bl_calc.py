import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from functions import *

set_mpl_params(1)

casename = 'test_freestream_contrac2'
output_dir = f'cases/{casename}'

#read case properties
case = read_case(output_dir)
vin = case['bcs']['vin']
Toin = case['bcs']['Toin']
Poin = case['bcs']['Poin']

#read gas properties
cp = case['gas']['cp']
mu_ref = case['gas']['mu_ref']
gamma = case['gas']['gamma']

R_gas = cp*(1-(1/gamma))
ro_ref = Poin/(R_gas*Toin)
gm1 = gamma -1
nu_ref = mu_ref/ro_ref

#read grid properties
blk = read_grid(f'cases/{casename}')

def blasius_ode(eta, y):
    f, f_prime, f_double_prime = y
    return np.array([f_prime, f_double_prime, -0.5 * f * f_double_prime])

def boundary_conditions(shooting_guess):
    y0 = [0, 0, shooting_guess]
    eta_span = (0, 10)
    solution = solve_ivp(blasius_ode, eta_span, y0, method='RK45', rtol=1e-8, atol=1e-8)
    f_prime_at_eta_max = solution.y[1, -1]
    return f_prime_at_eta_max - 1  # We want f'(∞) = 1

# Initial guess for f''(0)
initial_guess = 0.332057
tolerance = 1e-8
max_iterations = 100
optimal_guess = initial_guess

for _ in range(max_iterations):
    error = boundary_conditions(optimal_guess)
    if abs(error) < tolerance:
        break
    optimal_guess -= error * 0.1  # Adjust the guess

# Solve the ODE with the optimal initial condition
y0 = [0, 0, optimal_guess]
eta_span = (0, 10)
eta_eval = np.linspace(0, 10, 1000)
solution = solve_ivp(blasius_ode, eta_span, y0, t_eval=eta_eval, method='RK45', rtol=1e-8, atol=1e-8)

# Extract the results
eta = solution.t
f = solution.y[0]
f_prime = solution.y[1]

# Calculate Blasius the momentum thickness
momentum_thickness = np.trapz(f_prime * (1 - f_prime), eta)

# set a desired momentum thickness
momentum_thickness_desired = 0.005

# scale blasius solution to desired momentum thickness and U_inf
y_vals = eta*(momentum_thickness_desired/momentum_thickness)
velocity_vals = f_prime * vin

# define grid data
grid_y = blk[0]['y'][0,:]

# Interpolate velocity_vals onto grid_y
interpolated_velocity = np.interp(grid_y, y_vals, velocity_vals)

# Plot the interpolated results
plt.figure(figsize=(6, 6))  # Make the figure square
plt.plot(interpolated_velocity, grid_y)
plt.xlabel("velocity")
plt.ylabel("grid y")
plt.show()

# Calculate the momentum thickness
momentum_thickness = np.trapz((interpolated_velocity/vin)* (1 - interpolated_velocity/vin), grid_y)
print(f"Momentum thickness (θ): {momentum_thickness}")

u = interpolated_velocity
vstarsq = (u/np.sqrt(cp*Toin))**2

M = np.sqrt((vstarsq)/(gm1*(1-0.5*vstarsq)))
p = Poin*(1+0.5*gm1*M**2)**(-gamma/gm1)

with open(f'{output_dir}/inlet_bl.txt', 'w', encoding="ascii") as fidfree:
    fidfree.write(f"{int(len(grid_y))}\r\n")
    for i in range(len(grid_y)):
        fidfree.write(f"{grid_y[i]:20.16} {interpolated_velocity[i]:20.16e} {p[i]:20.16e}\r\n")