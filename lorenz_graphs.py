import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def lorenz_deriv(state, sigma=10.0, rho=28.0, beta=8.0/3.0):
    x, y, z = state
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    return np.array([dx, dy, dz])

def rk4_step(func, state, dt):
    k1 = func(state)
    k2 = func(state + 0.5 * dt * k1)
    k3 = func(state + 0.5 * dt * k2)
    k4 = func(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

def simulate_lorenz(initial_state, dt=0.01, t_max=50.0):
    num_steps = int(t_max / dt)
    trajectory = np.zeros((num_steps, 3))
    trajectory[0] = initial_state
    
    for i in range(1, num_steps):
        trajectory[i] = rk4_step(lorenz_deriv, trajectory[i - 1], dt)
    return trajectory

init_state = np.array([1.0, 1.0, 1.0])
dt_main = 0.01
traj = simulate_lorenz(init_state, dt=dt_main, t_max=50.0)

traj_fine = simulate_lorenz(init_state, dt=0.0005, t_max=5.0)
traj_coarse = simulate_lorenz(init_state, dt=dt_main, t_max=5.0)

max_error = np.max(np.abs(traj_coarse - traj_fine[::20]))
print(f"Max numerical error at t=5.0 (dt=0.01 vs dt=0.0005): {max_error:.2e}")

fig = plt.figure(figsize=(12, 5))

ax1 = fig.add_subplot(1, 2, 1, projection='3d')
ax1.plot(traj[:, 0], traj[:, 1], traj[:, 2], lw=0.6, color='#1f77b4')
ax1.set_title("Single Lorenz Attractor (RK4, dt=0.01)")
ax1.set_xlabel("X")
ax1.set_ylabel("Y")
ax1.set_zlabel("Z")

ax2 = fig.add_subplot(1, 2, 2)
time_axis = np.arange(len(traj)) * dt_main
ax2.plot(time_axis[:2000], traj[:2000, 0], lw=1.0, color='#d62728')
ax2.set_title("X(t) Two-Lobe Switching Dynamics")
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("X(t)")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("day1_lorenz_verification.png", dpi=300)
plt.show()