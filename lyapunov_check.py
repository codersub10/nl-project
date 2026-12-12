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

def compute_lyapunov(dt=0.01, transient_steps=2000, measure_steps=20000, d0=1e-8):
    state = np.array([1.0, 1.0, 1.0])
    for _ in range(transient_steps):
        state = rk4_step(lorenz_deriv, state, dt)

    perturbed = state + np.array([d0, 0.0, 0.0])

    lyap_sum = 0.0
    estimations = []

    for step in range(1, measure_steps+1):
        state = rk4_step(lorenz_deriv, state, dt)
        perturbed = rk4_step(lorenz_deriv, perturbed, dt)

        diff = perturbed - state
        dist = np.linalg.norm(diff)

        lyap_sum += np.log(dist/d0)
        estimations.append(lyap_sum / (step * dt))

        perturbed = state + (diff / dist) * d0

    return estimations[-1], estimations

lyapunov, estimates_over_time = compute_lyapunov(dt=0.01, measure_steps=20000)
print(f"Estimated Maximal Lyapunov Exponent: {lyapunov}")
print(f"Reference: 0.9056")

time_axis = np.arange(1, len(estimates_over_time)+1) * 0.01
plt.figure(figsize=(8, 4.5))
plt.plot(time_axis, estimates_over_time, lw=1.2, color='#1f77b4', label='RK4 Estimate $\lambda_1(t)$')
plt.axhline(0.9056, color='#d62728', linestyle='--', lw=1.2, label='Theoretical Benchmark (0.9056)')
plt.title("Convergence of Maximal Lyapunov Exponent (Single Lorenz Node)")
plt.xlabel("Integration Time (s)")
plt.ylabel("$\lambda_1$ (bits/s)")
plt.ylim(0.5, 1.3)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("lyapunov_convergence.png", dpi=300)
plt.show()