
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from scipy.stats import kendalltau

def coupled_lorenz_deriv(state, L, epsilon, sigma=10.0, rho=28.0, beta=8.0/3.0):
    x = state[:, 0]
    y = state[:, 1]
    z = state[:, 2]

    coupling_x = -epsilon * (L @ x)
    
    dx = sigma * (y - x) + coupling_x
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    
    return np.column_stack((dx, dy, dz))

def rk4_step_network(state, L, epsilon, dt):
    k1 = coupled_lorenz_deriv(state, L, epsilon)
    k2 = coupled_lorenz_deriv(state + 0.5 * dt * k1, L, epsilon)
    k3 = coupled_lorenz_deriv(state + 0.5 * dt * k2, L, epsilon)
    k4 = coupled_lorenz_deriv(state + dt * k3, L, epsilon)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

def compute_sync_error(trajectory):
    mean_state = np.mean(trajectory, axis=1, keepdims=True)
    node_deviations = np.linalg.norm(trajectory - mean_state, axis=2)
    return np.mean(node_deviations, axis=1) / 15.0

def run_network_sim(N=50, k_neighbors=4, e_start=0.0, e_end=25.0, dt=0.01, t_max=100.0, seed=42, p=0.0, scale_free=False, noise_level=0.05):
    rng = np.random.default_rng(seed=seed)
    epsilon = e_start
    
    G = nx.watts_strogatz_graph(n=N, k=k_neighbors, p=p, seed=seed)
    # G = nx.watts_strogatz_graph(n=N, k=k_neighbors, p=0.0, seed=seed)

    if scale_free:
        G = nx.barabasi_albert_graph(n=50, m=2, seed=seed)
        dt = 0.001

    L = nx.laplacian_matrix(G).toarray().astype(float)

    init_state = rng.uniform(-10.0, 10.0, size=(N, 3))
    init_state[:, 2] += 25.0  # Shift Z near attractor center
    
    num_steps = int(t_max / dt)
    epsilon_history = np.zeros(num_steps)
    trajectory = np.zeros((num_steps, N, 3))
    trajectory[0] = init_state
    
    for t in range(1, num_steps):
        epsilon += (e_end-e_start)*(1/num_steps)
        noise = np.array(noise_level * np.sqrt(dt) * rng.normal(0.0, 1.0, size=trajectory[t].shape))

        trajectory[t] = rk4_step_network(trajectory[t - 1], L, epsilon, dt) + noise
        epsilon_history[t] = epsilon
    sync_error = compute_sync_error(trajectory)
    return trajectory, sync_error, epsilon_history

def find_collapse_time(time, error):
    for i in range(len(error)):
        if error[i] <= 0.05:
            return time[i]
    return None

from scipy.stats import kendalltau
import numpy as np

def find_kendall_tau(t_c, indicator, K, t_axis, tau_thresh=0.8, M=20, burn_in=15.0):
    streak = 0
    for i in range(K, len(indicator)):
        if t_c is not None and t_axis[i] >= t_c:
            break

        if t_axis[i] < burn_in:
            continue

        window = indicator[i - K : i]
        # Skip flat/NaN windows (e.g., after exact synchronization)
        if np.any(np.isnan(window)) or np.var(window) == 0:
            streak = 0
            continue

        tau, p_val = kendalltau(np.arange(K), window)

        if tau > tau_thresh and p_val < 0.05:
            streak += 1
            if streak >= M:
                return t_axis[i]
        else:
            streak = 0

    return None