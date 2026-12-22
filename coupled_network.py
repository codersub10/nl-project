import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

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

#synchonization error, checking

def run_network_sim(N=50, k_neighbors=4, epsilon=0.5, dt=0.01, t_max=40.0, seed=42):
    rng = np.random.default_rng(seed)
    
    G = nx.watts_strogatz_graph(n=N, k=k_neighbors, p=0.150, seed=seed)
    # G = nx.watts_strogatz_graph(n=N, k=k_neighbors, p=0.0, seed=seed)
    L = nx.laplacian_matrix(G).toarray().astype(float)

    init_state = rng.uniform(-10.0, 10.0, size=(N, 3))
    init_state[:, 2] += 25.0  # Shift Z near attractor center
    
    num_steps = int(t_max / dt)
    trajectory = np.zeros((num_steps, N, 3))
    trajectory[0] = init_state
    
    for t in range(1, num_steps):
        trajectory[t] = rk4_step_network(trajectory[t - 1], L, epsilon, dt)
        
    sync_error = compute_sync_error(trajectory)
    return trajectory, sync_error

# Run comparison: Weak Coupling (Healthy) vs. Strong Coupling (Collapse)
traj_weak, err_weak = run_network_sim(epsilon=0.5)
traj_strong, err_strong = run_network_sim(epsilon=25.0)
time_axis = np.arange(len(err_weak)) * 0.01

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(time_axis, err_weak, color='#1f77b4', lw=1.2, label=r'Weak Coupling ($\epsilon = 0.5$): Independent Chaos')
axes[0].plot(time_axis, err_strong, color='#d62728', lw=1.5, label=r'Strong Coupling ($\epsilon = 25.0$): Lockstep Collapse')
axes[0].axhline(0.05, color='black', linestyle='--', lw=1.0, label='Collapse Threshold ($E = 0.05$)')
axes[0].set_title("Normalized Synchronization Error $E(t)$ ($N=50$ Ring)")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("Synchronization Error $E(t)$")
axes[0].grid(True, alpha=0.3)
axes[0].legend()

for i in range(20):
    axes[1].plot(time_axis[:4000], traj_strong[:4000, i, 0], lw=0.9, alpha=0.8)
axes[1].set_title(r"First 20 Nodes $X_i(t)$ Snapping Into Lockstep ($\epsilon = 25.0$)")
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("$X_i(t)$")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("figures/coupled_synchronization.png", dpi=300)
plt.show()

print(f"Final Sync Error (epsilon=0.5): {err_weak[-1]:.4f}")
print(f"Final Sync Error (epsilon=6.0): {err_strong[-1]:.6f}")