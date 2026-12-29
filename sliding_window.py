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



traj_sw, err_sw, eps_history1 = run_network_sim(p=0.15, noise_level=0, seed=41)
traj_sf, err_sf, eps_history2 = run_network_sim(scale_free=True, noise_level=0, seed=41)
traj_sw_noise, err_sw_noise, eps_history3 = run_network_sim(p=0.15, seed=41)
traj_sf_noise, err_sf_noise, eps_history4 = run_network_sim(scale_free=True, seed=41)
time_axis_sw = np.arange(len(err_sw)) * 0.01
time_axis_sf = np.arange(len(err_sf)) * 0.001



W = 50

sig_sw = err_sw[::10]
sig_sw_noise = err_sw_noise[::10]
sig_sf = err_sf[::100]
sig_sf_noise =err_sf_noise[::100]

t_axis_sw = time_axis_sw[::10][W-1:]
t_axis_sf = time_axis_sf[::100][W-1:]

n_sw = len(sig_sw) - W + 1
n_sf = len(sig_sf) - W + 1

var_sw, autoc_sw, var_sw_noise, autoc_sw_noise = [np.zeros(n_sw) for _ in range(4)]
var_sf, autoc_sf, var_sf_noise, autoc_sf_noise = [np.zeros(n_sf) for _ in range(4)]

for i in range(n_sw):
    w = sig_sw[i:i+W]
    w_noise = sig_sw_noise[i:i+W]
    var_sw[i], var_sw_noise[i] = np.var(w), np.var(w_noise)
    autoc_sw[i], autoc_sw_noise[i] = np.corrcoef(w[:-1], w[1:])[0, 1], np.corrcoef(w_noise[:-1], w_noise[1:])[0, 1]
    
for i in range(n_sf):
    w = sig_sf[i:i+W]
    w_noise = sig_sf_noise[i:i+W]
    var_sf[i], var_sf_noise[i] = np.var(w), np.var(w_noise)
    autoc_sf[i], autoc_sf_noise[i] = np.corrcoef(w[:-1], w[1:])[0, 1], np.corrcoef(w_noise[:-1], w_noise[1:])[0, 1]

fig, ax = plt.subplots(1, 3, figsize=(30, 7))


# plt.plot(eps_history1, err_regular_ring, color='#1f77b4', lw=1.5, label=r'Regular Ring Topology')
ax[0].plot(time_axis_sw, err_sw_noise, color="#ffa5a5", lw=1.5, label=r'Small World Topology With Noise')
ax[0].plot(time_axis_sf, err_sf_noise, color="#bff1a2", lw=1.5, label=r'Scale Free Topology With Noise')
ax[0].plot(time_axis_sw, err_sw, color='#d62728', lw=1.5, label=r'Small World Topology')
ax[0].plot(time_axis_sf, err_sf, color="#265a07", lw=1.5, label=r'Scale Free Topology')
ax[0].axhline(0.05, color='black', linestyle='--', lw=1.0, label='Collapse Threshold ($E = 0.05$)')
ax[0].set_title("Normalized Synchronization Error With Increasing Epsilon over Time")
ax[0].set_xlabel("Time")
ax[0].set_ylabel("Synchronization Error $E(t)$")
ax[0].grid(True, alpha=0.3)
ax[0].legend()

ax[1].plot(t_axis_sw, var_sw_noise, color="#9cd8ff", lw=1.5, label=r'Small World With Noise')
ax[1].plot(t_axis_sf, var_sf_noise, color="#d2c47b", lw=1.5, label=r'Scale Free With Noise')
ax[1].plot(t_axis_sw, var_sw, color="#075c94", lw=1.5, label=r'Small World')
ax[1].plot(t_axis_sf, var_sf, color="#9c6300", lw=1.5, label=r'Scale Free')
ax[1].set_title("Variance in Sliding Window With Increasing Epsilon over Time")
ax[1].set_xlabel("Time")
ax[1].set_ylabel("Variance")
ax[1].grid(True, alpha=0.3)
ax[1].legend()

ax[2].plot(t_axis_sw, autoc_sw_noise, color="#9cd8ff", lw=1.5, label=r'Small World With Noise')
ax[2].plot(t_axis_sf, autoc_sf_noise, color="#d2c47b", lw=1.5, label=r'Scale Free With Noise')
ax[2].plot(t_axis_sw, autoc_sw, color="#075c94", lw=1.5, label=r'Small World')
ax[2].plot(t_axis_sf, autoc_sf, color="#9c6300", lw=1.5, label=r'Scale Free')
ax[2].set_title("Lag-1 Autocorrelation in Sliding Window With Increasing Epsilon over Time")
ax[2].set_xlabel("Time")
ax[2].set_ylabel("Lag-1 Autocorrelation")
ax[2].grid(True, alpha=0.3)
ax[2].legend()

plt.tight_layout()
plt.savefig("figures/early_warning_trackers.png", dpi=300)
plt.show()

np.savez(
    "sim_data_seed41.npz",
    # Time axes (full & downsampled)
    time_axis_sw=time_axis_sw,
    time_axis_sf=time_axis_sf,
    t_axis_sw=t_axis_sw,
    t_axis_sf=t_axis_sf,
    # Epsilon histories
    eps_history1=eps_history1,
    eps_history2=eps_history2,
    eps_history3=eps_history3,
    eps_history4=eps_history4,
    # Synchronization error E(t)
    err_sw=err_sw,
    err_sf=err_sf,
    err_sw_noise=err_sw_noise,
    err_sf_noise=err_sf_noise,
    # Rolling variance
    var_sw=var_sw,
    var_sf=var_sf,
    var_sw_noise=var_sw_noise,
    var_sf_noise=var_sf_noise,
    # Rolling lag-1 autocorrelation
    autoc_sw=autoc_sw,
    autoc_sf=autoc_sf,
    autoc_sw_noise=autoc_sw_noise,
    autoc_sf_noise=autoc_sf_noise,
)