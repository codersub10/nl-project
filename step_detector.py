import numpy as np
import matplotlib.pyplot as plt
from functions import find_collapse_time, find_kendall_tau, run_network_sim

def detect_steps(t_axis, err_sig, dt, win_s=5, drop_thresh=0.03, min_gap_s=10.0):
    stairs = False
    w = int(win_s/dt)
    print(w)
    std_array = np.zeros(len(err_sig[:-w]))
    for i in range(len(err_sig[:-w])):
        std_array[i] = np.std(err_sig[i:i+w])
    return std_array, t_axis[:-w]
# Run a single collapsing Scale-Free seed

err=np.zeros((49,300000))
for i in range(49):
    _, err[i], _ = run_network_sim(scale_free=True, noise_level=0.05, seed=i)
    print(err[i])
dt, step, W, K = 0.001, 100, 50, 40

time_axis = np.arange(len(err[0])) * dt
# sig = err[::step]
# t_axis = time_axis[::step][W - 1:]
# n = len(sig) - W + 1
# stds, time = detect_steps(time_axis, err, 0.001)

fig, ax = plt.subplots(7, 7, figsize=(20, 20))
ax = ax.flatten()
for i in range(len(ax)):
    ax[i].plot(time_axis, err[i], color="#333333", linewidth=1.2)
    ax[i].set_ylim(0, 1.2)


plt.tight_layout()
# plt.savefig("figures/std_graph.png", dpi=300)
plt.show()

# autoc = np.array([
#     np.corrcoef(sig[i:i+W-1], sig[i+1:i+W])[0, 1] if np.var(sig[i:i+W]) > 0 else np.nan
#     for i in range(n)
# ])

# t_c = find_collapse_time(time_axis, err)
# t_alarm = find_kendall_tau(t_c, autoc, K, t_axis)

# times, sizes = detect_steps(time_axis, err)
# print(times)

# fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)

# # Top panel: Synchronization Error E(t)
# ax1.plot(time_axis, err, color="#333333", linewidth=1.2, label="Sync Error $E(t)$")
# ax1.axhline(0.05, color="crimson", linestyle="--", linewidth=1.2, label="Collapse Threshold (0.05)")
# ax1.axvline(t_c, color="crimson", linestyle=":", linewidth=1.5)
# ax1.set_ylabel("Sync Error $E(t)$")
# ax1.set_title("Early-Warning Detection on a Single Scale-Free Run (seed = 41, M = 20)")
# ax1.legend(loc="upper right")
# ax1.grid(True, alpha=0.25)

# # Bottom panel: Rolling Lag-1 Autocorrelation
# ax2.plot(t_axis, autoc, color="#1f5a8a", linewidth=1.4, label="Lag-1 Autocorrelation")
# ax2.axvline(t_alarm, color="#2ca02c", linestyle="--", linewidth=1.6, label=f"Alarm Trigger ($t_a$ = {t_alarm:.1f} s)")
# ax2.axvline(t_c, color="crimson", linestyle=":", linewidth=1.5, label=f"Collapse ($t_c$ = {t_c:.1f} s)")
# ax2.axvspan(t_alarm, t_c, color="#2ca02c", alpha=0.12, label=f"Lead Time ({t_c - t_alarm:.1f} s)")
# ax2.set_xlabel("Time (s)")
# ax2.set_ylabel("Lag-1 Autocorrelation")
# ax2.legend(loc="lower right")
# ax2.grid(True, alpha=0.25)
