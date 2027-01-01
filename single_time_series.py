import numpy as np
import matplotlib.pyplot as plt
from functions import run_network_sim
from alarm_trigger import find_collapse_time, find_kendall_tau

# Run a single collapsing Scale-Free seed
_, err, _ = run_network_sim(scale_free=True, noise_level=0.05, seed=41)
dt, step, W, K = 0.001, 100, 50, 40

time_axis = np.arange(len(err)) * dt
print(len(time_axis))
sig = err[::step]
t_axis = time_axis[::step][W - 1:]
n = len(sig) - W + 1

autoc = np.array([
    np.corrcoef(sig[i:i+W-1], sig[i+1:i+W])[0, 1] if np.var(sig[i:i+W]) > 0 else np.nan
    for i in range(n)
])

t_c = find_collapse_time(time_axis, err)
t_alarm = find_kendall_tau(t_c, autoc, K, t_axis)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)

# Top panel: Synchronization Error E(t)
ax1.plot(time_axis, err, color="#333333", linewidth=1.2, label="Sync Error $E(t)$")
ax1.axhline(0.05, color="crimson", linestyle="--", linewidth=1.2, label="Collapse Threshold (0.05)")
ax1.axvline(t_c, color="crimson", linestyle=":", linewidth=1.5)
ax1.set_ylabel("Sync Error $E(t)$")
ax1.set_title("Early-Warning Detection on a Single Scale-Free Run (seed = 41, M = 20)")
ax1.legend(loc="upper right")
ax1.grid(True, alpha=0.25)

# Bottom panel: Rolling Lag-1 Autocorrelation
ax2.plot(t_axis, autoc, color="#1f5a8a", linewidth=1.4, label="Lag-1 Autocorrelation")
ax2.axvline(t_alarm, color="#2ca02c", linestyle="--", linewidth=1.6, label=f"Alarm Trigger ($t_a$ = {t_alarm:.1f} s)")
ax2.axvline(t_c, color="crimson", linestyle=":", linewidth=1.5, label=f"Collapse ($t_c$ = {t_c:.1f} s)")
ax2.axvspan(t_alarm, t_c, color="#2ca02c", alpha=0.12, label=f"Lead Time ({t_c - t_alarm:.1f} s)")
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Lag-1 Autocorrelation")
ax2.legend(loc="lower right")
ax2.grid(True, alpha=0.25)

plt.tight_layout()
plt.savefig("fig4_hero_timeseries.png", dpi=300)
plt.close()
print("Saved fig4_hero_timeseries.png!")