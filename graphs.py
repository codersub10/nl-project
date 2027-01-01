import numpy as np
import matplotlib.pyplot as plt
import csv
import pandas as pd

df1 = pd.read_csv('mc_results_m1.csv')
df10 = pd.read_csv('mc_results_m10.csv')
df20 = pd.read_csv('mc_results_m20.csv')
df30 = pd.read_csv('mc_results_m30.csv')



def calc_percentages(df):
    ring = df[df['topology'] == 'ring']
    small_world = df[df['topology'] == 'small_world']
    scale_free = df[df['topology'] == 'scale_free']
    control = df[df['topology'] == 'control']

    controlfpr_ac = (control['t_alarm_ac'].notna() & control['t_c'].isna()).sum()
    controlfpr_var = (control['t_alarm_var'].notna() & control['t_c'].isna()).sum()

    scalefreetpr_ac = (scale_free['t_alarm_ac'].notna() & scale_free['t_c'].notna()).sum()
    scalefreetpr_var = (scale_free['t_alarm_var'].notna() & scale_free['t_c'].notna()).sum()

    return np.array([controlfpr_ac/50.0, controlfpr_var/50.0, scalefreetpr_ac/42.0, scalefreetpr_var/42.0]) * 100

percentage_array = np.array([calc_percentages(df1), calc_percentages(df10), calc_percentages(df20), calc_percentages(df30)])
streak_array = ["1", "10", "20", "30"]

fig, ax = plt.subplots(1, 3, figsize=(20, 6))

ax[0].plot(streak_array, percentage_array[:, 0], color="#3a75b8", label="Autocorrelation")
ax[0].plot(streak_array, percentage_array[:, 1], color="#b87f3a", label="Variance")
ax[0].set_title("Streak needed for alarm vs false alarm percentage rate for control group")
ax[0].set_xlabel("# of consecutive timesteps above tau threshold")
ax[0].set_ylabel("False alarm percentage")
ax[0].set_ylim((0, 100))
ax[0].grid(True, alpha=0.3)
ax[0].legend()

ax[1].plot(streak_array, percentage_array[:, 2], color="#3a75b8", label="Autocorrelation")
ax[1].plot(streak_array, percentage_array[:, 3], color="#b87f3a", label="Variance")
ax[1].set_title("Streak needed for alarm vs true alarm percentage rate for scale free topology")
ax[1].set_xlabel("# of consecutive timesteps above tau threshold")
ax[1].set_ylabel("True alarm percentage")
ax[1].set_ylim((0, 100))
ax[1].grid(True, alpha=0.3)
ax[1].legend()

topos = ["ring", "small_world", "scale_free"]
labels = ["Regular Ring\n(n=4 collapsed)", "Small-World\n(n=15 collapsed)", "Scale-Free\n(n=42 collapsed)"]

ac_data = [df20[(df20["topology"] == t) & (df20["lead_ac"].notna())]["lead_ac"].values for t in topos]
var_data = [df20[(df20["topology"] == t) & (df20["lead_var"].notna())]["lead_var"].values for t in topos]

positions = np.arange(len(topos)) * 2.0
width = 0.55

bp_ac = ax[2].boxplot(
    ac_data, positions=positions - 0.35, widths=width,
    patch_artist=True, showfliers=False,
    boxprops=dict(facecolor="#3a75b8", alpha=0.55),
    medianprops=dict(color="black", linewidth=1.8)
)
bp_var = ax[2].boxplot(
    var_data, positions=positions + 0.35, widths=width,
    patch_artist=True, showfliers=False,
    boxprops=dict(facecolor="#b87f3a", alpha=0.55),
    medianprops=dict(color="black", linewidth=1.8)
)

# Overlay individual seed dots with slight horizontal jitter
rng = np.random.default_rng(0)
for i in range(len(topos)):
    x_ac = np.full(len(ac_data[i]), positions[i] - 0.35) + rng.uniform(-0.12, 0.12, len(ac_data[i]))
    x_var = np.full(len(var_data[i]), positions[i] + 0.35) + rng.uniform(-0.12, 0.12, len(var_data[i]))
    ax[2].scatter(x_ac, ac_data[i], color="#3a75b8", alpha=0.85, s=22, zorder=3)
    ax[2].scatter(x_var, var_data[i], color="#b87f3a", alpha=0.85, s=22, zorder=3)

ax[2].set_xticks(positions)
ax[2].set_xticklabels(labels)
ax[2].set_ylabel("Warning Lead Time, $t_c - t_{\\mathrm{alarm}}$ (s)")
ax[2].set_title("Warning Lead-Time Distributions by Topology (M = 20, $\\sigma$ = 0.05)")
ax[2].grid(True, axis="y", alpha=0.25)

# Custom legend
from matplotlib.patches import Patch
ax[2].legend(
    handles=[
        Patch(facecolor="#3a75b8", alpha=0.7, label="Autocorrelation"),
        Patch(facecolor="#b87f3a", alpha=0.7, label="Variance"),
    ],

    loc="upper left"
)

plt.tight_layout()
plt.savefig("figures/persistence_trade_off.png", dpi=300)
plt.show()


    

