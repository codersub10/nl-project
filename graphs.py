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

fig, ax = plt.subplots(1, 2, figsize=(20, 6))

ax[0].plot(streak_array, percentage_array[:, 0], color="#3a75b8", label="Autocorrelation")
ax[0].plot(streak_array, percentage_array[:, 1], color="#b87f3a", label="Variance")
ax[0].set_title("Streak needed for alarm vs false alarm percentage rate for control group")
ax[0].set_xlabel("# of consecutive timesteps above tau threshold")
ax[0].set_ylabel("False alarm percentage")
ax[0].grid(True, alpha=0.3)
ax[0].legend()

ax[1].plot(streak_array, percentage_array[:, 2], color="#3a75b8", label="Autocorrelation")
ax[1].plot(streak_array, percentage_array[:, 3], color="#b87f3a", label="Variance")
ax[1].set_title("Streak needed for alarm vs true alarm percentage rate for scale free topology")
ax[1].set_xlabel("# of consecutive timesteps above tau threshold")
ax[1].set_ylabel("True alarm percentage")
ax[1].grid(True, alpha=0.3)
ax[1].legend()

plt.tight_layout()
plt.savefig("figures/persistence_trade_off.png", dpi=300)
plt.show()

    

