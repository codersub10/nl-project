import csv
import numpy as np
from scipy.stats import kendalltau
from functions import run_network_sim, find_collapse_time, find_kendall_tau
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed


def run_single_trial(args):
    topology, seed, noise_level, W, K, tau_thresh = args

    if topology == "ring":
        _, err, _ = run_network_sim(p=0.0, scale_free=False, noise_level=noise_level, seed=seed)
        dt, step = 0.01, 10
    elif topology == "small_world":
        _, err, _ = run_network_sim(p=0.15, scale_free=False, noise_level=noise_level, seed=seed)
        dt, step = 0.01, 10
    elif topology == "scale_free":
        _, err, _ = run_network_sim(scale_free=True, noise_level=noise_level, seed=seed)
        dt, step = 0.001, 100
    elif topology == "control":
        _, err, _ = run_network_sim(p=0.15, e_start=1.0, e_end=1.0, noise_level=noise_level, seed=seed)
        dt, step = 0.01, 10
    else:
        raise ValueError(f"Unknown topology: {topology}")

    time_axis = np.arange(len(err)) * dt
    sig = err[::step]
    t_axis = time_axis[::step][W - 1:]
    n = len(sig) - W + 1

    var = np.zeros(n)
    autoc = np.zeros(n)
    for i in range(n):
        w = sig[i:i + W]
        var[i] = np.var(w)
        autoc[i] = np.corrcoef(w[:-1], w[1:])[0, 1] if var[i] > 0 else np.nan

    t_c = find_collapse_time(time_axis, err)
    t_alarm_var = find_kendall_tau(t_c, var, K, t_axis)
    t_alarm_ac = find_kendall_tau(t_c, autoc, K, t_axis)

    lead_var = (t_c - t_alarm_var) if (t_c is not None and t_alarm_var is not None) else None
    lead_ac = (t_c - t_alarm_ac) if (t_c is not None and t_alarm_ac is not None) else None

    return [topology, seed, noise_level, t_c, t_alarm_var, lead_var, t_alarm_ac, lead_ac]


if __name__ == "__main__":
    topologies = ["ring", "small_world", "scale_free", "control"]
    n_seeds = 50
    noise_level = 0.05
    W, K, tau_thresh = 50, 40, 0.8

    # Leave 1 core free so your MacBook stays responsive
    max_workers = max(1, (os.cpu_count() or 2) - 1)
    tasks = [
        (topo, seed, noise_level, W, K, tau_thresh)
        for topo in topologies
        for seed in range(n_seeds)
    ]

    print(f"Running {len(tasks)} trials across {max_workers} CPU cores...")
    t0 = time.time()
    completed = 0

    with open("mc_results_m20.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "topology", "seed", "noise_level",
            "t_c", "t_alarm_var", "lead_var", "t_alarm_ac", "lead_ac"
        ])

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(run_single_trial, task) for task in tasks]
            for future in as_completed(futures):
                writer.writerow(future.result())
                f.flush()
                completed += 1
                if completed % 10 == 0 or completed == len(tasks):
                    elapsed = time.time() - t0
                    print(f"  {completed}/{len(tasks)} done ({elapsed:.1f}s elapsed)")

    print(f"Finished in {time.time() - t0:.1f}s. Saved to mc_results.csv")