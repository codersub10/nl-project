import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from scipy.stats import kendalltau

data = np.load("sim_data_seed41.npz")

time_axis_sw=data["time_axis_sw"]
time_axis_sf=data["time_axis_sf"]
t_axis_sw=data["t_axis_sw"]
t_axis_sf=data["t_axis_sf"]
err_sw=data["err_sw"]
err_sf=data["err_sf"]
err_sw_noise=data["err_sw_noise"]
err_sf_noise=data["err_sf_noise"]
var_sw=data["var_sw"]
var_sf=data["var_sf"]
var_sw_noise=data["var_sw_noise"]
var_sf_noise=data["var_sf_noise"]
autoc_sw=data["autoc_sw"]
autoc_sf=data["autoc_sf"]
autoc_sw_noise=data["autoc_sw_noise"]
autoc_sf_noise=data["autoc_sf_noise"]

def find_collapse_time(time, error):
    for i in range(len(error)):
        if error[i] <= 0.05:
            return time[i]
    return None



def find_kendall_tau(t_c, indicator, K, t_axis):
    t_alarm=None
    n=0
    for i in range(K, len(indicator)):
        if t_c is not None and t_axis[i] >= t_c:
            break

        tau, p_val = kendalltau(np.arange(K), indicator[i-K:i])

        if tau > 0.8 and p_val < 0.05 and t_axis[i] >= 15:
            n +=1 
            t_alarm = t_axis[i]
            break

    return t_alarm
        
collapse_time_array = [find_collapse_time(time_axis_sw, err_sw), find_collapse_time(time_axis_sw, err_sw_noise), find_collapse_time(time_axis_sf, err_sf), find_collapse_time(time_axis_sf, err_sf_noise)]

print(find_kendall_tau(collapse_time_array[0], var_sw, 40, t_axis_sw))
print(collapse_time_array[0])
print(find_kendall_tau(collapse_time_array[0], autoc_sw, 40, t_axis_sw))
print(collapse_time_array[0])
print(find_kendall_tau(collapse_time_array[1], var_sw_noise, 40, t_axis_sw))
print(collapse_time_array[1])
print(find_kendall_tau(collapse_time_array[1], autoc_sw_noise, 40, t_axis_sw))
print(collapse_time_array[1])
print(find_kendall_tau(collapse_time_array[2], var_sf, 40, t_axis_sf))
print(collapse_time_array[2])
print(find_kendall_tau(collapse_time_array[2], autoc_sf, 40, t_axis_sf))
print(collapse_time_array[2])
print(find_kendall_tau(collapse_time_array[3], var_sf_noise, 40, t_axis_sf))
print(collapse_time_array[3])
print(find_kendall_tau(collapse_time_array[3], autoc_sf_noise, 40, t_axis_sf))
print(collapse_time_array[3])