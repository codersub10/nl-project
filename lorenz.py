import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

o = 10
p = 28
B = 8/3

def lorenz(state):
    x, y, z = state

    return np.array([
        o * (y - x),
        x * (p - z) - y,
        x * y - B * z
    ])

def jacobian(state):
    x, y, z = state

    return np.array([
        [-o, o, 0],
        [p - z, -1, -x],
        [y, x, -B]
    ])

state = np.array([1.0, 1.0, 1.0])
perturbation = np.array([1.0, 0.0, 0.0])

h = 0.001

state = state + h * lorenz(state)
total_log_growth = 0
start = 0
end = 0
for i in range(500000):
    start, end = end, i


    old_state = state.copy()

    state = old_state + h * lorenz(old_state)

    perturbation = perturbation + h * (
        jacobian(old_state) @ perturbation
    )

    if (i+1) % 10 == 0:
        growth = np.linalg.norm(perturbation)
        total_log_growth += np.log(growth)
        perturbation /= growth

lyapunov = total_log_growth / (500000 * h)

print(lyapunov)