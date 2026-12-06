import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

u=-1

def system(t, state):
    x, y = state
    return [u*x-y-x*(x**2+y**2), x+u*y-y*(x**2+y**2)]

u_array = [-1, -0.5, 0, 0.5, 1]

fig, ax = plt.subplots(1, 5, figsize=(30, 5))

t_eval = np.linspace(0, 200, 1000)
t_span = (0, 200)

for i in range(5):
    u=u_array[i]
    sol = solve_ivp(system, t_span, (0, 2), t_eval=t_eval)
    ax[i].plot(sol.y[0], sol.y[1], linewidth=2)
    ax[i].set_ylim(-2, 2)
    ax[i].set_xlim(-2, 2)

plt.show()