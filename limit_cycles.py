import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

o=2
u=0.1

def forced_oscilator(t, state):
    x, v = state
    return [v, np.cos(o*t)-0.2*v-x]

def van_der_pol(t, state):
    x, y = state
    return [y, u*(1-x**2)*y-x]

t_eval = np.linspace(0, 100, 1000)
t_span = (0, 100)

o_array = [0.5, 0.8, 1, 1.2, 1.5, 2]
u_array = [0.1, 1, 3]

fig, ax = plt.subplots(1, 3, figsize=(30, 5))

for i in range(3):
    u=u_array[i]
    sol = solve_ivp(van_der_pol, t_span, [5, 5], t_eval=t_eval)
    ax[i].plot(t_eval, sol.y[0], linewidth=2)
plt.show()