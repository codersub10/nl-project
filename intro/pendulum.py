import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def oscillator(t, state):
    x, y = state
    return [y, -np.sin(x)]

t_eval = np.linspace(0, 20, 500)
t_span = (0, 20)

initial_conditions = [(0.2, 0), (1, 0), (2, 0), (3, 0)]

fig, (ax_time, ax_phase, ax_energy) = plt.subplots(1, 3, figsize=(21, 6))

sol_base = solve_ivp(oscillator, t_span, [1, 0], t_eval=t_eval)
ax_time.plot(sol_base.t, sol_base.y[0], label='x(t)', color='blue', linewidth=2)
ax_time.plot(sol_base.t, sol_base.y[1], label='y(t)', color='orange', linestyle='--', linewidth=2)
ax_time.set_title('Time Series for Initial Condition (1, 0)')
ax_time.set_xlabel('Time (t)')
ax_time.set_ylabel('State values')
ax_time.legend()
ax_time.grid(True)

ax_energy.plot(sol_base.t, ((sol_base.y[1])**2)/2 + 1 - np.cos(sol_base.y[0]), label='energy', linewidth=2)
ax_energy.set_ylim(0, 1)

for x0, y0 in initial_conditions:
    sol = solve_ivp(oscillator, t_span, [x0, y0], t_eval=t_eval)
    ax_phase.plot(sol.y[0], sol.y[1], label=f'IC: ({x0}, {y0})', linewidth=2)

ax_phase.set_title('Phase Portrait (x vs y)')
ax_phase.set_xlabel('x')
ax_phase.set_ylabel('y')
ax_phase.axis('equal')
ax_phase.legend()
ax_phase.grid(True)

plt.tight_layout()
plt.show()