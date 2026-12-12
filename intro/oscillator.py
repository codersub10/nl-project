import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


r=0

def oscillator(t, state):
    x, y = state
    return [y, -x]

def damped_oscillator(t, state):
    x, y = state
    return [y, -x-r*y]

t_eval = np.linspace(0, 40, 1000)
t_span = (0, 40)

initial_conditions = [(1, 0), (2, 0), (0, 1), (1, 1)]

fig, ax = plt.subplots(3, 4, figsize=(28, 6))

# sol_base = solve_ivp(damped_oscillator, t_span, [1, 0], t_eval=t_eval)
# ax_time.plot(sol_base.t, sol_base.y[0], label='x(t)', color='blue', linewidth=2)
# ax_time.plot(sol_base.t, sol_base.y[1], label='y(t)', color='orange', linestyle='--', linewidth=2)
# ax_time.set_title('Time Series for Initial Condition (1, 0)')
# ax_time.set_xlabel('Time (t)')
# ax_time.set_ylabel('State values')
# ax_time.legend()
# ax_time.grid(True)

# ax_energy.plot(sol_base.t, ((sol_base.y[0])**2 + (sol_base.y[1])**2)/2, label='energy', linewidth=2)
# ax_energy.set_ylim(0, 1)


r_arr = [0, 0.2, 1, 2]

for i in range(4):
    r=r_arr[i]
    for x0, y0 in initial_conditions:
        sol = solve_ivp(damped_oscillator, t_span, [x0, y0], t_eval=t_eval)
        ax[0, i].plot(sol.y[0], sol.y[1], label=f'IC: ({x0}, {y0})', linewidth=2)
        ax[0, i].set_ylim(-2, 2)
        ax[0, i].set_title(f'damping coefficient {r_arr[i]}')
        ax[1, i].plot(sol.t, (sol.y[0]**2+sol.y[1]**2)/2, label=f'IC: ({x0}, {y0})', linewidth=2)
        ax[1, i].set_ylim(0, 2)
        ax[1, i].set_title(f'energy')
        divergence_val=-r
        ax[2, i].plot(sol.t, np.full_like(sol.t, divergence_val), label=f'Div = {-r}', linewidth=1.5)
        ax[2, i].set_title(f'Divergence (r = {r})')
        ax[2, i].set_xlabel('Time (t)')
        ax[2, i].set_ylabel('div(F)')
        ax[2, i].set_ylim(-2.5, 0.5)
        ax[2, i].grid(True)





# ax_phase.set_title('Phase Portrait (x vs y)')
# ax_phase.set_xlabel('x')
# ax_phase.set_ylabel('y')
# ax_phase.axis('equal')
# ax_phase.legend()
# ax_phase.grid(True)

plt.tight_layout()
plt.show()