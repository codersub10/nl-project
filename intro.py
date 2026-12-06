import numpy as np
import matplotlib.pyplot as plt

dt = 0.1
t = np.arange(0, 50 + dt, dt)

# Exponential growth

# r = 0.1
# y0 = 1

# yarr = np.zeros(len(t))
# yarr[0] = y0

# for i in range(len(t)-1):
#     yarr[i+1] = yarr[i] + dt*r*yarr[i]

# yexact = y0 * np.exp(r*t)

#Logistic growth

r=0.1
y0 = 12
k = 10

yarr = np.zeros(len(t))
yarr[0] = y0

for y0 in np.array([1, 3, 8, 12]):
    yarr[0] = y0
    for i in range(len(t)-1):
        yarr[i+1] = yarr[i] + dt*r*yarr[i]*(1-yarr[i]/k)
    plt.plot(t, yarr)

# plt.plot(t, yarr, label="Logistic")
# plt.plot(t, yexact, label="Exact solution")
plt.xlabel("Time")
plt.ylabel("y")
plt.legend()
plt.grid()
plt.show()

