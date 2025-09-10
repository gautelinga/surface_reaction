import numpy as np
from scipy.integrate import solve_bvp
import matplotlib.pyplot as plt

# x^2 y'' + x^2 y' + (1 - x) y + 1 = 0
#
# or..
#
# y'' + y' + (1 - x)/x^2 y  + 1/x^2 = 0
# or...
# y' = z
# z' = - z - (1 - x)/x^2 y - 1/x^2 
eps = 1e-14
L_plot = 20.0

def fun(x, y):
    return np.vstack((y[1], - 1/2*y[1] - (1 - 2*x)/(2*x)**2*y[0] - 1/(2*x)))

def bc(ya, yb):
    return np.stack((ya[0], yb[1]))

x_plot = np.linspace(0, L_plot, 1000000)

fig, ax = plt.subplots(1, 1)
for L in [10, 100, 1000]:
    x = np.linspace(eps, L, 100)
    y = np.zeros((2, x.size))

    res = solve_bvp(fun, bc, x, y)

    y_plot = res.sol(x_plot)[0]

    ax.plot(x_plot, y_plot, label=f"L={L}")

#ax.plot(x_plot, 1/x_plot, '--')

a1_2 = np.sqrt(15)/2
b1 = 7/4

ax.plot(x_plot, (a1_2*np.sqrt(x_plot) + b1*x_plot)/(1+a1_2*np.sqrt(x_plot)+b1*x_plot), 'k--')
ax.plot(x_plot, 2*np.sqrt(x_plot)-x_plot, 'k--')

ax.loglog()
ax.legend()

fig, ax = plt.subplots()
ax.plot(x_plot, y_plot, label=r"$g(\xi)$")
ax.plot(x_plot, np.ones_like(x_plot), "k--", label="1")
ax.set_xlabel(r"$\xi$")
ax.set_ylabel(r"$g(\xi)$")
fig.savefig("gfunc.pdf")

xx = np.linspace(0, L, 10000)

np.savetxt("gfunc.dat", np.vstack((xx, res.sol(xx)[0])).T, header="x g(x)")

plt.show()