import numpy as np
from scipy.integrate import solve_bvp
import matplotlib.pyplot as plt
import matplotlib as mpl

# 4x^2 y'' + 2x(1 - beta + x) y' + (beta - 2x) y + 2x = 0
#
# or..
#
# y'' + (1 - beta + x)/(2x) y' + (beta - 2x)/(2x)^2 y + 1/(2x) = 0
# or...
# y' = z
# z' = - (1 - beta + x)/(2x) z - (beta - 2x)/(2x)^2 y - 1/(2x)
eps = 1e-17
L_plot = 20.0
#beta_ = np.array([1/3, 1/2, 2/3, 1, 4/3, 3/2, 2])
beta_ = np.linspace(0.1, 3., 20)
L = 1000.

def bc(ya, yb):
    return np.stack((ya[0], yb[1]))

x_plot = np.linspace(0, L_plot, 10000)
x_plotlog = np.logspace(-7, 1, 1000)

fig, ax = plt.subplots(1, 2)

cmap = mpl.colormaps["viridis"]
colors = cmap( (beta_-beta_.min())/(beta_.max()-beta_.min()))

for ic, beta in enumerate(beta_):
    def fun(x, y):
        return np.vstack((y[1],
                        -(1-beta+x)/(2*x)*y[1] - (beta - 2*x)/(2*x)**2*y[0] - 1/(2*x)))

    x = np.linspace(eps, L, 200)
    y = np.zeros((2, x.size))

    res = solve_bvp(fun, bc, x, y)

    y_plot = res.sol(x_plot)[0]
    y_plotlog = res.sol(x_plotlog)[0]

    ax[0].plot(x_plot, y_plot, c=colors[ic], label=f"$\\beta={beta:1.2f}$")
    ax[1].plot(x_plotlog, y_plotlog, c=colors[ic], label=f"$\\beta={beta:1.2f}$")

    gamma = max(1, min(beta, 2))/2
    a = y_plotlog[0] / x_plotlog[0]**gamma

    if beta > 2:
        a = 2/(beta - 2)

    ax[1].plot(x_plotlog[:len(x_plotlog)//2], a*x_plotlog[:len(x_plotlog)//2]**gamma, 'k--')


ax[0].plot(x_plot, np.ones_like(x_plot), "k--", label="1")
for _ax in ax:
    _ax.set_xlabel(r"$\xi$")
    _ax.set_ylabel(r"$g(\xi)$")
ax[0].legend()
ax[1].loglog()
fig.savefig("gfunc_gen.pdf")

plt.show()