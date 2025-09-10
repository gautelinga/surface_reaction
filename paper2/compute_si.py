import numpy as np
import argparse
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import os

def parse_args():
    parser = argparse.ArgumentParser(description="Compute the saturation index.")
    parser.add_argument("-J", type=float, default=1e-4, help="Dissolution rate [mol/(m^2 s)]")
    parser.add_argument("-alpha", type=float, default=0.05, help="Height increase of cavity [-]")
    parser.add_argument("-D", type=float, default=1e-9, help="Diffusion coefficient [m^2/s]")
    parser.add_argument("-L", type=float, default=1.0, help="Length of the cavity [m]")
    parser.add_argument("-t_max", type=float, default=1e1, help="max time value for plotting [s]")
    parser.add_argument("-x_max", type=float, default=1e-4, help="max x value for plotting [m]")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()

    gfunc_data = np.loadtxt("gfunc.dat", skiprows=1)
    xi = gfunc_data[:, 0]
    g = gfunc_data[:, 1]

    g_intp = interp1d(xi, g, bounds_error=False, fill_value=1.0) #, fill_value="extrapolate")

    xi_new = np.linspace(0, 20000, 1000000)
    g_new = g_intp(xi_new)
    plt.plot(xi_new, g_new, label=r"Interpolated $g(\xi)$")
    plt.show()

    phreeq_data = [a for a in os.listdir("phreeq") if a.endswith(".txt")]
    print(phreeq_data)

    t = np.linspace(0, args.t_max, 101)
    x = np.linspace(0, args.x_max, 100)

    x_, t_ = np.meshgrid(x, t)

    xi_ = x_**2 / (2 * args.D * t_ + 1e-29)
    c_ = args.J * t_ / (args.alpha * x_) * g_intp(xi_)

    fig, ax = plt.subplots()
    
    c = ax.pcolormesh(x_, t_, c_)
    fig.colorbar(c, label=r"$c(x,t)$ [mol/m$^3$]")
    #ax.plot(xi_new, g_new, label=r"Interpolated g(\xi)")
    #ax.set_xlabel(r"$\xi$")
    #ax.set_ylabel(r"$g(\xi)$")
    #ax.legend()
    #plt.title("Saturation Index Interpolation")
    #plt.grid()
    #plt.savefig("saturation_index_interpolation.pdf")
    ax.set_xlabel(r"$x$ [m]")
    ax.set_ylabel(r"$t$ [s]")
    plt.show()