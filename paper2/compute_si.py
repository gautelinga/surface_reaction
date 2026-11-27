import numpy as np
import argparse
from scipy.interpolate import interp1d, InterpolatedUnivariateSpline
import matplotlib.pyplot as plt
import os

def parse_args():
    parser = argparse.ArgumentParser(description="Compute the saturation index.")
    parser.add_argument("-J", type=float, default=None, help="Dissolution rate [mol/(m^2 s)]")
    parser.add_argument("-alpha", type=float, default=0.025, help="Height increase of cavity [-]")
    parser.add_argument("-D", type=float, default=1e-9, help="Diffusion coefficient [m^2/s]")
    parser.add_argument("-L", type=float, default=1.0, help="Length of the cavity [m]")
    parser.add_argument("-t_max", type=float, default=1e2, help="max time value for plotting [s]")
    parser.add_argument("-x_max", type=float, default=1e-3, help="max x value for plotting [m]")
    return parser.parse_args()

if __name__ == "__main__":
    chem_folder = "phreeq"
    flux_folder = "fluxes"

    args = parse_args()

    J_ = dict()
    if args.J is None:
        for filename in os.listdir(flux_folder):
            if filename.endswith(".txt"):
                J_data = np.loadtxt(os.path.join(flux_folder, filename), skiprows=1)
                J_[filename[:-4]] = J_data
        print(J_)

    gfunc_data = np.loadtxt("gfunc.dat", skiprows=1)
    xi = gfunc_data[:, 0]
    g = gfunc_data[:, 1]

    plt.plot(xi, g, 'r*')
    plt.show()

    g_intp = interp1d(np.sqrt(xi), g, bounds_error=False, fill_value=1.0) #, fill_value="extrapolate")

    xi_new = np.linspace(0, args.x_max, 1000)
    g_new = g_intp(xi_new)

    if True:
        plt.plot(xi_new, g_new, label=r"Interpolated $g(\xi)$")
        plt.show()

    #print(phreeq_data)

    t = np.linspace(0, args.t_max, 401)[1:]
    x = np.linspace(0, args.x_max, 400)[1:]

    x_, t_ = np.meshgrid(x, t)

    xi_ = x_**2 / (2 * args.D * t_)
    cred_ = t_ / (args.alpha * x_) * g_intp(np.sqrt(xi_))

    plt.plot(x_[10, :], cred_[10, :])
    plt.show()

    phreeq_data = [a for a in os.listdir(chem_folder) if a.endswith(".txt")]

    for filename in phreeq_data:
        print(filename)
        if args.J is not None:
            J = args.J
        else:
            J = J_[filename[:-4]]

        c_ = cred_ * J

        chem_data = np.loadtxt(os.path.join(chem_folder, filename), skiprows=1)
        #print(chem_data)
        chem_intp = InterpolatedUnivariateSpline(chem_data[:, 1], chem_data[:, 0])

        fig, ax = plt.subplots()

        c = ax.pcolormesh(x_, t_, c_)
        fig.colorbar(c, label=r"$c(x,t)$ [mol/m$^3$]")
        ax.set_title(f"Ca$^{{2+}}$ with {filename[:-4]}, $J$ = {J:.2e} mol/(m$^2$ s)")
        #ax.plot(xi_new, g_new, label=r"Interpolated g(\xi)")
        #ax.set_xlabel(r"$\xi$")
        #ax.set_ylabel(r"$g(\xi)$")
        #ax.legend()
        #plt.title("Saturation Index Interpolation")
        #plt.grid()
        #plt.savefig("saturation_index_interpolation.pdf")
        ax.set_xlabel(r"$x$ [m]")
        ax.set_ylabel(r"$t$ [s]")
        #plt.show()
        fig.savefig(f"conc_Ca_{filename[:-4]}.png")

        fig, ax = plt.subplots(1, 1)
        SI = chem_intp(c_)
        cSI = ax.pcolormesh(x_, t_, SI)
        #ax.contour(x_, t_, levels=[0], zorder=11)
        fig.colorbar(cSI, label=r"$SI(x,t)$ [-]")
        ax.set_title(f"SI with {filename[:-4]}, $J$ = {J:.2e} mol/(m$^2$ s)")

        fig.savefig(f"SI_{filename[:-4]}.png")

    plt.show()