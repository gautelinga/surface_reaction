import numpy as np
from scipy.special import erf
import matplotlib.pyplot as plt

def compute_conserved_species(c_, u_):
    u_[0, :] = 2*c_[0, :] + c_[1, :]

def compute_primary_species(c_, u_):
    c_[1, :] = u_[0, :] - 2 * c_[0, :]

if  __name__ == "__main__":
    c0 = 1e-7
    Nz = 100

    cname_ = [r"$O_2$", r"$OH^-$"]

    c_inf_in = np.array([2.031e-5, 10**-7.3])  # mol/L

    c_inf = c_inf_in/c0

    xi = np.linspace(0., 10., Nz)
    
    c_ = np.zeros((len(c_inf), Nz))
    for i, ci_inf in enumerate(c_inf):
        c_[i, :] = ci_inf
    
    u_ = np.zeros((1, Nz))
    compute_conserved_species(c_, u_)

    c_[0, :] = c_inf[0] * erf(xi/2)

    compute_primary_species(c_, u_)

    fig, ax = plt.subplots(1, 2)
    
    ax[0].plot(xi, c_[0, :]/c_inf[0], label="$c_{}$ [{}]".format(1, cname_[0]))
    ax[0].set_ylabel(r"$c_i / c_i^\infty$")
    for axi in ax:
        axi.set_xlabel(r"$z/\sqrt{t}$")
    ax[1].plot(xi, 14 + np.log10(c0 * c_[1, :]))
    ax[1].set_ylabel(r"$pH$")
    #ax[1].semilogy()
    ax[0].legend()
    plt.show()