import numpy as np
from scipy.special import erf
import matplotlib.pyplot as plt
from scipy import interpolate as intp

def compute_secondary_species(c_, K_):
    is1d = len(c_.shape) == 1
    if is1d:
        c__ = c_.reshape((len(c_), 1))
    else:
        c__ = c_
    c__[3, :] = K_[0] * c__[2, :] / c__[1, :]
    c__[4, :] = K_[0] * K_[1] * c__[2, :] / c__[1, :]**2
    if is1d:
        c_[:] = c__.flatten()
    else:
        c__[:, :] = c_[:, :]

def compute_conserved_species(c_, u_):
    u_[0, :] = c_[1, :] + c_[2, :] - c_[4, :] + 2*c_[0, :]
    u_[1, :] = c_[1, :] + 2*c_[2, :] + c_[3, :] + 2*c_[0, :]

def poly_coeff(c0i, ui_, K_):
    coeff = [1,
        K_[0] + 2*c0i + ui_[1] - 2*ui_[0],
        K_[0]*(K_[1] + 2*c0i - ui_[0]),
        (2*c0i - ui_[1])*K_[0]*K_[1]]
    return coeff

def compute_primary_species(c_, u_, K_):
    for i in range(c_.shape[1]):
        coeff = poly_coeff(c_[0, i], u_[:, i], K_)
        c1i_ = np.roots(coeff)
        for c1i in c1i_[c1i_ >= 0]:
            c2i = (u_[1, i] - c1i - 2*c_[0, i])/(2*c1i + K_[0]) * c1i
            if c2i >= 0:
                c_[1, i] = c1i
                c_[2, i] = c2i

def poly_check(ci_, ui_, K_):
    coeff = poly_coeff(ci_[0], ui_[:], K_)
    poly = np.poly1d(coeff)
    assert (abs(poly(ci_[1])) < 1e-7)

def consistency_check(c_inf_in, K_, c0):
    c_inf = c_inf_in/c0
    K_ = K_in/c0

    compute_secondary_species(c_inf, K_)

    c_inf_out = c0 * c_inf
    K_out = c0 * K_

    # Consistency check
    assert (abs(c_inf_out-c_inf_in).max() < 1e-8 and abs(K_out-K_in).max() < 1e-8)


if  __name__ == "__main__":
    D = 2e-9
    c0 = 1e-7 # mol/L, numerical scaling parameter
    Nz = 1000 # Resolution along z

    cname_ = [r"$O_2$", r"$OH^-$", r"$CO_3^{2-}$", r"$HCO_3^-$", r"$H_2CO_3$"]

    c_inf_in = np.array(
        [2.031e-5, # O2
         6.570e-7, # 10**-7.3, # OH^-
         4.847e-5, #1.115e-5, # CO3^2-
         1.170e-2, #2.060e-2, # HCO3^-
         3.661e-4 #, 6.760e-3  # H2CO3
         ])  # mol/L

    # K_ = [10**-4.6693, 10**-8.6474] # [2.141e-5, 2.252e-9] # mol/L
    # Setting equilibrium constants to ensure that far-field concentrations are consistent
    K_in = np.array([c_inf_in[3]*c_inf_in[1]/c_inf_in[2], c_inf_in[1]*c_inf_in[4]/c_inf_in[3]])

    # Scaling
    c_inf = c_inf_in/c0
    K_ = K_in/c0
    
    consistency_check(c_inf_in, K_in, c0)

    xi = np.linspace(0., 10., Nz)
    
    c_ = np.zeros((len(c_inf), Nz))
    for i, ci_inf in enumerate(c_inf):
        c_[i, :] = ci_inf
    
    u_ = np.zeros((2, Nz))
    compute_conserved_species(c_, u_)

    # Consistency check
    poly_check(c_[:, 0], u_[:, 0], K_)

    c_[0, :] = c_inf[0] * erf(xi/2)

    compute_primary_species(c_, u_, K_)
    compute_secondary_species(c_, K_)

    for i in range(Nz):
        poly_check(c_[:, i], u_[:, i], K_)

    # We map each species to physical spacetime by interpolating in xi space
    c_intp = [intp.InterpolatedUnivariateSpline(xi, c_[i, :]) for i in range(len(c_inf))]

    fig, ax = plt.subplots(1, 1)
    for i in range(5):
        ax.plot(xi, c_[i, :]/c_inf[i], label="$c_{}$ [{}]".format(i+1, cname_[i]))
        ax.plot(xi, c_intp[i](xi)/c_inf[i], "k:")
    #ax.plot(xi, u_[0, :])
    #ax.plot(xi, u_[1, :])
    ax.set_xlabel(r"$z/\sqrt{t}$")
    ax.set_ylabel(r"$c_i / c_i^\infty$")
    plt.legend()
    plt.show()

    z = np.linspace(0, 3e-3, 1000) # m
    t = np.linspace(0, 1e3, 1001)[1:] # s

    Z, T = np.meshgrid(z, t)
    Xi = Z/np.sqrt(D*T)

    cOH = c_intp[1](Xi)
    print(cOH)

    pH = 14 + np.log10(c0) + np.log10(cOH)
    pHmaxi = np.ceil(pH.max())
    pHmini = np.floor(pH.min())

    #pHlevels = np.linspace(pHmini, pHmaxi, 4*int(pHmaxi-pHmini)+1)

    fig, ax = plt.subplots(1, 1, figsize=(5, 3))
    c = ax.contourf(T, Z/1e-3, pH) #, levels=pHlevels)

    cb = fig.colorbar(c)
    # ax.loglog()
    #ax.semilogy()
    ax.set_xlabel(r"$t$ [s]")
    ax.set_ylabel(r"$z$ [mm]")
    cb.ax.set_ylabel(r"pH")

    fig.tight_layout()
    fig.savefig("spacetime_model2.pdf")

    plt.show()