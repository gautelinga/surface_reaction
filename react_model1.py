import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf

def conc_OH(z, t, D_a, D_b, a_0, b_0):
   kappa = D_b/D_a
   return 2*kappa**-0.5*a_0 * (1 - erf(z / (2*np.sqrt(D_b*t+1e-23)))) + b_0

if __name__ == "__main__":
   D_b = 5e-9 # m^2/s
   D_a = 2e-9 # m^2/s
   a_0 = 2e-5 # mol/L
   b_0 = 1e-7 # mol/L

   z = np.linspace(0, 1e-2, 1000) # m
   t = np.linspace(0, 1e3, 1000) # s

   Z, T = np.meshgrid(z, t)

   pH = 14 + np.log10(conc_OH(Z, T, D_a, D_b, a_0, b_0))

   pHmaxi = np.ceil(pH.max())
   pHmini = np.floor(pH.min())

   pHlevels = np.linspace(pHmini, pHmaxi, 4*int(pHmaxi-pHmini)+1)

   fig, ax = plt.subplots(1, 1, figsize=(5, 3))
   c = ax.contourf(T, Z/1e-3, pH, levels=pHlevels)
   cb = fig.colorbar(c)
   # ax.loglog()
   #ax.semilogy()
   ax.set_xlabel(r"$t$ [s]")
   ax.set_ylabel(r"$z$ [mm]")
   cb.ax.set_ylabel(r"pH")

   fig.tight_layout()
   fig.savefig("spacetime_model1.pdf")

   plt.show()
