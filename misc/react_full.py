import dolfin as df
import os
import numpy as np
import argparse

mpi_comm = df.MPI.comm_world
mpi_rank = mpi_comm.Get_rank()

c0 = 1e-7 # mol/L, numerical scaling parameter

class Top(df.SubDomain):
    def __init__(self, Lz):
        self.Lz = Lz
        df.SubDomain.__init__(self)

    def inside(self, x, on_boundary):
        return x[0] > self.Lz - df.DOLFIN_EPS_LARGE and on_boundary
    
class Btm(df.SubDomain):
    def inside(self, x, on_boundary):
        return x[0] < df.DOLFIN_EPS_LARGE and on_boundary

def parse_args():
    parser = argparse.ArgumentParser(description="Full FEM solution")
    #parser.add_argument("file", type=str, help="XDMF file")
    parser.add_argument("--sameD", action="store_true", help="Enforce same D")
    parser.add_argument("--nobuffer", action="store_true", help="Turn off buffer in bulk")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()

    Nz = 100
    L = 1e-2 # m 
    # D = 2e-9 # m2/s
    dt = 0.1
    T = 1000.0 # s
    eps = 0.01

    foldername = ["_results"]

    cname_ = [r"$O_2$", r"$OH^-$", r"$CO_3^{2-}$", r"$HCO_3^-$", r"$H_2CO_3$"]

    D_ = np.array([
        2e-9, # O2
        5e-9, # OH^-
        0.955e-9, # CO3^2-
        1.19e-9, # HCO3^-
        2e-9 # H2CO3
    ]) # m2/s

    if args.sameD:
        D_[:] = D_[0]
        foldername.append("sameD")

    c_inf_in = np.array([
        2.031e-5, # O2
        6.570e-7, # 10**-7.3, # OH^-
        4.847e-5, # 1.115e-5, # CO3^2-
        1.170e-2, # 2.060e-2, # HCO3^-
        3.661e-4  # 6.760e-3  # H2CO3
    ])  # mol/L

    # K_ = [10**-4.6693, 10**-8.6474] # [2.141e-5, 2.252e-9] # mol/L
    # Setting equilibrium constants to ensure that far-field concentrations are consistent
    K_in = np.array([c_inf_in[3]*c_inf_in[1]/c_inf_in[2], c_inf_in[1]*c_inf_in[4]/c_inf_in[3]])
    K_ = K_in/c0
    c_inf_ = c_inf_in / c0

    if args.nobuffer:
        c_inf_[2:] = 0.0
        foldername.append("nobuffer")
    foldername = "_".join(foldername)[1:]

    mesh = df.UnitIntervalMesh(Nz)
    mesh.coordinates()[:] *= L
    scalar_el = df.FiniteElement("CG", mesh.ufl_cell(), 1)
    mixed_el = df.MixedElement([scalar_el,]*5)
    W = df.FunctionSpace(mesh, mixed_el)
    S = df.FunctionSpace(mesh, scalar_el)

    c_ = df.Function(W, name="c")
    c_1 = df.Function(W, name="c_1")

    c = df.TrialFunction(W)
    eta = df.TestFunction(W)

    Q = 1./eps * (K_[0] * c_[2] - c_[1]*c_[3])
    P = 1./eps * (K_[1] * c_[3] - c_[1]*c_[4])

    top = Top(L)
    btm = Btm()
    subd = df.MeshFunction("size_t", mesh, mesh.topology().dim()-1)
    subd.set_all(0)
    top.mark(subd, 1)
    btm.mark(subd, 2)

    normal = df.FacetNormal(mesh)
    ds = df.Measure("ds", mesh, subdomain_data=subd)

    F = []
    for i, (ci_, ci_1, etai) in enumerate(zip(c_, c_1, eta)):
        Fi = (ci_ - ci_1)*etai*df.dx 
        Fi += dt * D_[i] * df.dot(df.grad(ci_), df.grad(etai)) * df.dx
        F.append(Fi)
    F = sum(F)
    F += -dt * (P + Q) * eta[1] * df.dx
    F += -dt * (-Q) * eta[2] * df.dx
    F += -dt * (-P + Q) * eta[3] * df.dx
    F += -dt * (P) * eta[4] * df.dx

    F += dt * 2 * D_[0] * eta[1] * df.dot(normal, df.grad(c_[0])) * ds(2)

    J = df.derivative(F, u=c_, du=c)

    bcs_top = [df.DirichletBC(W.sub(i), df.Constant(ci), subd, 1) for i, ci in enumerate(c_inf_)]
    bcs_btm = [df.DirichletBC(W.sub(0), df.Constant(0.), subd, 2)]
    bcs = [*bcs_btm, *bcs_top]

    prob = df.NonlinearVariationalProblem(F, c_, bcs, J=J)
    sol = df.NonlinearVariationalSolver(prob)

    c_.interpolate(df.Expression(["{}".format(ci_top) for ci_top in c_inf_], degree=2))
    c_1.vector()[:] = c_.vector()[:]

    if mpi_rank == 0 and not os.path.exists(foldername):
        os.makedirs(foldername)

    xdmff = df.XDMFFile(mesh.mpi_comm(), os.path.join(foldername, "c.xdmf"))
    xdmff.parameters["functions_share_mesh"] = True
    xdmff.parameters["rewrite_function_mesh"] = False
    xdmff.parameters["flush_output"] = True

    cname = ["c1", "c2", "c3", "c4", "c5"]

    t = 0
    C_ = c_.split(deepcopy=True)
    for i in range(5):
        C_[i].rename(cname[i], cname[i])
        xdmff.write(C_[i], t)

    it = 0
    while t < T:
        t += dt
        it += 1
        sol.solve()

        if it % 10 == 0:
            if mpi_rank == 0:
                print("t = {}".format(t))
            C_ = c_.split(deepcopy=True)
            for i in range(5):
                C_[i].rename(cname[i], cname[i])
                xdmff.write(C_[i], t)

        c_1.assign(c_)