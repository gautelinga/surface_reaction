import dolfin as df
import os

class Top(df.SubDomain):
    def __init__(self, Lz):
        self.Lz = Lz
        df.SubDomain.__init__(self)

    def inside(self, x, on_boundary):
        return x[0] > self.Lz - df.DOLFIN_EPS_LARGE and on_boundary
    
class Btm(df.SubDomain):
    def inside(self, x, on_boundary):
        return x[0] < df.DOLFIN_EPS_LARGE and on_boundary

if __name__ == "__main__":
    Nz = 100
    Lz = 1.0  # unit
    D = 1.0
    dt = 0.1
    T = 1.0
    eps = 0.1
    K1 = 2.1
    K2 = 1.2
    c_top = [1.0, 1.0, 1.0, 1.0, 1.0]

    mesh = df.UnitIntervalMesh(Nz)
    scalar_el = df.FiniteElement("CG", mesh.ufl_cell(), 1)
    mixed_el = df.MixedElement([scalar_el,]*5)
    W = df.FunctionSpace(mesh, mixed_el)
    S = df.FunctionSpace(mesh, scalar_el)

    c_ = df.Function(W, name="c")
    c_1 = df.Function(W, name="c_1")

    c = df.TrialFunction(W)
    eta = df.TestFunction(W)

    P = 1./eps * (K1 * c_[3] - c_[1]*c_[4])
    Q = 1./eps * (K2 * c_[2] - c_[1]*c_[3])

    top = Top(Lz)
    btm = Btm()
    subd = df.MeshFunction("size_t", mesh, mesh.topology().dim()-1)
    subd.set_all(0)
    top.mark(subd, 1)
    btm.mark(subd, 2)

    normal = df.FacetNormal(mesh)
    ds = df.Measure("ds", mesh, subdomain_data=subd)

    F = []
    for ci_, ci_1, etai in zip(c_, c_1, eta):
        Fi = (ci_ - ci_1)*etai*df.dx 
        Fi += dt * D * df.dot(df.grad(ci_), df.grad(etai)) * df.dx
        F.append(Fi)
    F = sum(F)
    F += -dt * (P + Q) * eta[1] * df.dx
    F += -dt * (-Q) * eta[2] * df.dx
    F += -dt * (-P + Q) * eta[3] * df.dx
    F += -dt * (P) * eta[4] * df.dx

    F += dt * 2 * D * eta[1] * df.dot(normal, df.grad(c_[0])) * ds(2)

    J = df.derivative(F, u=c_, du=c)

    bcs_top = [df.DirichletBC(W.sub(i), df.Constant(ci_top), subd, 1) for i, ci_top in enumerate(c_top)]
    bcs_btm = [df.DirichletBC(W.sub(0), df.Constant(0.), subd, 2)]
    bcs = [*bcs_btm, *bcs_top]

    prob = df.NonlinearVariationalProblem(F, c_, bcs, J=J)
    sol = df.NonlinearVariationalSolver(prob)

    c_.interpolate(df.Expression(["{}".format(ci_top) for ci_top in c_top], degree=2))
    c_1.vector()[:] = c_.vector()[:]

    xdmff = df.XDMFFile(mesh.mpi_comm(), os.path.join("c.xdmf"))
    xdmff.parameters["functions_share_mesh"] = True
    xdmff.parameters["rewrite_function_mesh"] = False
    xdmff.parameters["flush_output"] = True

    cname = ["a", "b", "c", "d", "e"]

    t = 0
    C_ = c_.split(deepcopy=True)
    for i in range(5):
        xdmff.write(C_[i], t)

    while t < T:
        t += dt
        sol.solve()

        C_ = c_.split(deepcopy=True)
        for i in range(5):
            #C_[i].rename(cname[i], "tmp")
            xdmff.write(C_[i], t)

        c_1.assign(c_)