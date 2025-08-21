from lxml import etree
import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from react_full import c0
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Postprocess FEM solution")
    parser.add_argument("file", type=str, help="XDMF file")
    return parser.parse_args()


def parse_xdmf(xdmf_path):
    tree = etree.parse(xdmf_path)
    root = tree.getroot()

    entries = []
    geometry_path = None
    topology_path = None

    for el in root[0]:
        if el.tag == "Grid":
            for subel in el:
                if subel.tag == "Grid":
                    #entries_loc = dict()
                    c_path = []
                    for subsubel in subel:
                        if subsubel.tag == "Topology":
                            topology_path = subsubel[0].text.strip().split(":")
                        if subsubel.tag == "Geometry":
                            geometry_path = subsubel[0].text.strip().split(":")
                        if subsubel.tag == "Attribute" and subsubel.attrib["Name"][:1] == "c":
                            c_path.append((subsubel.attrib["Name"], subsubel[0].text.strip().split(":")))
                        if subsubel.tag == "Time":
                            t = float(subsubel.attrib["Value"])
                    entries_loc = (t, dict(c_path))
                    entries.append(entries_loc)
    return topology_path, geometry_path, entries

if __name__ == "__main__":
    args = parse_args()

    key2tex = dict(
        c1=r"$O_2$",
        c2=r"$OH^-$",
        c3=r"$CO_3^{2-}$",
        c4=r"$HCO_3^-$",
        c5=r"$H_2CO_3$"
    )

    topology_path, geometry_path, tsteps = parse_xdmf(args.file) #os.path.join(tsfolder, "c.xdmf"))
    tsfolder = os.path.dirname(args.file)

    with h5py.File(os.path.join(tsfolder, geometry_path[0]), "r") as h5f:
        z_ = np.array(h5f[geometry_path[1]])[:, 0]
    
    #with h5py.File(os.path.join(tsfolder, topology_path[0]), "r") as h5f:
    #    cells = np.array(h5f[topology_path[1]])

    Nz = len(z_)

    keys = set()
    for t, fields in tsteps:
        for key, val in fields.items():
            keys.add(key)
    keys = list(sorted(keys))
    
    print(keys)

    Nt = len(tsteps)
    c_ = dict()
    for key in keys:
        c_[key] = np.zeros((Nt, Nz))
    t_ = np.array([t for t, _ in tsteps])

    for it, (t, fields) in enumerate(tsteps):
        for key in keys:
            c_path = fields[key]
            with h5py.File(os.path.join(tsfolder, c_path[0]), "r") as h5f:
                c_[key][it, :] = np.array(h5f[c_path[1]]).flatten()

    Z, T = np.meshgrid(z_, t_)

    fig, ax = plt.subplots(1, len(keys), figsize=(4*len(keys), 4))

    for i, key in enumerate(keys):
        ax[i].set_title(key2tex[key])
        cc = ax[i].contourf(T, Z/1e-3, c_[key] * c0)
        divider = make_axes_locatable(ax[i])
        cax = divider.append_axes('right', size='5%', pad=0.05)
        fig.colorbar(cc, cax=cax, orientation='vertical')

        #cb.ax.set_ylabel(r"pH")
        ax[i].set_xlabel(r"$t$ [s]")
        ax[i].set_ylabel(r"$z$ [mm]")

    fig.set_tight_layout(True)
    fig.savefig(os.path.join(tsfolder, "spacetime_panels.pdf"))

    fig, ax = plt.subplots(1, 1, figsize=(4, 4))

    pH = 14 + np.log10(c_["c2"] * c0)

    cc = ax.contourf(T, Z/1e-3, pH)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size='5%', pad=0.05)
    cb = fig.colorbar(cc, cax=cax, orientation='vertical')

    cb.ax.set_ylabel(r"pH")
    ax.set_xlabel(r"$t$ [s]")
    ax.set_ylabel(r"$z$ [mm]")

    fig.set_tight_layout(True)
    fig.savefig(os.path.join(tsfolder, "spacetime_pH.pdf"))


    plt.show()