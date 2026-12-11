"""

Åshild Telle / UW / 2024

Script for simulating active contraction; over (parts of) one cardiac cycle.

"""

from argparse import ArgumentParser
import numpy as np
import dolfin as df
from mpi4py import MPI
import matplotlib.pyplot as plt
import matplotlib
from mycolorpy import colorlist as mcp
import matplotlib.colors as mcolors


from emimechanicalmodel import (
    load_mesh,
    compute_active_component,
    SarcomereModel,
)

from parameter_setup import (
    add_emi_holzapfel_arguments,
    add_default_arguments,
    add_active_arguments,
    setup_monitor,
)


def read_cl_args():

    parser = ArgumentParser()

    add_default_arguments(parser)
    add_active_arguments(parser)
    parser.set_defaults(mesh_file="meshes/sarcomere/cell_geometries_more/cell_0_with_1_nuclei.h5")

    pp = parser.parse_args()

    return (
        pp.mesh_file,
        pp.output_folder,
        pp.time_max,
        pp.num_time_steps,
        pp.plot_at_peak,
        pp.plot_all_steps,
        pp.verbose,
    )


# read in (relevant) parameters from the command line

(
    mesh_file,
    output_folder,
    time_max,
    num_time_steps,
    plot_at_peak,
    plot_all_steps,
    verbose,
) = read_cl_args()

# compute active stress, given from the Rice model

time = np.linspace(0, time_max, num_time_steps)  # ms
active_values = compute_active_component(time)
active_values *= 150 #*sarcomere_scale

# load mesh, subdomains

mesh, volumes = load_mesh(mesh_file, verbose)
enable_monitor = True  # save output if != None

model = SarcomereModel(
            mesh,
            volumes,
            experiment="contraction",
            active_model="active_stress",
            verbose=verbose,
)

scaling = set(model.sarcomere_scaling.vector()[:])

n = len(scaling)

curves = np.array([
    s * active_values
    for s in scaling
    if s > 0.1
])

mean = curves.mean(axis=0)
std = curves.std(axis=0)

plt.figure(figsize=(3.5, 2.3))

plt.plot(time, mean, color="tab:blue", linewidth=2)

plt.fill_between(
    time,
    mean - std,
    mean + std,
    color="tab:blue",
    alpha=0.25,
)

plt.xlim(0, 500)

plt.xlabel("Time (ms)")
plt.ylabel("Active tension (kPa)")
plt.tight_layout()

plt.savefig("active_tension_sarcomeres.pdf", dpi=300)
plt.show()

