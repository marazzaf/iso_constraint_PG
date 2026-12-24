from firedrake import *
from firedrake.petsc import PETSc
import sys

with CheckpointFile(sys.argv[1], 'r') as afile: #LVPP $gf
    mesh = afile.load_mesh("mesh")
    y = afile.load_function(mesh, "sol") #sol #solution

import numpy as np

# Define the start and end points of the line
start_point = np.array([0, 4])
end_point = np.array([4, 0])

# Number of sample points
n_points = 100

# Generate points along the line
line_points = np.linspace(start_point, end_point, n_points)

#Values
values = np.array([y.at(tuple(p)) for p in line_points]) - np.array([[p[0], p[1], 0] for p in line_points])
norms = np.linalg.norm(values, axis=1)

import matplotlib.pyplot as plt

x_coords = line_points[:, 0]
plt.plot(x_coords, norms)
#plt.xlabel("x")
#plt.ylabel("u(x, 0)")
#plt.title("Function values along y = 0")
#plt.grid(True)
plt.savefig('PG.pdf')
plt.show()
