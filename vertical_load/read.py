from firedrake import *
from firedrake.output import VTKFile
import sys

with CheckpointFile(sys.argv[1], 'r') as afile:
    mesh = afile.load_mesh("mesh")
    sol = afile.load_function(mesh, "sol")

V = VectorFunctionSpace(mesh, 'DG', 2, dim=3)

aux = Function(V, name='surf')    
file = VTKFile('res.pvd')
x = SpatialCoordinate(mesh)
aux.interpolate(sol - as_vector((x[0], x[1], 0)))
file.write(aux)
