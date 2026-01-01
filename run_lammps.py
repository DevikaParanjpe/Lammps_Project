from lammps import lammps

# Start LAMMPS
lmp = lammps()

# Option A: Direct input commands
lmp.command("units lj")
lmp.command("atom_style molecular")
lmp.command("read_data one_rbc.data")
lmp.command("pair_style soft 1.0")
lmp.command("pair_coeff * * 1.0")
lmp.command("bond_style harmonic")
lmp.command("bond_coeff 1 30.0 1.0")
lmp.command("angle_style cosine/squared")
lmp.command("angle_coeff 1 20.0 60.0")
lmp.command("fix 1 all langevin 1.0 1.0 0.5 12345")
lmp.command("fix 2 all nve")
lmp.command("thermo 100")
lmp.command("dump 1 all atom 100 dump.rbc.lammpstrj")
lmp.command("minimize 1e-6 1e-8 1000 10000")

# Extract final coordinates
natoms = lmp.get_natoms()
xs = lmp.numpy.extract_atom("x")
# print("Final positions:", xs.shape)
