import numpy as np

# ==============================
# USER PARAMETERS
# ==============================

N_NODES = 200              # number of membrane particles
RADIUS = 10.0              # base radius
SICKLE_FACTOR = 1.5        # >1.0 gives sickle shape (elongation)
MASS = 1.0

ATOM_TYPE = 1
BOND_TYPE = 1
ANGLE_TYPE = 1

OUTPUT_FILE = "rbc.data"

# ==============================
# GEOMETRY GENERATION
# ==============================

def generate_sickle_ring(n, r, sickle_factor):
    """
    Generates a 2D sickle-shaped RBC ring in XY plane
    """
    coords = []
    for i in range(n):
        theta = 2 * np.pi * i / n

        # elongate x-direction to create sickle-like shape
        x = r * sickle_factor * np.cos(theta)
        y = r * np.sin(theta)
        z = 0.0

        coords.append([x, y, z])
    return np.array(coords)


coords = generate_sickle_ring(N_NODES, RADIUS, SICKLE_FACTOR)

# ==============================
# TOPOLOGY
# ==============================

# Bonds: connect i -> i+1 (ring)
bonds = []
for i in range(N_NODES):
    a1 = i + 1
    a2 = (i + 1) % N_NODES + 1
    bonds.append((BOND_TYPE, a1, a2))

# Angles: i-1, i, i+1
angles = []
for i in range(N_NODES):
    a1 = (i - 1) % N_NODES + 1
    a2 = i + 1
    a3 = (i + 1) % N_NODES + 1
    angles.append((ANGLE_TYPE, a1, a2, a3))

# ==============================
# WRITE LAMMPS DATA FILE
# ==============================

with open(OUTPUT_FILE, "w") as f:
    f.write("LAMMPS RBC Coarse-Grained Membrane\n\n")

    f.write(f"{N_NODES} atoms\n")
    f.write(f"{len(bonds)} bonds\n")
    f.write(f"{len(angles)} angles\n\n")

    f.write("1 atom types\n")
    f.write("1 bond types\n")
    f.write("1 angle types\n\n")

    # Box (large enough to avoid boundary effects)
    box = 3 * RADIUS * SICKLE_FACTOR
    f.write(f"{-box} {box} xlo xhi\n")
    f.write(f"{-box} {box} ylo yhi\n")
    f.write(f"{-box} {box} zlo zhi\n\n")

    # Masses
    f.write("Masses\n\n")
    f.write(f"{ATOM_TYPE} {MASS}\n\n")

    # Atoms section
    f.write("Atoms\n\n")
    for i, (x, y, z) in enumerate(coords):
        atom_id = i + 1
        mol_id = 1
        f.write(f"{atom_id} {mol_id} {ATOM_TYPE} {x:.6f} {y:.6f} {z:.6f}\n")

    # Bonds section
    f.write("\nBonds\n\n")
    for i, (btype, a1, a2) in enumerate(bonds):
        bond_id = i + 1
        f.write(f"{bond_id} {btype} {a1} {a2}\n")

    # Angles section
    f.write("\nAngles\n\n")
    for i, (atype, a1, a2, a3) in enumerate(angles):
        angle_id = i + 1
        f.write(f"{angle_id} {atype} {a1} {a2} {a3}\n")

print(f"LAMMPS data file written to: {OUTPUT_FILE}")
