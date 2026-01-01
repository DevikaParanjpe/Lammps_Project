#!/usr/bin/env python3
"""
make_one_rbc_lammps_data_bonds_angles.py

Generates ONE RBC membrane geometry (biconcave) as a triangulated network and writes
a LAMMPS data file containing Atoms + Bonds + Angles.

- Bonds: unique edges from triangle connectivity
- Angles: unique triplets (i-j-k) built from neighbor pairs around each center node j

LAMMPS:
  atom_style angle
  read_data one_rbc.data

This is a common starting point for spring-network membranes (bonds) plus bending
regularization (angles). Choose your bond/angle styles & coefficients in LAMMPS.
"""

from __future__ import annotations
import argparse
import numpy as np


def clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def generate_rbc_nodes(
    R=3.91,        # radius
    z0=0.81,        # thickness scale
    c0=0.207, c1=2.002, c2=-1.123,
    nr=30, nt=60,
    scale=1.0
):
    """
    Create a closed RBC surface node set with shared rim nodes.

    Returns:
      xyz: (N,3)
      id_top, id_bot: (nr,nt) integer atom IDs (1-indexed)
    """
    r = np.linspace(0.0, R, nr)
    th = np.linspace(0.0, 2.0*np.pi, nt, endpoint=False)
    rr, tt = np.meshgrid(r, th, indexing="ij")

    rho = rr / R
    inside = np.clip(1.0 - rho**2, 0.0, 1.0)
    poly = (c0 + c1*rho**2 + c2*rho**4)
    zz = z0 * np.sqrt(inside) * poly

    xx = rr * np.cos(tt)
    yy = rr * np.sin(tt)

    id_top = np.zeros((nr, nt), dtype=int)
    id_bot = np.zeros((nr, nt), dtype=int)

    xyz = []
    atom_id = 1
    for i in range(nr):
        for j in range(nt):
            if i == nr - 1:
                xyz.append((xx[i, j]*scale, yy[i, j]*scale, 0.0))
                id_top[i, j] = atom_id
                id_bot[i, j] = atom_id
                atom_id += 1
            else:
                xyz.append((xx[i, j]*scale, yy[i, j]*scale, zz[i, j]*scale))
                id_top[i, j] = atom_id
                atom_id += 1
                xyz.append((xx[i, j]*scale, yy[i, j]*scale, -zz[i, j]*scale))
                id_bot[i, j] = atom_id
                atom_id += 1

    return np.asarray(xyz, dtype=float), id_top, id_bot


def build_triangles(id_top: np.ndarray, id_bot: np.ndarray) -> list[tuple[int, int, int]]:
    """Two triangles per quad on each surface; bottom is wound opposite."""
    nr, nt = id_top.shape
    tris: list[tuple[int, int, int]] = []
    for i in range(nr - 1):
        for j in range(nt):
            j2 = (j + 1) % nt

            # Top
            a = int(id_top[i, j])
            b = int(id_top[i + 1, j])
            c = int(id_top[i + 1, j2])
            d = int(id_top[i, j2])
            tris.append((a, b, c))
            tris.append((a, c, d))

            # Bottom (reverse)
            a = int(id_bot[i, j])
            b = int(id_bot[i + 1, j])
            c = int(id_bot[i + 1, j2])
            d = int(id_bot[i, j2])
            tris.append((a, c, b))
            tris.append((a, d, c))
    return tris


def triangles_to_edges(tris: list[tuple[int, int, int]]) -> set[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    for (a, b, c) in tris:
        for u, v in ((a, b), (b, c), (c, a)):
            if u == v:
                continue
            edges.add((u, v) if u < v else (v, u))
    return edges


def edges_to_neighbor_list(edges: set[tuple[int, int]], n_atoms: int) -> list[list[int]]:
    nbr = [[] for _ in range(n_atoms + 1)]  # 1-indexed
    for u, v in edges:
        nbr[u].append(v)
        nbr[v].append(u)
    return nbr


def build_angles_from_neighbors(nbr: list[list[int]]) -> set[tuple[int, int, int]]:
    """
    Build unique angles i-j-k for each center j from all unordered neighbor pairs.
    Canonicalize so i < k to avoid duplicates.
    """
    angles: set[tuple[int, int, int]] = set()
    for j in range(1, len(nbr)):
        neigh = nbr[j]
        if len(neigh) < 2:
            continue
        neigh = sorted(neigh)
        # all pairs (i,k) around j
        for a in range(len(neigh) - 1):
            for b in range(a + 1, len(neigh)):
                i = neigh[a]
                k = neigh[b]
                # canonical ordering for uniqueness
                if i < k:
                    angles.add((i, j, k))
                else:
                    angles.add((k, j, i))
    return angles


def write_lammps_data(
    out_path: str,
    xyz: np.ndarray,
    edges: set[tuple[int, int]],
    angles: set[tuple[int, int, int]],
    mass: float = 1.0,
    pad: float = 1.0
):
    """
    Writes a LAMMPS data file compatible with:
      atom_style angle

    Sections:
      Masses
      Atoms # angle
      Bonds
      Angles
    """
    n_atoms = xyz.shape[0]
    n_bonds = len(edges)
    n_angles = len(angles)

    mins = xyz.min(axis=0) - pad
    maxs = xyz.max(axis=0) + pad

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("LAMMPS data file: one RBC membrane (atoms + bonds + angles)\n\n")
        f.write(f"{n_atoms} atoms\n")
        f.write(f"{n_bonds} bonds\n")
        f.write(f"{n_angles} angles\n\n")
        f.write("1 atom types\n")
        f.write("1 bond types\n")
        f.write("1 angle types\n\n")
        f.write(f"{mins[0]:.8f} {maxs[0]:.8f} xlo xhi\n")
        f.write(f"{mins[1]:.8f} {maxs[1]:.8f} ylo yhi\n")
        f.write(f"{mins[2]:.8f} {maxs[2]:.8f} zlo zhi\n\n")

        f.write("Masses\n\n")
        f.write(f"1 {mass:.6f}\n\n")

        # atom_style angle: atom-ID molecule-ID atom-type x y z
        f.write("Atoms # angle\n\n")
        mol_id = 1
        atom_type = 1
        for i, (x, y, z) in enumerate(xyz, start=1):
            f.write(f"{i} {mol_id} {atom_type} {x:.8f} {y:.8f} {z:.8f}\n")
        f.write("\n")

        f.write("Bonds\n\n")
        bond_type = 1
        for b_id, (u, v) in enumerate(sorted(edges), start=1):
            f.write(f"{b_id} {bond_type} {u} {v}\n")
        f.write("\n")

        f.write("Angles\n\n")
        angle_type = 1
        for a_id, (i, j, k) in enumerate(sorted(angles), start=1):
            f.write(f"{a_id} {angle_type} {i} {j} {k}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="one_rbc.data", help="Output LAMMPS data filename")
    ap.add_argument("--nr", type=int, default=30, help="Radial resolution (>= 6)")
    ap.add_argument("--nt", type=int, default=60, help="Angular resolution (>= 12)")
    ap.add_argument("--scale", type=float, default=1.0, help="Multiply all coordinates by this factor")
    ap.add_argument("--pad", type=float, default=1.0, help="Padding on simulation box")
    args = ap.parse_args()

    nr = int(clip(args.nr, 6, 500))
    nt = int(clip(args.nt, 12, 2000))

    xyz, id_top, id_bot = generate_rbc_nodes(nr=nr, nt=nt, scale=args.scale)
    tris = build_triangles(id_top, id_bot)
    edges = triangles_to_edges(tris)

    nbr = edges_to_neighbor_list(edges, n_atoms=xyz.shape[0])
    angles = build_angles_from_neighbors(nbr)

    # quick bond-length stats (handy to pick bond r0)
    edge_lengths = np.array([np.linalg.norm(xyz[u-1] - xyz[v-1]) for (u, v) in edges])
    print(f"Atoms={xyz.shape[0]} Bonds={len(edges)} Angles={len(angles)}")
    print(f"Bond length mean={edge_lengths.mean():.6f} median={np.median(edge_lengths):.6f} "
          f"min={edge_lengths.min():.6f} max={edge_lengths.max():.6f}")

    write_lammps_data(args.out, xyz, edges, angles, mass=1.0, pad=args.pad)
    print(f"Wrote: {args.out}")


if __name__ == "__main__":
    main()
