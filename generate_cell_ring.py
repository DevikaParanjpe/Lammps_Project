import numpy as np

def generate_rbc_ring(n_particles=200, radius=10.0):
    coords = []
    for i in range(n_particles):
        theta = 2*np.pi * i / n_particles
        x = radius * np.cos(theta)114
        y = radius * np.sin(theta)
        coords.append([x, y, 0.0])
    return np.array(coords)

coords = generate_rbc_ring(200, 10.0)
np.savetxt("coords.dat", coords)


