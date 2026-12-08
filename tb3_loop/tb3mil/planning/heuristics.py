import numpy as np


def euclidean(a, b, cell_size=1.0):
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return cell_size * np.sqrt(dx ** 2 + dy ** 2)


def chebyshev(a, b, cell_size=1.0):
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return cell_size * max(dx, dy)


def octile(a, b, cell_size=1.0):
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return cell_size * (max(dx, dy) + (np.sqrt(2) - 1) * min(dx, dy))


def diagonal(a, b, cell_size=1.0):
    return octile(a, b, cell_size)
