"""Camera-plane directions of the upper arms, forearms, thighs and shins."""

import numpy as np


EDGES = np.array([(0, 2), (2, 4), (1, 3), (3, 5), (6, 8), (8, 10), (7, 9), (9, 11)])


def directions(points, valid):
    vectors = points[:, EDGES[:, 1]] - points[:, EDGES[:, 0]]
    lengths = np.linalg.norm(vectors, axis=2)
    visible = valid[:, EDGES].all(axis=2) & (lengths >= 3)
    return np.where(visible[:, :, None], vectors / np.maximum(lengths[:, :, None], 1), 0).astype("<f4")


def similarities(subject, candidates):
    common = np.any(subject != 0, axis=1) & np.any(candidates != 0, axis=2)
    dots = (candidates * subject).sum(axis=2)
    scores = (dots * common).sum(axis=1) / np.maximum(common.sum(axis=1), 1)
    return scores, common
