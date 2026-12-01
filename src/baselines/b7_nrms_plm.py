"""NRMS with a frozen MiniLM article encoder."""

import numpy as np
import torch

from src.baselines.b6_nrms_glove import fit_nrms


def fit_nrms_plm(rows, store, **settings):
    dimension = store.vectors.shape[1]
    # Reserve index zero for missing articles and history padding.
    inputs = np.vstack((np.zeros((1, dimension), dtype=np.float32), store.vectors))
    indices = {item: position + 1 for item, position in store.indices.items()}
    return fit_nrms(rows, indices, torch.from_numpy(inputs), None, dimension=dimension, **settings)
