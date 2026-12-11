import numpy as np


def top_pairs(scores, ids,  k, mask=None):
  """Top-k (job_id, score) pairs, optionally restricted to mask == True."""
  if mask is not None:
    scores = np.where(mask, scores, -np.inf)
    n_valid = int(mask.sum())
  else:
    n_valid = len(scores)
  k = min(k, n_valid)
  if k <= 0:
    return []
  top = np.argpartition(-scores, k-1)[:k]
  top = top[np.argsort(-scores[top])]
  return [(int(ids[i]), float(scores[i])) for i in top]