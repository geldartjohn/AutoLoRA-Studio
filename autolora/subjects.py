"""Cosine similarity and centroid clustering for subject photo embeddings."""
from __future__ import annotations

import numpy as np

# Bound the scratch space for similarities, even when every photo is different.
_BLOCK = 256


def _closest_pair(centers: np.ndarray, threshold: float) -> tuple[int, int] | None:
    """Find the strongest qualifying pair without allocating a k × k matrix."""
    best = None
    best_score = -np.inf
    for start in range(0, len(centers), _BLOCK):
        block = centers[start:start + _BLOCK]
        scores = block @ centers[start:].T
        np.fill_diagonal(scores, -np.inf)
        i, j = np.unravel_index(scores.argmax(), scores.shape)
        score = scores[i, j]
        if score >= threshold and score > best_score:
            best = (start + min(i, j), start + max(i, j))
            best_score = score
    return best


def cluster_embeddings(embeddings: np.ndarray, threshold: float) -> np.ndarray:
    """Group embeddings by cosine similarity to centroids, largest groups first."""
    count = len(embeddings)
    if count == 0:
        return np.zeros(0, dtype=np.int64)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Object embeddings must be finite, nonzero vectors.")
    vectors = embeddings / norms
    sums = np.empty_like(vectors)
    # A folder often contains a single item. If even the last shot resembles
    # the first, test every shot against the running centroid in one pass.
    # Reuse the sums buffer and leave borderline comparisons to the loop below.
    if count >= 8 and vectors[0] @ vectors[-1] > threshold:
        running = sums[:-1]
        np.cumsum(vectors[:-1], axis=0, out=running)
        dots = np.einsum("ij,ij->i", running, vectors[1:])
        lengths = np.sqrt(np.einsum("ij,ij->i", running, running))
        if (dots > (threshold + 1e-4) * lengths).all():
            return np.zeros(count, dtype=np.int64)

    # Only renormalize the group that changed.
    centers = np.empty_like(vectors)
    labels = np.empty(count, dtype=np.int64)
    groups = 0
    for index, vector in enumerate(vectors):
        if groups:
            similarities = centers[:groups] @ vector
            best = similarities.argmax()
            if similarities[best] >= threshold:
                total = sums[best]
                total += vector
                centers[best] = total / np.sqrt(total @ total)
                labels[index] = best
                continue
        sums[groups] = centers[groups] = vector
        labels[index] = groups
        groups += 1
    # Singleton centers have never moved, so no pair can meet the threshold.
    if groups == count or groups == 1:
        return labels

    # Merge clusters whose centroids agree strongly.
    while groups > 1:
        pair = _closest_pair(centers[:groups], threshold + 0.06)
        if pair is None:
            break
        keep, drop = pair
        sums[keep] += sums[drop]
        centers[keep] = sums[keep] / np.linalg.norm(sums[keep])
        groups -= 1
        sums[drop:groups] = sums[drop + 1:groups + 1]
        centers[drop:groups] = centers[drop + 1:groups + 1]
        labels[labels == drop] = keep
        labels[labels > drop] -= 1

    # One reassignment pass reduces order dependence.
    for start in range(0, count, _BLOCK):
        scores = vectors[start:start + _BLOCK] @ centers[:groups].T
        best = np.argmax(scores, axis=1)
        confident = scores[np.arange(len(best)), best] >= threshold
        block = labels[start:start + _BLOCK]
        block[confident] = best[confident]

    # Relabel by cluster size, largest first.
    order = np.argsort(-np.bincount(labels), kind="stable")
    return np.argsort(order)[labels]


def centroid(vectors: list[np.ndarray]) -> np.ndarray | None:
    if not vectors:
        return None
    mean = np.mean(np.stack(vectors), axis=0)
    norm = np.linalg.norm(mean)
    return mean / norm if norm else None
