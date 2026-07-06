import numpy as np


def undersample(indices, labels):
    """Randomly drop majority-class samples down to the minority-class count."""
    indices = np.asarray(indices)
    labels = np.asarray(labels)

    pos = indices[labels == 1]
    neg = indices[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return indices

    majority, minority = (neg, pos) if len(neg) > len(pos) else (pos, neg)
    sampled_majority = majority[np.random.choice(len(majority), size=len(minority), replace=False)]

    return np.concatenate([minority, sampled_majority])


def oversample(indices, labels):
    """Randomly duplicate minority-class samples up to the majority-class count."""
    indices = np.asarray(indices)
    labels = np.asarray(labels)

    pos = indices[labels == 1]
    neg = indices[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return indices

    majority, minority = (neg, pos) if len(neg) > len(pos) else (pos, neg)
    sampled_minority = minority[np.random.choice(len(minority), size=len(majority), replace=True)]

    return np.concatenate([majority, sampled_minority])
