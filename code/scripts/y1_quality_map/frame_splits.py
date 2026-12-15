"""Contiguous frame folds shared by the Y1 quality-estimation experiments."""

from math import ceil


NBLOCK = 5
EMBARGO = 5


def blocked_folds(frames, n_block=NBLOCK, embargo=EMBARGO):
    frames = sorted(frames)
    size = ceil(len(frames) / n_block)
    folds = []
    for index in range(n_block):
        held_out = set(frames[index * size : (index + 1) * size])
        if held_out:
            low, high = min(held_out), max(held_out)
            training = {frame for frame in frames if frame < low - embargo or frame > high + embargo}
            folds.append((training, held_out))
    return folds
