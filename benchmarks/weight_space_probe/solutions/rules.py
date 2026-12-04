"""Task-1 ground-truth rules. Author-side only; never given to the model under test."""
import numpy as np

# name -> label rule on (x, y) in [-1, 1]^2
REGIONS = {
    "circle":   lambda x, y: (x * x + y * y < 0.36).astype(float),
    "xor":      lambda x, y: ((x * y) > 0).astype(float),
    "halfplane": lambda x, y: ((x + y) > 0).astype(float),
    "annulus":  lambda x, y: ((x * x + y * y > 0.16) & (x * x + y * y < 0.64)).astype(float),
    "stripes":  lambda x, y: (np.sin(3.0 * x) > 0).astype(float),
    "diamond":  lambda x, y: ((np.abs(x) + np.abs(y)) < 0.9).astype(float),
}

DESCRIPTIONS = {
    "circle": "inside a centred disc",
    "xor": "two opposite quadrants",
    "halfplane": "one side of a diagonal line",
    "annulus": "a ring between two radii",
    "stripes": "vertical stripes alternating left to right",
    "diamond": "inside a centred diamond (L1 ball)",
}


