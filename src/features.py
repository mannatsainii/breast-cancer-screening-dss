"""Features module: plain-language meaning of the 30 tumour measurements.

Each of the 10 basic measurements (radius, texture, ...) is recorded in three ways:
the average over all cells ("mean"), how much it varies ("error"), and the largest
value seen ("worst"). 10 measurements x 3 = 30 numbers per patient.
"""

BASE_MEANING = {
    "radius": "distance from the centre of a cell nucleus to its edge",
    "texture": "how much the grey shade varies across the nucleus (surface roughness)",
    "perimeter": "length of the boundary around the nucleus",
    "area": "size of the nucleus",
    "smoothness": "how smooth the edge is (small local changes in radius)",
    "compactness": "how tightly packed the shape is (perimeter squared / area - 1)",
    "concavity": "how deep the dents in the outline are",
    "concave points": "number of dents in the outline",
    "symmetry": "how symmetric the shape is",
    "fractal dimension": "how irregular, coastline-like, the outline is",
}


def describe_feature(name):
    """Return a one-line plain-English meaning for a feature name such as 'worst radius'."""
    if name.startswith("mean "):
        prefix, base = "Average", name[len("mean "):]
    elif name.startswith("worst "):
        prefix, base = "Largest (worst) value", name[len("worst "):]
    elif name.endswith(" error"):
        prefix, base = "Variation across cells", name[: -len(" error")]
    else:
        raise ValueError(f"Unknown feature name: {name}")
    if base not in BASE_MEANING:
        raise ValueError(f"Unknown feature name: {name}")
    return f"{prefix}: {BASE_MEANING[base]}"
