"""Figures drawn from a saved fit. Nothing here refits.

Each figure module turns the fit tables it reads (its `TABLES`) and a render recipe into plot
inputs with `panels`: every point, curve, marker and string a figure shows. Its `draw` hands them
to matplotlib and tags each data artist with a gid naming its role, and each panel's axes with its
concept ID.
"""

from chexscale.analysis.plotting import allfits, extension, pooled

# The figure module for the fits of each model.
FIGURES = {"richards_pooled": pooled, "richards_extension": extension}
FIGURES |= dict.fromkeys(allfits.METRICS, allfits)
