"""Keep strokes and markers legible at the journal's 4.25-inch figure width."""
from matplotlib.collections import Collection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def finalize(fig):
    minimum = fig.get_figwidth() / 4.25
    for artist in fig.findobj():
        if isinstance(artist, (Line2D, Patch)):
            width = artist.get_linewidth()
            if width > 0:
                artist.set_linewidth(max(minimum, width))
        if isinstance(artist, Line2D) and artist.get_markersize() > 0:
            artist.set_markersize(max(minimum, artist.get_markersize()))
        if isinstance(artist, Collection):
            artist.set_linewidth([max(minimum, w) if w > 0 else 0 for w in artist.get_linewidths()])
