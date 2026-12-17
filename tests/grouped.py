"""A reader of windows' sites held as grouped arrays, for the tests.

In a module of its own because it subclasses `quadrat.cache.SiteReader`,
and `tests.builders`, which the conftest imports, must leave the package
unimported until a test asks for it.
"""

from quadrat.cache import SiteReader, require_index


class GroupedReader(SiteReader):
    """A reader of windows' sites held as grouped arrays, in memory.

    Answers draws as `quadrat.cache.WindowSignalCache` and
    `quadrat.dynamic.SourceWindows` answer them for the same windows,
    through `quadrat.cache.SiteReader`, so a test that wants a reader
    whose sites it chose, or the grouping of a window set as a
    reference, needs neither a store nor a source. Pickles, so a
    dataset over it can be copied into workers.
    """

    def __init__(self, offsets, pos, val, chan, n_channels):
        self.arrays = (offsets, pos, val, chan)
        self._n_channels = int(n_channels)
        self._local = None

    @property
    def n_channels(self):
        return self._n_channels

    @property
    def n_windows(self):
        return len(self.arrays[0]) - 1

    def read_sites(self, indices):
        offsets, pos, val, chan = self.arrays
        sites = []
        for index in indices:
            index = require_index("index", index, self.n_windows)
            first, last = int(offsets[index]), int(offsets[index + 1])
            sites.append((pos[first:last], val[first:last], chan[first:last]))
        return sites
