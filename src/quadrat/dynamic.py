"""Reading windows' signal straight from their sources, as they are drawn.

Provides `SourceWindows`, a reader of a fixed set of windows from
their signal sources at each read. It answers the interface
`quadrat.dataset.LocusDataset` reads signal through, as
`quadrat.cache.SiteReader` states it, and is what
`quadrat.cache.WindowSignalCache` reads the windows it lacks from, so
the two answer alike, byte for byte.

Everything here is package-internal: no name carries a ``# public``
marker and none is re-exported from `quadrat`.
"""

import copy
import hashlib
from importlib.metadata import version

import numpy

from quadrat.cache import SiteReader, require_rows
from quadrat.sources import SITE_DTYPES, SourceStack, framed_key, leaves, site_order

#: The bytes one site takes in a read: its window's place, offset,
#: value and channel, as `SourceWindows` gathers them.
_READ_SITE_BYTES = sum(numpy.dtype(dtype).itemsize for dtype in SITE_DTYPES)

#: Folded into every key first, so a store key can never equal a key
#: minted for anything else from the same bytes.
_KEY_DOMAIN = b"quadrat-filled-windows\x00"


class SourceWindows(SiteReader):
    """Signal for a fixed set of windows, read from its sources at each read.

    The channels are the sources', laid end to end in the order given,
    as `quadrat.sources.SourceStack` lays them. Nothing is kept between
    reads but what the sources keep: every read asks each source for
    the windows it names, every window of a fetch in one call, and the
    draws `quadrat.cache.SiteReader` answers come from one
    `quadrat.sources.SignalSource.sites` of each. A window's sites are
    put in `quadrat.sources.site_order` wherever a source may repeat
    one, so repeated sites add as the window cache adds them. So a
    draw costs what its sources' reads cost, and answers what
    `quadrat.cache.WindowSignalCache` answers for the same windows of
    the same sources, byte for byte, and a total what each source's
    `quadrat.sources.SignalSource.totals` answers.

    :param sources: The sources, each a `quadrat.sources.SignalSource`,
        prepared, in channel order.
    :param chroms: Each window's contig, one per window.
    :param starts: Each window's first base, as integers: the base a
        jitter of ``0`` reads first.
    :param ends: Each window's end, one past its last base.
    :raises ValueError: if ``chroms``, ``starts`` and ``ends`` differ in
        length.
    """

    def __init__(self, sources, chroms, starts, ends):
        chroms = numpy.asarray(chroms, dtype=str)
        starts = numpy.asarray(starts, dtype=numpy.int64)
        ends = numpy.asarray(ends, dtype=numpy.int64)
        if not len(chroms) == len(starts) == len(ends):
            raise ValueError(
                "SourceWindows takes one contig, start and end per window; got "
                "{}, {} and {}.".format(len(chroms), len(starts), len(ends))
            )
        names, codes = numpy.unique(chroms, return_inverse=True)
        self.source = SourceStack(sources)
        self._names = names
        self._codes = codes.astype(numpy.int32)
        self._starts = starts
        self._ends = ends
        self._key = None

    @property
    def n_channels(self):
        """Return how many channels a read answers with."""

        return self.source.n_channels

    @property
    def n_windows(self):
        """Return how many windows this reader reads."""

        return len(self._starts)

    def subset(self, rows):
        """Return a reader over the windows ``rows`` names, in that order.

        The sources are this reader's, with whatever they keep.

        :param rows: Row numbers of this reader's windows, each as
            `quadrat.cache.require_index` takes one.
        :returns: A `SourceWindows` over the same sources.
        :raises TypeError: as `quadrat.cache.require_index` raises.
        :raises IndexError: as `quadrat.cache.require_index` raises.
        """

        rows = require_rows(rows, self.n_windows)
        picked = copy.copy(self)
        picked._codes = self._codes[rows]
        picked._starts = self._starts[rows]
        picked._ends = self._ends[rows]
        picked._key = None
        return picked

    def key(self):
        """Return the key of this reader's windows and sources, which names a store of them.

        `quadrat.cache.WindowSignalCache.open` files a store under it,
        behind the store's layout version. It holds the installed
        version of this package; each source's
        `quadrat.sources.SignalSource.key`, framed as
        `quadrat.sources.framed_key` frames it, in channel order, a
        stack counting as the sources it holds; and every
        window's contig, start and end, in row order. A change to any
        of them files a new store. Made at the first call and kept, so
        a copy of the reader, a worker's among them, answers it without
        asking the sources again.

        :returns: The key, as a hex `str`.
        :raises TypeError: if a source has no key.
        :raises: whatever else a source's ``key`` raises.
        """

        if self._key is None:
            digest = hashlib.sha256()
            digest.update(_KEY_DOMAIN)
            digest.update(version("quadrat").encode())
            for source in leaves([self.source]):
                digest.update(framed_key(source.key()).encode())
            for chrom in self._names[self._codes].tolist():
                digest.update(chrom.encode() + b"\x00")
            digest.update(self._starts.astype("<i8").tobytes())
            digest.update(self._ends.astype("<i8").tobytes())
            self._key = digest.hexdigest()
        return self._key

    def read(self, indices):
        """Return each window's sites and totals over its whole width, in one read of each source.

        :param indices: The windows, as row numbers, each as
            `quadrat.cache.require_index` takes one.
        :returns: A `list`, one entry per window in the order given, of
            ``((pos, val, chan), totals)``: each position holding
            anything, as its offset from the window's start, its value
            and its channel, at the widths
            `quadrat.cache.WindowSignalCache` holds them; and each
            channel's total over the window, ``float64``, as its source
            totals it.
        :raises TypeError: as `quadrat.cache.require_index` raises.
        :raises IndexError: as `quadrat.cache.require_index` raises.
        :raises: whatever a source's read raises.
        """

        rows = require_rows(indices, self.n_windows)
        if not len(rows):
            return []
        unique = numpy.unique(rows)
        parts, totals = self.source.read(*self._bounds(unique))
        sites = self._by_window(parts, len(unique))
        found = {
            row: (sites[place], totals[place])
            for place, row in enumerate(unique.tolist())
        }
        return [found[row] for row in rows.tolist()]

    def read_sites(self, indices):
        """Return each window's sites, as `read` answers them, totalling nothing.

        :raises TypeError: as `quadrat.cache.require_index` raises.
        :raises IndexError: as `quadrat.cache.require_index` raises.
        :raises: whatever a source's read raises.
        """

        rows = require_rows(indices, self.n_windows)
        if not len(rows):
            return []
        unique = numpy.unique(rows)
        sites = self._by_window(self.source.sites(*self._bounds(unique)), len(unique))
        place = {row: at for at, row in enumerate(unique.tolist())}
        return [sites[place[row]] for row in rows.tolist()]

    def totals(self, indices):
        """Return each window's per-channel totals, as the sources' ``totals`` answer them.

        :param indices: The windows, as `read` takes them.
        :returns: A ``float64`` array of shape ``(len(indices),
            n_channels)``.
        :raises TypeError: as `quadrat.cache.require_index` raises.
        :raises IndexError: as `quadrat.cache.require_index` raises.
        """

        return self.source.totals(*self._bounds(require_rows(indices, self.n_windows)))

    def runs(self, rows, budget):
        """Yield ``rows`` as runs to read at once: each on one contig, in order of start, within ``budget``.

        A run holds as many windows as ``budget`` bytes hold were every
        base of every window a site of every channel, the most a read
        of them can answer, and at least one.

        :param rows: Row numbers of this reader's windows, as integers.
        :param budget: The bytes a run's read may take, as an integer.
        :returns: An iterator of ``int64`` arrays of rows.
        """

        rows = numpy.asarray(rows, dtype=numpy.int64)
        if not len(rows):
            return
        rows = rows[numpy.lexsort((self._starts[rows], self._codes[rows]))]
        widths = numpy.maximum(self._ends[rows] - self._starts[rows], 1)
        per_window = int(widths.max()) * max(self.n_channels, 1) * _READ_SITE_BYTES
        size = max(1, int(budget) // per_window)
        codes = self._codes[rows]
        edges = numpy.flatnonzero(numpy.diff(codes)) + 1
        for run in numpy.split(rows, edges):
            for first in range(0, len(run), size):
                yield run[first : first + size]

    def _bounds(self, rows):
        """The contig, start and end of each of ``rows``, as a source's read takes them."""

        return self._names[self._codes[rows]], self._starts[rows], self._ends[rows]

    def _by_window(self, parts, n_windows):
        """Site parts as one ``(pos, val, chan)`` per window of a read, in the read's order.

        Each window's sites are in `quadrat.sources.site_order` where a
        source may repeat one, and otherwise as the sources answered
        them, source by source.
        """

        # An empty part first, so a read of windows holding nothing
        # concatenates to empty arrays of the right types.
        parts = [tuple(numpy.zeros(0, dtype=dtype) for dtype in SITE_DTYPES)] + [
            tuple(
                numpy.asarray(column).astype(dtype, copy=False)
                for column, dtype in zip(part, SITE_DTYPES)
            )
            for part in parts
        ]
        index, pos, val, chan = (numpy.concatenate(column) for column in zip(*parts))
        if self.source.distinct:
            order = numpy.argsort(index, kind="stable")
        else:
            width = int(pos.max()) + 1 if len(pos) else 1
            order = site_order(index, pos, val, chan, width, self.n_channels)
        index, pos, val, chan = index[order], pos[order], val[order], chan[order]
        places = numpy.arange(n_windows)
        lows = numpy.searchsorted(index, places, side="left").tolist()
        highs = numpy.searchsorted(index, places, side="right").tolist()
        return [(pos[lo:hi], val[lo:hi], chan[lo:hi]) for lo, hi in zip(lows, highs)]
