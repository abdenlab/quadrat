"""The names a benchmark loader goes by, shared by the cell and the grid.

A loader is a signal source and a cache choice, named ``<source>+<cache>``;
`LOADERS` gives three pairings names of their own. A ``regions`` source may
name the reader it is read through in brackets, ``regions[<reader>]``, one
of `READERS`; without one it is read through the package's default. This
module imports nothing of quadrat, so run_grid.py reads it on the host,
where the package need not be installed.
"""

#: How a cell's channels are given to the loader as signal sources; the
#: docstring of bam_reader.py says what each is.
SOURCES = ("whole", "regions", "bigwig")

#: The readers a ``regions`` source can name, beside the default, each by
#: the module it needs: ``oxbow`` is `quadrat.managed.OxbowRegions`, which
#: needs oxbow2.
READERS = {"oxbow": "oxbow"}

#: The loader's cache choices, by the name a cell gives one: ``on`` and
#: ``warm`` are ``cache=True``, ``warm`` also calling the loader's ``warm()``
#: before its first batch, and ``off`` is ``cache=False``.
CACHES = {"on": True, "warm": True, "off": False}

#: The pairings of a source and a cache that have a name of their own, in
#: the order the grids run them. Any other is named ``<source>+<cache>``.
LOADERS = {
    "pileup": ("whole", "warm"),
    "dynamic_cached": ("regions", "on"),
    "dynamic": ("regions", "off"),
}

#: The two reference readers, which read outside the package.
REFERENCES = ("bam", "polarsbio")

#: Every pairing of a way of piling the BAMs up with a cache choice, the
#: three with names of their own under those names.
PAIRINGS = [*LOADERS, "whole+on", "whole+off", "regions+warm"]

#: Every pairing of a ``regions`` source read through oxbow2 with a cache
#: choice, which a run skips where oxbow2 is not installed.
OXBOW_PAIRINGS = ["regions[oxbow]+{}".format(cache) for cache in CACHES]


def source_spec(source):
    """The ``(kind, reader)`` a source's name gives: a kind of `SOURCES`, and a reader of `READERS` or ``None``; ``(None, None)`` where the name is no source."""

    kind, bracket, reader = source.partition("[")
    if not bracket:
        return (source, None) if source in SOURCES else (None, None)
    if kind != "regions" or not reader.endswith("]") or reader[:-1] not in READERS:
        return None, None
    return kind, reader[:-1]


def loader_spec(name):
    """The ``(source, cache)`` a loader's name gives: a source `source_spec` reads, and a cache of `CACHES`."""

    if name in LOADERS:
        return LOADERS[name]
    source, _, cache = name.partition("+")
    if source_spec(source)[0] is None or cache not in CACHES:
        raise ValueError(
            "{!r} names no loader: one of {}, or <source>+<cache> with a source "
            "of {}, or regions[<reader>] with a reader of {}, and a cache of "
            "{}".format(
                name,
                ", ".join(LOADERS),
                ", ".join(SOURCES),
                ", ".join(READERS),
                ", ".join(CACHES),
            )
        )
    return source, cache


def loader_name(name):
    """A loader's name, checked, for use as an argparse ``type``; a reference's passes."""

    if name not in REFERENCES:
        loader_spec(name)
    return name
