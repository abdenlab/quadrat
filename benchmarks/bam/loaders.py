"""The names a benchmark loader goes by, shared by the cell and the grid.

A loader is a signal source and a cache choice, named ``<source>+<cache>``;
`LOADERS` gives three pairings names of their own. This module imports
nothing of quadrat, so run_grid.py reads it on the host, where the package
need not be installed.
"""

#: How a cell's channels are given to the loader as signal sources; the
#: docstring of bam_reader.py says what each is.
SOURCES = ("whole", "regions", "bigwig")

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


def loader_spec(name):
    """The ``(source, cache)`` a loader's name gives, each as `SOURCES` and `CACHES` name it."""

    if name in LOADERS:
        return LOADERS[name]
    source, _, cache = name.partition("+")
    if source not in SOURCES or cache not in CACHES:
        raise ValueError(
            "{!r} names no loader: one of {}, or <source>+<cache> with a source "
            "of {} and a cache of {}".format(
                name, ", ".join(LOADERS), ", ".join(SOURCES), ", ".join(CACHES)
            )
        )
    return source, cache


def loader_name(name):
    """A loader's name, checked, for use as an argparse ``type``; a reference's passes."""

    if name not in REFERENCES:
        loader_spec(name)
    return name
