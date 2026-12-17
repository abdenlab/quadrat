# quadrat

Sequence-to-function training data, straight from BAM.

A quadrat is the fixed-size frame a field ecologist drops on the ground to tally everything inside it, moved across a landscape by a sampling design chosen separately from the frame. This package is that: a fixed-length window, placed at loci by a sampling scheme, tallying the positions that fall inside.

Everything between a set of alignments and a batch of `(sequence, signal)` pairs is independent of the model that consumes them. `quadrat` implements that span — the pileup, the window cache, the sampler and the loader — so any sequence-to-function architecture can be trained without reimplementing it.

## Status

Under construction. The data path is being extracted from [cherimoya](https://github.com/conradbzura/cherimoya); see [#1](https://github.com/abdenlab/quadrat/issues/1) for the specification and the slices it lands in.

## Install

Nothing is published yet. Once the data path lands, the two installs will be:

```bash
pip install quadrat            # verify and inspect tracks, and train from bigWigs
pip install "quadrat[pileup]"  # also build them from alignments
```

The `pileup` extra is the engine: [polars-bio](https://github.com/biodatageeks/polars-bio), which reads alignments, and [giql](https://github.com/abdenlab/giql), which transpiles interval joins. Whatever reads alignments through polars-bio or joins intervals needs it, and building tracks from alignments does both; reading a track that already exists does neither, and nor does reading alignments by region through oxbow2 when the reference has a `.fai` index beside it or one can be written there (otherwise contig lengths are read through polars-bio).

The base install is for a track that already exists: it verifies one, lists the contigs it holds, and reads the record it was written with. That is enough to inspect a corpus someone else piled up, and it is the install `quadrat`'s package docstring states the import guarantee about.

The extra resolves with `uv` and not yet with pip, because one of its dependencies is pinned to a git revision that only `uv` reads — the comment on `[tool.uv.sources]` in `pyproject.toml` says why and when that changes.

A bigWig is the other form a track takes. Wherever the loader, `extract_loci` or `TrackStore` takes a track, it takes a bigWig, told by its first bytes rather than its name and read through [figwig](https://pypi.org/project/figwig/), which the base install brings, only over the windows it needs. Signal converted elsewhere, by `figwig bam2bw` or downloaded from ENCODE, trains without a pileup, and its values reach a batch byte for byte as tangermeme's `extract_loci` reads them. Training from bigWigs alone needs only the base install, given a reference that is indexed or can be; `group_track`, `load_windows` and `extract_loci` state when the `pileup` extra is needed.

Every channel is read through a signal source: a Parquet track, a bigWig, alignments (`quadrat.managed.Alignments`, piled up whole into tracks once, or by region as windows are read, through polars-bio by default or through oxbow2 with `reader=quadrat.managed.OxbowRegions` where oxbow2 is built and installed, a reader that may change until the readers are published), or a caller's own subclass of `quadrat.sources.SignalSource`, whose docstring states the interface; it is supported, but may change until the loader and its sources are published. A path is shorthand for the built-in source of what is at it. The loader takes sources and makes one choice about signal, the same whatever they read from: whether to keep what it reads in a window cache, one memory-mapped store that every worker shares, filled as windows are first read or, through the loader's `warm()`, before training; or to keep none.

## Development

```bash
uv sync --locked --all-extras                     # install, pileup engine included
uv run pytest -q                                  # run the suite
uv run ruff format --check src tests build-hooks   # check formatting
uv run ruff check src tests build-hooks            # lint
```

The version is the repository's rather than a literal in the tree: a `vMAJOR.MINOR.PATCH` tag names a release, and a commit between tags reports the last release plus the commit it is, so releasing is pushing a tag and nothing in the tree changes for one. A build from a tree that is not a checkout — an unpacked source distribution — reports the version that distribution was built with.

`uv sync --locked --no-dev` installs what `pip install quadrat` will, which is the base install the import guarantee above is about; CI runs it as a job of its own.

## License

MIT.
