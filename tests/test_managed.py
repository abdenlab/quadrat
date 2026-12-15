"""Tests for alignments as a signal source.

`Alignments` is pinned on what it accepts and refuses, subclassing
included, and on being a value. `alignments_key` is pinned on each
input that moves it, and `managed_tracks` on piling an entry up once,
reusing it, and answering what a direct `quadrat.pileup_alignments`
call writes. `Alignments.prepare` is pinned on where it piles the
alignments up whole and the source it answers over the tracks.
`EngineRegions` is pinned on what it refuses, the longest spans it
keeps and the batches it yields, and `AlignmentRegions` on answering,
byte for byte, what the tracks of the same alignments answer, through
the default reader and through a caller's own. The loader's own use of
them is pinned in ``tests/test_loader.py``.

Ordered foundational to derived, so ``pytest -x`` stops at the most
fundamental failure.
"""

import dataclasses
import fcntl
import gc
import multiprocessing
import os
import pathlib
import pickle
import shutil
import time

import numpy
import polars
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from quadrat import Aggregate, cache, managed, pileup_alignments, sources, tables
from tests import TWO_CONTIGS, aggregates, builders

#: Path names a property draws: short, and safe in every spelling.
_path_names = st.text(
    alphabet=st.characters(whitelist_categories=("Ll", "Nd")), min_size=1, max_size=8
).map(lambda name: name + ".bam")

#: A path name in one of the three spellings `Alignments` accepts.
_spelled_paths = st.one_of(
    _path_names,
    _path_names.map(os.fsencode),
    _path_names.map(pathlib.Path),
)

#: Records placed by hand over `TWO_CONTIGS`, as `corpus_factory` takes
#: ``reads``: both strands, records sharing a 5' end, one longer than
#: the rest, some across a bound of `SEVERAL_CONTIGS`' windows, and
#: none reaching ``chr1`` from 600 to 800.
PLACED_READS = (
    ("a", "chr1", 10, "20M", 0),
    ("b", "chr1", 15, "20M", 0),
    ("c", "chr1", 15, "20M", 0),
    ("d", "chr1", 30, "20M", 16),
    ("e", "chr1", 100, "20M", 0),
    ("f", "chr1", 100, "20M", 16),
    ("g", "chr1", 180, "60M", 0),
    ("h", "chr1", 225, "20M", 16),
    ("i", "chr1", 230, "20M", 0),
    ("j", "chr1", 400, "20M", 16),
    ("k", "chr1", 900, "20M", 0),
    ("l", "chr1", 950, "20M", 16),
    ("m", "chr2", 5, "20M", 0),
    ("n", "chr2", 240, "20M", 16),
    ("o", "chr2", 250, "20M", 0),
    ("p", "chr2", 470, "20M", 16),
)

#: Windows on one contig, overlapping.
ONE_CONTIG = (("chr1", 0, 240), ("chr1", 180, 420))

#: Windows on both contigs, in no order, one of them, the third,
#: holding no record of `PLACED_READS`.
SEVERAL_CONTIGS = (
    ("chr2", 260, 500),
    ("chr1", 0, 240),
    ("chr1", 600, 800),
    ("chr2", 0, 240),
    ("chr1", 180, 420),
    ("chr1", 760, 1000),
)

#: The aggregates a read by region is compared with a whole pileup
#: under: 5' ends pooled, 5' ends per strand, and scaled coverage.
REGION_AGGREGATES = {
    "unstranded": Aggregate(unstranded=True),
    "stranded": Aggregate(),
    "span": Aggregate(position="span", scale_factor=1 / 3),
}

#: How long a child is given to reach the lock before the test releases
#: it, in seconds. Generous, because a spawned child imports the whole
#: package before it gets there; a child that is late still finds the
#: entry the first one committed, so a slow machine weakens the test
#: rather than failing it.
_LOCK_HOLD_SECONDS = 8

#: How long a child may take to pile up and return, in seconds.
_CHILD_TIMEOUT = 120


@pytest.fixture(scope="module")
def corpus(corpus_factory):
    """Two small indexed alignments over two contigs, with an indexed reference."""

    pytest.importorskip("polars_bio")
    return corpus_factory("managed", TWO_CONTIGS, n_bams=2, index_fasta=True)


@pytest.fixture
def copied(corpus, tmp_path):
    """One alignment and its index, copied where a test may rewrite them."""

    path = str(tmp_path / "copy.bam")
    shutil.copy(corpus.bams[0], path)
    shutil.copy(corpus.bams[0] + ".bai", path + ".bai")
    return path


def entry_of(paths):
    """Return the entry directory a list of managed track paths sits in."""

    return os.path.dirname(paths[0])


def pile_up_in_child(bam, fasta, track_dir, queue):
    """Pile one `Alignments` up in a child process and report the entry's inode.

    Module-level so a spawned child can import it.
    """

    paths = managed.managed_tracks(managed.Alignments(bam), fasta, track_dir)
    queue.put((paths, os.stat(entry_of(paths)).st_ino))


@pytest.fixture(scope="module")
def placed(corpus_factory):
    """`PLACED_READS` in one indexed alignment, then one whose header names ``chr1`` alone.

    Over `TWO_CONTIGS`, with an indexed reference.
    """

    pytest.importorskip("polars_bio")
    corpus = corpus_factory(
        "managed-placed", TWO_CONTIGS, n_bams=1, index_fasta=True, reads=PLACED_READS
    )
    header = builders.alignment_header({"chr1": 1000})
    corpus.bams.append(
        builders.write_bam(
            corpus.path("only-chr1.bam"),
            [
                builders.aligned_read(header, "q", "chr1", 12),
                builders.aligned_read(header, "r", "chr1", 235, flag=16),
            ],
            header,
        )
    )
    return corpus


@pytest.fixture(scope="module")
def placed_tracks(tmp_path_factory):
    """A managed track directory every whole pileup of `placed` shares."""

    return str(tmp_path_factory.mktemp("managed-placed-tracks"))


def columns(windows):
    """Return ``(chrom, start, end)`` windows as the three columns a source reads."""

    return (
        [chrom for chrom, _, _ in windows],
        [start for _, start, _ in windows],
        [end for _, _, end in windows],
    )


def sorted_sites(parts):
    """Return a read's sites as their dtypes and ``(index, chan, pos, val)`` rows, sorted.

    Parts may split a window's sites and order them freely, so two
    reads are compared on this.
    """

    index, pos, val, chan = (
        numpy.concatenate([part[column] for part in parts])
        if parts
        else numpy.empty(0, dtype=dtype)
        for column, dtype in enumerate(sources.SITE_DTYPES)
    )
    order = numpy.lexsort((pos, chan, index))
    return (
        [column.dtype for column in (index, pos, val, chan)],
        list(
            zip(
                index[order].tolist(),
                chan[order].tolist(),
                pos[order].tolist(),
                val[order].tolist(),
            )
        ),
    )


class FixedRegions:
    """A region reader answering rows fixed in advance, whatever it is asked.

    Made as `Alignments` makes its ``reader``, so the class is itself
    the callable an `Alignments` takes. Module-level so it pickles.
    """

    def __init__(self, alignments, sequences):
        self.alignments = alignments
        self.sequences = sequences

    def rasterize(self, chroms, starts, ends):
        yield (
            list(range(len(starts))),
            [
                {
                    "chr1": (
                        numpy.array([5, 10, 300], dtype=numpy.int64),
                        numpy.array([2.0, 3.0, 7.0]),
                    )
                }
            ],
        )


class TestAlignments:
    """Tests for `Alignments`."""

    def test___init___should_hold_one_path_as_a_tuple_of_one(self):
        """Test that a bare path is one alignment rather than its characters.

        Given:
            One path, as a `str` and as a `pathlib.Path`.
        When:
            An `Alignments` is built from each.
        Then:
            Its ``paths`` should be a `tuple` holding that path as a
            `str`.
        """

        # Act & assert
        for path in ("a.bam", pathlib.Path("a.bam")):
            assert managed.Alignments(path).paths == ("a.bam",)

    def test___init___should_hold_a_list_of_paths_in_order(self):
        """Test that several alignments keep the order they were given in.

        Given:
            A `list` of a `str`, a `bytes` and a `pathlib.Path`.
        When:
            An `Alignments` is built from it.
        Then:
            Its ``paths`` should be those three paths as `str`, in order.
        """

        # Act
        built = managed.Alignments(["b.bam", b"a.bam", pathlib.Path("c.bam")])

        # Assert
        assert built.paths == ("b.bam", "a.bam", "c.bam")

    @pytest.mark.parametrize("paths", [7, ["a.bam", None], {"a.bam"}])
    def test___init___should_raise_type_error_when_paths_is_not_paths(self, paths):
        """Test the refusal of alignments that are not paths.

        Given:
            A number, a list holding something that is not a path, and
            a `set`, which states no order.
        When:
            An `Alignments` is built from each.
        Then:
            It should raise `TypeError`.
        """

        # Act & assert
        with pytest.raises(TypeError, match="one path or a list or tuple"):
            managed.Alignments(paths)

    def test___init___should_raise_value_error_when_paths_is_empty(self):
        """Test the refusal of a channel with no alignment to pile up.

        Given:
            An empty `list` and an empty `tuple`.
        When:
            An `Alignments` is built from each.
        Then:
            It should raise `ValueError`.
        """

        # Act & assert
        for paths in ([], ()):
            with pytest.raises(ValueError, match="holds no path"):
                managed.Alignments(paths)

    def test___init___should_raise_type_error_when_aggregate_is_not_one(self):
        """Test the refusal of an aggregate that is not an `Aggregate`.

        Given:
            A `dict` of aggregate fields.
        When:
            An `Alignments` is built with it.
        Then:
            It should raise `TypeError`.
        """

        # Act & assert
        with pytest.raises(TypeError, match="as an Aggregate"):
            managed.Alignments("a.bam", {"position": "span"})

    @settings(max_examples=100)
    @given(
        paths=st.lists(_spelled_paths, min_size=1, max_size=4), as_tuple=st.booleans()
    )
    def test___init___should_hold_any_spelling_of_paths_as_str_in_order(
        self, paths, as_tuple
    ):
        """Test path normalisation over every accepted spelling.

        Given:
            Any non-empty list of paths, each a `str`, `bytes` or
            `pathlib.Path`, given as a `list` or as a `tuple`.
        When:
            An `Alignments` is built from it.
        Then:
            Its ``paths`` should be the same paths as `str`, in order.
        """

        # Act
        built = managed.Alignments(tuple(paths) if as_tuple else paths)

        # Assert
        assert built.paths == tuple(os.fsdecode(os.fspath(path)) for path in paths)

    @settings(max_examples=100)
    @given(names=st.lists(_path_names, min_size=1, max_size=4))
    def test___eq___should_compare_by_fields(self, names):
        """Test that two spellings of one channel are equal, and another is not.

        Given:
            Any paths, once as `str` and once as `pathlib.Path`, and the
            same paths under another aggregate.
        When:
            The three are compared.
        Then:
            The first two should be equal, and the third should differ.
        """

        # Arrange
        first = managed.Alignments(names)
        second = managed.Alignments([pathlib.Path(name) for name in names])
        third = managed.Alignments(names, Aggregate(unstranded=True))

        # Act & assert
        assert first == second
        assert third != first

    @settings(max_examples=100)
    @given(names=st.lists(_path_names, min_size=1, max_size=4))
    def test___hash___should_agree_with_equality(self, names):
        """Test that two spellings of one channel hash alike.

        Given:
            Any paths, once as `str` and once as `bytes`.
        When:
            Both are hashed.
        Then:
            The hashes should be equal, so either spelling finds the
            other in a `set`.
        """

        # Arrange
        first = managed.Alignments(names)
        second = managed.Alignments([os.fsencode(name) for name in names])

        # Act & assert
        assert hash(first) == hash(second)
        assert second in {first}

    @pytest.mark.parametrize("rasterize", ["pileup", "Whole", None, 1])
    def test___init___should_raise_value_error_when_rasterize_is_unknown(
        self, rasterize
    ):
        """Test the refusal of a way of piling up that is not one of `RASTERIZATIONS`.

        Given:
            A misspelled name, a miscased one, ``None`` and a number.
        When:
            An `Alignments` is built with each as ``rasterize``.
        Then:
            It should raise `ValueError` naming the two choices.
        """

        # Act & assert
        with pytest.raises(
            ValueError, match="rasterize is one of 'whole', 'regions', got"
        ):
            managed.Alignments("a.bam", rasterize=rasterize)

    def test___init___should_raise_value_error_when_a_reader_is_given_under_whole(self):
        """Test the refusal of a region reader where no region is read.

        Given:
            A callable as ``reader``, under the default ``rasterize``.
        When:
            An `Alignments` is built.
        Then:
            It should raise `ValueError` saying ``"whole"`` reads no
            region.
        """

        # Act & assert
        with pytest.raises(ValueError, match="rasterize='whole' reads none"):
            managed.Alignments("a.bam", reader=FixedRegions)

    @pytest.mark.parametrize("reader", [7, "engine", ["reader"]])
    def test___init___should_raise_type_error_when_reader_is_not_callable(self, reader):
        """Test the refusal of a reader that cannot be called.

        Given:
            A number, a `str` and a `list` as ``reader``, under
            ``"regions"``.
        When:
            An `Alignments` is built with each.
        Then:
            It should raise `TypeError` saying it must be callable or
            ``None``.
        """

        # Act & assert
        with pytest.raises(TypeError, match="callable or None"):
            managed.Alignments("a.bam", rasterize="regions", reader=reader)

    @pytest.mark.parametrize("track_dir", ["tracks", pathlib.Path("tracks"), False])
    def test___init___should_raise_value_error_when_a_track_dir_is_given_under_regions(
        self, track_dir
    ):
        """Test the refusal of a place for tracks where none is kept.

        Given:
            A directory as a `str` and as a `pathlib.Path`, and
            ``False`` for a scratch one, under ``"regions"``.
        When:
            An `Alignments` is built with each as ``track_dir``.
        Then:
            It should raise `ValueError` saying ``"regions"`` keeps no
            track.
        """

        # Act & assert
        with pytest.raises(ValueError, match="rasterize='regions' keeps none"):
            managed.Alignments("a.bam", rasterize="regions", track_dir=track_dir)

    @pytest.mark.parametrize("track_dir", [True, 7, 0, ["tracks"]])
    def test___init___should_raise_type_error_when_track_dir_is_not_a_directory(
        self, track_dir
    ):
        """Test the refusal of a managed track directory that is not a path.

        Given:
            ``True``, two numbers, one of them equal to ``False``, and
            a `list`.
        When:
            An `Alignments` is built with each as ``track_dir``.
        Then:
            It should raise `TypeError`.
        """

        # Act & assert
        with pytest.raises(
            TypeError, match="track_dir is a directory, None or False, got"
        ):
            managed.Alignments("a.bam", track_dir=track_dir)

    @pytest.mark.parametrize(
        "track_dir, held",
        [
            ("tracks", "tracks"),
            (b"tracks", "tracks"),
            (pathlib.Path("tracks"), "tracks"),
            (None, None),
            (False, False),
        ],
        ids=["str", "bytes", "path", "none", "false"],
    )
    def test___init___should_hold_a_track_dir_as_a_str_or_as_given(
        self, track_dir, held
    ):
        """Test what ``track_dir`` is held as, in each spelling it accepts.

        Given:
            A directory as a `str`, `bytes` and `pathlib.Path`, ``None``
            and ``False``.
        When:
            An `Alignments` is built with each.
        Then:
            A path should be held as a `str`, and ``None`` and
            ``False`` as themselves.
        """

        # Act
        built = managed.Alignments("a.bam", track_dir=track_dir)

        # Assert
        assert built.track_dir == held
        assert type(built.track_dir) is type(held)

    @pytest.mark.parametrize(
        "aggregate, expected",
        [
            (Aggregate(), 2),
            (Aggregate(unstranded=True), 1),
            (Aggregate(position="span"), 2),
            (Aggregate(position="midpoint"), 1),
        ],
        ids=["default", "unstranded", "span", "midpoint"],
    )
    @pytest.mark.parametrize("rasterize", managed.RASTERIZATIONS)
    def test_n_channels_should_count_one_channel_unstranded_and_two_stranded(
        self, aggregate, expected, rasterize
    ):
        """Test how many channels an `Alignments` makes, however it piles up.

        Given:
            A stranded and an unstranded aggregate, by choice and by
            the position rule's default, under each ``rasterize``.
        When:
            The channels of an `Alignments` over several paths are
            counted.
        Then:
            It should count two where the aggregate is stranded and
            one where it is not, whatever the paths.
        """

        # Arrange
        built = managed.Alignments(["a.bam", "b.bam"], aggregate, rasterize=rasterize)

        # Act & assert
        assert built.n_channels == expected

    def test___eq___should_tell_apart_each_way_of_piling_up(self):
        """Test that the fields saying how to pile up are compared and hashed.

        Given:
            One path under the defaults; under ``"regions"``; under
            ``"regions"`` with a reader; under a named track directory,
            twice in two spellings; and under a scratch one.
        When:
            They are compared and hashed.
        Then:
            The two spellings of one directory should be equal and
            hash alike, and every other pair should differ.
        """

        # Arrange
        spelled = managed.Alignments("a.bam", track_dir=pathlib.Path("tracks"))
        distinct = [
            managed.Alignments("a.bam"),
            managed.Alignments("a.bam", rasterize="regions"),
            managed.Alignments("a.bam", rasterize="regions", reader=FixedRegions),
            managed.Alignments("a.bam", track_dir="tracks"),
            managed.Alignments("a.bam", track_dir=False),
        ]

        # Act & assert
        assert spelled == distinct[3]
        assert hash(spelled) == hash(distinct[3])
        assert len(set(distinct)) == len(distinct)
        for index, one in enumerate(distinct):
            for other in distinct[index + 1 :]:
                assert one != other

    @pytest.mark.parametrize(
        "fields",
        [
            {},
            {"track_dir": "tracks"},
            {"track_dir": False},
            {"rasterize": "regions"},
            {"rasterize": "regions", "reader": FixedRegions},
        ],
        ids=["default", "track-dir", "scratch", "regions", "reader"],
    )
    def test___reduce___should_pickle_to_an_equal_value(self, fields):
        """Test that an `Alignments` crosses a pickle as the value it is.

        Given:
            An `Alignments` over two paths and an unstranded aggregate,
            under each way of piling up.
        When:
            It is pickled and unpickled.
        Then:
            The copy should equal it, hash alike, and still be frozen.
        """

        # Arrange
        built = managed.Alignments(
            ["a.bam", "b.bam"], Aggregate(unstranded=True), **fields
        )

        # Act
        copy = pickle.loads(pickle.dumps(built))

        # Assert
        assert copy == built
        assert hash(copy) == hash(built)
        with pytest.raises(dataclasses.FrozenInstanceError):
            copy.rasterize = "whole"

    def test_prepare_should_answer_a_track_source_over_the_entry_when_unstranded(
        self, corpus, tmp_path
    ):
        """Test what a whole pileup of one channel is read through, and where it is kept.

        Given:
            An unstranded `Alignments` whose ``track_dir`` names a
            directory, as a `pathlib.Path`.
        When:
            It is prepared.
        Then:
            It should answer a `TrackSource` of one channel over the
            track `managed_tracks` answers for it, in the entry of its
            key under the named directory.
        """

        # Arrange
        track_dir = tmp_path / "tracks"
        spec = managed.Alignments(
            corpus.bams, Aggregate(unstranded=True), track_dir=track_dir
        )
        key = managed.alignments_key(spec, corpus.fasta)

        # Act
        prepared = spec.prepare(corpus.fasta)

        # Assert
        assert type(prepared) is sources.TrackSource
        assert prepared.n_channels == spec.n_channels == 1
        assert os.path.dirname(prepared.path) == str(track_dir / key)
        assert [prepared.path] == managed.managed_tracks(
            spec, corpus.fasta, str(track_dir)
        )

    def test_prepare_should_answer_a_stack_of_two_track_sources_when_stranded(
        self, corpus, tmp_path
    ):
        """Test what a whole pileup of a stranded pair is read through.

        Given:
            A stranded `Alignments` whose ``track_dir`` names a
            directory.
        When:
            It is prepared.
        Then:
            It should answer a `SourceStack` of two `TrackSource`s
            over the tracks `managed_tracks` answers for it, the ``+``
            one first, in the entry of its key under that directory.
        """

        # Arrange
        track_dir = str(tmp_path / "tracks")
        spec = managed.Alignments(corpus.bams, track_dir=track_dir)
        key = managed.alignments_key(spec, corpus.fasta)

        # Act
        prepared = spec.prepare(corpus.fasta)

        # Assert
        assert type(prepared) is sources.SourceStack
        assert prepared.n_channels == spec.n_channels == 2
        assert [type(source) for source in prepared.sources] == [
            sources.TrackSource,
            sources.TrackSource,
        ]
        paths = [source.path for source in prepared.sources]
        assert {os.path.dirname(path) for path in paths} == {
            os.path.join(track_dir, key)
        }
        assert paths == managed.managed_tracks(spec, corpus.fasta, track_dir)

    @pytest.mark.parametrize("unstranded", [False, True], ids=["stranded", "unstranded"])
    def test_prepare_should_answer_a_source_reading_what_a_direct_pileup_holds(
        self, corpus, tmp_path, unstranded
    ):
        """Test that the source prepared reads the tracks of the alignments' pileup.

        Given:
            Both alignments piled up by `quadrat.pileup_alignments`,
            stranded and unstranded, and windows over both contigs.
        When:
            An `Alignments` over them is prepared and the windows are
            read through what it answers.
        Then:
            The sites and, bit for bit, the totals should be those a
            `SourceStack` of `TrackSource`s over the pileup's tracks
            reads, and each window should be the one a `TrackStore`
            over those tracks reads.
        """

        # Arrange
        aggregate = Aggregate(unstranded=unstranded)
        direct = pileup_alignments(
            corpus.bams, corpus.fasta, str(tmp_path / "direct"), aggregate=aggregate
        )
        expected = sources.SourceStack(
            [sources.TrackSource(path) for path in direct]
        ).read(*columns(SEVERAL_CONTIGS))
        expected_store = sources.TrackStore(direct)
        spec = managed.Alignments(
            corpus.bams, aggregate, track_dir=str(tmp_path / "tracks")
        )

        # Act
        prepared = spec.prepare(corpus.fasta)
        actual = prepared.read(*columns(SEVERAL_CONTIGS))

        # Assert
        assert sorted_sites(actual[0]) == sorted_sites(expected[0])
        assert len(sorted_sites(actual[0])[1]) > 0
        assert actual[1].dtype == numpy.float64
        assert actual[1].tobytes() == expected[1].tobytes()
        actual_store = sources.TrackStore([prepared])
        for window in SEVERAL_CONTIGS:
            assert (
                actual_store.window(*window).numpy().tobytes()
                == expected_store.window(*window).numpy().tobytes()
            )

    def test_prepare_should_pile_up_under_the_default_cache_when_track_dir_is_none(
        self, corpus
    ):
        """Test where the tracks go when the caller names no directory.

        Given:
            An `Alignments` with no ``track_dir``, the cache root being
            this test's own.
        When:
            It is prepared.
        Then:
            Its track should sit in the entry of its key under
            ``quadrat.cache.default_cache_dir("tracks")``.
        """

        # Arrange
        spec = managed.Alignments(corpus.bams[0], Aggregate(unstranded=True))
        key = managed.alignments_key(spec, corpus.fasta)

        # Act
        prepared = spec.prepare(corpus.fasta)

        # Assert
        assert os.path.dirname(prepared.path) == os.path.join(
            cache.default_cache_dir("tracks"), key
        )
        assert os.path.isdir(prepared.path)

    def test_prepare_should_pile_up_under_a_scratch_directory_when_track_dir_is_false(
        self, corpus, tmp_path, monkeypatch
    ):
        """Test that scratch tracks are made under the scratch root, at the pileup, and kept.

        Given:
            An `Alignments` whose ``track_dir`` is ``False``, with a
            scratch root named in the environment.
        When:
            It is built, and then prepared.
        Then:
            Building it should make nothing; preparing it should put
            its track in the entry of its key inside one directory
            under the scratch root, which is still there afterwards,
            and nothing under the default cache.
        """

        # Arrange
        root = tmp_path / "scratch"
        root.mkdir()
        monkeypatch.setenv("QUADRAT_SCRATCH_DIR", str(root))
        spec = managed.Alignments(
            corpus.bams[0], Aggregate(unstranded=True), track_dir=False
        )
        key = managed.alignments_key(spec, corpus.fasta)
        before = list(root.iterdir())

        # Act
        prepared = spec.prepare(corpus.fasta)

        # Assert
        assert before == []
        (scratch,) = root.iterdir()
        assert os.path.dirname(prepared.path) == str(scratch / key)
        tables.require_complete(prepared.path)
        assert not os.path.exists(cache.default_cache_dir("tracks"))

    def test_prepare_should_key_scratch_tracks_by_what_was_piled_up(
        self, corpus, tmp_path, monkeypatch
    ):
        """Test what a cache of tracks piled up into scratch is keyed by.

        Given:
            A stranded `Alignments` with ``track_dir=False``, prepared
            twice under a scratch root named in the environment.
        When:
            The key of each source answered is asked.
        Then:
            The two should be equal although their tracks are in two
            directories, and hold `alignments_key` and a channel each,
            so a later run finds what an earlier one kept; and both
            directories should still be there, each source being read
            for as long as the process lasts.
        """

        # Arrange
        root = tmp_path / "scratch"
        root.mkdir()
        monkeypatch.setenv("QUADRAT_SCRATCH_DIR", str(root))
        alignments = managed.Alignments(corpus.bams[0], track_dir=False)
        key = managed.alignments_key(alignments, corpus.fasta)

        # Act
        first = alignments.prepare(corpus.fasta)
        second = alignments.prepare(corpus.fasta)
        del first
        gc.collect()

        # Assert
        assert [source.key() for source in second.sources] == [key + ":0", key + ":1"]
        assert alignments.prepare(corpus.fasta).key() == second.key()
        assert len(list(root.iterdir())) == 3

    def test_prepare_should_remove_its_scratch_directory_when_the_pileup_fails(
        self, corpus, tmp_path, monkeypatch
    ):
        """Test that a scratch directory does not outlive a pileup that fails into it.

        Given:
            An `Alignments` whose ``track_dir`` is ``False``, a scratch
            root named in the environment, and a reference holding
            none of the alignment's contigs, which
            `quadrat.pileup_alignments` refuses.
        When:
            It is prepared.
        Then:
            The refusal should be raised, and the scratch root should
            be empty afterwards.
        """

        # Arrange
        root = tmp_path / "scratch"
        root.mkdir()
        monkeypatch.setenv("QUADRAT_SCRATCH_DIR", str(root))
        reference = str(tmp_path / "other.fa")
        with open(reference, "w") as handle:
            handle.write(">chrZ\nACGTACGTACGT\n")
        spec = managed.Alignments(corpus.bams[0], track_dir=False)

        # Act & assert
        with pytest.raises(ValueError, match="none of the 2 contigs"):
            spec.prepare(reference)
        assert list(root.iterdir()) == []

    def test_prepare_should_find_an_entry_without_piling_up_again(
        self, corpus, tmp_path, mocker
    ):
        """Test that preparing equal alignments twice piles them up once.

        Given:
            An `Alignments` prepared once into a named directory, with
            `quadrat.pileup_alignments` spied on.
        When:
            An equal `Alignments` built anew is prepared.
        Then:
            It should answer the same tracks in the same entry
            directory, which a second pileup would have replaced, and
            the pileup should have run once.
        """

        # Arrange
        track_dir = str(tmp_path / "tracks")
        spy = mocker.spy(managed, "pileup_alignments")
        first = managed.Alignments(corpus.bams, track_dir=track_dir).prepare(
            corpus.fasta
        )
        first_paths = [source.path for source in first.sources]
        inode = os.stat(entry_of(first_paths)).st_ino

        # Act
        second = managed.Alignments(corpus.bams, track_dir=track_dir).prepare(
            corpus.fasta
        )

        # Assert
        second_paths = [source.path for source in second.sources]
        assert second_paths == first_paths
        assert os.stat(entry_of(second_paths)).st_ino == inode
        assert spy.call_count == 1

    @pytest.mark.parametrize(
        "given, passed",
        [({}, False), ({"verbose": True}, True)],
        ids=["default", "verbose"],
    )
    def test_prepare_should_pass_verbose_to_the_pileup(
        self, corpus, tmp_path, mocker, given, passed
    ):
        """Test that ``verbose`` reaches the pileup, and is off unless asked for.

        Given:
            An `Alignments` with nothing piled up for it, and
            `quadrat.pileup_alignments` spied on.
        When:
            It is prepared with no ``verbose`` and with
            ``verbose=True``.
        Then:
            The pileup should be called once, with ``verbose`` as
            `False` and as `True`.
        """

        # Arrange
        spy = mocker.spy(managed, "pileup_alignments")
        spec = managed.Alignments(
            corpus.bams[0], Aggregate(unstranded=True), track_dir=str(tmp_path / "t")
        )

        # Act
        spec.prepare(corpus.fasta, **given)

        # Assert
        assert spy.call_count == 1
        assert spy.call_args.kwargs["verbose"] is passed

    @pytest.mark.parametrize("unstranded", [False, True], ids=["stranded", "unstranded"])
    def test_prepare_should_answer_alignment_regions_and_write_nothing_when_by_region(
        self, corpus, unstranded, mocker
    ):
        """Test what an `Alignments` piling up by region is read through.

        Given:
            An `Alignments` under ``"regions"`` with no reader,
            stranded and unstranded, and `quadrat.pileup_alignments`
            spied on.
        When:
            It is prepared.
        Then:
            It should answer an `AlignmentRegions` over the
            `Alignments`, read through an `EngineRegions`, with as
            many channels, keyed by `alignments_key`, naming no
            contigs; and nothing should be piled up or written under
            the default cache.
        """

        # Arrange
        spy = mocker.spy(managed, "pileup_alignments")
        spec = managed.Alignments(
            corpus.bams, Aggregate(unstranded=unstranded), rasterize="regions"
        )

        # Act
        prepared = spec.prepare(corpus.fasta)

        # Assert
        assert type(prepared) is managed.AlignmentRegions
        assert prepared.alignments is spec
        assert type(prepared.reader) is managed.EngineRegions
        assert prepared.n_channels == spec.n_channels == (1 if unstranded else 2)
        assert prepared.key() == managed.alignments_key(spec, corpus.fasta)
        assert prepared.contigs() is None
        assert spy.call_count == 0
        assert not os.path.exists(cache.default_cache_dir("tracks"))

    def test_prepare_should_read_through_the_reader_its_callable_answers(self):
        """Test that a caller's reader stands in for the engine's.

        Given:
            An `Alignments` under ``"regions"`` over a path naming no
            file, whose ``reader`` answers an object yielding one
            batch of fixed rows: 2 at base 5, 3 at base 10 and 7 at
            base 300 of ``chr1``.
        When:
            It is prepared, and three windows are read through what it
            answers, the last on another contig.
        Then:
            The source's reader should be the object the callable
            made from the `Alignments` and the reference, and the
            read should answer the fixed rows inside each window, as
            sites and as totals.
        """

        # Arrange
        spec = managed.Alignments(
            "absent.bam",
            Aggregate(unstranded=True),
            rasterize="regions",
            reader=FixedRegions,
        )
        windows = (("chr1", 0, 20), ("chr1", 290, 310), ("chr2", 0, 20))

        # Act
        prepared = spec.prepare("ref.fa")
        parts, totals = prepared.read(*columns(windows))

        # Assert
        assert type(prepared) is managed.AlignmentRegions
        assert type(prepared.reader) is FixedRegions
        assert prepared.reader.alignments is spec
        assert prepared.reader.sequences == "ref.fa"
        assert sorted_sites(parts) == (
            [numpy.dtype(dtype) for dtype in sources.SITE_DTYPES],
            [(0, 0, 5, 2.0), (0, 0, 10, 3.0), (1, 0, 10, 7.0)],
        )
        assert totals.tolist() == [[5.0], [7.0], [0.0]]
        assert prepared.totals(*columns(windows)).tobytes() == totals.tobytes()

    def test_prepare_should_raise_type_error_when_the_reader_answers_no_rasterize(
        self, tmp_path
    ):
        """Test a reader factory that answers something that reads no region.

        Given:
            An `Alignments` read by region whose ``reader`` answers
            ``None``.
        When:
            It is prepared.
        Then:
            It should raise `TypeError` naming ``rasterize``, and not leave
            the first read to fail on a missing attribute.
        """

        # Arrange
        built = managed.Alignments("a.bam", rasterize="regions", reader=no_reader)

        # Act & assert
        with pytest.raises(TypeError, match="an object with a rasterize"):
            built.prepare(str(tmp_path / "ref.fa"))

    @pytest.mark.parametrize("rasterize", managed.RASTERIZATIONS)
    def test_read_should_raise_type_error(self, rasterize):
        """Test that an `Alignments` is not itself read.

        Given:
            An `Alignments` under each ``rasterize``.
        When:
            A window is read from it.
        Then:
            It should raise `TypeError` pointing at ``prepare``.
        """

        # Arrange
        built = managed.Alignments("a.bam", rasterize=rasterize)

        # Act & assert
        with pytest.raises(TypeError, match="read through the source its prepare"):
            built.read(["chr1"], [0], [10])

    @pytest.mark.parametrize("rasterize", managed.RASTERIZATIONS)
    def test_key_should_raise_type_error(self, rasterize):
        """Test that an `Alignments` is not itself keyed.

        Given:
            An `Alignments` under each ``rasterize``.
        When:
            Its key is asked.
        Then:
            It should raise `TypeError` pointing at ``prepare``, and
            not at defining a key on a class that cannot be subclassed.
        """

        # Arrange
        built = managed.Alignments("a.bam", rasterize=rasterize)

        # Act & assert
        with pytest.raises(TypeError, match="was keyed itself"):
            built.key()

    @pytest.mark.parametrize("rasterize", managed.RASTERIZATIONS)
    def test_release_should_do_nothing_to_the_frozen_value(self, rasterize):
        """Test that releasing an `Alignments`, which opens nothing, leaves it be.

        Given:
            An `Alignments` under each ``rasterize``, and an equal one
            built apart.
        When:
            It is released.
        Then:
            It should not raise, though the value is frozen, and it
            should still equal the other.
        """

        # Arrange
        built = managed.Alignments("a.bam", rasterize=rasterize)
        same = managed.Alignments("a.bam", rasterize=rasterize)

        # Act
        built.release()

        # Assert
        assert built == same
        assert hash(built) == hash(same)

    def test___init_subclass___should_refuse_a_subclass(self):
        """Test that a subclass cannot bypass the validation readers trust.

        Given:
            A class deriving from `Alignments`.
        When:
            It is defined.
        Then:
            It should raise `TypeError` naming the subclass.
        """

        # Act & assert
        with pytest.raises(TypeError, match="cannot be subclassed, and Mine"):

            class Mine(managed.Alignments):
                pass


def test_alignments_key_should_be_stable_for_unchanged_inputs(corpus):
    """Test that a key is a function of its inputs.

    Given:
        One `Alignments` and its reference.
    When:
        The key is taken twice, the second time from an equal
        `Alignments` built anew.
    Then:
        The two keys should be equal.
    """

    # Arrange
    spec = managed.Alignments(corpus.bams[0])

    # Act
    first = managed.alignments_key(spec, corpus.fasta)
    second = managed.alignments_key(managed.Alignments(corpus.bams[0]), corpus.fasta)

    # Assert
    assert first == second


def test_alignments_key_should_change_with_the_aggregate_and_the_alignments(corpus):
    """Test that what the tracks hold moves the key.

    Given:
        One alignment under the default aggregate; the same under an
        unstranded one; the other alignment; and both, in each order.
    When:
        Each key is taken.
    Then:
        Every key should differ from every other.
    """

    # Arrange
    one, two = corpus.bams
    specs = [
        managed.Alignments(one),
        managed.Alignments(one, Aggregate(unstranded=True)),
        managed.Alignments(two),
        managed.Alignments([one, two]),
        managed.Alignments([two, one]),
    ]

    # Act
    keys = [managed.alignments_key(spec, corpus.fasta) for spec in specs]

    # Assert
    assert len(set(keys)) == len(keys)


def test_alignments_key_should_change_when_an_alignment_is_rewritten(copied, corpus):
    """Test that a rewritten alignment moves the key.

    Given:
        A copied alignment, keyed, then rewritten in place with one
        more byte.
    When:
        It is keyed again.
    Then:
        The key should differ.
    """

    # Arrange
    spec = managed.Alignments(copied)
    before = managed.alignments_key(spec, corpus.fasta)
    with open(copied, "ab") as handle:
        handle.write(b"\0")

    # Act
    after = managed.alignments_key(spec, corpus.fasta)

    # Assert
    assert after != before


def test_alignments_key_should_change_when_the_index_is_removed(copied, corpus):
    """Test that an alignment's index is part of its identity.

    Given:
        A copied alignment with its index, keyed, then with the index
        removed.
    When:
        It is keyed again.
    Then:
        The key should differ.
    """

    # Arrange
    spec = managed.Alignments(copied)
    before = managed.alignments_key(spec, corpus.fasta)
    os.remove(copied + ".bai")

    # Act
    after = managed.alignments_key(spec, corpus.fasta)

    # Assert
    assert after != before


def test_alignments_key_should_change_when_the_index_is_rewritten(copied, corpus):
    """Test that an index's stamp, and not only its presence, is in the key.

    Given:
        A copied alignment with its index, keyed, then the index
        rewritten in place with one more byte.
    When:
        It is keyed again.
    Then:
        The key should differ.
    """

    # Arrange
    spec = managed.Alignments(copied)
    before = managed.alignments_key(spec, corpus.fasta)
    with open(copied + ".bai", "ab") as handle:
        handle.write(b"\0")

    # Act
    after = managed.alignments_key(spec, corpus.fasta)

    # Assert
    assert after != before


def test_alignments_key_should_change_with_the_alignments_path(copied, tmp_path, corpus):
    """Test that an alignment's path is in the key, beside its stamp.

    Given:
        A copied alignment and index, and a second copy of both at
        another path, given the same sizes and modification times.
    When:
        Each is keyed.
    Then:
        The two keys should differ.
    """

    # Arrange
    moved = str(tmp_path / "moved.bam")
    for source, target in ((copied, moved), (copied + ".bai", moved + ".bai")):
        shutil.copy(source, target)
        info = os.stat(source)
        os.utime(target, ns=(info.st_atime_ns, info.st_mtime_ns))

    # Act
    keys = [
        managed.alignments_key(managed.Alignments(path), corpus.fasta)
        for path in (copied, moved)
    ]

    # Assert
    assert keys[0] != keys[1]


def test_alignments_key_should_change_with_the_reference(corpus, tmp_path):
    """Test that the reference's index is in the key, not only its path.

    Given:
        One alignment, and one reference path holding a contig of 1000
        bases, then rewritten with one of 1001 and its stale index
        removed.
    When:
        The alignment is keyed over each.
    Then:
        The two keys should differ, so another genome behind one path
        never answers the first genome's entry.
    """

    # Arrange
    spec = managed.Alignments(corpus.bams[0])
    reference = tmp_path / "ref.fa"
    keys = []

    # Act
    for size in (1000, 1001):
        reference.write_text(">chr1\n{}\n".format("A" * size))
        pathlib.Path(str(reference) + ".fai").unlink(missing_ok=True)
        keys.append(managed.alignments_key(spec, str(reference)))

    # Assert
    assert keys[0] != keys[1]


def test_alignments_key_should_answer_one_key_for_a_relative_and_an_absolute_path(
    copied, corpus, monkeypatch
):
    """Test that an alignment is keyed by the file it names, however it is spelled.

    Given:
        A copied alignment named by its absolute path, and by a path
        relative to its directory as the working directory.
    When:
        Each is keyed.
    Then:
        The two keys should be equal.
    """

    # Arrange
    monkeypatch.chdir(os.path.dirname(copied))

    # Act
    keys = [
        managed.alignments_key(managed.Alignments(path), corpus.fasta)
        for path in (copied, os.path.basename(copied))
    ]

    # Assert
    assert keys[0] == keys[1]


def test_alignments_key_should_change_with_the_package_version(corpus, mocker):
    """Test that the installed version of the package is in the key.

    Given:
        One alignment keyed, then keyed again with the package's
        installed version read as another, the metadata being a system
        boundary.
    When:
        Each is keyed.
    Then:
        The two keys should differ.
    """

    # Arrange
    spec = managed.Alignments(corpus.bams[0])
    before = managed.alignments_key(spec, corpus.fasta)
    mocker.patch.object(managed, "version", return_value="0.0.0+other")

    # Act
    after = managed.alignments_key(spec, corpus.fasta)

    # Assert
    assert after != before


@pytest.mark.parametrize(
    "field", [field.name for field in dataclasses.fields(Aggregate)]
)
@settings(
    max_examples=30,
    deadline=None,
    suppress_health_check=[
        HealthCheck.function_scoped_fixture,
        HealthCheck.filter_too_much,
    ],
)
@given(first=aggregates(), second=aggregates())
def test_alignments_key_should_change_with_any_field_of_the_aggregate(
    corpus, field, first, second
):
    """Test that each field of the aggregate is in the key on its own.

    Given:
        Any aggregate `Aggregate` accepts, and a second differing from
        it in the one named field only, over one alignment and one
        reference.
    When:
        Each is keyed.
    Then:
        The two keys should differ.
    """

    # Arrange
    try:
        variant = dataclasses.replace(first, **{field: getattr(second, field)})
    except (TypeError, ValueError):
        variant = first
    assume(variant != first)

    # Act
    keys = [
        managed.alignments_key(
            managed.Alignments(corpus.bams[0], aggregate), corpus.fasta
        )
        for aggregate in (first, variant)
    ]

    # Assert
    assert keys[0] != keys[1]


@pytest.mark.parametrize(
    "fields",
    [
        {"track_dir": "elsewhere"},
        {"track_dir": False},
        {"rasterize": "regions"},
        {"rasterize": "regions", "reader": FixedRegions},
    ],
    ids=["track-dir", "scratch", "regions", "reader"],
)
def test_alignments_key_should_not_change_with_how_the_alignments_are_piled_up(
    corpus, fields
):
    """Test that the key holds what decides the counts, and not how they are reached.

    Given:
        One alignment under the defaults, and the same under another
        track directory, a scratch one, ``"regions"``, and
        ``"regions"`` with a reader.
    When:
        Each is keyed.
    Then:
        Every key should equal the default's.
    """

    # Arrange
    plain = managed.Alignments(corpus.bams[0])
    other = managed.Alignments(corpus.bams[0], **fields)

    # Act
    keys = [managed.alignments_key(spec, corpus.fasta) for spec in (plain, other)]

    # Assert
    assert keys[0] == keys[1]


def test_alignments_key_should_raise_file_not_found_error_for_a_missing_alignment(
    corpus, tmp_path
):
    """Test the refusal of an alignment that does not exist.

    Given:
        An `Alignments` naming a path with nothing at it.
    When:
        It is keyed.
    Then:
        It should raise `FileNotFoundError`.
    """

    # Arrange
    spec = managed.Alignments(str(tmp_path / "absent.bam"))

    # Act & assert
    with pytest.raises(FileNotFoundError):
        managed.alignments_key(spec, corpus.fasta)


def test_alignments_key_should_raise_type_error_when_the_reference_is_not_a_path(
    corpus,
):
    """Test the refusal of a reference that is not a path.

    Given:
        A reference given as a number.
    When:
        An `Alignments` is keyed over it.
    Then:
        It should raise `TypeError`.
    """

    # Act & assert
    with pytest.raises(TypeError, match="sequences must be"):
        managed.alignments_key(managed.Alignments(corpus.bams[0]), 7)


@pytest.mark.parametrize("unstranded", [False, True], ids=["stranded", "unstranded"])
def test_managed_tracks_should_answer_what_a_direct_pileup_writes(
    corpus, tmp_path, unstranded
):
    """Test that a managed entry holds the tracks a pileup of its alignments writes.

    Given:
        Both alignments, stranded and unstranded.
    When:
        They are piled up through `managed_tracks` and, separately,
        through `quadrat.pileup_alignments`.
    Then:
        The two should answer as many tracks, each complete and holding
        the same rows.
    """

    # Arrange
    aggregate = Aggregate(unstranded=unstranded)
    direct = pileup_alignments(
        corpus.bams, corpus.fasta, str(tmp_path / "direct"), aggregate=aggregate
    )

    # Act
    paths = managed.managed_tracks(
        managed.Alignments(corpus.bams, aggregate),
        corpus.fasta,
        str(tmp_path / "tracks"),
    )

    # Assert
    assert len(paths) == len(direct) == (1 if unstranded else 2)
    for ours, theirs in zip(paths, direct):
        tables.require_complete(ours)
        assert polars.read_parquet(ours).equals(polars.read_parquet(theirs))


def test_managed_tracks_should_reuse_a_complete_entry(corpus, tmp_path):
    """Test that a second call finds the entry and piles nothing up.

    Given:
        An `Alignments` piled up once into a managed directory.
    When:
        It is asked for again.
    Then:
        The same paths should be answered, and the entry should be the
        same directory, which a second pileup would have replaced.
    """

    # Arrange
    spec = managed.Alignments(corpus.bams[0])
    track_dir = str(tmp_path / "tracks")
    first = managed.managed_tracks(spec, corpus.fasta, track_dir)
    inode = os.stat(entry_of(first)).st_ino

    # Act
    second = managed.managed_tracks(spec, corpus.fasta, track_dir)

    # Assert
    assert second == first
    assert os.stat(entry_of(second)).st_ino == inode


def test_managed_tracks_should_answer_a_complete_entry_it_cannot_write(corpus, tmp_path):
    """Test that reading a complete entry needs no write access.

    Given:
        An entry piled up once, its lock file removed and its managed
        directory made read-only, as one another user populated.
    When:
        It is asked for again.
    Then:
        Its paths should be answered, with no lock file made.
    """

    # Arrange
    spec = managed.Alignments(corpus.bams[0])
    track_dir = tmp_path / "tracks"
    first = managed.managed_tracks(spec, corpus.fasta, str(track_dir))
    for lock in track_dir.glob("*.lock"):
        lock.unlink()
    track_dir.chmod(0o500)

    # Act
    try:
        again = managed.managed_tracks(spec, corpus.fasta, str(track_dir))
    finally:
        track_dir.chmod(0o700)

    # Assert
    assert again == first
    assert list(track_dir.glob("*.lock")) == []


def test_managed_tracks_should_pile_up_again_over_an_incomplete_entry(corpus, tmp_path):
    """Test that an entry whose record is gone is a miss, not an answer.

    Given:
        An entry piled up once, then stripped of its completeness
        record, as a crash between the swap and the record leaves it.
    When:
        It is asked for again.
    Then:
        It should be piled up again, so its record is back and every
        track is complete.
    """

    # Arrange
    spec = managed.Alignments(corpus.bams[0])
    track_dir = str(tmp_path / "tracks")
    paths = managed.managed_tracks(spec, corpus.fasta, track_dir)
    os.remove(tables.manifest_path(entry_of(paths)))

    # Act
    again = managed.managed_tracks(spec, corpus.fasta, track_dir)

    # Assert
    assert tables.read_manifest(entry_of(again)) is not None
    for path in again:
        tables.require_complete(path)


def test_managed_tracks_should_pile_up_again_when_a_track_is_incomplete(
    corpus, tmp_path
):
    """Test that an entry whose record stands but whose track does not is a miss.

    Given:
        An entry piled up once, then one of its tracks stripped of its
        own completeness record, the entry's record left in place.
    When:
        It is asked for again.
    Then:
        It should be committed afresh, a new directory, with every
        track complete.
    """

    # Arrange
    spec = managed.Alignments(corpus.bams[0])
    track_dir = str(tmp_path / "tracks")
    paths = managed.managed_tracks(spec, corpus.fasta, track_dir)
    inode = os.stat(entry_of(paths)).st_ino
    os.remove(tables.manifest_path(paths[0]))

    # Act
    again = managed.managed_tracks(spec, corpus.fasta, track_dir)

    # Assert
    assert os.stat(entry_of(again)).st_ino != inode
    for path in again:
        tables.require_complete(path)


def test_managed_tracks_should_commit_nothing_when_the_pileup_fails(corpus, tmp_path):
    """Test that a failed pileup leaves no entry and no staging directory.

    Given:
        An `Alignments` whose alignment names contigs the reference
        does not have, which `quadrat.pileup_alignments` refuses.
    When:
        It is piled up into an empty managed directory.
    Then:
        The refusal should be raised, and the directory should hold
        nothing but the lock.
    """

    # Arrange
    track_dir = tmp_path / "tracks"
    reference = str(tmp_path / "other.fa")
    with open(reference, "w") as handle:
        handle.write(">chrZ\nACGTACGTACGT\n")

    # Act & assert
    with pytest.raises(ValueError, match="none of the 2 contigs"):
        managed.managed_tracks(
            managed.Alignments(corpus.bams[0]), reference, str(track_dir)
        )
    assert [name for name in os.listdir(track_dir) if not name.endswith(".lock")] == []


def test_managed_tracks_should_pile_an_entry_up_once_under_concurrent_callers(
    corpus, tmp_path
):
    """Test that two processes asking for one entry share one pileup.

    Given:
        The entry's lock held by the test, and two spawned processes
        each asking for the same `Alignments` while it is held.
    When:
        The lock is released and both finish.
    Then:
        Nothing should be staged or committed while the lock is held,
        and both should answer the same paths and the same entry
        directory, which a second pileup would have replaced.
    """

    # Arrange
    spec = managed.Alignments(corpus.bams[0])
    track_dir = str(tmp_path / "tracks")
    os.makedirs(track_dir)
    key = managed.alignments_key(spec, corpus.fasta)
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    children = [
        context.Process(
            target=pile_up_in_child,
            args=(corpus.bams[0], corpus.fasta, track_dir, queue),
        )
        for _ in range(2)
    ]

    # Act
    try:
        with open(os.path.join(track_dir, key + ".lock"), "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for child in children:
                child.start()
            time.sleep(_LOCK_HOLD_SECONDS)
            during = sorted(os.listdir(track_dir))
        for child in children:
            child.join(timeout=_CHILD_TIMEOUT)
        exit_codes = [child.exitcode for child in children]
        answers = [queue.get_nowait() for child in children if child.exitcode == 0]
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()

    # Assert
    assert during == [key + ".lock"]
    assert exit_codes == [0, 0]
    (first_paths, first_inode), (second_paths, second_inode) = answers
    assert first_paths == second_paths
    assert first_inode == second_inode


class TestEngineRegions:
    """Tests for `EngineRegions`."""

    def test___init___should_raise_for_midpoints_with_no_template_ceiling(self, placed):
        """Test that midpoints read by region need a template-length ceiling.

        Given:
            An aggregate counting midpoints with no
            ``max_template_length``, and the same with one.
        When:
            An `EngineRegions` is built over each.
        Then:
            The first should raise `ValueError` naming
            ``max_template_length``; the second should be built.
        """

        # Arrange
        unbounded = managed.Alignments(placed.bams[0], Aggregate(position="midpoint"))
        bounded = managed.Alignments(
            placed.bams[0], Aggregate(position="midpoint", max_template_length=400)
        )

        # Act & assert
        with pytest.raises(
            ValueError,
            match="Reading midpoints by region needs Aggregate.max_template_length",
        ):
            managed.EngineRegions(unbounded, placed.fasta)
        assert managed.EngineRegions(bounded, placed.fasta).alignments is bounded

    def test___init___should_raise_for_a_missing_alignment(self, placed, tmp_path):
        """Test that an alignment that does not exist is refused when the reader is built.

        Given:
            An `Alignments` of one alignment that exists and one path
            with nothing at it.
        When:
            An `EngineRegions` is built over it.
        Then:
            It should raise `FileNotFoundError` naming the missing
            path.
        """

        # Arrange
        absent = str(tmp_path / "absent.bam")
        spec = managed.Alignments([placed.bams[0], absent])

        # Act & assert
        with pytest.raises(FileNotFoundError, match="No alignment at .*absent.bam"):
            managed.EngineRegions(spec, placed.fasta)

    def test___init___should_raise_for_an_alignment_with_no_index(
        self, placed, tmp_path
    ):
        """Test that a read by region needs each alignment's index.

        Given:
            A copy of an alignment with no index beside it.
        When:
            An `EngineRegions` is built over it.
        Then:
            It should raise `FileNotFoundError` naming the path and
            the index it lacks.
        """

        # Arrange
        bare = str(tmp_path / "bare.bam")
        shutil.copyfile(placed.bams[0], bare)

        # Act & assert
        with pytest.raises(
            FileNotFoundError, match="needs an index, and .*bare.bam' has none"
        ):
            managed.EngineRegions(managed.Alignments(bare), placed.fasta)

    def test___init___should_raise_for_an_alignment_that_is_no_bam(
        self, placed, tmp_path
    ):
        """Test that an indexed file whose header is no BAM's is refused.

        Given:
            A file of bytes that are no BAM, beside a copy of a real
            alignment's index.
        When:
            An `EngineRegions` is built over it.
        Then:
            It should raise `ValueError` naming the path.
        """

        # Arrange
        garbage = str(tmp_path / "garbage.bam")
        with open(garbage, "wb") as handle:
            handle.write(b"not a bam" * 100)
        shutil.copyfile(placed.bams[0] + ".bai", garbage + ".bai")

        # Act & assert
        with pytest.raises(
            ValueError,
            match="needs a BAM whose header names its contigs, and the header "
            "of .*garbage.bam' cannot be read as one",
        ):
            managed.EngineRegions(managed.Alignments(garbage), placed.fasta)

    def test_longest_should_span_only_the_records_the_aggregate_counts(
        self, corpus_factory
    ):
        """Test that a record the aggregate does not count does not lengthen a contig's span.

        Given:
            Short records on one contig, none on the other, and one
            supplementary record spanning most of the first, which the
            default aggregate excludes.
        When:
            A reader under the default aggregate, and one that counts
            supplementary records, are asked for their longest spans.
        Then:
            The first should answer the short records' span and the
            second the long one's, each for the one contig holding a
            record.
        """

        # Arrange
        pytest.importorskip("polars_bio")
        corpus = corpus_factory(
            "managed-longest",
            TWO_CONTIGS,
            n_bams=1,
            index_fasta=True,
            reads=(
                ("a", "chr1", 100, "20M", 0),
                ("b", "chr1", 300, "20M", 16),
                ("long", "chr1", 10, "900M", 0x800),
            ),
        )
        plain = managed.EngineRegions(managed.Alignments(corpus.bams), corpus.fasta)
        every = managed.EngineRegions(
            managed.Alignments(corpus.bams, Aggregate(exclude_flags=0)), corpus.fasta
        )

        # Act & assert
        assert plain.longest() == {"chr1": 20}
        assert every.longest() == {"chr1": 900}

    def test_longest_should_take_the_longest_span_over_every_alignment(self, placed):
        """Test that the spans are pooled over an `Alignments`' paths, per contig.

        Given:
            One alignment whose longest record spans 60 bases of
            ``chr1`` and 20 of ``chr2``, and one holding 20-base
            records on ``chr1`` alone, in either order.
        When:
            A reader over both is asked for its longest spans.
        Then:
            It should answer 60 for ``chr1`` and 20 for ``chr2``.
        """

        # Arrange
        readers = [
            managed.EngineRegions(managed.Alignments(paths), placed.fasta)
            for paths in (placed.bams, placed.bams[::-1])
        ]

        # Act & assert
        for reader in readers:
            assert reader.longest() == {"chr1": 60, "chr2": 20}

    def test_longest_should_keep_its_answer_and_carry_it_into_a_copy(
        self, placed, tmp_path
    ):
        """Test that the pass over the alignments is made once, and not by a later copy.

        Given:
            A reader over a copied alignment, asked for its longest
            spans once, then pickled, and the alignment and its index
            removed.
        When:
            The reader and its unpickled copy are asked again.
        Then:
            Both should answer what the first call answered, with no
            alignment left to read.
        """

        # Arrange
        path = str(tmp_path / "copy.bam")
        shutil.copy(placed.bams[0], path)
        shutil.copy(placed.bams[0] + ".bai", path + ".bai")
        reader = managed.EngineRegions(managed.Alignments(path), placed.fasta)
        first = reader.longest()
        pickled = pickle.dumps(reader)
        os.remove(path)
        os.remove(path + ".bai")

        # Act
        again = reader.longest()
        copied = pickle.loads(pickled).longest()

        # Assert
        assert first == {"chr1": 60, "chr2": 20}
        assert again == first
        assert copied == first

    @pytest.mark.parametrize(
        "aggregate", REGION_AGGREGATES.values(), ids=REGION_AGGREGATES.keys()
    )
    def test_rasterize_should_yield_every_window_in_exactly_one_batch(
        self, placed, aggregate
    ):
        """Test the batches of a few windows, and the shape of their rows.

        Given:
            Six windows over both contigs, in no order, and a reader
            over two alignments, one of whose headers lacks a contig.
        When:
            The windows are piled up.
        Then:
            It should yield one batch asking for every window's place
            once, its rows one mapping per channel from contig to
            ascending ``int64`` positions and as many ``float64``
            values.
        """

        # Arrange
        spec = managed.Alignments(placed.bams, aggregate)
        reader = managed.EngineRegions(spec, placed.fasta)
        chroms, starts, ends = columns(SEVERAL_CONTIGS)

        # Act
        batches = list(
            reader.rasterize(
                numpy.asarray(chroms, dtype=str),
                numpy.asarray(starts, dtype=numpy.int64),
                numpy.asarray(ends, dtype=numpy.int64),
            )
        )

        # Assert
        ((asked, rows),) = batches
        assert sorted(asked) == list(range(len(SEVERAL_CONTIGS)))
        assert len(rows) == spec.n_channels
        for held in rows:
            assert set(held) == {"chr1", "chr2"}
            for positions, values in held.values():
                assert positions.dtype == numpy.int64
                assert values.dtype == numpy.float64
                assert len(positions) == len(values) > 0
                assert (numpy.diff(positions) > 0).all()

    def test_rasterize_should_yield_several_batches_when_a_query_cannot_hold_the_regions(
        self, corpus_factory, mocker
    ):
        """Test that more regions than a query holds are split among batches.

        Given:
            Two alignments, and 320 windows 3 kb apart on one contig,
            too far apart to merge and more than the 256 regions a
            query holds over all its alignments, with `pileup_sql`
            spied on.
        When:
            The windows are piled up.
        Then:
            It should yield more than one batch, every window's place
            in exactly one, each from one query holding at most 256
            regions across its alignments.
        """

        # Arrange
        pytest.importorskip("polars_bio")
        corpus = corpus_factory(
            "managed-batches",
            {"chr1": 1_000_000},
            n_bams=2,
            index_fasta=True,
            reads=(("a", "chr1", 5010, "20M", 0), ("b", "chr1", 905_100, "20M", 16)),
        )
        windows = [("chr1", 5000 + 3000 * i, 5240 + 3000 * i) for i in range(320)]
        chroms, starts, ends = columns(windows)
        reader = managed.EngineRegions(managed.Alignments(corpus.bams), corpus.fasta)
        spy = mocker.spy(managed, "pileup_sql")

        # Act
        batches = list(
            reader.rasterize(
                numpy.asarray(chroms, dtype=str),
                numpy.asarray(starts, dtype=numpy.int64),
                numpy.asarray(ends, dtype=numpy.int64),
            )
        )

        # Assert
        assert len(batches) > 1
        assert sorted(place for asked, _ in batches for place in asked) == list(
            range(len(windows))
        )
        assert spy.call_count == len(batches)
        for call in spy.call_args_list:
            regions = call.kwargs["regions"]
            assert sum(len(spans) for spans in regions.values()) <= 256


class TestAlignmentRegions:
    """Tests for `AlignmentRegions`."""

    @pytest.mark.parametrize(
        "windows", [ONE_CONTIG, SEVERAL_CONTIGS], ids=["one-contig", "several-contigs"]
    )
    @pytest.mark.parametrize(
        "aggregate", REGION_AGGREGATES.values(), ids=REGION_AGGREGATES.keys()
    )
    def test_read_should_answer_what_the_whole_pileup_answers_bit_for_bit(
        self, placed, placed_tracks, aggregate, windows
    ):
        """Test that nothing read can tell a pileup by region from a whole one.

        Given:
            Two alignments, one of whose headers lacks ``chr2``, under
            5' ends pooled, 5' ends per strand, and scaled coverage;
            and windows on one contig, and on both in no order, one of
            them holding nothing.
        When:
            The windows are read through the source an `Alignments`
            prepares under ``"regions"``.
        Then:
            The sites and, bit for bit, the totals should be those the
            source the same `Alignments` prepares under ``"whole"``
            reads, some site among them, and `totals` should answer
            the same totals, bit for bit.
        """

        # Arrange
        whole = managed.Alignments(
            placed.bams, aggregate, track_dir=placed_tracks
        ).prepare(placed.fasta)
        expected = whole.read(*columns(windows))
        by_region = managed.Alignments(
            placed.bams, aggregate, rasterize="regions"
        ).prepare(placed.fasta)

        # Act
        actual = by_region.read(*columns(windows))
        totals = by_region.totals(*columns(windows))

        # Assert
        assert sorted_sites(actual[0]) == sorted_sites(expected[0])
        assert len(sorted_sites(actual[0])[1]) > 0
        assert actual[1].dtype == numpy.float64
        assert actual[1].shape == (len(windows), by_region.n_channels)
        assert actual[1].tobytes() == expected[1].tobytes()
        assert actual[1].any()
        assert totals.dtype == numpy.float64
        assert totals.tobytes() == actual[1].tobytes()

    @pytest.mark.parametrize(
        "aggregate", REGION_AGGREGATES.values(), ids=REGION_AGGREGATES.keys()
    )
    def test_read_should_answer_nothing_for_a_window_holding_no_record(
        self, placed, aggregate
    ):
        """Test the windows no record reaches, read beside ones a record does.

        Given:
            Windows on both contigs, the third of them reached by no
            record.
        When:
            They are read by region.
        Then:
            No site should be answered for the third window, and its
            totals should be zero in every channel, the other windows
            holding sites.
        """

        # Arrange
        by_region = managed.Alignments(
            placed.bams[0], aggregate, rasterize="regions"
        ).prepare(placed.fasta)

        # Act
        parts, totals = by_region.read(*columns(SEVERAL_CONTIGS))

        # Assert
        held = {index for index, _, _, _ in sorted_sites(parts)[1]}
        assert held == {0, 1, 3, 4, 5}
        assert not totals[2].any()

    @pytest.mark.parametrize(
        "aggregate", REGION_AGGREGATES.values(), ids=REGION_AGGREGATES.keys()
    )
    def test_read_should_answer_nothing_on_a_contig_the_header_lacks(
        self, placed, aggregate
    ):
        """Test windows on a contig the only alignment's header does not name.

        Given:
            An alignment whose header names ``chr1`` alone, and
            windows on ``chr2``, alone and beside one on ``chr1``.
        When:
            They are read by region.
        Then:
            The windows on ``chr2`` should answer no site and zero
            totals, as a pileup leaves that contig empty, and the one
            on ``chr1`` its records.
        """

        # Arrange
        by_region = managed.Alignments(
            placed.bams[1], aggregate, rasterize="regions"
        ).prepare(placed.fasta)
        lacking = (("chr2", 0, 240), ("chr2", 260, 500))

        # Act
        alone = by_region.read(*columns(lacking))
        beside = by_region.read(*columns(lacking + (("chr1", 0, 240),)))

        # Assert
        assert alone[0] == []
        assert alone[1].tobytes() == numpy.zeros((2, by_region.n_channels)).tobytes()
        assert {index for index, _, _, _ in sorted_sites(beside[0])[1]} == {2}
        assert not beside[1][:2].any()
        assert beside[1][2].any()

    def test_read_should_raise_for_a_skipping_record_under_an_unspliced_span(
        self, spliced_corpus
    ):
        """Test that an unspliced span refuses a record it reaches that skips reference.

        Given:
            A window over records that skip reference, read by region
            under ``"span"`` without ``spliced``.
        When:
            The window is read.
        Then:
            It should raise `ValueError` naming ``spliced``, as a
            pileup of the same records refuses them.
        """

        # Arrange
        by_region = managed.Alignments(
            spliced_corpus.bams, Aggregate(position="span"), rasterize="regions"
        ).prepare(spliced_corpus.fasta)

        # Act & assert
        with pytest.raises(ValueError, match="spliced"):
            by_region.read(["chr1"], [0], [700])

    def test_read_should_raise_when_a_readers_batches_miss_a_window(self, tmp_path):
        """Test a reader whose batches do not hold every window exactly once.

        Given:
            An `Alignments` read by region through a reader that answers
            the first window twice and the second never.
        When:
            Two windows are read.
        Then:
            It should raise `ValueError` naming how many windows were
            answered other than once, where a missed window would read as
            zeros.
        """

        # Arrange
        source = managed.Alignments(
            "a.bam", Aggregate(unstranded=True), rasterize="regions", reader=HalfRegions
        ).prepare(str(tmp_path / "ref.fa"))

        # Act & assert
        with pytest.raises(ValueError, match="answered 2 of the 2 windows"):
            source.read(numpy.array(["chr1", "chr1"]), [0, 100], [50, 150])

    def test_release_should_release_the_reader_that_has_one(self, tmp_path):
        """Test that releasing a source by region reaches its reader.

        Given:
            An `Alignments` read by region through a reader with a
            ``release``, and one through a reader with none.
        When:
            Each source is released.
        Then:
            The first reader's ``release`` should be called once, and the
            second source should release without raising.
        """

        # Arrange
        reference = str(tmp_path / "ref.fa")
        aggregate = Aggregate(unstranded=True)
        with_release = managed.Alignments(
            "a.bam", aggregate, rasterize="regions", reader=HalfRegions
        ).prepare(reference)
        without = managed.Alignments(
            "a.bam", aggregate, rasterize="regions", reader=FixedRegions
        ).prepare(reference)
        before = HalfRegions.released

        # Act
        with_release.release()
        without.release()

        # Assert
        assert HalfRegions.released == before + 1


class HalfRegions(FixedRegions):
    """A region reader that answers the first window twice and no other."""

    released = 0

    def rasterize(self, chroms, starts, ends):
        for asked, rows in super().rasterize(chroms, starts, ends):
            yield [0, 0], rows

    def release(self):
        type(self).released += 1


def no_reader(alignments, sequences):
    """A reader factory that answers nothing."""

    return None
