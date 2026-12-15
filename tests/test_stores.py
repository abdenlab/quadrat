"""Tests for the per-window readers.

The contract is that a window read answers exactly what the files hold
at those coordinates, and keeps answering it after the crossing into a
loader worker. So the assertions here are of two kinds: a dense array
or a one-hot matrix built independently of the code under test, and a
pickle round-trip followed by another read.

A reader with a live file handle is the failure a worker provokes, and
it is silent under ``fork``, so the round-trip tests open a handle
first and pickle afterwards -- pickling a store that has never read
anything would pass whether or not the handles are dropped.

Ordered foundational to derived, so ``pytest -x`` stops at the most
fundamental failure.
"""

import os
import pathlib
import pickle
from collections import Counter

import figwig
import numpy
import polars
import pyfaidx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quadrat import sources, stores
from tests import (
    DELTA_ROWS,
    FILE_BACKED,
    TWO_CONTIGS,
    builders,
    dense,
    one_hot,
    track_rows,
)

# Two channels over two contigs, with chr2 absent from channel 1, which
# is the contig-missing-from-a-channel case every reader has to answer
# as zeros rather than as an error.
CHANNEL_0 = [("chr1", 10, 1.0), ("chr1", 12, 3.0), ("chr2", 5, 2.0)]


CHANNEL_1 = [("chr1", 11, 5.0)]


# A soft-masked run and an N run, so the one-hot tests have a residue
# that must be upcased and one that must encode to nothing.
SOFT_MASK = (("chr1", 200, 240),)


N_RUNS = (("chr1", 300, 320),)


# Intervals a bigWig holds: a run of several bases, a single base, and
# one base on the second contig. Values are exact in ``float32``.
BIGWIG_ROWS = [("chr1", 5, 9, 2.5), ("chr1", 12, 13, 0.75), ("chr2", 3, 4, 1.0)]


@pytest.fixture(scope="module")
def corpus(corpus_factory):
    root = corpus_factory(
        "stores",
        TWO_CONTIGS,
        index_fasta=True,
        soft_mask=SOFT_MASK,
        n_runs=N_RUNS,
        tracks=[CHANNEL_0, CHANNEL_1],
        in_window=60,
        out_window=30,
        max_jitter=6,
    )
    return root


@pytest.fixture
def store(corpus):
    return sources.TrackStore(corpus.tracks)


@pytest.fixture(scope="module")
def bigwig(tmp_path_factory):
    return builders.write_bigwig(
        tmp_path_factory.mktemp("stores-bigwig") / "signal.bw", TWO_CONTIGS, BIGWIG_ROWS
    )


@pytest.fixture(scope="module")
def deltas(delta_track):
    """`tests.DELTA_ROWS` as a one-channel coverage track at a scale of one."""

    return delta_track()


@pytest.fixture
def sequence(corpus):
    return stores.SequenceStore(corpus.fasta)


class TestSequenceStore:
    """The one-hot sequence reader."""

    @pytest.mark.parametrize("source", [None, 42, object()])
    def test___init___should_refuse_a_path_that_is_not_one(self, source):
        """Test the refusal of an argument that is no kind of path.

        Given:
            A reference that is not a path.
        When:
            A store is built from it.
        Then:
            It should raise `TypeError` naming the store and the
            parameter, rather than failing later from inside the FASTA
            provider with a message about neither.
        """

        # Act & assert
        with pytest.raises(TypeError, match="SequenceStore reads sequence"):
            stores.SequenceStore(source)

    @pytest.mark.parametrize("shape", [str, os.fsencode, pathlib.Path])
    def test___init___should_accept_every_path_shape(self, corpus, shape):
        """Test that the accepted path shapes all reach the same reader.

        Given:
            One reference named as a `str`, as `bytes` and as a
            `pathlib.Path`.
        When:
            A store is built from each and asked for one window.
        Then:
            All three should answer identically, so a caller holding
            any of the three shapes Python calls a path is not made to
            convert it first.
        """

        # Arrange
        expected = stores.SequenceStore(corpus.fasta).window("chr1", 100, 110)

        # Act
        window = stores.SequenceStore(shape(corpus.fasta)).window("chr1", 100, 110)

        # Assert
        assert window.tolist() == expected.tolist()

    def test_window_should_one_hot_the_residues_at_those_coordinates(
        self, corpus, sequence
    ):
        """Test the window against the file rather than against the encoder.

        Given:
            A reference and an interval inside one of its contigs.
        When:
            The window is read.
        Then:
            It should be the one-hot matrix of exactly those residues,
            in alphabet row order, with one column per base.
        """

        # Arrange
        residues = str(pyfaidx.Fasta(corpus.fasta)["chr1"][100:140])

        # Act
        window = sequence.window("chr1", 100, 140)

        # Assert
        assert tuple(window.shape) == (4, 40)
        assert numpy.array_equal(window.numpy(), one_hot(residues))

    def test_window_should_upcase_a_soft_masked_residue(self, corpus, sequence):
        """Test that lowercase sequence still encodes to a base.

        Given:
            A soft-masked run, which a reference writes in lowercase.
        When:
            That interval is read.
        Then:
            Every column should still carry exactly one set row, so
            repeat-masked sequence reads as the base it is rather than
            as no base.

        The masking convention is the reference's, not this format's. A
        store that passed it through would silently drop every
        repeat-masked locus to zero.
        """

        # Arrange
        residues = str(pyfaidx.Fasta(corpus.fasta)["chr1"][200:240])
        assert residues.islower()

        # Act
        window = sequence.window("chr1", 200, 240)

        # Assert
        assert window.numpy().sum(axis=0).tolist() == [1] * 40

    def test_window_should_order_the_rows_by_the_alphabet_it_was_given(self, corpus):
        """Test that the alphabet reaches the encoder.

        Given:
            Two stores over one reference, one with the default
            alphabet and one with the same residues in another order.
        When:
            Both read the same window.
        Then:
            The second's rows should be the first's permuted to that
            order, because the alphabet is the row axis.

        The encoder's own default is the same four residues in the same
        order as this store's, so dropping the argument entirely left
        every window test passing.
        """

        # Arrange
        default = stores.SequenceStore(corpus.fasta)
        reordered = stores.SequenceStore(corpus.fasta, alphabet=("T", "G", "C", "A"))

        # Act
        rows = default.window("chr1", 100, 140).numpy()
        moved = reordered.window("chr1", 100, 140).numpy()

        # Assert
        assert numpy.array_equal(moved, rows[[3, 2, 1, 0]])

    def test_window_should_encode_a_residue_the_caller_does_not_ignore(self, corpus):
        """Test that the ignore set reaches the encoder.

        Given:
            A store whose alphabet includes ``N`` and whose ignore set
            is empty, over a run of ``N``.
        When:
            The window is read.
        Then:
            The ``N`` row should be set, because the caller narrowed the
            ignore set and an ambiguity code is a residue like any
            other once it has a row.

        The encoder's own default ignores ``N``, exactly as this store
        does, so dropping the argument left the test for the default
        behaviour passing.
        """

        # Arrange
        store = stores.SequenceStore(
            corpus.fasta, alphabet=("A", "C", "G", "T", "N"), ignore=()
        )

        # Act
        window = store.window("chr1", 300, 320).numpy()

        # Assert
        assert tuple(window.shape) == (5, 20)
        assert window[4].tolist() == [1] * 20

    def test_window_should_zero_a_column_for_an_ignored_residue(self, sequence):
        """Test what an ambiguous base encodes to.

        Given:
            A run of ``N``, which is in the ignore set.
        When:
            That interval is read.
        Then:
            Every column should be all zero, so an ambiguous base reads
            as no base rather than as one of the four.
        """

        # Act
        window = sequence.window("chr1", 300, 320)

        # Assert
        assert window.numpy().sum() == 0

    def test_window_should_raise_when_a_residue_is_neither_encoded_nor_ignored(
        self, corpus
    ):
        """Test the refusal for a residue the store has no provision for.

        Given:
            A store with the default alphabet and nothing ignored, over
            a run of ``N``.
        When:
            That interval is read.
        Then:
            It should raise `ValueError` saying a residue is in neither
            the alphabet nor the ignored residues.
        """

        # Arrange
        store = stores.SequenceStore(corpus.fasta, ignore=())

        # Act & assert
        with pytest.raises(ValueError, match="not in `alphabet` or in `ignore`"):
            store.window("chr1", 300, 320)

    @pytest.mark.parametrize(
        "start, end",
        [(990, 1010), (1000, 1010), (-5, 10), (1200, 1220)],
        ids=["over_the_end", "at_the_end", "before_the_start", "past_the_contig"],
    )
    def test_window_should_pad_a_span_reaching_outside_the_contig(
        self, sequence, start, end
    ):
        """Test the shape of a window that does not fit inside the contig.

        Given:
            A span running past the contig's end, starting at its end,
            starting before zero, or lying wholly past it.
        When:
            The window is read.
        Then:
            It should be as wide as the span asked for in every case,
            with the positions outside the contig all zero, so the
            shape is a function of the span rather than of where the
            span sits.

            `TrackStore.window` answers the full span for these same
            coordinates, and two readers of one locus disagreeing on
            width is a wrong-shaped pair much later rather than an
            error here.
        """

        # Act
        window = sequence.window("chr1", start, end).numpy()

        # Assert
        assert tuple(window.shape) == (4, end - start)
        assert window[:, : max(0, -start)].sum() == 0
        assert window[:, min(end - start, max(0, 1000 - start)) :].sum() == 0

    def test_window_should_match_the_signal_readers_width_for_one_span(
        self, sequence, store
    ):
        """Test that the two readers agree on the width of a span.

        Given:
            A span running past the contig's end.
        When:
            Sequence and signal are both read over it.
        Then:
            They should be the same number of columns wide, because a
            training sample pairs one with the other and nothing
            downstream checks that they match.
        """

        # Act
        residues = sequence.window("chr1", 990, 1010)
        signal = store.window("chr1", 990, 1010)

        # Assert
        assert residues.shape[1] == signal.shape[1]

    def test_window_should_refuse_a_span_that_runs_backwards(self, sequence):
        """Test a window whose end is before its start.

        Given:
            A span given back to front.
        When:
            The window is read.
        Then:
            It should refuse, rather than answering the empty window
            the clipping would otherwise produce.
        """

        # Act & assert
        with pytest.raises(ValueError, match="SequenceStore.window"):
            sequence.window("chr1", 20, 10)

    def test_window_should_answer_the_same_after_a_pickle_round_trip(self, sequence):
        """Test that a store survives the crossing into a worker.

        Given:
            A store that has already read a window, so its reference is
            open.
        When:
            It is pickled, restored, and asked again.
        Then:
            It should answer identically, which requires the open
            handle to have been dropped on the way out: a
            ``pyfaidx.Fasta`` cannot be pickled at all.

        A store pickled before its first read would pass this whether
        or not the handles are process-local, which is why the read
        comes first.
        """

        # Arrange
        expected = sequence.window("chr1", 100, 140)

        # Act
        restored = pickle.loads(pickle.dumps(sequence))

        # Assert
        assert restored.window("chr1", 100, 140).tolist() == expected.tolist()

    def test_window_should_reopen_the_reference_after_the_pid_moves(
        self, mocker, sequence
    ):
        """Test that a forked child does not read the parent's handle.

        Given:
            A store that has opened its reference.
        When:
            The process id changes and another window is read.
        Then:
            It should open the reference again rather than reuse the
            descriptor it inherited, because two processes sharing one
            descriptor seek the same file out from under each other and
            neither read looks wrong afterwards.
        """

        # Arrange
        opened = mocker.spy(pyfaidx, "Fasta")
        sequence.window("chr1", 100, 110)
        mocker.patch.object(os, "getpid", return_value=os.getpid() + 1)

        # Act
        sequence.window("chr1", 100, 110)

        # Assert
        assert opened.call_count == 2

    def test_window_should_raise_os_error_when_no_index_can_be_written(
        self, unindexable_fasta
    ):
        """Test the refusal for a reference that cannot be indexed in place.

        Given:
            A reference with no index, in a directory that cannot be
            written to.
        When:
            A window is read.
        Then:
            It should raise `OSError` naming the reference and the
            command that indexes it.
        """

        # Arrange
        unindexed = stores.SequenceStore(unindexable_fasta)

        # Act & assert
        with pytest.raises(
            OSError, match=r"genome\.fa has no usable faidx index.*`samtools faidx \S+`"
        ):
            unindexed.window("chr1", 0, 8)

    def test_window_should_raise_file_not_found_when_the_reference_is_missing(
        self, tmp_path
    ):
        """Test that a missing reference is refused as `load_windows` refuses it.

        Given:
            A path at which there is no reference.
        When:
            A window is read.
        Then:
            It should raise `FileNotFoundError` naming the path and
            saying it is not a reference, and nothing of an index.
        """

        # Arrange
        missing = stores.SequenceStore(str(tmp_path / "missing.fa"))

        # Act & assert
        with pytest.raises(
            FileNotFoundError, match=r"missing\.fa is not a reference"
        ) as caught:
            missing.window("chr1", 0, 8)
        assert "faidx index" not in str(caught.value)

    def test_contig_lengths_should_raise_file_not_found_when_the_reference_is_missing(
        self, tmp_path
    ):
        """Test the second reader of a store's reference on a missing one.

        Given:
            A path at which there is no reference.
        When:
            Its contig lengths are read.
        Then:
            It should raise `FileNotFoundError` naming the path and
            saying it is not a reference.
        """

        # Arrange
        missing = stores.SequenceStore(str(tmp_path / "missing.fa"))

        # Act & assert
        with pytest.raises(FileNotFoundError, match=r"missing\.fa is not a reference"):
            missing.contig_lengths()

    @settings(FILE_BACKED, max_examples=25)
    @given(bounds=st.tuples(st.integers(-200, 1200), st.integers(-200, 1200)))
    def test_window_should_be_as_wide_as_any_span_it_is_given(self, sequence, bounds):
        """Test the shape invariant over spans inside and outside the contig.

        Given:
            Any span, including ones reaching past either end of the
            contig.
        When:
            The window is read.
        Then:
            It should be as wide as the span and every column should sum to
            zero or one, so the shape is a function of the span alone and
            no column claims two residues.
        """

        # Arrange
        start, end = min(bounds), max(bounds)

        # Act
        window = sequence.window("chr1", start, end).numpy()

        # Assert
        assert tuple(window.shape) == (4, end - start)
        assert set(window.sum(axis=0).tolist()) <= {0, 1}

    def test_contig_lengths_should_answer_every_contig_in_the_references_order(
        self, sequence
    ):
        """Test the lengths a store reads off its reference's index.

        Given:
            A store over an indexed reference of a known geometry.
        When:
            Its contig lengths are asked for.
        Then:
            It should answer every contig at the length it was written
            at, in the reference's own order.
        """

        # Act
        lengths = sequence.contig_lengths()

        # Assert
        assert list(lengths.items()) == list(TWO_CONTIGS.items())

    def test_contig_lengths_should_build_the_index_a_reference_lacks(self, tmp_path):
        """Test that asking for lengths counts as a first read.

        Given:
            A reference with no index, in a directory that can be
            written to.
        When:
            Its contig lengths are asked for.
        Then:
            It should answer them and leave the index beside the
            reference.
        """

        # Arrange
        path = builders.write_fasta(str(tmp_path / "genome.fa"), TWO_CONTIGS)

        # Act
        lengths = stores.SequenceStore(path).contig_lengths()

        # Assert
        assert lengths == dict(TWO_CONTIGS)
        assert os.path.exists(path + ".fai")

    def test_contig_lengths_should_raise_os_error_when_no_index_can_be_written(
        self, unindexable_fasta
    ):
        """Test the refusal for a reference that cannot be indexed in place.

        Given:
            A reference with no index, in a directory that cannot be
            written to.
        When:
            Its contig lengths are asked for.
        Then:
            It should raise `OSError` naming the reference and the
            command that indexes it.
        """

        # Arrange
        unindexed = stores.SequenceStore(unindexable_fasta)

        # Act & assert
        with pytest.raises(
            OSError, match=r"genome\.fa has no usable faidx index.*`samtools faidx \S+`"
        ):
            unindexed.contig_lengths()


def test_chrom_plan_should_answer_none_for_a_contig_the_track_lacks(corpus):
    """Test what a track with no rows for a contig answers.

    Given:
        A channel that recorded nothing on a contig.
    When:
        Its plan for that contig is asked for.
    Then:
        It should be ``None``, which is what tells a caller to leave
        the window at zero rather than to read an empty frame.
    """

    # Act & assert
    assert stores.chrom_plan(corpus.tracks[1], "chr2") is None


def test_chrom_plan_should_read_a_table_written_as_a_single_file(tmp_path):
    """Test a plan over a single Parquet file holding every contig.

    Given:
        One Parquet file holding every contig's rows.
    When:
        A plan for one contig is asked for and collected.
    Then:
        It should carry that contig's rows and no other's, so a track
        in the single-file layout reads as a directory does.

    The suffix is write-side only and a reader is handed a path, so a
    caller holding a single-file table is not made to rewrite it.
    """

    # Arrange
    path = str(tmp_path / "flat.parquet")
    polars.DataFrame(
        {
            "chrom": ["chr1", "chr2", "chr1"],
            "pos": [10, 5, 12],
            "value": [1.0, 2.0, 3.0],
        },
        schema={"chrom": polars.Utf8, "pos": polars.Int64, "value": polars.Float64},
    ).write_parquet(path)

    # Act
    rows = stores.chrom_plan(path, "chr1").collect().sort("pos")

    # Assert
    assert rows.get_column("pos").to_list() == [10, 12]
    assert rows.get_column("value").to_list() == [1.0, 3.0]


def test_chrom_plan_should_project_away_the_contig_column(corpus):
    """Test the columns a plan carries.

    Given:
        A track directory, whose per-contig files each hold a contig
        column as well as the two a reader wants.
    When:
        A plan for one contig is asked for and its schema read.
    Then:
        It should carry the position and the value and nothing else,
        because the contig is already known from the file the plan
        opens and every caller indexes the result by name.
    """

    # Act
    plan = stores.chrom_plan(corpus.tracks[0], "chr1")

    # Assert
    assert plan.collect_schema().names() == ["pos", "value"]


def test_chrom_plan_should_read_a_contig_whose_name_needs_quoting(tmp_path):
    """Test a contig named with a character a filesystem reserves.

    Given:
        A track holding a contig whose name carries a slash, a space
        and a percent sign.
    When:
        Its plan is asked for and collected.
    Then:
        It should carry that contig's rows, because the per-contig
        filename is percent-quoted and this is the only reader of that
        quoting.
    """

    # Arrange
    name = "chr1/a b%c"
    path = str(tmp_path / "t.track.parquet")
    builders.write_track(path, [(name, 5, 2.0)])

    # Act
    rows = stores.chrom_plan(path, name).collect()

    # Assert
    assert rows["pos"].to_list() == [5]
    assert rows["value"].to_list() == [2.0]


def test_chrom_track_should_answer_positions_in_order(tmp_path):
    """Test the order a collected contig comes back in.

    Given:
        A single-file table whose rows for one contig descend by
        position, which is the layout this package does not write and
        still reads.
    When:
        The contig is collected.
    Then:
        The positions should ascend with each value still beside its
        own position, because both callers search the result -- the
        grouping with two searches and the group sums with a prefix
        sum -- and an unsorted array answers neither.
    """

    # Arrange
    path = str(tmp_path / "flat.parquet")
    polars.DataFrame(
        {
            "chrom": ["chr1"] * 3,
            "pos": [12, 8, 10],
            "value": [3.0, 1.0, 2.0],
        },
        schema={"chrom": polars.Utf8, "pos": polars.Int64, "value": polars.Float64},
    ).write_parquet(path)

    # Act
    positions, values = stores.chrom_track(stores.chrom_plan(path, "chr1"))

    # Assert
    assert positions.tolist() == [8, 10, 12]
    assert values.tolist() == [1.0, 2.0, 3.0]


@pytest.mark.parametrize("layout", ["directory", "single_file"])
def test_chrom_track_should_answer_none_for_a_contig_with_no_rows(tmp_path, layout):
    """Test a contig neither layout has rows for.

    Given:
        A track as a directory and as a single file, neither holding
        the contig asked for.
    When:
        It is collected.
    Then:
        It should answer nothing in both cases, so a caller leaves that
        window at zero -- where a plan for a single-file table answers
        an empty plan rather than nothing, and the difference would
        otherwise reach the caller.
    """

    # Arrange
    if layout == "directory":
        source = str(tmp_path / "t.track.parquet")
        builders.write_track(source, [("chr1", 5, 2.0)])
    else:
        source = str(tmp_path / "flat.parquet")
        polars.DataFrame(
            {"chrom": ["chr1"], "pos": [5], "value": [2.0]},
            schema={
                "chrom": polars.Utf8,
                "pos": polars.Int64,
                "value": polars.Float64,
            },
        ).write_parquet(source)

    # Act & assert
    assert stores.chrom_track(stores.chrom_plan(source, "chr2")) is None


@settings(FILE_BACKED, max_examples=25)
@given(rows=track_rows)
def test_chrom_track_should_answer_sorted_rows_for_any_input(tmp_path, rows):
    """Test the sort and the round trip over arbitrary rows.

    Given:
        Any rows over one contig, in any order, with any duplicates.
    When:
        The contig is collected.
    Then:
        The positions should ascend and the pairs should be the same
        multiset that was written, because both callers search the
        result and neither may have rows reordered out from under their
        values.
    """

    # Arrange
    path = str(tmp_path / "property.track.parquet")
    builders.write_track(path, [("chr1", pos, value) for pos, value in rows])

    # Act
    answer = stores.chrom_track(stores.chrom_plan(path, "chr1"))

    # Assert
    if not rows:
        assert answer is None
        return
    positions, values = answer
    assert positions.tolist() == sorted(positions.tolist())
    assert Counter(zip(positions.tolist(), values.tolist())) == Counter(
        (pos, numpy.float64(value)) for pos, value in rows
    )


def test_chrom_track_should_answer_the_stored_deltas_of_a_coverage_track(deltas):
    """Test that a contig of deltas is handed back as it is stored.

    Given:
        A track whose manifest declares coverage deltas.
    When:
        One of its contigs is collected.
    Then:
        It should answer the deltas themselves, unsummed and unscaled,
        because summing them is `coverage_levels`' to do and a caller
        that reads values knows the signal.
    """

    # Act
    positions, values = stores.chrom_track(stores.chrom_plan(deltas, "chr1"))

    # Assert
    assert positions.tolist() == [pos for _, pos, _ in DELTA_ROWS]
    assert values.tolist() == [value for _, _, value in DELTA_ROWS]


def test_coverage_levels_should_step_through_the_running_total_then_scale():
    """Test the levels a contig's deltas step through.

    Given:
        Deltas that rise, fall and rise again, a scale, and an unscaled
        total carried in from before them.
    When:
        Their levels are asked for.
    Then:
        Element ``i`` should be the carried total plus the first ``i``
        deltas, multiplied by the scale.
    """

    # Arrange
    deltas = [1.0, 1.0, -1.0, 1.0, -1.0, -1.0]

    # Act
    levels = stores.coverage_levels(deltas, 0.5, before=2.0)

    # Assert
    assert levels.tolist() == [1.0, 1.5, 2.0, 1.5, 2.0, 1.5, 1.0]


@pytest.mark.parametrize("scale", [0.1, 1 / 3, 1e6 / 7])
def test_coverage_levels_should_be_exactly_zero_once_the_deltas_cancel(scale):
    """Test that the scale cannot leave residue where coverage has ended.

    Given:
        Deltas ``+3, +2, +1, -1, -3, -2``, which cancel, and a scale
        that is not a power of two.
    When:
        Their levels are asked for.
    Then:
        The last level should be exactly ``0.0``, because the deltas
        are summed before anything is scaled; scaling each delta first
        leaves a residue such as ``-5.55e-17`` at ``0.1``.
    """

    # Act
    levels = stores.coverage_levels([3.0, 2.0, 1.0, -1.0, -3.0, -2.0], scale)

    # Assert
    assert levels[-1] == 0.0
    assert levels[3] == pytest.approx(6 * scale)


@settings(max_examples=50)
@given(
    deltas=st.lists(st.integers(-1000, 1000), max_size=40),
    before=st.integers(-1000, 1000),
    scale=st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False),
)
def test_coverage_levels_should_step_through_the_running_total_for_any_deltas(
    deltas, before, scale
):
    """Test the levels any whole-number deltas step through.

    Given:
        Any whole-number deltas, an unscaled total carried in from
        before them, and any finite scale.
    When:
        Their levels are asked for.
    Then:
        There should be one more level than deltas, and element ``i``
        should be the carried total plus the first ``i`` deltas,
        multiplied by the scale.
    """

    # Arrange
    expected = [(before + sum(deltas[:i])) * scale for i in range(len(deltas) + 1)]

    # Act
    levels = stores.coverage_levels([float(delta) for delta in deltas], scale, before)

    # Assert
    assert levels.tolist() == expected


@settings(max_examples=50)
@given(
    magnitudes=st.lists(st.integers(1, 1000), min_size=1, max_size=20),
    scale=st.floats(1e-6, 1e6, allow_nan=False, allow_infinity=False),
    data=st.data(),
)
def test_coverage_levels_should_be_exactly_zero_once_any_deltas_cancel(
    magnitudes, scale, data
):
    """Test that no scale leaves residue where any spans have all ended.

    Given:
        Any spans' whole-number deltas, each rise matched by a fall of
        the same size, in any order that never takes the running total
        below zero, and any positive finite scale.
    When:
        Their levels are asked for.
    Then:
        The last level should be exactly ``0.0``.
    """

    # Arrange
    rises = [float(size) for size in magnitudes]
    falls = data.draw(st.permutations([-size for size in rises]))
    deltas, running = [], 0.0
    while rises or falls:
        if rises and (not falls or running + falls[0] < 0 or data.draw(st.booleans())):
            deltas.append(rises.pop(0))
        else:
            deltas.append(falls.pop(0))
        running += deltas[-1]

    # Act
    levels = stores.coverage_levels(deltas, scale)

    # Assert
    assert levels[-1] == 0.0


@settings(max_examples=50)
@given(data=st.data())
def test_coverage_runs_should_tile_each_window_at_the_coverage_in_force(data):
    """Test the runs any deltas and windows are cut into.

    Given:
        Any ascending delta positions on a contig, possibly repeated,
        any levels one longer than them, and any windows, empty ones
        included.
    When:
        The windows are cut into runs.
    Then:
        Each window's runs should be ordered, non-empty and contiguous,
        start at its first base and end at its end, an empty window
        having none, and each run's level should be the one in force at
        its first base, i.e., the level after every delta at or before
        that base.
    """

    # Arrange
    positions = numpy.array(
        sorted(data.draw(st.lists(st.integers(0, 200), max_size=30))), dtype=numpy.int64
    )
    levels = numpy.array(
        data.draw(
            st.lists(
                st.integers(-5, 5),
                min_size=len(positions) + 1,
                max_size=len(positions) + 1,
            )
        ),
        dtype=numpy.float64,
    )
    bounds = data.draw(
        st.lists(st.tuples(st.integers(0, 220), st.integers(0, 40)), max_size=8)
    )
    starts = numpy.array([lo for lo, _ in bounds], dtype=numpy.int64)
    ends = numpy.array([lo + width for lo, width in bounds], dtype=numpy.int64)

    # Act
    window, left, right, level = stores.coverage_runs(positions, levels, starts, ends)

    # Assert
    assert window.tolist() == sorted(window.tolist())
    for index, (lo, hi) in enumerate(zip(starts.tolist(), ends.tolist())):
        mine = window == index
        lefts, rights = left[mine].tolist(), right[mine].tolist()
        if hi == lo:
            assert lefts == []
            continue
        assert lefts[0] == lo and rights[-1] == hi
        assert lefts[1:] == rights[:-1]
        assert all(a < b for a, b in zip(lefts, rights))
        in_force = levels[numpy.searchsorted(positions, left[mine], side="right")]
        assert level[mine].tolist() == in_force.tolist()


def test_bigwig_windows_should_yield_each_width_in_chunks_of_its_own(bigwig):
    """Test that the bigWig reader groups windows by width.

    Given:
        An open bigWig and windows on chr1 of two widths, interleaved.
    When:
        Its values are read over them.
    Then:
        Every chunk should hold windows of one width, every window
        should be yielded once, and each row should hold its window's
        values.
    """

    # Arrange
    reader = figwig.BigWigReader(bigwig)
    starts = numpy.array([0, 4, 10, 12])
    ends = numpy.array([8, 7, 18, 15])
    rows = numpy.arange(4)
    expected = dense(builders.interval_bases(BIGWIG_ROWS))["chr1"]

    # Act
    chunks = list(stores.bigwig_windows(reader, "chr1", rows, starts, ends))

    # Assert
    assert sorted(int(row) for chunk, _ in chunks for row in chunk) == [0, 1, 2, 3]
    for chunk, values in chunks:
        assert len({int(ends[row] - starts[row]) for row in chunk}) == 1
        for row, got in zip(chunk, values):
            numpy.testing.assert_array_equal(
                got, expected[int(starts[row]) : int(ends[row])]
            )


@pytest.mark.parametrize(
    ("chrom", "start", "end"),
    [("chr1", 5, 5), ("chr1", -9, 0), ("chr3", 0, 10)],
    ids=["empty", "before-the-contig", "unnamed-contig"],
)
def test_bigwig_windows_should_yield_nothing_for_a_window_that_reads_nothing(
    bigwig, chrom, start, end
):
    """Test the windows the bigWig reader skips.

    Given:
        An open bigWig, and a window that is empty, ends at chr1's
        first base, or lies on a contig the file does not name.
    When:
        Its values are read over it.
    Then:
        Nothing should be yielded, every base it holds being zero.
    """

    # Arrange
    reader = figwig.BigWigReader(bigwig)

    # Act
    chunks = list(
        stores.bigwig_windows(
            reader, chrom, numpy.arange(1), numpy.array([start]), numpy.array([end])
        )
    )

    # Assert
    assert chunks == []


def test_bigwig_windows_should_read_a_width_in_chunks_of_the_chunk_bound(tmp_path):
    """Test that the reader splits one width's windows at the chunk bound.

    Given:
        A bigWig on a contig of 2**25 bases, and three windows of 2**23
        bases, two of which fill the 64 MiB a chunk may hold, read
        through a reader that records every read figwig is asked for.
    When:
        Its values are read over them.
    Then:
        It should ask for two windows and then one, and yield each
        window's values.
    """

    # Arrange
    width = 2**23
    path = builders.write_bigwig(
        tmp_path / "s.bw",
        {"chr1": 2**25},
        [("chr1", width * i + 5, 1.0) for i in range(3)],
    )
    reader = figwig.BigWigReader(path)
    asked = []

    class Spy:
        chrom_sizes = reader.chrom_sizes

        def read(self, chrom, starts, *args, **kwargs):
            asked.append(len(starts))
            return reader.read(chrom, starts, *args, **kwargs)

    starts = numpy.arange(3) * width

    # Act
    chunks = list(
        stores.bigwig_windows(Spy(), "chr1", numpy.arange(3), starts, starts + width)
    )

    # Assert
    assert asked == [2, 1]
    assert [values[:, 5].tolist() for _, values in chunks] == [[1.0, 1.0], [1.0]]
    assert sum(float(values.sum()) for _, values in chunks) == 3.0


def test_bigwig_windows_should_clean_values_that_are_not_finite():
    """Test how the reader cleans an infinity, which no bigWig writer here can write, and a NaN.

    Given:
        A reader answering a chunk holding ``inf``, ``-inf``, NaN and a
        finite value, standing in for figwig, whose writer refuses
        infinities.
    When:
        Its values are read over one window.
    Then:
        The infinities should read as the largest finite ``float32`` of
        their sign and the NaN as zero, as tangermeme's cleaning of the
        same read makes them.
    """

    # Arrange
    class Reader:
        chrom_sizes = {"chr1": 100}

        def read(self, chrom, starts, width, n_jobs, missing):
            return numpy.array(
                [[numpy.inf, -numpy.inf, numpy.nan, 2.5]], dtype=numpy.float32
            )

    # Act
    [(_, values)] = stores.bigwig_windows(
        Reader(), "chr1", numpy.arange(1), numpy.array([0]), numpy.array([4])
    )

    # Assert
    big = numpy.finfo(numpy.float32).max
    assert values[0].tolist() == [big, -big, 0.0, 2.5]


def test_bigwig_windows_should_copy_a_chunk_it_may_not_write_into():
    """Test the reader given a chunk it cannot change in place.

    Given:
        A reader answering a read-only chunk that holds a NaN, standing
        in for a figwig that answers one.
    When:
        Its values are read over one window.
    Then:
        The values yielded should be cleaned, and the chunk the reader
        answered left as it was.
    """

    # Arrange
    chunk = numpy.array([[1.0, numpy.nan, 2.0]], dtype=numpy.float32)
    chunk.setflags(write=False)

    class Reader:
        chrom_sizes = {"chr1": 100}

        def read(self, chrom, starts, width, n_jobs, missing):
            return chunk

    # Act
    [(_, values)] = stores.bigwig_windows(
        Reader(), "chr1", numpy.arange(1), numpy.array([0]), numpy.array([3])
    )

    # Assert
    assert values[0].tolist() == [1.0, 0.0, 2.0]
    assert numpy.isnan(chunk[0, 1])


def test_bigwig_windows_should_yield_nothing_for_a_bigwig_holding_no_data():
    """Test the reader of a bigWig holding no interval.

    Given:
        No reader, as `quadrat.sources.BigWigSource` holds none for a
        bigWig holding no interval.
    When:
        Its values are read over a window.
    Then:
        Nothing should be yielded.
    """

    # Act
    chunks = list(
        stores.bigwig_windows(
            None, "chr1", numpy.arange(1), numpy.array([0]), numpy.array([10])
        )
    )

    # Assert
    assert chunks == []
