"""Tests for how many pileups to run at once, and in how many batches.

Relocated from the ported ``tests/test_pileup.py``, which held tests
for four modules. The assertions are the port's evidence and are
carried over unchanged; what changed is the docstring form, the names,
the phase comments, and the seam each test holds.

The seam is the substantive change. The ported tests read the machine
through ``n_cpus``, ``memory_budget`` and ``group_floor``,
which made each helper the subject rather than the behaviour. Here the
machine is pinned at the OS boundary by the ``machine`` fixture, the
budget is recomputed from public constants by `budget` below, and the
scan floor is read as ``plan_pileup(0, bytes)[1]`` -- the batch count
the planner reports when there is no work to do, which is the floor by
construction.

This module needs none of the ``pileup`` extra: `quadrat.pileup.plan`
is a leaf whose only import from the package is
`quadrat._engine.n_cpus`, so unlike the file these came from it runs
on a base install. The core count a budget is computed for is the one
each test pins through ``machine``, a literal the test chose.
"""

import math

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from quadrat.pileup import plan
from tests import budget

# Input sizes from nothing to past what one scan may hold at the batch
# ceiling, drawn as a whole number of scan caps and a remainder, so
# every regime of the floor is drawn rather than mostly small sizes.
input_bytes = st.builds(
    lambda caps, rest: caps * plan.MAX_GROUP_INPUT_BYTES + rest,
    st.integers(0, 15),
    st.integers(0, plan.MAX_GROUP_INPUT_BYTES - 1),
)


# Record weights a plan may be asked for: the three an `Aggregate`
# answers, and any fraction between them, as a fan-out's mean weighted
# by each job's bytes is.
weights = st.sampled_from((1, 2, 10)) | st.floats(1, 10)


# What one worker's share of a budget may be, from nothing to past the
# largest projected peak, drawn as whole GiB and a remainder for the
# reason `input_bytes` is.
shares = st.builds(
    lambda gib, rest: gib * 1024**3 + rest,
    st.integers(0, 64),
    st.integers(0, 1024**3 - 1),
)


# A budget that fits a worker at any batch count, so the scan floor is
# the only thing a solver's answer can depend on.
AMPLE = 2**80


def test_projected_peak_should_sum_the_per_worker_cost_and_the_scanned_bytes():
    """Test the peak a single batch projects.

    Given:
        A known input size and one contig batch.
    When:
        The peak is projected.
    Then:
        It should be the fixed per-worker cost plus the input ratio
        times the bytes that batch scans.
    """

    # Arrange
    fixed = plan.PEAK_BYTES_PER_WORKER
    ratio = plan.PEAK_BYTES_PER_INPUT_BYTE
    job = 8 * 1024**3

    # Act & assert
    assert plan.projected_peak(job, 1) == fixed + int(job * ratio)


def test_projected_peak_should_divide_only_the_input_part_when_the_batch_count_rises():
    """Test that batches divide the input part in proportion.

    Given:
        A known input size at one batch and at four.
    When:
        The part above the fixed per-worker cost is compared.
    Then:
        It should fall in proportion rather than as a square root,
        because four batches scan a quarter of the bytes and hold a
        quarter of the distinct positions.
    """

    # Arrange
    fixed = plan.PEAK_BYTES_PER_WORKER
    ratio = plan.PEAK_BYTES_PER_INPUT_BYTE
    job = 8 * 1024**3

    # Act
    quarter = plan.projected_peak(job, 4) - fixed

    # Assert
    assert quarter == pytest.approx(int(job * ratio) // 4, rel=1e-6)


def test_projected_peak_should_stay_near_the_per_worker_cost_when_split_far():
    """Test the floor the batches cannot divide away.

    Given:
        A known input size split far past any real batch count.
    When:
        The peak is projected.
    Then:
        It should stay above the fixed per-worker cost and within a
        percent of it, that part being what a worker holds whatever it
        reads.

    The single multiple this replaced had nowhere to put the engine, the
    interpreter and the buffers a worker holds regardless, so it
    believed eight batches made all of it nearly three times smaller.
    Measured across the twelve arms in
    cherimoya's post-fix benchmark ladder, that part does not move.
    """

    # Arrange
    fixed = plan.PEAK_BYTES_PER_WORKER
    job = 8 * 1024**3

    # Act & assert
    assert plan.projected_peak(job, 1024) > fixed
    assert plan.projected_peak(job, 1024) < fixed * 1.01


def test_projected_peak_should_project_a_record_weight_of_two_as_twice_the_bytes():
    """Test that the record weight multiplies the input part of the peak.

    Given:
        A known input size at a record weight of two, and twice that
        size at one, each at one batch and at four.
    When:
        The peaks are projected.
    Then:
        They should be equal, the weight multiplying the bytes.
    """

    # Arrange
    job = 3 * 1024**3

    # Act & assert
    for groups in (1, 4):
        assert plan.projected_peak(job, groups, 2) == plan.projected_peak(
            2 * job, groups
        )


@settings(max_examples=50)
@given(
    job=st.integers(min_value=1, max_value=2**45),
    groups=st.integers(1, 64),
    weight=weights,
)
def test_projected_peak_should_project_a_record_weight_as_that_multiple_of_the_bytes(
    job, groups, weight
):
    """Test the record-weight equivalence over sized jobs and batch counts.

    Given:
        Any sized job, any batch count, and a record weight of one, two
        or ten or any fraction from one to ten.
    When:
        The peak is projected at that weight, and for that multiple of
        the bytes at one.
    Then:
        It should be the same figure.
    """

    # Act
    weighted = plan.projected_peak(job, groups, weight)
    multiplied = plan.projected_peak(weight * job, groups)

    # Assert
    assert weighted == multiplied


def test_projected_peak_should_return_the_unknown_input_figure_when_no_size_is_given():
    """Test the projection for an input that cannot be sized.

    Given:
        No input size.
    When:
        The peak is projected.
    Then:
        It should be the measured unknown-input figure, which is better
        than guessing low and having the run die partway.
    """

    # Act & assert
    assert plan.projected_peak(None) == plan.UNKNOWN_INPUT_PEAK_BYTES


def test_default_partitions_should_divide_the_cores_among_the_workers(machine):
    """Test that the machine is divided rather than claimed by each worker.

    Given:
        A machine pinned to a known core count.
    When:
        The default partition count is taken for one, two and that many
        workers.
    Then:
        It should divide the cores among the workers, and never answer
        zero however many are asked for.

    The setting is process-global in DataFusion, so eight pileups each
    asking for every core would oversubscribe the thread pool eightfold.
    """

    # Arrange
    cpus = 64
    machine(cpus, 64 * 1024**3)

    # Act & assert
    assert plan.default_partitions(1) == cpus
    assert plan.default_partitions(cpus) == 1
    assert plan.default_partitions(2) == max(1, cpus // 2)
    assert plan.default_partitions(cpus * 100) == 1


def test_default_partitions_should_divide_by_one_when_the_worker_count_is_not_positive(
    machine,
):
    """Test the clamp below one worker.

    Given:
        A worker count of zero, and a negative one.
    When:
        The default partition count is taken.
    Then:
        It should answer as it does for one worker, a fan-out of none
        being a fan-out of one as far as dividing the cores goes.
    """

    # Arrange
    machine(64, 64 * 1024**3)

    # Act & assert
    assert plan.default_partitions(0) == plan.default_partitions(1)
    assert plan.default_partitions(-5) == plan.default_partitions(1)


def test_default_partitions_should_read_the_allocation_when_the_process_is_confined(
    machine,
):
    """Test that the core count is the restriction, not the machine.

    Given:
        A process confined to eight cores of a 256-core machine.
    When:
        The default partition count is taken for one worker, which is
        the whole allocation by construction.
    Then:
        It should report the confinement rather than what the machine
        has.

    A pileup is usually launched under something that confines it --
    SLURM, a cgroup, a container quota, ``taskset`` -- and ``cpu_count``
    reports the whole node whatever the allocation. Believing it sets
    ``target_partitions`` to a parallelism the job cannot have and lets
    the worker cap oversubscribe by the restriction's factor. Measured
    on js031 under ``taskset``, the harness went on recording 256 cores
    while confined to 32.
    """

    # Arrange
    machine(8, 64 * 1024**3)

    # Act & assert
    assert plan.default_partitions(1) == 8


def test_default_partitions_should_read_the_machine_when_affinity_is_unavailable(
    machine,
):
    """Test the fallback where the platform has no affinity call.

    Given:
        A 256-core machine whose ``sched_getaffinity`` does not exist.
    When:
        The default partition count is taken for one worker.
    Then:
        It should report the machine's core count, that being the only
        answer there is.
    """

    # Arrange
    machine(256, 64 * 1024**3, affinity=False)

    # Act & assert
    assert plan.default_partitions(1) == 256


def test_plan_pileup_should_plan_no_workers_when_there_are_no_jobs(machine):
    """Test the answer for an empty fan-out.

    Given:
        No jobs and a known input size.
    When:
        The fan-out is planned.
    Then:
        It should answer no workers and the scan floor those bytes ask
        for, the floor being a property of the bytes rather than of the
        job count.
    """

    # Arrange
    machine(64, 64 * 1024**3)

    # Act
    workers, groups = plan.plan_pileup(0, plan.MAX_GROUP_INPUT_BYTES + 1)

    # Assert
    assert workers == 0
    assert groups == 2


def test_plan_pileup_should_plan_no_workers_when_the_job_count_is_negative(machine):
    """Test the answer for a negative job count.

    Given:
        A job count below zero.
    When:
        The fan-out is planned.
    Then:
        It should answer no workers, as it does for zero, since zero or
        fewer jobs plans nothing.
    """

    # Arrange
    machine(64, 64 * 1024**3)

    # Act & assert
    assert plan.plan_pileup(-7, 1024**4)[0] == 0


def test_plan_pileup_should_cap_the_workers_at_the_job_count(machine):
    """Test the cap on the worker count.

    Given:
        Fewer jobs than the machine has cores.
    When:
        The fan-out is planned.
    Then:
        It should never ask for more workers than there are jobs.
    """

    # Arrange
    machine(64, 64 * 1024**3)

    # Act & assert
    assert plan.plan_pileup(0)[0] == 0
    assert plan.plan_pileup(1)[0] == 1
    assert plan.plan_pileup(3)[0] <= 3


def test_plan_pileup_should_count_batches_from_the_bytes_one_scan_may_hold(machine):
    """Test the scan floor at and either side of the cap.

    Given:
        Input sizes at, just over and far over the scan cap, and none at
        all.
    When:
        The batch floor is read from the plan.
    Then:
        It should be the fewest batches keeping one scan under the cap,
        and never more than the batch ceiling.
    """

    # Arrange
    machine(64, 64 * 1024**3)
    cap = plan.MAX_GROUP_INPUT_BYTES

    # Act & assert
    assert plan.group_floor(None) == 1
    assert plan.group_floor(0) == 1
    assert plan.group_floor(cap) == 1
    assert plan.group_floor(cap + 1) == 2

    # The ceiling is real and the floor does not pretend otherwise: past
    # `MAX_CONTIG_GROUPS` batches it asks for no more than it can get.
    assert plan.group_floor(1024**4) == plan.MAX_CONTIG_GROUPS


def test_group_floor_should_divide_the_scan_cap_by_the_record_weight(machine):
    """Test the scan floor at a record weight of two.

    Given:
        Input sizes either side of half the scan cap and of the whole
        of it, at record weights of one and two.
    When:
        The batch floor is read.
    Then:
        It should split at half the bytes at a weight of two, as a
        job of twice the bytes splits at one.
    """

    # Arrange
    machine(64, 64 * 1024**3)
    cap = plan.MAX_GROUP_INPUT_BYTES

    # Act & assert
    assert plan.group_floor(cap // 2, record_weight=2) == 1
    assert plan.group_floor(cap // 2 + 1, record_weight=2) == 2
    assert plan.group_floor(cap, record_weight=2) == 2
    assert plan.group_floor(cap) == 1
    assert plan.group_floor(5 * cap, record_weight=2) == plan.MAX_CONTIG_GROUPS


def test_group_floor_should_round_a_fractional_record_weight_up(machine):
    """Test the scan floor at a record weight between two integers.

    Given:
        An input one byte over half the scan cap, at a record weight of
        ``1.5``, where rounding up the weight and rounding up the
        weighted bytes disagree: three quarters of the cap fits one
        batch, and twice the input does not.
    When:
        The batch floor is read.
    Then:
        It should equal the floor at a weight of two, the weight
        rounded up before it multiplies the bytes.
    """

    # Arrange
    machine(64, 64 * 1024**3)
    size = plan.MAX_GROUP_INPUT_BYTES // 2 + 1

    # Act
    floor = plan.group_floor(size, record_weight=1.5)

    # Assert
    assert floor == plan.group_floor(size, record_weight=2) == 2


def test_group_floor_should_leave_each_batch_over_the_cap_past_the_spliced_cover():
    """Test where the batch ceiling stops the scan cap covering a spliced job.

    Given:
        The largest input whose scan, at a spliced record weight of ten,
        the batch ceiling keeps within the cap, about 6.4 GiB, and one
        byte more.
    When:
        The batch floor is read for each.
    Then:
        It should answer the batch ceiling for both, each batch within
        the cap for the first and over it for the second.
    """

    # Arrange
    cap, ceiling = plan.MAX_GROUP_INPUT_BYTES, plan.MAX_CONTIG_GROUPS
    covered = ceiling * cap // 10
    sizes = (covered, covered + 1)

    # Act
    floors = [plan.group_floor(size, record_weight=10) for size in sizes]

    # Assert
    assert round(covered / 1024**3, 1) == 6.4
    assert floors == [ceiling, ceiling]
    scans = [size * 10 / floor for size, floor in zip(sizes, floors, strict=True)]
    assert scans[0] <= cap < scans[1]


# Ten times its siblings' examples: rounding a fractional weight up
# changes the floor only at some sizes, and in memory 500 cost a fifth
# of a second.
@settings(max_examples=500)
@given(size=input_bytes, weight=weights)
def test_group_floor_should_answer_the_fewest_batches_under_the_cap_for_any_input(
    size, weight
):
    """Test the scan floor over every input size and record weight.

    Given:
        Any input size, at a record weight of one, two or ten or any
        fraction from one to ten.
    When:
        The batch floor is read.
    Then:
        It should be the fewest batches, from one up to the batch
        ceiling, whose share of the bytes times the weight rounded up
        is within the scan cap, i.e., that product over the cap rounded
        up; and the same as the floor of that product at a weight of
        one.
    """

    # Arrange
    cap = plan.MAX_GROUP_INPUT_BYTES
    multiple = math.ceil(weight)
    needed = max(1, -(-size * multiple // cap))

    # Act
    floor = plan.group_floor(size, record_weight=weight)

    # Assert
    assert floor == min(plan.MAX_CONTIG_GROUPS, needed)
    assert floor == plan.group_floor(size * multiple)


def test_plan_pileup_should_divide_the_scan_cap_by_the_record_weight(machine):
    """Test that the fan-out solver takes the record weight to the scan floor.

    Given:
        A 16 GiB input on a machine with memory to spare, at record weights
        of one and two.
    When:
        `plan_pileup` is asked for a batch count.
    Then:
        It should answer the scan floor at that weight:
        two batches at a weight of one and four at two.
    """

    # Arrange
    machine(8, 512 * 1024**3)
    size = 2 * plan.MAX_GROUP_INPUT_BYTES

    # Act
    answers = {
        weight: plan.plan_pileup(1, size, record_weight=weight).contig_groups
        for weight in (1, 2)
    }

    # Assert
    assert answers == {1: 2, 2: 4}


@settings(max_examples=50)
@given(size=input_bytes, weight=weights)
def test_plan_pileup_should_answer_the_scan_floor_for_any_input_when_memory_is_ample(
    size, weight
):
    """Test the fan-out solver's batch count where memory binds nothing.

    Given:
        Any input size, at a record weight of one, two or ten or any
        fraction from one to ten, for one job
        against a budget every batch count fits.
    When:
        `plan_pileup` is asked for a batch count.
    Then:
        It should answer the scan floor at that weight.
    """

    # Act
    groups = plan.plan_pileup(1, size, AMPLE, record_weight=weight).contig_groups

    # Assert
    assert groups == plan.group_floor(size, record_weight=weight)


def test_memory_floor_should_divide_the_scan_cap_by_the_record_weight(machine):
    """Test that the memory solver takes the record weight to the scan floor.

    Given:
        A 16 GiB input on a machine with memory to spare, at record weights
        of one and two.
    When:
        `memory_floor` is asked for a batch count for one worker.
    Then:
        It should answer the scan floor at that weight:
        two batches at a weight of one and four at two.
    """

    # Arrange
    machine(8, 512 * 1024**3)
    size = 2 * plan.MAX_GROUP_INPUT_BYTES

    # Act
    answers = {
        weight: plan.memory_floor(size, 1, record_weight=weight).groups
        for weight in (1, 2)
    }

    # Assert
    assert answers == {1: 2, 2: 4}


@settings(max_examples=50)
@given(size=input_bytes, weight=weights)
def test_memory_floor_should_answer_the_scan_floor_for_any_input_when_memory_is_ample(
    size, weight
):
    """Test the memory solver's batch count where memory binds nothing.

    Given:
        Any input size, at a record weight of one, two or ten or any
        fraction from one to ten, for one
        worker against a budget every batch count fits.
    When:
        `memory_floor` is asked for a batch count.
    Then:
        It should answer the scan floor at that weight,
        and report that it fits.
    """

    # Act
    floor = plan.memory_floor(size, 1, AMPLE, record_weight=weight)

    # Assert
    assert floor == (plan.group_floor(size, record_weight=weight), True)


def test_the_two_solvers_should_choose_from_the_same_batch_counts(machine):
    """Test that the scan floor binds both solvers where memory does not.

    Given:
        A 32 GiB input on a machine with enough memory to hold a single
        genome-wide aggregate of it four times over.
    When:
        `plan_pileup` and `memory_floor` are each asked for a batch
        count for those bytes.
    Then:
        Both should answer the input's scan floor, so a search whose
        lower bound drifts in one solver and not the other fails here.

    The two search the same candidates and score them differently, and
    for a while each expressed the search itself -- so a wrong bound
    was wrong in one solver, right in the other, and invisible to a
    suite that only ever asked one of them.

    The geometry is the whole of the test. On a machine where memory is
    the binding constraint, every candidate below the scan floor is
    refused on the memory axis anyway and a missing floor is
    unobservable; 512 GiB against a 408 GiB budget leaves one worker at
    one batch fitting comfortably at 50 GiB, so the only thing standing
    between the solvers and a single aggregate reading 32 GiB is the
    floor itself.
    """

    # Arrange
    machine(8, 512 * 1024**3)
    size = 4 * plan.MAX_GROUP_INPUT_BYTES
    floor = plan.group_floor(size)

    # Act & assert
    assert floor == 4
    assert plan.plan_pileup(1, size).contig_groups == floor
    assert plan.memory_floor(size, 1).groups == floor


def test_plan_pileup_should_admit_fewer_workers_when_the_input_is_larger(machine):
    """Test that the memory bound tracks the input.

    Given:
        A 4 GB input and a 256 MB one, planned on the same 64-core,
        64 GB machine.
    When:
        Each fan-out is planned.
    Then:
        It should admit fewer workers for the larger input, buy batches
        to win most of them back, and leave the small input unsplit.

    A pileup peaks at roughly three times the bytes it reads, so what is
    safe for a 300 MB alignment is fatal for a 4 GB one. The constant
    this replaced said 2 GB regardless, which on a 64 GB machine
    admitted 32 workers against a real need of about 380 GB.

    The bound is now something to spend rather than only to obey, and
    the numbers are the planner's own documented worked example: one
    batch of a 4 GB input admits four pileups, and splitting it five
    ways brings the peak to 3.2 GB and buys back twelve.
    """

    # Arrange
    machine(64, 64 * 1024**3)

    # Act
    big, big_groups = plan.plan_pileup(32, 4 * 1024**3)
    small, small_groups = plan.plan_pileup(32, 256 * 1024**2)

    # Assert
    assert big < small, "a larger input must not permit more workers"
    assert (big, big_groups) == (12, 5)
    assert plan.projected_peak(4 * 1024**3, big_groups) == pytest.approx(
        3.2 * 1024**3, rel=1e-6
    )

    # A small input is not split, because what the batches divide is
    # only the part of the peak that follows the input, and on a
    # 256 MB alignment that part is already small beside the fixed
    # cost of running a worker at all. Splitting anyway would buy a
    # few percent more concurrency for a quarter more wall clock.
    assert small_groups == 1

    # Nor does it reach the job count: thirty-two workers would cost
    # 64 GB in fixed per-worker memory alone, which is the whole
    # machine. The bound that binds here is the one the single-multiple
    # model had no way to express.
    assert small < 32
    assert small * plan.PEAK_BYTES_PER_WORKER <= budget(plan, 64 * 1024**3, 64)


def test_plan_pileup_should_bound_the_fan_out_conservatively_when_no_size_is_given(
    machine,
):
    """Test the fan-out for inputs that cannot be sized.

    Given:
        Thirty-two jobs whose alignments cannot be sized, on a 64-core,
        64 GB machine.
    When:
        The fan-out is planned.
    Then:
        It should bound the workers from the measured unknown-input
        figure and still split the genome, rather than guessing the peak
        is smaller than it is.
    """

    # Arrange
    machine(64, 64 * 1024**3)

    # Act
    workers, groups = plan.plan_pileup(32)

    # Assert
    # Twelve GB per worker ungrouped, so four at once on a 64 GB
    # machine; batches bring that down without ever guessing the peak
    # is smaller than it is.
    assert 4 <= workers < 32
    assert groups > 1


def test_plan_pileup_should_admit_fewer_workers_when_the_machine_has_more_cores(
    machine,
):
    """Test that the engine's machine-wide cost is spent once.

    Given:
        Two 256 GB machines differing only in core count, and the same
        8 GB input across sixteen jobs.
    When:
        Each fan-out is planned.
    Then:
        It should admit fewer workers on the machine with more cores,
        because what the engine holds per core comes off the shared
        budget rather than being charged to each worker.

    Measured by confining the process tree with ``taskset`` and changing
    nothing else: at twelve workers and eight partitions the peak goes
    50.2, 62.4, 70.0 and 73.8 GB at 32, 64, 128 and 256 cores. Holding
    the cores and sweeping ``target_partitions`` 4 to 32 instead moves it
    72.0 to 76.8 GB, inside the replicate spread -- so the cost follows
    the cores and not the partitions, and not the fan-out either.

    The *budget* falls monotonically with the core count and is checked
    across all three machines. The *worker* count is checked between 16
    and 64 cores only, and deliberately: at 256 cores it rises again to
    16, because the smaller budget lowers the gain gate enough to admit
    a higher batch count. Generalizing this into "more cores never
    admits more workers" states something false of the planner.
    """

    # Arrange
    ram = 256 * 1024**3
    job = 8 * 1024**3

    # Act
    machine(16, ram)
    few_cores, small_budget = (
        plan.plan_pileup(16, job)[0],
        budget(plan, ram, 16),
    )
    machine(64, ram)
    many_cores, mid_budget = (
        plan.plan_pileup(16, job)[0],
        budget(plan, ram, 64),
    )
    machine(256, ram)
    large_budget = budget(plan, ram, 256)

    # Assert
    assert many_cores < few_cores
    assert large_budget < mid_budget < small_budget
    assert small_budget - large_budget == 240 * plan.PEAK_BYTES_PER_CORE


@pytest.mark.parametrize(
    "cgroup, slurm, ram_bytes, source, total",
    [
        (4 * 1024**3, None, 16 * 1024**3, "the allocation", 4 * 1024**3),
        (
            None,
            {"SLURM_MEM_PER_NODE": "4096"},
            16 * 1024**3,
            "the allocation",
            4 * 1024**3,
        ),
        (16 * 1024**3, None, 16 * 1024**3, "the host's memory", 16 * 1024**3),
        (64 * 1024**3, None, 16 * 1024**3, "the host's memory", 16 * 1024**3),
        (None, None, 16 * 1024**3, "the host's memory", 16 * 1024**3),
        (None, None, None, None, None),
    ],
)
def test_memory_budget_and_source_should_name_what_the_budget_was_read_from(
    machine, cgroup, slurm, ram_bytes, source, total
):
    """Test the source named for a budget read from the machine.

    Given:
        A cgroup or SLURM allocation smaller than the host's memory, one
        equal to it or larger, none, or a host whose memory cannot be
        read, and no ``QUADRAT_MEMORY_BUDGET``.
    When:
        The source is read.
    Then:
        It should name the allocation only where it is the smaller,
        the host's memory otherwise, and nothing where there is no
        budget, beside the budget the smaller total leaves eight cores.
    """

    # Arrange
    machine(8, ram_bytes, cgroup=cgroup, slurm=slurm)

    # Act
    found, named = plan.memory_budget_and_source()

    # Assert
    assert named == source
    assert found == (None if total is None else budget(plan, total, 8))


@pytest.mark.parametrize("cgroup", [2 * 1024**3, 64 * 1024**3])
def test_memory_budget_and_source_should_answer_the_environment_in_place_of_the_allocation(
    machine, monkeypatch, cgroup
):
    """Test a budget stated in ``QUADRAT_MEMORY_BUDGET``.

    Given:
        A cgroup allocation smaller or larger than 8 GiB, and
        ``QUADRAT_MEMORY_BUDGET`` set to ``8G``.
    When:
        The budget and its source are read.
    Then:
        It should answer 8 GiB, with no headroom taken from it, from
        the variable.
    """

    # Arrange
    machine(8, 128 * 1024**3, cgroup=cgroup)
    monkeypatch.setenv(plan.MEMORY_BUDGET_ENV, "8G")

    # Act
    stated, source = plan.memory_budget_and_source()

    # Assert
    assert stated == 8 * 1024**3
    assert source == "QUADRAT_MEMORY_BUDGET"


@pytest.mark.parametrize("value", ["", "  "])
def test_memory_budget_and_source_should_read_the_machine_where_the_environment_is_empty(
    machine, monkeypatch, value
):
    """Test an empty ``QUADRAT_MEMORY_BUDGET``.

    Given:
        A 16 GiB host of 8 cores, and ``QUADRAT_MEMORY_BUDGET`` set to
        nothing or to spaces.
    When:
        The budget and its source are read.
    Then:
        It should answer what the host gives, from the host's memory,
        as though the variable were unset.
    """

    # Arrange
    machine(8, 16 * 1024**3)
    monkeypatch.setenv(plan.MEMORY_BUDGET_ENV, value)

    # Act
    found, source = plan.memory_budget_and_source()

    # Assert
    assert found == budget(plan, 16 * 1024**3, 8)
    assert source == "the host's memory"


def test_memory_budget_should_keep_room_for_a_worker_when_the_cores_outweigh_it(
    machine,
):
    """Test the budget on a machine whose cores cost more than it has.

    Given:
        An 8 GB allocation and 4096 visible cores, so the per-core term
        is two orders of magnitude larger than the headroom.
    When:
        The budget is computed.
    Then:
        It should still be large enough to hold one worker's fixed
        cost, rather than collapsing to the floor.

    The subtraction was unguarded, and the floor turned every such
    machine into a one-byte budget -- which reads as a real bound
    rather than as "unknowable", so nothing fit at any batch count. A
    budget half the headroom is an over-reservation; a budget of one
    byte is a wrong answer.
    """

    # Arrange
    machine(4096, 8 * 1024**3)

    # Act
    allowance = budget(plan, 8 * 1024**3, 4096)

    # Assert
    assert allowance > plan.PEAK_BYTES_PER_WORKER


@settings(max_examples=50, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    figure=st.integers(1, 10**6),
    unit=st.sampled_from(["", "k", "K", "m", "M", "g", "G", "t", "T"]),
    padding=st.sampled_from(["", " ", "\t"]),
)
def test_memory_budget_should_read_the_environment_in_bytes_or_any_unit(
    machine, monkeypatch, figure, unit, padding
):
    """Test the spellings ``QUADRAT_MEMORY_BUDGET`` takes.

    Given:
        Any whole figure up to a million, with no suffix or any of
        ``K``, ``M``, ``G`` and ``T`` in either case, padded or not.
    When:
        It is set as ``QUADRAT_MEMORY_BUDGET`` and the budget is read.
    Then:
        It should answer the figure in bytes, times 1,024 per step of
        the suffix.
    """

    # Arrange
    machine(8, 16 * 1024**3)
    monkeypatch.setenv(plan.MEMORY_BUDGET_ENV, padding + str(figure) + unit + padding)
    steps = " KMGT".index(unit.upper()) if unit else 0

    # Act
    stated = plan.memory_budget()

    # Assert
    assert stated == figure * 1024**steps


@pytest.mark.parametrize(
    "value",
    [
        "abc",
        "0",
        "0G",
        "-5",
        "+5",
        "1.5G",
        "8X",
        "G",
        "8 G",
        "1 024",
        "\u00b2G",
        "\u0663G",
    ],
)
def test_memory_budget_should_raise_value_error_for_an_environment_it_cannot_read(
    machine, monkeypatch, value
):
    """Test a ``QUADRAT_MEMORY_BUDGET`` that states no positive whole figure.

    Given:
        ``QUADRAT_MEMORY_BUDGET`` set to text, zero, a signed or
        fractional figure, an unknown suffix, a suffix alone, space
        inside the figure, or digits outside ASCII.
    When:
        The budget is read.
    Then:
        It should raise `ValueError` naming the variable, rather than
        fall back to the machine.
    """

    # Arrange
    machine(8, 16 * 1024**3)
    monkeypatch.setenv(plan.MEMORY_BUDGET_ENV, value)

    # Act & assert
    with pytest.raises(ValueError, match="QUADRAT_MEMORY_BUDGET"):
        plan.memory_budget()


def test_plan_pileup_should_solve_against_the_budget_the_environment_states(
    machine, monkeypatch
):
    """Test the plan when ``QUADRAT_MEMORY_BUDGET`` states the budget.

    Given:
        A 64 GiB host of 8 cores, and ``QUADRAT_MEMORY_BUDGET`` set to
        6 GiB.
    When:
        Four pileups of 4 GiB each are planned with no budget passed.
    Then:
        It should answer the plan for a budget of 6 GiB passed outright.
    """

    # Arrange
    machine(8, 64 * 1024**3)
    monkeypatch.setenv(plan.MEMORY_BUDGET_ENV, "6G")

    # Act
    planned = plan.plan_pileup(4, 4 * 1024**3)

    # Assert
    assert planned == plan.plan_pileup(4, 4 * 1024**3, budget=6 * 1024**3)


def test_plan_pileup_should_raise_value_error_for_a_budget_environment_it_cannot_read(
    machine, monkeypatch
):
    """Test the plan when ``QUADRAT_MEMORY_BUDGET`` states no figure.

    Given:
        ``QUADRAT_MEMORY_BUDGET`` set to ``8GB``.
    When:
        Four pileups are planned with no budget passed.
    Then:
        It should raise `ValueError` naming the variable.
    """

    # Arrange
    machine(8, 64 * 1024**3)
    monkeypatch.setenv(plan.MEMORY_BUDGET_ENV, "8GB")

    # Act & assert
    with pytest.raises(ValueError, match="QUADRAT_MEMORY_BUDGET"):
        plan.plan_pileup(4)


def test_plan_pileup_should_split_the_genome_when_a_memory_cap_meets_many_cores(
    machine,
):
    """Test the plan inside a memory-capped container on a large host.

    Given:
        An 8 GB cgroup allocation on a 64-core host with no cpuset, and
        a single 3.9 GB alignment.
    When:
        One pileup is planned.
    Then:
        It should answer more than one contig batch, because one batch
        projects about 7.9 GB against the 8 GB the container has.

    The two axes are read from different sources -- affinity sees the
    whole host while the allocation is capped -- so this regime is
    reachable with ample real memory. It is also the regime the
    module's own asymmetry is inverted in: the planner used to answer
    the batch count with the *highest* peak here.
    """

    # Arrange
    machine(cores=64, ram_bytes=256 * 1024**3, cgroup=8 * 1024**3)

    # Act
    plan_for_one = plan.plan_pileup(1, 3_900_000_000)

    # Assert
    assert plan_for_one.workers == 1
    assert plan_for_one.contig_groups > 1
    assert plan_for_one.workers * plan.projected_peak(
        3_900_000_000, plan_for_one.contig_groups
    ) <= budget(plan, 8 * 1024**3, 64)


def test_plan_pileup_should_keep_one_batch_when_splitting_buys_a_marginal_gain(machine):
    """Test the gain gate on spending a batch.

    Given:
        An input small enough that the fixed per-worker cost dominates.
    When:
        The batch count is planned.
    Then:
        It should stay at one, because splitting would buy a few percent
        of concurrency for a quarter more wall clock.

    The part of the peak the batches divide can always be driven to
    nearly nothing, so without this the planner takes every batch it is
    allowed on inputs where none of them help.
    """

    # Arrange
    machine(64, 64 * 1024**3)
    size = 256 * 1024**2
    free = budget(plan, 64 * 1024**3, 64)

    # Act
    workers, groups = plan.plan_pileup(32, size)

    # Assert
    assert groups == 1

    # Not because splitting was unavailable -- it would have admitted
    # more workers, just not enough more to be worth the wall clock.
    more = 0
    for count in range(2, plan.MAX_CONTIG_GROUPS + 1):
        fits = free // plan.projected_peak(size, count)
        more = max(more, min(32, fits))
    assert workers < more < workers * plan.CONTIG_GROUP_GAIN


def test_plan_pileup_should_spend_batches_when_they_buy_the_required_gain(machine):
    """Test that a real gain is taken.

    Given:
        A 4 GB input, where one batch admits far fewer workers than
        several.
    When:
        The fan-out is planned.
    Then:
        It should split the genome and admit at least the gain multiple
        of what one batch would have allowed.
    """

    # Arrange
    machine(64, 64 * 1024**3)
    size = 4 * 1024**3

    # Act
    big, big_groups = plan.plan_pileup(32, size)

    # Assert
    whole = budget(plan, 64 * 1024**3, 64) // plan.projected_peak(size, 1)
    assert big_groups > 1
    assert big >= whole * plan.CONTIG_GROUP_GAIN


def test_plan_pileup_should_split_a_large_job_however_large_the_machine_is(machine):
    """Test that the scan cap binds independently of free memory.

    Given:
        One 21.2 GB input on a 256-core, 1007 GB machine with memory to
        spare.
    When:
        The fan-out is planned.
    Then:
        It should split the genome anyway, the bound that matters being
        how much one query scans rather than how much memory is free.

    Solving from headroom alone answers one batch here, which is how a
    21.2 GB alignment came to be read as a single aggregate over
    291,063,148 records.
    """

    # Arrange
    # js031, where the overflow was found: 256 cores and 1007 GB, which
    # is enough memory that the planner never had to split anything.
    machine(256, 1007 * 1024**3)

    # Act & assert
    assert plan.plan_pileup(1, int(21.2 * 1024**3)) == (1, 3)

    # And not otherwise: batches cost 25% of the pileup wall clock at
    # the sizes the ladder measured, so the cap must stay clear of them.
    assert plan.plan_pileup(1, 2 * 1024**3)[1] == 1


def test_plan_pileup_should_spend_batches_until_one_worker_fits_the_budget(machine):
    """Test the memory half of the batch solve, for a single job.

    Given:
        One pileup on a 32-core, 16 GB machine whose peak at the scan
        floor exceeds the budget.
    When:
        The fan-out is planned.
    Then:
        It should spend batches past the floor until the projected peak
        fits.

    The scan cap and the memory budget are separate bounds and either
    can be the one that asks for more batches. This is the memory half,
    which a single job could not reach while the worker count was
    clamped to one inside the search: "one worker fits" and "not even
    one fits" scored the same, the first candidate took the answer, and
    the batch count stayed at the scan floor however far over budget it
    projected. Measured at 1.18x here and 2.83x on the smaller machine
    below.
    """

    # Arrange
    machine(32, 16 * 1024**3)
    size = 4 * 1024**3
    free = budget(plan, 16 * 1024**3, 32)
    floor = plan.group_floor(size)
    assert plan.projected_peak(size, floor) > free

    # Act
    workers, groups = plan.plan_pileup(1, size)

    # Assert
    assert groups > floor
    assert workers * plan.projected_peak(size, groups) <= free


def test_memory_floor_should_report_the_count_and_whether_it_fits(machine):
    """Test both elements of what the batch-count solver answers.

    Given:
        An 8-core, 64 GB machine and a 4 GB job at two workers.
    When:
        The batch count is solved.
    Then:
        It should answer a count readable by name, and report that the
        count fits.
    """

    # Arrange
    machine(8, 64 * 1024**3)

    # Act
    floor = plan.memory_floor(4 * 1024**3, 2)

    # Assert
    assert floor.fits
    assert floor.groups == min(
        groups
        for groups in range(1, plan.MAX_CONTIG_GROUPS + 1)
        if 2 * plan.projected_peak(4 * 1024**3, groups) <= budget(plan, 64 * 1024**3, 8)
    )


def test_memory_floor_should_report_no_fit_when_no_count_in_range_works(machine):
    """Test the answer that is the best available failure.

    Given:
        An 8-core, 8 GB machine and a 32 GB job that fits at no batch
        count.
    When:
        The batch count is solved.
    Then:
        It should answer the largest count and report that it does not
        fit.

    The count alone cannot say which of the two it is --
    ``MAX_CONTIG_GROUPS`` is both the count a concurrency genuinely
    needs and the count returned when nothing works -- and a caller
    that warns on the second has to be able to tell them apart.
    """

    # Arrange
    machine(8, 8 * 1024**3)

    # Act
    floor = plan.memory_floor(32 * 1024**3, 1)

    # Assert
    assert floor == (plan.MAX_CONTIG_GROUPS, False)


def test_memory_floor_should_report_a_fit_when_the_budget_is_unknowable(machine):
    """Test the answer when there is nothing to solve against.

    Given:
        A machine whose physical memory cannot be read.
    When:
        The batch count is solved.
    Then:
        It should answer the scan floor and report a fit, because an
        unknown bound is not a bound that was exceeded.
    """

    # Arrange
    machine(8, None)

    # Act
    floor = plan.memory_floor(32 * 1024**3, 1)

    # Assert
    assert floor == (plan.group_floor(32 * 1024**3), True)


def test_memory_floor_should_solve_against_a_budget_it_is_handed(machine, mocker):
    """Test that a passed budget replaces reading the machine.

    Given:
        A budget passed by the caller, and a machine read that raises
        if it is attempted.
    When:
        The batch count is solved.
    Then:
        It should answer from the passed budget.

    A fan-out solves for every job in a set, and the budget comes from
    two cgroup files, the SLURM environment, ``sysconf`` and the
    affinity mask -- none of which can change during the loop, and all
    of which were re-read per job. The budget is also mutable OS state,
    so two reads inside one plan are not guaranteed to agree.
    """

    # Arrange
    machine(8, 64 * 1024**3)
    mocker.patch.object(
        plan, "memory_budget", side_effect=AssertionError("budget re-read")
    )

    # Act
    floor = plan.memory_floor(4 * 1024**3, 2, budget=budget(plan, 64 * 1024**3, 8))

    # Assert
    assert floor == plan.MemoryFloor(1, True)


@pytest.mark.parametrize(
    "input_bytes, workers",
    [(1 * 1024**3, 4), (3 * 1024**3, 6), (6 * 1024**3, 2), (None, 3)],
)
def test_memory_floor_should_solve_a_record_weight_of_two_as_twice_the_bytes(
    machine, input_bytes, workers
):
    """Test that the memory solver sees the record weight, not only the scan cap.

    Given:
        Inputs at several sizes, and unsized, each at a concurrency the
        budget can afford only some batch counts of.
    When:
        The batch count is solved at a record weight of two, and for twice
        the bytes at one.
    Then:
        The two answers should be the same, so a job of weight two is split
        for memory as a job of twice its bytes would be; an unsized job
        is the same either way.
    """

    # Arrange
    machine(16, 64 * 1024**3)
    held = budget(plan, 64 * 1024**3, 16)
    doubled = None if input_bytes is None else 2 * input_bytes

    # Act
    doubled_weight = plan.memory_floor(input_bytes, workers, held, record_weight=2)
    doubled_bytes = plan.memory_floor(doubled, workers, held)

    # Assert
    assert doubled_weight == doubled_bytes


def test_memory_floor_should_project_a_fractional_record_weight_as_given_when_memory_binds(
    machine,
):
    """Test that the memory solver multiplies the peak by a fractional weight unrounded.

    Given:
        A 3 GiB input on a 16-core, 64 GiB machine at thirteen workers,
        where memory binds and the scan cap does not: thirteen jobs of
        4.5 GiB fit the budget in four batches and of 6 GiB in six,
        and either fits the cap in one.
    When:
        The batch count is solved at a record weight of ``1.5``, and
        for one and a half times the bytes at one.
    Then:
        Both should answer four batches that fit: the weight multiplies
        the projected peak as given, where rounded up to two it would
        ask for six.
    """

    # Arrange
    machine(16, 64 * 1024**3)
    held = budget(plan, 64 * 1024**3, 16)
    size = 3 * 1024**3

    # Act
    fractional = plan.memory_floor(size, 13, held, record_weight=1.5)
    multiplied = plan.memory_floor(size * 3 // 2, 13, held)

    # Assert
    assert fractional == multiplied == plan.MemoryFloor(4, True)


@settings(max_examples=50)
@given(size=input_bytes, workers=st.integers(1, 64), share=shares)
def test_memory_floor_should_solve_a_record_weight_of_two_as_twice_the_bytes_for_any_job(
    size, workers, share
):
    """Test the record-weight equivalence over sizes, concurrencies and budgets.

    Given:
        Any input size, worker count and budget.
    When:
        The batch count is solved at a record weight of two, and for twice
        the bytes at one.
    Then:
        The two answers should be the same, whether or not either fits.
    """

    # Arrange
    held = workers * share

    # Act
    doubled_weight = plan.memory_floor(size, workers, held, record_weight=2)
    doubled_bytes = plan.memory_floor(2 * size, workers, held)

    # Assert
    assert doubled_weight == doubled_bytes


@settings(max_examples=50, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(size=input_bytes, jobs=st.integers(1, 64), share=shares)
def test_plan_pileup_should_solve_a_record_weight_of_two_as_twice_the_bytes_for_any_job(
    machine, size, jobs, share
):
    """Test the record-weight equivalence in the fan-out solver.

    Given:
        A 16-core machine, and any job count, input size and budget.
    When:
        The fan-out is planned at a record weight of two, and for twice
        the bytes at one.
    Then:
        The two plans should be the same.
    """

    # Arrange
    machine(16, 64 * 1024**3)
    held = min(jobs, 16) * share

    # Act
    doubled_weight = plan.plan_pileup(jobs, size, held, record_weight=2)
    doubled_bytes = plan.plan_pileup(jobs, 2 * size, held)

    # Assert
    assert doubled_weight == doubled_bytes


def test_plan_pileup_should_solve_against_a_budget_it_is_handed(machine, mocker):
    """Test that a passed budget replaces reading the machine here too.

    Given:
        A budget passed by the caller, and a machine read that raises
        if it is attempted.
    When:
        The fan-out is planned.
    Then:
        It should answer from the passed budget.

    The counterpart of the `memory_floor` test above, and the residual
    the per-job fix did not name: `pileup_many` reads the budget once
    and said so, then called this function, which read it again -- so
    the auto-planned path paid two full reads per fan-out and solved
    the worker count against one figure while checking every per-job
    floor against the other.
    """

    # Arrange
    machine(8, 64 * 1024**3)
    free = budget(plan, 64 * 1024**3, 8)
    expected = plan.plan_pileup(4, 4 * 1024**3)
    mocker.patch.object(
        plan, "memory_budget", side_effect=AssertionError("budget re-read")
    )

    # Act
    answer = plan.plan_pileup(4, 4 * 1024**3, budget=free)

    # Assert
    assert answer == expected


def test_plan_pileup_should_take_the_lowest_peak_when_no_batch_count_fits(machine):
    """Test which arrangement is handed back when none of them fits.

    Given:
        One 32 GB job on an 8-core, 8 GB machine that fits at no batch
        count.
    When:
        The fan-out is planned.
    Then:
        It should answer the largest batch count and one worker, which
        is the lowest peak available rather than the highest.

    Over budget at every count, how far over is the only thing left to
    choose, and the module's asymmetry decides it: too low a projection
    ends a run while too high costs wall clock. The scan floor was the
    answer here -- 14.00 GB against 8.00 GB at eight batches -- which
    inverted that asymmetry at exactly the allocations where memory is
    scarcest. It is also what `memory_floor` already answered in this
    situation, so the two solvers disagreed.
    """

    # Arrange
    machine(8, 8 * 1024**3)
    size = 32 * 1024**3
    free = budget(plan, 8 * 1024**3, 8)
    assert all(
        plan.projected_peak(size, groups) > free
        for groups in range(1, plan.MAX_CONTIG_GROUPS + 1)
    )

    # Act
    planned = plan.plan_pileup(1, size)

    # Assert
    assert planned == (1, plan.MAX_CONTIG_GROUPS)
    assert plan.projected_peak(size, planned.contig_groups) == min(
        plan.projected_peak(size, groups)
        for groups in range(plan.group_floor(size), plan.MAX_CONTIG_GROUPS + 1)
    )


def test_plan_pileup_should_plan_against_the_headroom_fraction_of_memory(machine):
    """Test that the headroom is held back rather than planned against.

    Given:
        A 64-core, 64 GB machine and an input whose peak the memory
        bound is what limits.
    When:
        The fan-out is planned.
    Then:
        It should keep the workers' projected total inside the headroom
        fraction of memory, leaving the rest unplanned.

    `plan.MEMORY_HEADROOM` is otherwise referenced by no test: the one
    assertion that could have caught it compares two budgets to each
    other, and the headroom cancels. Nothing would have failed if it
    became 1.0 and the planner started handing out the whole machine.
    """

    # Arrange
    total = 64 * 1024**3
    machine(64, total)
    size = 4 * 1024**3

    # Act
    workers, groups = plan.plan_pileup(32, size)

    # Assert
    assert workers * plan.projected_peak(size, groups) <= total * plan.MEMORY_HEADROOM
    assert plan.MEMORY_HEADROOM < 1


def test_plan_pileup_should_guess_four_workers_when_the_memory_total_is_unknowable(
    machine,
):
    """Test the fan-out where the machine's memory cannot be read.

    Given:
        A machine whose memory total cannot be read, and a hundred jobs.
    When:
        The fan-out is planned.
    Then:
        It should guess four workers and keep the scan floor, four being
        what this has always guessed and the floor being the one thing
        still knowable without a memory figure.

    The only statement in the module that the rest of the suite never
    executes.
    """

    # Arrange
    machine(64, None)
    size = 32 * 1024**3

    # Act & assert
    assert plan.plan_pileup(100, size) == (4, plan.group_floor(size))
    assert plan.plan_pileup(2) == (2, 1)


def test_plan_pileup_should_cap_the_guess_at_the_job_count_when_memory_is_unknowable(
    machine,
):
    """Test that the guess respects the job count.

    Given:
        The same unreadable machine and three jobs.
    When:
        The fan-out is planned.
    Then:
        It should cap the guess at the job count rather than ask for
        four workers to run three jobs.
    """

    # Arrange
    machine(64, None)

    # Act & assert
    assert plan.plan_pileup(3, 32 * 1024**3)[0] == 3


def test_plan_pileup_should_read_the_cgroup_limit_rather_than_the_host_total(machine):
    """Test the plan on a host whose memory the process may not all have.

    Given:
        A 256 GB host and a cgroup v2 limit of 16 GB.
    When:
        A fan-out is planned.
    Then:
        It should be the plan a 16 GB host gets, not the plan the 256 GB
        host gets.
    """

    # Arrange
    machine(cores=8, ram_bytes=16 * 1024**3)
    allowance = plan.plan_pileup(64, 4 * 1024**3)
    machine(cores=8, ram_bytes=256 * 1024**3)
    host = plan.plan_pileup(64, 4 * 1024**3)
    # The two have to disagree or the assertion below holds for the
    # wrong reason.
    assert allowance != host

    # Act
    machine(cores=8, ram_bytes=256 * 1024**3, cgroup=16 * 1024**3)
    confined = plan.plan_pileup(64, 4 * 1024**3)

    # Assert
    assert confined == allowance


def test_plan_pileup_should_ignore_a_cgroup_limit_of_max(machine):
    """Test the plan under a cgroup that states no limit.

    Given:
        A 256 GB host whose cgroup v2 limit file reads ``max``.
    When:
        A fan-out is planned.
    Then:
        It should be the plan the host's own total gives, because
        ``max`` is how v2 spells the absence of a limit.
    """

    # Arrange
    machine(cores=8, ram_bytes=256 * 1024**3)
    host = plan.plan_pileup(64, 4 * 1024**3)

    # Act
    machine(cores=8, ram_bytes=256 * 1024**3, cgroup="max")
    unlimited = plan.plan_pileup(64, 4 * 1024**3)

    # Assert
    assert unlimited == host


def test_plan_pileup_should_read_the_cgroup_v1_limit_when_there_is_no_v2_file(machine):
    """Test the plan on a host running cgroup v1.

    Given:
        A 256 GB host with no v2 limit file and a v1 limit of 16 GB.
    When:
        A fan-out is planned.
    Then:
        It should be the plan a 16 GB host gets.
    """

    # Arrange
    machine(cores=8, ram_bytes=16 * 1024**3)
    allowance = plan.plan_pileup(64, 4 * 1024**3)

    # Act
    machine(cores=8, ram_bytes=256 * 1024**3, cgroup_v1=16 * 1024**3)
    confined = plan.plan_pileup(64, 4 * 1024**3)

    # Assert
    assert confined == allowance


def test_plan_pileup_should_read_the_slurm_node_allocation(machine):
    """Test the plan under a SLURM allocation stated per node.

    Given:
        A 256 GB host and ``SLURM_MEM_PER_NODE`` of 16384, in MB as
        SLURM states it.
    When:
        A fan-out is planned.
    Then:
        It should be the plan a 16 GB host gets.
    """

    # Arrange
    machine(cores=8, ram_bytes=16 * 1024**3)
    allowance = plan.plan_pileup(64, 4 * 1024**3)

    # Act
    machine(
        cores=8,
        ram_bytes=256 * 1024**3,
        slurm={"SLURM_MEM_PER_NODE": 16 * 1024},
    )
    confined = plan.plan_pileup(64, 4 * 1024**3)

    # Assert
    assert confined == allowance


def test_plan_pileup_should_read_a_suffixed_slurm_allocation(machine):
    """Test the plan under an allocation SLURM states with a unit.

    Given:
        A 256 GB host and ``SLURM_MEM_PER_NODE`` of ``"16G"``.
    When:
        A fan-out is planned.
    Then:
        It should be the plan the same figure in bare MB gets.

    The suffix was stripped and its multiplier discarded, so ``"16G"``
    read as 16 MB -- a cluster fan-out collapsing to one worker at the
    scan floor on an allocation three orders of magnitude larger than
    the one it planned against.
    """

    # Arrange
    machine(cores=8, ram_bytes=256 * 1024**3, slurm={"SLURM_MEM_PER_NODE": 16 * 1024})
    bare = plan.plan_pileup(64, 4 * 1024**3)

    # Act
    machine(cores=8, ram_bytes=256 * 1024**3, slurm={"SLURM_MEM_PER_NODE": "16G"})
    suffixed = plan.plan_pileup(64, 4 * 1024**3)

    # Assert
    assert suffixed == bare


def test_plan_pileup_should_read_a_slurm_allocation_stated_in_kilobytes(machine):
    """Test the unit that is smaller than the one the figure is in.

    Given:
        A 256 GB host and ``SLURM_MEM_PER_NODE`` of ``"131072K"``,
        which is 128 MB.
    When:
        A fan-out of sixteen 4 GB jobs is planned.
    Then:
        It should answer one worker, because 128 MB admits none.

    ``K`` is the suffix the discarded multiplier was wrong about in the
    unsafe direction: stripping it read this allocation as 131072 MB,
    a thousandfold over-read on a cluster, where every other suffix
    under-read. It is also why the product is taken in bytes rather
    than in megabytes -- a sub-MB allocation computed in integer
    megabytes floors to zero, and the ``limit > 0`` filter then drops
    it as though nothing had been stated.
    """

    # Arrange
    machine(cores=8, ram_bytes=256 * 1024**3)
    unconfined = plan.plan_pileup(16, 4 * 1024**3)

    # Act
    machine(cores=8, ram_bytes=256 * 1024**3, slurm={"SLURM_MEM_PER_NODE": "131072K"})
    confined = plan.plan_pileup(16, 4 * 1024**3)

    # Assert
    assert unconfined.workers > 1
    assert confined.workers == 1


def test_plan_pileup_should_multiply_the_slurm_per_cpu_allocation_by_the_cores(machine):
    """Test the plan under a SLURM allocation stated per CPU.

    Given:
        A 256 GB host, eight cores, and ``SLURM_MEM_PER_CPU`` of 2048 MB.
    When:
        A fan-out is planned.
    Then:
        It should be the plan a 16 GB host gets, because the per-CPU
        figure is an allowance per core rather than in total.
    """

    # Arrange
    machine(cores=8, ram_bytes=16 * 1024**3)
    allowance = plan.plan_pileup(64, 4 * 1024**3)

    # Act
    machine(
        cores=8,
        ram_bytes=256 * 1024**3,
        slurm={"SLURM_MEM_PER_CPU": 2 * 1024},
    )
    confined = plan.plan_pileup(64, 4 * 1024**3)

    # Assert
    assert confined == allowance


def test_plan_pileup_should_hold_to_the_smallest_allowance_any_source_states(machine):
    """Test the plan when a cgroup and a SLURM variable disagree.

    Given:
        A 256 GB host under a 32 GB cgroup limit and a 16 GB SLURM
        allocation.
    When:
        A fan-out is planned.
    Then:
        It should be the plan a 16 GB host gets, because the two are
        bounds rather than opinions and the job is held to both.
    """

    # Arrange
    machine(cores=8, ram_bytes=16 * 1024**3)
    allowance = plan.plan_pileup(64, 4 * 1024**3)

    # Act
    machine(
        cores=8,
        ram_bytes=256 * 1024**3,
        cgroup=32 * 1024**3,
        slurm={"SLURM_MEM_PER_NODE": 16 * 1024},
    )
    confined = plan.plan_pileup(64, 4 * 1024**3)

    # Assert
    assert confined == allowance


def test_plan_pileup_should_name_both_halves_of_the_plan(machine):
    """Test that the plan is readable by name as well as by position.

    Given:
        A machine the planner can size a fan-out for.
    When:
        A plan is made.
    Then:
        Its two elements should be reachable as ``workers`` and
        ``contig_groups``, and it should still compare equal to the
        pair it used to be.

    The pair was read by position at three call sites and the summary
    had to spell the shape out, which is what positional indexing
    becoming a published read protocol looks like. Tuple compatibility
    is kept deliberately so the assertions written against the pair did
    not have to move.
    """

    # Arrange
    machine(8, 64 * 1024**3)

    # Act
    plan_made = plan.plan_pileup(4, 4 * 1024**3)

    # Assert
    assert plan_made.workers == plan_made[0]
    assert plan_made.contig_groups == plan_made[1]
    assert plan_made == (plan_made.workers, plan_made.contig_groups)
