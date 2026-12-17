"""Tests for the package surface and the distribution built from it.

The package surface is a docstring, a version and an `__all__`, so what
is worth pinning is not behaviour but the wiring
between the source tree and the artifact a user installs: the version
the build backend reads, the export list and the marker convention it
agrees with, what an import of the package costs, and what reaches a
source distribution.

The last of those spawn a subprocess or a real build, because once
pytest is running, its plugins and the suite's own modules have already
populated `sys.modules` and the question cannot be asked.

The refusals of an absent extra or of an ``oxbow`` that is not oxbow2
are asked of `quadrat._engine.import_on_first_use` itself, in process,
with the module it is given faked: it is the one seam every deferred
import goes through, and no public route reaches each refusal.
"""

import ast
import importlib.metadata
import re
import shutil
import sys
import tarfile
import types
import zipfile
from pathlib import Path

import pytest

import quadrat
from quadrat import _engine, tables
from tests import PROJECT_ROOT, builders, load_build_hook, run_child

# What the ``pileup`` extra installs, by import name, against what the
# base install carries but still declines to import at package import
# time. The package docstring states the guarantee both are checked
# against, and the split is the one `pyproject.toml` declares -- which
# `TestDistribution.test_metadata_should_declare_the_partition_it_imports_by`
# pins, so these two tuples cannot drift from it in silence.
EXTRA_MODULES = ("polars_bio", "giql")


DEFERRED_MODULES = ("polars", "pyfaidx", "figwig")


PILEUP_MODULES = EXTRA_MODULES + DEFERRED_MODULES


# A public call that reaches each deferred module's first import, for a
# child interpreter in which that module will not import. Several calls
# rather than one, because no single entry point reaches them all:
# an exclusion join needs polars-bio and giql, a sequence read is the
# one that opens a reference, and reading a bigWig that holds data is
# the one that needs figwig. ``BIGWIG`` is such a file, which the test
# writes and names in the child.
REACHES = {
    "polars": "tables.track_contigs(42)",
    "polars_bio": (
        "loci.exclusion_mask(polars.DataFrame("
        "{'chrom': ['chr1'], 'outer_start': [0], 'outer_end': [8]}), "
        "[polars.DataFrame({'chrom': ['chr1'], 'start': [2], 'end': [4]})])"
    ),
    "pyfaidx": "stores.SequenceStore('absent.fa').window('chr1', 0, 4)",
    "figwig": "sources.BigWigSource(BIGWIG).read(['chr1'], [0], [10])",
}
REACHES["giql"] = REACHES["polars_bio"]


def declared_names(node):
    """Return the names one top-level declaration binds."""

    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, ast.AnnAssign):
        targets = [node.target]
    elif isinstance(node, ast.Assign):
        targets = node.targets
    else:
        return set()

    names = set()
    for target in targets:
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            names.update(
                element.id for element in target.elts if isinstance(element, ast.Name)
            )
    return names


def marked_public(source):
    """Return the names declared under a ``# public`` marker in ``source``.

    A decorated declaration is measured from its first decorator, since
    that is where the marker has to sit to read as marking it.
    """

    lines = source.splitlines()
    names = set()
    for node in ast.parse(source).body:
        decorators = getattr(node, "decorator_list", [])
        first = min([node.lineno] + [item.lineno for item in decorators])
        if first > 1 and lines[first - 2].strip() == "# public":
            names.update(declared_names(node))
    return names


def uv_build(project, out_dir, kind):
    """Build a ``"sdist"`` or ``"wheel"`` from ``project`` and return its path.

    A failed build is reported with its stderr, which
    `subprocess.CalledProcessError` carries but does not print: without
    it a cold uv cache reads as an unexplained non-zero exit.
    """

    command = [
        "uv",
        "build",
        "--offline",
        "--" + kind,
        "--out-dir",
        str(out_dir),
        str(project),
    ]
    run_child(command, "uv build --{} failed".format(kind))

    (archive,) = Path(out_dir).glob("*.tar.gz" if kind == "sdist" else "*.whl")
    return archive


def sdist_members(project, out_dir):
    """Return the member paths of a source distribution built from ``project``.

    The archive's leading version directory is stripped, so a member
    reads as the path it occupies in the project tree.
    """

    with tarfile.open(uv_build(project, out_dir, "sdist")) as handle:
        return {name.split("/", 1)[1] for name in handle.getnames() if "/" in name}


def declared_partition():
    """Return the installed distribution's requirements as ``(extra, base)`` import names.

    A requirement marked for any extra lands in the first set and every
    other one in the second, each spelled as the module it imports as.
    """

    extra = set()
    base = set()
    for requirement in importlib.metadata.requires("quadrat"):
        name = re.split(r"[\s<>=!;\[]", requirement, maxsplit=1)[0]
        (extra if "extra ==" in requirement else base).add(name.replace("-", "_"))
    return extra, base


def wheel_metadata(project, out_dir):
    """Return the metadata of a wheel built from ``project``, as text."""

    with zipfile.ZipFile(uv_build(project, out_dir, "wheel")) as handle:
        (name,) = [
            member
            for member in handle.namelist()
            if member.endswith(".dist-info/METADATA")
        ]
        return handle.read(name).decode()


derived_version = load_build_hook("_git").version


class TestDistribution:
    """The package's public surface and its built artifacts."""

    def test___version___should_match_the_installed_distribution(self):
        """Test that the declared version is the one that ships.

        Given:
            An installed distribution of the package.
        When:
            The declared version and the distribution metadata version
            are compared.
        Then:
            It should report the same version from both, so the
            attribute reads the version the build resolved rather than
            carrying a literal that can drift from it.
        """

        # Act
        declared = quadrat.__version__
        packaged = importlib.metadata.version("quadrat")

        # Assert
        assert declared == packaged

    def test___all___should_bind_only_its_names_when_star_imported(self):
        """Test that the export list is the whole public contract.

        Given:
            The package's declared export list.
        When:
            The package is star-imported into a fresh namespace.
        Then:
            It should bind exactly the declared names, so `__all__` is
            enforced rather than documentary.
        """

        # Arrange
        namespace = {}

        # Act
        exec("from quadrat import *", namespace)

        # Assert
        bound = set(namespace) - {"__builtins__"}
        assert bound == set(quadrat.__all__)

    def test___all___should_name_every_symbol_marked_public(self):
        """Test that the marker convention and the export list agree.

        Given:
            Every module of the installed package.
        When:
            The top-level declarations carrying a ``# public`` marker
            are collected across all of them.
        Then:
            It should name exactly the package's export list, so a
            symbol marked public but never re-exported -- or
            re-exported without the marker -- fails here rather than
            drifting until someone reads both files.
        """

        # Arrange
        root = Path(quadrat.__file__).parent

        # Act
        marked = set()
        for path in sorted(root.rglob("*.py")):
            marked |= marked_public(path.read_text())

        # Assert
        assert marked == set(quadrat.__all__)

    def test___doc___should_record_the_declined_signals_and_their_seam(self):
        """Test that the package says which signals it declines, and where.

        Given:
            The package docstring.
        When:
            It is read for the declined signals.
        Then:
            It should name splice junctions, contact maps and
            methylation, and the two functions whose channel split is
            methylation's reopening condition, each of which should
            still exist under the name it is given.
        """

        # Arrange
        text = " ".join(quadrat.__doc__.split())

        # Act
        seams = re.findall(r"``quadrat\.tables\.(\w+)``", text)

        # Assert
        for declined in ("Splice junctions", "contact maps", "Methylation"):
            assert declined in text
        assert seams == ["strand_slices", "track_paths"]
        assert all(callable(getattr(tables, name)) for name in seams)

    def test_metadata_should_declare_the_partition_it_imports_by(self):
        """Test which dependencies the distribution puts behind the extra.

        Given:
            The installed distribution's declared requirements.
        When:
            They are split by whether they are marked for the ``pileup``
            extra.
        Then:
            The engine -- polars-bio and giql -- should be behind it and
            polars and pyfaidx should not, because that line is what
            decides whether a caller is told to install an extra or
            told their install is incomplete.

        Read from the metadata rather than restated here, so the tuples
        above are checked against what `pyproject.toml` declares.
        """

        # Act
        extra, base = declared_partition()

        # Assert
        assert extra == set(EXTRA_MODULES)
        assert set(DEFERRED_MODULES) <= base

    @pytest.mark.packaging
    @pytest.mark.parametrize("name", PILEUP_MODULES)
    def test_deferred_import_should_name_the_extra_only_for_an_extra_module(
        self, name, tmp_path
    ):
        """Test the remedy a deferred import reports a missing module with.

        Given:
            A fresh interpreter in which one deferred module will not
            import, and the extra the installed metadata declares.
        When:
            A public call that needs that module is made.
        Then:
            It should raise `ImportError` naming the module, and should
            name the ``pileup`` extra exactly when the metadata puts the
            module behind it -- a missing extra module is a minimal
            install the extra completes, and a missing base one is a
            broken install no extra repairs.

        The partition the package reports by and the one it declares
        are two lists, so this is what keeps the first from naming a
        module the second puts in the base install, or the reverse.
        """

        # Arrange
        for other in PILEUP_MODULES:
            if other != name and REACHES[name] == REACHES.get(other):
                pytest.importorskip(other)
        extra, _ = declared_partition()
        bigwig = builders.write_bigwig(
            tmp_path / "s.bw", {"chr1": 100}, [("chr1", 5, 1.0)]
        )
        program = (
            "import sys\n"
            "BIGWIG = {!r}\n"
            "sys.modules[{!r}] = None\n"
            "from quadrat import loci, sources, stores, tables\n"
            "polars = None if {!r} == 'polars' else __import__('polars')\n"
            "try:\n"
            "    {}\n"
            "except ImportError as error:\n"
            "    print(error)\n".format(bigwig, name, name, REACHES[name])
        )

        # Act
        result = run_child(
            [sys.executable, "-c", program], "the child interpreter failed"
        )

        # Assert
        assert result.stdout.startswith(name + " is ")
        assert ("`pileup` extra" in result.stdout) is (name in extra)

    @pytest.mark.parametrize(
        "members",
        (
            {},
            {"BamFile": print, "read": print},
            {"events": print},
            {"BamFile": print, "events": print, "rasterize": print},
        ),
        ids=("bare", "py-oxbow", "events-only", "older-oxbow2"),
    )
    def test_import_on_first_use_should_name_oxbow2_when_oxbow_is_not_oxbow2(
        self, members, monkeypatch
    ):
        """Test the refusal of an ``oxbow`` module that is py-oxbow's.

        Given:
            An ``oxbow`` module lacking some of what the reader calls of
            oxbow2's, as py-oxbow's lacks ``events`` and ``rasterize``
            and an older oxbow2 may lack ``filter`` or ``union``.
        When:
            ``oxbow`` is imported on first use.
        Then:
            It should raise `ImportError` naming oxbow2 and where it is
            built from, never handing back the module that is not it.
        """

        # Arrange
        module = types.ModuleType("oxbow")
        vars(module).update(members)
        monkeypatch.setitem(sys.modules, "oxbow", module)

        # Act
        with pytest.raises(ImportError) as raised:
            _engine.import_on_first_use("oxbow")

        # Assert
        assert "oxbow2" in str(raised.value)
        assert _engine.OXBOW2_REPOSITORY in str(raised.value)

    def test_import_on_first_use_should_name_oxbow2_when_oxbow_is_absent(
        self, monkeypatch
    ):
        """Test the refusal when no ``oxbow`` can be imported.

        Given:
            An interpreter in which ``oxbow`` will not import.
        When:
            ``oxbow`` is imported on first use.
        Then:
            It should raise `ImportError` naming oxbow2 and where it is
            built from, and not the ``pileup`` extra.
        """

        # Arrange
        monkeypatch.setitem(sys.modules, "oxbow", None)

        # Act
        with pytest.raises(ImportError) as raised:
            _engine.import_on_first_use("oxbow")

        # Assert
        assert "oxbow2" in str(raised.value)
        assert _engine.OXBOW2_REPOSITORY in str(raised.value)
        assert "`pileup` extra" not in str(raised.value)

    def test_import_on_first_use_should_not_call_oxbow2_absent_when_it_fails_to_import(
        self, monkeypatch
    ):
        """Test the refusal of an ``oxbow`` that is installed and cannot be imported.

        Given:
            An ``oxbow`` whose import fails for want of something else,
            as a broken wheel's or one missing pyarrow's would.
        When:
            ``oxbow`` is imported on first use.
        Then:
            It should raise `ImportError` naming oxbow2 and the
            failure, and not say that ``oxbow`` is not installed.
        """

        # Arrange
        class Broken:
            def find_spec(self, name, path=None, target=None):
                if name == "oxbow":
                    raise ImportError("no pyarrow", name="pyarrow")
                return None

        monkeypatch.delitem(sys.modules, "oxbow", raising=False)
        monkeypatch.setattr(sys, "meta_path", [Broken(), *sys.meta_path])

        # Act
        with pytest.raises(ImportError) as raised:
            _engine.import_on_first_use("oxbow")

        # Assert
        assert "cannot be imported (no pyarrow)" in str(raised.value)
        assert "is not installed" not in str(raised.value)

    def test_import_on_first_use_should_return_oxbow_when_it_is_oxbow2(
        self, monkeypatch
    ):
        """Test that an ``oxbow`` offering oxbow2's functions is accepted.

        Given:
            An ``oxbow`` module with every function the reader calls of
            oxbow2's.
        When:
            ``oxbow`` is imported on first use.
        Then:
            It should return that module.
        """

        # Arrange
        module = types.ModuleType("oxbow")
        for member in ("BamFile", "events", "filter", "rasterize", "union"):
            setattr(module, member, lambda *args, **kwargs: None)
        monkeypatch.setitem(sys.modules, "oxbow", module)

        # Act
        result = _engine.import_on_first_use("oxbow")

        # Assert
        assert result is module

    def test_import_on_first_use_should_not_mention_oxbow2_for_a_pileup_module(
        self, monkeypatch
    ):
        """Test that the refusal of an ordinary extra module is unchanged.

        Given:
            An interpreter in which ``giql``, a ``pileup`` extra
            module, will not import.
        When:
            ``giql`` is imported on first use.
        Then:
            It should raise `ImportError` naming ``giql`` and the
            ``pileup`` extra, and not oxbow2.
        """

        # Arrange
        monkeypatch.setitem(sys.modules, "giql", None)

        # Act
        with pytest.raises(ImportError) as raised:
            _engine.import_on_first_use("giql")

        # Assert
        assert str(raised.value).startswith("giql is ")
        assert "`pileup` extra" in str(raised.value)
        assert "oxbow2" not in str(raised.value)

    @pytest.mark.packaging
    @pytest.mark.parametrize("name", PILEUP_MODULES)
    def test_quadrat_should_import_none_of_the_pileup_engine(self, name):
        """Test what importing the package costs, one module at a time.

        Given:
            A fresh interpreter, and one module the package defers.
        When:
            The package is imported and the loaded modules inspected.
        Then:
            That module should not have been loaded, so a caller who
            already has tracks never pays for the engine that builds
            them.

        One case per module rather than one case for the set, because
        an absent module is indistinguishable from one the package
        declined to import and so has to be skipped. Checked as a set,
        a base install -- where polars and pyfaidx are installed and
        their deferral is the whole guarantee -- would skip the whole
        check on account of the two that are absent.
        """

        # Arrange
        pytest.importorskip(name)
        program = "import sys, quadrat\nprint({!r} in sys.modules)\n".format(name)

        # Act
        result = run_child(
            [sys.executable, "-c", program], "the child interpreter failed"
        )

        # Assert
        assert result.stdout.strip() == "False"

    @pytest.mark.packaging
    @pytest.mark.parametrize("module", ("quadrat", "quadrat.managed"))
    def test_quadrat_and_quadrat_managed_should_import_nothing_from_oxbow(self, module):
        """Test that importing the package or its alignment sources never reaches for oxbow.

        Given:
            A fresh interpreter whose import system records every
            module it is asked to find, whether or not oxbow is
            installed.
        When:
            The package, or ``quadrat.managed``, which holds
            ``OxbowRegions``, is imported.
        Then:
            No module named ``oxbow`` nor any submodule of it should
            have been asked for, so oxbow2 is reached only by a reader
            that is made.
        """

        # Arrange
        program = (
            "import sys\n"
            "asked = []\n"
            "class Recorder:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        asked.append(name)\n"
            "        return None\n"
            "sys.meta_path.insert(0, Recorder())\n"
            "import {}\n"
            "print(sorted(name for name in asked "
            "if name == 'oxbow' or name.startswith('oxbow.')))\n".format(module)
        )

        # Act
        result = run_child(
            [sys.executable, "-c", program], "the child interpreter failed"
        )

        # Assert
        assert result.stdout.strip() == "[]"

    @pytest.mark.packaging
    def test_quadrat_cache_should_read_tracks_with_figwig_unimportable(self, tmp_path):
        """Test that reading tables of counts never reaches for the bigWig reader.

        Given:
            A Parquet table of counts, and a fresh interpreter in which
            figwig will not import.
        When:
            The table is grouped and totalled over a window.
        Then:
            Nothing should be raised, so a build from tracks alone never
            needs figwig.
        """

        # Arrange
        pytest.importorskip("polars_bio")
        track = builders.write_flat_track(
            str(tmp_path / "s.parquet"), [("chr1", 10, 1.0)]
        )
        program = (
            "import sys\n"
            "sys.modules['figwig'] = None\n"
            "import polars\n"
            "from quadrat import cache\n"
            "windows = polars.DataFrame({{'chrom': ['chr1'], 'sig_start': [0],"
            " 'sig_end': [20]}})\n"
            "cache.group_track(windows, [{track!r}])\n"
            "from quadrat.sources import as_source\n"
            "as_source({track!r}).totals(['chr1'], [0], [20])\n"
            "print('figwig' in sys.modules and sys.modules['figwig'] is not None)\n"
        ).format(track=track)

        # Act
        result = run_child(
            [sys.executable, "-c", program], "the child interpreter failed"
        )

        # Assert
        assert result.stdout.strip() == "False"

    @pytest.mark.packaging
    @pytest.mark.parametrize("name", PILEUP_MODULES + ("torch", "tangermeme", "tqdm"))
    def test_quadrat_cache_should_import_neither_the_engine_nor_a_tensor_library(
        self, name
    ):
        """Test what importing the window cache costs, one module at a time.

        Given:
            A fresh interpreter, and one module the window cache defers:
            the engine, torch, tangermeme or tqdm.
        When:
            ``quadrat.cache`` is imported and the loaded modules
            inspected.
        Then:
            That module should not have been loaded, so importing the
            module costs nothing that running it will.

        One case per module, for the reason the package-import test
        gives: an absent module has to be skipped, and a skip should
        cost only its own case.

        tqdm is the one that bites rather than merely costs. The
        package quiets the engine's progress bars by setting
        ``TQDM_DISABLE`` before importing polars-bio, and that works
        only while nothing has imported tqdm already -- so a
        module-level torch or tangermeme import here would put the bars
        back on every grouping run.
        """

        # Arrange
        pytest.importorskip(name)
        program = "import sys, quadrat.cache\nprint({!r} in sys.modules)\n".format(name)

        # Act
        result = run_child(
            [sys.executable, "-c", program], "the child interpreter failed"
        )

        # Assert
        assert result.stdout.strip() == "False"

    @pytest.mark.packaging
    @pytest.mark.parametrize(
        "name", PILEUP_MODULES + ("torch", "tangermeme", "tqdm", "pandas")
    )
    def test_quadrat_loci_should_import_nothing_it_defers(self, name):
        """Test what importing the locus module costs, one module at a time.

        Given:
            A fresh interpreter, and one module the locus module
            defers: the engine, a frame library, torch, tangermeme or
            tqdm.
        When:
            ``quadrat.loci`` is imported and the loaded modules
            inspected.
        Then:
            That module should not have been loaded.
        """

        # Arrange
        pytest.importorskip(name)
        program = "import sys, quadrat.loci\nprint({!r} in sys.modules)\n".format(name)

        # Act
        result = run_child(
            [sys.executable, "-c", program], "the child interpreter failed"
        )

        # Assert
        assert result.stdout.strip() == "False"

    @pytest.mark.packaging
    @pytest.mark.parametrize("name", ("torch", "tangermeme", "tqdm", "pandas"))
    def test_quadrat_should_import_no_tensor_or_frame_library(self, name):
        """Test that the package's own import stays clear of the stream's.

        Given:
            A fresh interpreter, and one library the sampler, the
            dataset and the loader import or reach: torch, tangermeme,
            tqdm or pandas.
        When:
            The package is imported and the loaded modules inspected.
        Then:
            That module should not have been loaded, so the one name
            the package exports from beside the stream costs none of
            what the stream imports.
        """

        # Arrange
        pytest.importorskip(name)
        program = "import sys, quadrat\nprint({!r} in sys.modules)\n".format(name)

        # Act
        result = run_child(
            [sys.executable, "-c", program], "the child interpreter failed"
        )

        # Assert
        assert result.stdout.strip() == "False"

    @pytest.mark.packaging
    @pytest.mark.parametrize(
        "name", PILEUP_MODULES + ("torch", "tangermeme", "tqdm", "pandas", "numpy")
    )
    def test_quadrat_groups_should_import_nothing_third_party(self, name):
        """Test what importing the signal-group module costs.

        Given:
            A fresh interpreter, and one third-party module: the
            engine, a frame library, torch, tangermeme, tqdm or numpy.
        When:
            ``quadrat.groups`` is imported and the loaded modules
            inspected.
        Then:
            That module should not have been loaded, so a model that
            imports the group check alone imports no data path with it.
        """

        # Arrange
        pytest.importorskip(name)
        program = "import sys, quadrat.groups\nprint({!r} in sys.modules)\n".format(name)

        # Act
        result = run_child(
            [sys.executable, "-c", program], "the child interpreter failed"
        )

        # Assert
        assert result.stdout.strip() == "False"

    @pytest.mark.packaging
    @pytest.mark.parametrize(
        "name", PILEUP_MODULES + ("torch", "tangermeme", "tqdm", "pandas")
    )
    def test_quadrat_pileup_aggregate_should_import_nothing_it_does_not_need(self, name):
        """Test what importing the aggregate record costs.

        Given:
            A fresh interpreter, and one module the record has no use
            for: the engine, a frame library, torch, tangermeme or tqdm.
        When:
            ``quadrat.pileup.aggregate`` is imported, and a record
            constructed and pickled.
        Then:
            That module should not have been loaded, so the record is
            data a base install builds and ships to a worker.
        """

        # Arrange
        pytest.importorskip(name)
        program = (
            "import pickle, sys\n"
            "from quadrat.pileup.aggregate import Aggregate\n"
            "pickle.dumps(Aggregate(position='span', unstranded=True))\n"
            "print({!r} in sys.modules)\n".format(name)
        )

        # Act
        result = run_child(
            [sys.executable, "-c", program], "the child interpreter failed"
        )

        # Assert
        assert result.stdout.strip() == "False"

    @pytest.mark.packaging
    @pytest.mark.parametrize("module", ("sampling", "dataset", "loader"))
    def test_quadrat_sampling_dataset_and_loader_should_import_torch_and_nothing_deferred(
        self, module
    ):
        """Test what importing a module of the stream loads.

        Given:
            A fresh interpreter, and one of the sampler, dataset and
            loader modules.
        When:
            It is imported and the loaded modules inspected.
        Then:
            It should have loaded torch, which each of them subclasses
            or builds on at import, and none of the engine, polars,
            pyfaidx, tangermeme or pandas, which each reaches only when
            it reads.
        """

        # Arrange
        # tqdm is left out on purpose: torch imports it where it is
        # installed, so these modules load it without naming it.
        deferred = PILEUP_MODULES + ("tangermeme", "pandas")
        program = (
            "import sys, quadrat.{}\n"
            "print('torch' in sys.modules)\n"
            "print(sorted(set({!r}) & set(sys.modules)))\n".format(module, deferred)
        )

        # Act
        result = run_child(
            [sys.executable, "-c", program], "the child interpreter failed"
        )

        # Assert
        assert result.stdout.split("\n")[:2] == ["True", "[]"]

    @pytest.mark.packaging
    @pytest.mark.skipif(
        shutil.which("uv") is None,
        reason="uv builds the wheel under test",
    )
    def test_metadata_should_carry_the_version_the_repository_derives(self, tmp_path):
        """Test that the artifact is versioned by the tag history.

        Given:
            A wheel built from the repository, and the version the
            build hook derives from that same repository.
        When:
            The wheel's metadata version is compared with it.
        Then:
            It should be that version, so the hook the manifest names
            is the one that versioned the artifact rather than some
            default the backend fell back to.
        """

        # Act
        metadata = wheel_metadata(PROJECT_ROOT, tmp_path)

        # Assert
        expected = "Version: {}".format(derived_version(PROJECT_ROOT))
        assert expected in metadata.splitlines()

    @pytest.mark.packaging
    @pytest.mark.skipif(
        shutil.which("uv") is None,
        reason="uv builds the wheel under test",
    )
    def test_metadata_should_declare_the_license_once(self, tmp_path):
        """Test that the built metadata names the licence exactly once.

        Given:
            A wheel built from the repository.
        When:
            Its metadata is inspected.
        Then:
            It should carry a licence expression and no licence
            classifier, because PEP 639 directs tools not to combine the
            two and PyPI rejects a distribution that does.
        """

        # Act
        metadata = wheel_metadata(PROJECT_ROOT, tmp_path)

        # Assert
        assert "License-Expression: MIT" in metadata
        classifiers = [
            line
            for line in metadata.splitlines()
            if line.startswith("Classifier: License")
        ]
        assert classifiers == []

    @pytest.mark.packaging
    @pytest.mark.skipif(
        shutil.which("uv") is None,
        reason="uv builds the source distribution under test",
    )
    def test_sdist_should_carry_the_test_tree(self, tmp_path):
        """Test that the suite ships inside a source distribution.

        Given:
            A source distribution built from the repository.
        When:
            Its members are inspected.
        Then:
            It should carry the test package including conftest, so the
            suite runs from an sdist exactly as it does from the
            repository.
        """

        # Act
        members = sdist_members(PROJECT_ROOT, tmp_path)

        # Assert
        assert "tests/__init__.py" in members
        assert "tests/conftest.py" in members
        assert "tests/builders.py" in members
        assert "src/quadrat/__init__.py" in members

    @pytest.mark.packaging
    @pytest.mark.skipif(
        shutil.which("uv") is None,
        reason="uv builds the source distribution under test",
    )
    def test_sdist_should_exclude_notebook_checkpoints_at_any_depth(self, tmp_path):
        """Test that no notebook checkpoint ships, however deep it sits.

        Given:
            A staged tree holding exactly what the sdist declares it
            includes, with checkpoint directories planted one and two
            levels inside those roots. The copy carries no
            ``.gitignore``, whose own checkpoint entry would otherwise
            keep them out of the archive and leave this unable to fail.
        When:
            A source distribution is built from that tree.
        Then:
            It should ship none of them, so the exclusion rests on the
            build configuration the distribution declares rather than on
            an ignore file that is no part of it.
        """

        # Arrange
        staged = tmp_path / "project"
        staged.mkdir()
        for name in ("pyproject.toml", "README.md", "LICENSE"):
            shutil.copy(PROJECT_ROOT / name, staged / name)
        for name in ("src", "tests", "build-hooks"):
            shutil.copytree(
                PROJECT_ROOT / name,
                staged / name,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
        planted = (
            staged / "src" / ".ipynb_checkpoints",
            staged / "src" / "quadrat" / ".ipynb_checkpoints",
            staged / "tests" / "sub" / ".ipynb_checkpoints",
        )
        for directory in planted:
            directory.mkdir(parents=True)
            (directory / "notebook-checkpoint.py").write_text("x = 1\n")

        # Act
        members = sdist_members(staged, tmp_path / "dist")

        # Assert
        assert [name for name in members if ".ipynb_checkpoints" in name] == []
