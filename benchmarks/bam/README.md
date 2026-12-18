# BAM loader benchmark

quadrat's training loader (`quadrat.loader.build_training_loader`) over BAM files, measured for setup time, throughput (samples per second) and peak memory over channels (BAMs), vCPUs, assay and loader workers. A loader here is a signal source and a cache choice, named `<source>+<cache>`.

The source is how a channel is given to the loader:

- **`whole`:** a `quadrat.managed.Alignments` piled up genome-wide with DataFusion into Parquet tracks before anything is read, which the loader then reads as tracks.
- **`regions`:** the same `Alignments` with `rasterize="regions"`: nothing is piled up ahead, and each read piles its windows' regions up from the BAMs through quadrat's engine (polars-bio), with the same SQL the pileup runs.
- **`regions[oxbow]`:** the same, read through `quadrat.managed.OxbowRegions`, which reads each batch of windows through oxbow2 and its kernel instead of the engine. It needs oxbow2 (abdenlab/oxbow2), built with maturin and installed, which the image does not hold: without it, `check_parity.py` skips these loaders and a cell records itself as skipped. Quote the name in a shell, e.g., `--loaders 'regions[oxbow]+off'`.
- **`bigwig`:** the bigWigs the manifest lists for the assay, for a dataset that has them.

The cache is the loader's `cache` argument:

- **`on`:** `cache=True`. A window is read from the sources at its first read and its sites kept in a memory-mapped store on disk that every worker reads and fills; every later draw of it is served from the store. The peak windows (and the negatives, under a count band) are read before the first batch, by the outlier filter's totals, and the rest of the store fills over the first epoch.
- **`warm`:** `cache=True`, and the loader's `warm()` called before the first batch, which reads every kept window the store lacks, so sampling reads only the store.
- **`off`:** `cache=False`. Every fetch is read from the sources and nothing is kept.

Three pairings keep the names they had as alignment modes: **`pileup`** is `whole+warm`, **`dynamic_cached`** is `regions+on` and **`dynamic`** is `regions+off`.

Two reference loaders read every draw per window outside the package: `bam`, the first prototype, which reads with pysam and applies the `Aggregate` rules in Python, and `polarsbio`, which runs one GIQL range query per BAM per window through quadrat's engine. Neither drops outlier peaks. `check_parity.py --reference` holds the pileup against either.

Every pairing of a source and a cache uses the same sampler, `LocusDataset` and `RechunkedLoader`, keeps the same loci (the totals the outlier filter weighs are read from the sources before the first batch), and with one seed draws the same batches as every other pairing over the same signal, byte for byte, which the two reference loaders above need not; `check_parity.py` checks that, for every pairing of `whole`, `regions` or `regions[oxbow]` with a cache, before anything is timed.

In the `pileup` loader and the `bam` reference, DataFusion runs only in setup and sampling is single-threaded Python in each worker process, so `num_workers` is what moves samples per second. A `regions` source read through the default reader and the `polarsbio` reference run a DataFusion query, which uses several cores, for every read from the BAMs: every fetch in `dynamic`, every miss in `dynamic_cached`, and every window in `polarsbio`, in each worker. Their rates move with the vCPUs as well as the workers. A `regions[oxbow]` source runs no query; how its rate moves with the vCPUs is for its cells to say. A cell measures one of three phases:

- **Setup** (`pileup` only): seconds and peak memory from BAMs to the first batch.
- **Drain:** samples per second and peak memory over a fixed time, after a warm-up long enough for every worker to hand over its first fetch.
- **Epochs:** from nothing, the setup, one whole epoch timed (the first-epoch rate, where an `on` cache fills its store), then a fixed time more (the steady-state rate), with peak memory in each. The `modes` grids run this phase for the three named loaders on the same grid, and the `sources` grids for every pairing of `whole` or `regions` with a cache; `--loaders` names any others, e.g., `bigwig+on`.

## Datasets

A cell finds its inputs through a `dataset.json` manifest, so a real dataset replaces the synthetic one by writing another manifest:

```json
{"reference": "reference.fa", "peaks": "peaks.narrowPeak", "negatives": "negatives.bed",
 "chroms": ["chr1", "..."],
 "bams": {"dna": ["dna/s00.bam", "..."], "rna": ["rna/s00.bam", "..."]},
 "assays": {
   "five_prime": {"family": "dna", "aggregate": {"position": "five_prime", "unstranded": false}},
   "midpoint":   {"family": "dna", "aggregate": {"position": "midpoint", "max_template_length": 1000}},
   "span":       {"family": "dna", "aggregate": {"position": "span", "unstranded": true}},
   "spliced":    {"family": "rna", "aggregate": {"position": "span", "spliced": true, "unstranded": false}}},
 "in_window": 2114, "out_window": 1000, "max_jitter": 128, "batch_size": 64}
```

A manifest may also list bigWigs for the `bigwig` source, per assay, one entry per channel: `"bigwigs": {"five_prime": [["dna/s00.plus.bw", "dna/s00.minus.bw"], "..."]}`. An entry is a path, or the `[plus, minus]` pair of a stranded channel. `make_bams.py` writes none.

- Paths are relative to the manifest.
- `aggregate` holds the keyword arguments of `quadrat.pileup.Aggregate`.
- A cell with N channels reads the first N BAMs of its assay's family. A stranded assay makes two output channels per BAM.

`make_bams.py` writes the synthetic dataset: a 100 Mb reference, 20,000 peaks and 20,000 negatives, and 16 BAMs per family.

- **`dna`:** paired-end 50 bp reads of 2M fragments, enriched round the summits of half the peaks. That is about 0.02 fragments per base, close to a 50M-fragment ATAC run over a human genome.
- **`rna`:** 2M stranded single-end 75 bp reads from three-exon genes, 40% of the gene reads spliced.

Per-window costs therefore resemble a real run's. Setup costs scale with the total records, which here are about a thirtieth of a human-scale BAM's.

## Running

```sh
# from the repository root
docker build -f benchmarks/bam/Dockerfile -t quadrat-bambench .
docker volume create qbam-data && docker volume create qbam-work
docker run --rm -v $PWD/benchmarks/bam:/harness:ro -v qbam-data:/data quadrat-bambench \
  python /harness/make_bams.py /data/bam-synth --jobs 4

# every source and cache choice must draw the same batches before anything is timed
docker run --rm -v $PWD/benchmarks/bam:/harness:ro -v qbam-data:/data:ro quadrat-bambench \
  python /harness/check_parity.py --data /data/bam-synth/dataset.json --work /tmp/parity

cd benchmarks/bam
python3 run_grid.py smoke          # 2 assays x 2 channel counts x 2 vCPU counts x 2 worker counts
python3 run_grid.py full           # 4 x 5 x 4: 80 setup cells; 400 drain cells each for pileup, dynamic, bam and polarsbio; resumable
python3 run_grid.py peaks          # pileup setup against peak count, over make_loci.py's loci
python3 run_grid.py modes-smoke --memory 8g   # 2 assays, 2 BAMs, 2 vCPU, 2 workers, every mode
python3 run_grid.py modes --memory 8g         # 4 assays x 3 channel counts x 2 worker counts x 3 loaders
python3 run_grid.py sources-smoke --memory 8g # 2 assays, 2 BAMs, 2 vCPU, 2 workers, every source and cache
python3 run_grid.py sources --memory 8g       # 4 assays x 3 channel counts x 2 worker counts x 6 loaders
python3 summarize.py out/full      # summary.csv and summary.md
```

- Each cell runs alone in a container with `--cpuset-cpus 0-(v-1) --cpus v`, a memory cap with no swap (`--memory`, 32 GiB by default), and a 4 GiB `/dev/shm`.
- Drain cells run `pileup`, `dynamic` and the references; every other loader runs on the `modes` and `sources` grids alone, where an epochs cell measures a store filling.
- The cpuset is needed because quadrat sizes DataFusion and its builds to the CPUs in its affinity, which a bare `--cpus` quota leaves at the whole VM.
- Docker Desktop's VM must have at least 8 CPUs and more memory than the cap.

## Files

| File | What it does |
|---|---|
| `make_bams.py` | writes the synthetic dataset and its `dataset.json` |
| `make_loci.py` | writes the peak-count variants of the dataset's loci, for the `peaks` grid |
| `Dockerfile` | the image every cell runs in |
| `loaders.py` | the names a loader goes by, a source and a cache choice, shared by the cell and the grid |
| `bam_reader.py` | `build_loader`: quadrat's loader over the manifest's channels, as any source with any cache; `build_bam_loader` over either reference reader |
| `check_parity.py` | compares the loaders' batches over two epochs, byte for byte, and with `--reference`, the pileup against a reference reader |
| `bench_cell.py` | one cell, measured: a pileup setup, a drain, or an epochs run of any loader |
| `run_grid.py` | the grid, one container at a time, resumable |
| `summarize.py` | the CSV and the Markdown tables |
| `measure.py` | the cgroup and PSS sampler, from the limits harness |
