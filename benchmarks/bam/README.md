# BAM loader benchmark

quadrat's training loader over BAM files and nothing else, in each of its three alignment modes (`alignment_mode` of `quadrat.loader.build_training_loader`), measured for setup time, throughput (samples per second) and peak memory over channels (BAMs), vCPUs, assay and loader workers.

- **`pileup`:** each BAM is piled up genome-wide with DataFusion into Parquet tracks before the first batch, the tracks are grouped into the sparse window cache, and sampling reads only the cache.
- **`dynamic_cached`:** nothing is piled up ahead of the draws. The first read of a window piles its region up from every BAM through quadrat's engine (polars-bio), with the same SQL the pileup runs, and keeps its sites in a store on disk that every worker reads and fills; every later draw of it is served from the store. The peak windows (and the negatives, under a count band) are read before the first batch, by the outlier filter's totals, and the rest of the store fills over the first epoch.
- **`dynamic`:** nothing is piled up ahead of the draws and nothing is written. Every fetch piles its windows' regions up from every BAM, as the cached mode's first read does.

Two reference loaders read every draw per window outside the package: `bam`, the first prototype, which reads with pysam and applies the `Aggregate` rules in Python, and `polarsbio`, which runs one GIQL range query per BAM per window through quadrat's engine. Neither drops outlier peaks. `check_parity.py --reference` holds the pileup against either.

All three modes use the same sampler, `LocusDataset` and `RechunkedLoader`, keep the same loci (the dynamic modes total the peak windows from the BAMs for the outlier filter before the first batch), and with one seed draw the same batches, byte for byte; `check_parity.py` checks that before anything is timed.

In the `pileup` mode and the `bam` reference, DataFusion runs only in setup and sampling is single-threaded Python in each worker process, so `num_workers` is what moves samples per second. The dynamic modes and the `polarsbio` reference run a DataFusion query, which uses several cores, for every read from the BAMs: every fetch in `dynamic`, every miss in `dynamic_cached`, and every window in `polarsbio`, in each worker. Their rates move with the vCPUs as well as the workers. A cell measures one of three phases:

- **Setup** (`pileup` only): seconds and peak memory from BAMs to the first batch.
- **Drain:** samples per second and peak memory over a fixed time, after a warm-up long enough for every worker to hand over its first fetch.
- **Epochs:** from nothing, the setup, one whole epoch timed (the first-epoch rate, where the cached mode fills its store), then a fixed time more (the steady-state rate), with peak memory in each. The `modes` grids run this phase for all three modes on the same grid.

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

# the three modes must draw the same batches before anything is timed
docker run --rm -v $PWD/benchmarks/bam:/harness:ro -v qbam-data:/data:ro quadrat-bambench \
  python /harness/check_parity.py --data /data/bam-synth/dataset.json --work /tmp/parity

cd benchmarks/bam
python3 run_grid.py smoke          # 2 assays x 2 channel counts x 2 vCPU counts x 2 worker counts
python3 run_grid.py full           # 4 x 5 x 4: 80 setup cells; 400 drain cells each for pileup, dynamic, bam and polarsbio; resumable
python3 run_grid.py peaks          # pileup setup against peak count, over make_loci.py's loci
python3 run_grid.py modes-smoke --memory 8g   # 2 assays, 2 BAMs, 2 vCPU, 2 workers, every mode
python3 run_grid.py modes --memory 8g         # 4 assays x 3 channel counts x 2 worker counts x 3 modes
python3 summarize.py out/full      # summary.csv and summary.md
```

- Each cell runs alone in a container with `--cpuset-cpus 0-(v-1) --cpus v`, a memory cap with no swap (`--memory`, 32 GiB by default), and a 4 GiB `/dev/shm`.
- Drain cells run `pileup`, `dynamic` and the references; `dynamic_cached` runs on the `modes` grids alone, where an epochs cell measures its store filling.
- The cpuset is needed because quadrat sizes DataFusion and its builds to the CPUs in its affinity, which a bare `--cpus` quota leaves at the whole VM.
- Docker Desktop's VM must have at least 8 CPUs and more memory than the cap.

## Files

| File | What it does |
|---|---|
| `make_bams.py` | writes the synthetic dataset and its `dataset.json` |
| `make_loci.py` | writes the peak-count variants of the dataset's loci, for the `peaks` grid |
| `Dockerfile` | the image every cell runs in |
| `bam_reader.py` | `build_loader`: quadrat's loader over the manifest's BAMs, in any of the three modes; `build_bam_loader` over either reference reader |
| `check_parity.py` | compares the three modes' batches over two epochs, byte for byte, and with `--reference`, the pileup against a reference reader |
| `bench_cell.py` | one cell, measured: a pileup setup, a drain, or an epochs run of any mode |
| `run_grid.py` | the grid, one container at a time, resumable |
| `summarize.py` | the CSV and the Markdown tables |
| `measure.py` | the cgroup and PSS sampler, from the limits harness |
