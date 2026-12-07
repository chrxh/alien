# Headless runs and checkpoints on macOS

The CLI runs physics on Metal and streams statistics and periodic checkpoints.
It does not record a movie. Use the [camera recorder](macos-video.md) for video.

## Run an experiment

After building the desktop/CLI configuration, use a new recording directory:

```sh
python3 tools/run_macos_guarded.py --max-memory-gib 16 \
  ./build-agent-macos/alien-cli \
  -i /absolute/path/input.sim -o /absolute/path/final.sim \
  --duration-seconds 900 \
  --record-dir /absolute/path/new-recording-directory \
  --stats-every 100 --checkpoint-every 500 --keep-checkpoints 20 \
  --plain --no-count-as-active
```

This requests 15 minutes of simulation-loop wall time. Loading and the final save
are additional. Limits are checked between GPU batches; a batch/checkpoint can
extend the duration. `-t N` also limits steps; the first reached limit wins.
Q or Ctrl+C requests a stop followed by a final save. A memory-guard stop may
prevent that save, so retain completed checkpoints.

## Options and output

- `--duration-seconds N`: loop wall-clock limit, not biological integration time.
- `--stats-every N`: statistics interval in steps relative to this run; default 100.
- `--checkpoint-every N`: periodic checkpoint interval; disabled when omitted.
- `--keep-checkpoints N`: retain 1--1000 periodic checkpoints; default 3.
- `--record-dir PATH`: new directory for `statistics.jsonl` and `checkpoints/`.

The final output can be separate or use a non-reserved filename inside the
recording directory. Collision checks include case-insensitive filenames and
symbolic-link aliases. Existing recordings are preserved; resume a checkpoint
into a new directory.

Statistics contain version/world/device metadata, sampled timesteps and counts,
energy, and per-lineage records. `sampleEnd` marks a complete sample. An `end`
record marks loop completion; the process exit status confirms the final save.
Mutation/activity aggregates describe currently active lineages.

```sh
python3 tools/summarize_recording.py \
  /absolute/path/recording/statistics.jsonl \
  --csv /absolute/path/new-summary.csv
```

The summary reader streams records and excludes an incomplete tail. It preserves
existing CSV files. Statistics/checkpoints apply synchronous backpressure instead
of accumulating worlds in memory. Checkpoints are ordinary `.sim` files,
published after a complete write; a leftover `.pending` file is not completed.

Open a checkpoint to inspect that state or record a camera tour. A few retained
checkpoints cannot reconstruct the exact continuous trajectory of a headless run.

## Resource limits

The guard stops owned processes at elevated system pressure, more than 256 MiB
added swap, or its configured footprint. It defaults `MallocLargeCache=0` for
child processes to reduce allocator retention; explicit caller settings survive.
These checks do not prevent GPU-driver hangs.

A one-hour evolved-world run near 2.34 million objects completed on the test M5
Pro. That result does not certify arbitrary worlds or long GUI/video runs. Increase
world size and duration gradually; see [current limits](macos-migration.md#known-limitations)
and [memory design](macos-optimization.md).
