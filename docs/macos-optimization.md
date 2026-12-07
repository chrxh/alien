# macOS memory and rendering design

The Metal backend retains the existing simulation operators and rendering
shaders. Memory reductions must preserve object identity, topology, random
streams, payloads, and snapshot lifetime.

## Shared storage

Physics uses Metal shared buffers on Apple integrated GPUs. Neural, sensor,
attacker, muscle, and injector payloads use participant-sized storage with
recycled slots. Sequential emission producers share scratch. Genome growth
reuses bounded headroom and replaces planes sequentially instead of duplicating
all planes together. Dense proposal arrays and persistent ID/genome metadata
still scale with world size.

## Readback and selection

GPU counts, energy reductions, and compact live fields supply routine statistics
and selection. The CPU completes lineage metadata. Inspection and selected-data
export reconstruct requested subsets; explicit full-description and large-region
queries can still materialize substantial CPU data. Running worlds release their
full CPU object cache.

## Geometry

The extractor borrows the strided Metal connection table under the simulation
lock and copies a compact solid-traversal cache when smoothing needs it. Other
backends keep an indexed fallback. Borrowed source storage does not escape into
render snapshots.

Visible fields feed vertices directly. Scratch follows eligible solid objects.
Geometry arrays shed significant unused capacity only after a retention window;
retained snapshots remain immutable. Frequently returning wide views preserve
capacity to avoid allocation churn.

Eligible Apple GPUs import retained, page-aligned geometry snapshots into
MoltenVK. Other transfers use mapped or staging buffers. Outstanding command
buffers retain their owners until completion. Background geometry requests are
bounded; replacing a destination cannot invalidate an in-flight snapshot.

Live presentation requests short fence/acquisition timeouts and defers a busy
frame before overwriting its resources. Captures survive deferred frames.
Capture readbacks, device-idle waits, and presentation can still block inside the
driver. Event-loop cadence must not be reported as presented FPS when frames defer.

## Persistence and history

Creation/paste, cell inspection, and genome injection upload changed payloads.
Movement, topology edits, and particle inspection use compact live storage.
Saving streams object batches; restore validates disk-backed content and builds
one GPU world with rollback support. Undo and flashback store compressed states
on disk with size/count bounds. Large edits and buffer growth still need headroom.

## Recording and analysis

The video encoder queues at most four frames. Mac FFmpeg conversion uses one
thread and encoding uses two. Export backpressure bounds queued images; physics,
rendering, and scene storage remain additional costs. See [recording](macos-video.md).

Statistics stream per lineage, and checkpoints are written one at a time with
bounded retention. See [headless runs](macos-long-runs.md). A standalone offscreen
renderer must also retire completed frame resources; the regular GUI supplies
that lifecycle through its frame renderer.

## Resource guard

The packaged launcher monitors its own process group. It stops at elevated
system memory pressure, more than 256 MiB added swap, or a 16 GiB combined
footprint. Warning pressure can stop the app below that ceiling. Forced stops
can lose unsaved work. This is a memory guard, not a GPU-hang recovery mechanism.

## Validation scope and remaining work

Targeted tests cover geometry-byte comparisons, retained-snapshot lifetime,
capacity trimming, editing, streamed saves/restores, and deferred captures.
An evolved world completed one hour of headless Metal stepping with about
2.34 million objects and a sampled 5.90 GiB peak. Offline camera exports have
also completed on million-object worlds. These are workload-specific results;
visible ray geometry is a subset of the simulated world.

Remaining work includes GPU geometry generation, GPU selection reductions,
smaller lineage/statistics scratch, broader scene comparisons, and sustained
interactive/recording validation. High-quality export FPS is a playback rate,
not evidence of live FPS or simulation TPS. Current platform limits are listed
in the [macOS guide](macos-migration.md#known-limitations).
