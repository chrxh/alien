# Experimental native Metal ray queries

The default Mac package uses stable MoltenVK and compute ray traversal. A pinned
experimental MoltenVK build can expose native Metal acceleration structures and
ray queries to ALIEN's existing hardware-lighting shaders. Physics stays on Metal.

This opt-in driver has caused a WindowServer watchdog timeout during a large
GUI run on the test Mac. Memory guards do not protect against this failure.
Native GUI stability is not established; this is not a production driver option.

## Setup

Python 3.12 or later and GitHub CLI access to public workflow artifacts are
required:

```sh
python3 tools/setup_macos_native_rt.py
```

The helper pins upstream MoltenVK commit
`c7496b0482c1dcf349001b335207001d647b3308` and workflow run `43993323407`.
It verifies archive and library SHA-256 digests, the driver manifest, and a
provenance manifest before staged installation. Files stay under
`build-agent-deps/moltenvk-rayquery-c7496b0/`; system drivers and vcpkg are not
replaced. Expired GitHub artifacts can prevent a fresh download.

To verify an existing installation without downloading or modifying it:

```sh
python3 tools/setup_macos_native_rt.py --verify --print-driver
```

For an explicit experimental launch:

```sh
./tools/test_macos.sh --native-rt-gui
```

The launcher verifies the pin and requires native hardware ray-query support.
Keep **Hardware ray tracing** enabled in the world parameters. To use the
stable compute-lighting route, launch a new process with
`./tools/test_macos.sh --quality-gui`.

## Implementation and validation scope

Completed compatible scenes refit acceleration structures only when primitive
counts and activity masks permit it; periodic rebuilds and command-completion
tracking preserve lifetime. The shader calculations for tissue, fluids, source
lighting, shadows, and anti-aliasing are reused.

Targeted tests compare refits with fresh builds and selected NVIDIA/Mac stills.
Successful offline exports do not establish sustained GUI stability, universal
pixel equivalence, or live 60 FPS. Capture and idle/presentation waits still
require driver-level investigation. See [known limitations](macos-migration.md#known-limitations).
