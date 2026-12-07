# Video recording on macOS

The camera-flight recorder exports MP4 at a fixed playback frame rate. It can
advance simulation steps between frames or move through a paused checkpoint.
A 60 FPS file does not mean the simulation ran at 60 TPS or the GUI displayed
60 FPS. Export may take much longer than playback.

## Encoder setup

Use FFmpeg with H.264/libx264 support:

```sh
./tools/setup_macos_video.sh /absolute/path/to/ffmpeg
```

The helper verifies encoding before copying FFmpeg beside the built app. An
explicit `ALIEN_FFMPEG` executable takes priority; otherwise the app checks beside
its binary and then `PATH`. The [package](macos-package.md) bundles the encoder.

## Camera and output settings

Open **Tools > Recorder** (`Alt+V`). Add at least two waypoints, position and zoom
them, set durations, and choose smoothing. The camera pans and zooms in a 2D world.

- **Resolution:** native Retina pixels, 1920 x 1080, or 3840 x 2160. Fixed output
  renders at that resolution and preserves aspect ratio during window resizing.
- **FPS:** the exported video's playback rate.
- **Bit rate:** higher values preserve more detail at a larger file size.
  H.264 with 4:2:0 color is lossy, not an archival lossless format.
- **Time steps per second at 1x:** simulated evolution per second of video,
  multiplied by each waypoint's time-lapse setting.
- **Run simulation during flight:** enable for evolving dynamics; disable for
  a camera tour of a frozen checkpoint.

The encoder keeps at most four pending RGB frames. Physics and rendering use
additional memory. A headless run does not retroactively contain video: rendering
its final snapshot produces a new final-state tour, not the original trajectory.
Keep periodic checkpoints if intermediate worlds are needed.

## Rendering modes and limits

`./tools/test_macos.sh --quality-gui` selects stable-driver compute lighting for
tissue, fluids, source shadows, and anti-aliasing. Enable the simulation's
**Hardware ray tracing** setting; it retains the upstream name even for compute
traversal. If requested lighting cannot be rendered, recording stops instead of
silently exporting the raster fallback.

The [native ray-query mode](macos-native-ray-tracing.md) is a separate opt-in
experiment with a known GUI driver-stall failure. Matched still comparisons cover
selected scenes/views; universal image or motion equivalence is not certified.

Both launchers use the process [memory guard](macos-package.md#guard-and-configuration).
It cannot prevent graphics-driver hangs. Million-object offline recordings have
completed, but sustained large-world GUI recording and hour-scale recording
remain acceptance work. See [current limits](macos-migration.md#known-limitations).
