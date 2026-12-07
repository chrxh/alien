"""Exercise the production Metal CLI using native simulation files."""

import argparse
import json
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def run(*args, expected=0):
    result = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    print(result.stdout, end="")
    if (expected is None and result.returncode == 0) or (expected is not None and result.returncode != expected):
        raise AssertionError(f"Command {args[0]} returned {result.returncode}, expected {expected}")
    return result.stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cli", type=Path)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="alien-metal-cli-") as directory:
        directory = Path(directory)
        source = directory / "input.sim"
        zero = directory / "zero.sim"
        first = directory / "first.sim"
        resumed = directory / "resumed.sim"
        continuous = directory / "continuous.sim"
        run(str(args.fixture), "write", str(source))

        def simulate(input_file, output_file, steps):
            run(str(args.cli), "-i", str(input_file), "-o", str(output_file), "-t", str(steps), "--plain", "--no-count-as-active")
            run(str(args.fixture), "verify", str(input_file), str(output_file), str(steps))

        simulate(source, zero, 0)
        simulate(source, first, 12)
        simulate(first, resumed, 8)
        simulate(source, continuous, 20)
        run(str(args.fixture), "compare", str(resumed), str(continuous))

        recorded = directory / "recorded.sim"
        recording = directory / 'run "quality"'
        run(str(args.cli), "-i", str(source), "-o", str(recorded), "-t", "12", "--plain", "--no-count-as-active",
            "--record-dir", str(recording), "--stats-every", "3", "--checkpoint-every", "4", "--keep-checkpoints", "2")
        run(str(args.fixture), "verify", str(source), str(recorded), "12")
        run(str(args.fixture), "compare", str(first), str(recorded))
        rows = [json.loads(line) for line in (recording / "statistics.jsonl").read_text().splitlines()]
        assert rows[0]["recordType"] == "start" and rows[0]["schemaVersion"] == 1
        assert rows[0]["timestepSize"] > 0
        samples = [row for row in rows if row["recordType"] == "statistics"]
        assert [row["timestep"] for row in samples] == [100, 103, 106, 109, 112]
        assert all(row["objects"]["numSolidObjects"] == 1 and row["objects"]["numCellObjects"] == 1 for row in samples)
        assert [row["lineageId"] for row in rows if row["recordType"] == "lineage"] == [7] * len(samples)
        assert [row["timestep"] for row in rows if row["recordType"] == "sampleEnd"] == [100, 103, 106, 109, 112]
        assert rows[-1]["recordType"] == "end" and rows[-1]["timestep"] == 112
        checkpoints = sorted((recording / "checkpoints").glob("*.sim"))
        assert len(checkpoints) == 2
        for checkpoint, steps in zip(checkpoints, (8, 12)):
            run(str(args.fixture), "verify", str(source), str(checkpoint), str(steps))
        simulate(checkpoints[0], directory / "checkpoint-resumed.sim", 4)
        run(str(args.fixture), "compare", str(recorded), str(directory / "checkpoint-resumed.sim"))
        assert not list(recording.rglob("*.pending"))
        analyzer = Path(__file__).with_name("summarize_recording.py")
        summary = json.loads(run(sys.executable, str(analyzer), str(recording / "statistics.jsonl"), "--csv", str(directory / "samples.csv")))
        assert summary["samples"] == 5 and summary["simulationEnded"] and not summary["incompleteTail"]
        assert summary["first"]["numObjects"] == 4 and summary["last"]["numCreatures"] == 1
        with (directory / "samples.csv").open() as sampleFile:
            assert [int(row["timestep"]) for row in csv.DictReader(sampleFile)] == [100, 103, 106, 109, 112]
        partial = directory / "partial.jsonl"
        partial.write_text("\n".join(json.dumps(row) for row in rows[:6]) + '\n{"recordType":"lineage"')
        interrupted = json.loads(run(sys.executable, str(analyzer), str(partial)))
        assert interrupted["samples"] == 1 and interrupted["incompleteTail"] and not interrupted["simulationEnded"]
        originalStatistics = (recording / "statistics.jsonl").read_bytes()
        run(str(args.cli), "-i", str(source), "-o", str(recorded), "-t", "1", "--plain", "--no-count-as-active",
            "--record-dir", str(recording), expected=None)
        assert (recording / "statistics.jsonl").read_bytes() == originalStatistics

        zeroRecording = directory / "zero-recording"
        run(str(args.cli), "-i", str(source), "-o", str(directory / "recorded-zero.sim"), "-t", "0", "--plain", "--no-count-as-active",
            "--record-dir", str(zeroRecording), "--checkpoint-every", "4")
        zeroRows = [json.loads(line) for line in (zeroRecording / "statistics.jsonl").read_text().splitlines()]
        assert [row["recordType"] for row in zeroRows] == ["start", "statistics", "lineage", "sampleEnd", "end"]
        assert not list((zeroRecording / "checkpoints").iterdir())

        timed = directory / "timed"
        run(str(args.cli), "-i", str(source), "-o", str(directory / "timed.sim"), "--duration-seconds", "1", "--plain",
            "--no-count-as-active", "--record-dir", str(timed), "--stats-every", "10")
        timedRows = [json.loads(line) for line in (timed / "statistics.jsonl").read_text().splitlines()]
        assert timedRows[-1]["recordType"] == "end" and timedRows[-1]["elapsedMs"] >= 1000
        assert timedRows[-1]["timestep"] > 100

        overlap = directory / "overlap"
        run(str(args.cli), "-i", str(source), "-o", str(overlap / "statistics.jsonl"), "-t", "1", "--plain",
            "--no-count-as-active", "--record-dir", str(overlap), expected=1)
        assert not overlap.exists()
        caseProbe = directory / "case-probe"
        caseProbe.write_text("probe")
        if (directory / "CASE-PROBE").exists():
            for name, target in (("case-overlap", "STATISTICS.JSONL"), ("case-checkpoints", "CHECKPOINTS/final.sim")):
                caseRecording = directory / name
                run(str(args.cli), "-i", str(source), "-o", str(caseRecording / target), "-t", "0", "--plain",
                    "--no-count-as-active", "--record-dir", str(caseRecording), expected=1)
                assert not (caseRecording / "statistics.jsonl").read_bytes()
        aliasRecording = directory / "alias-recording"
        aliasOutput = directory / "alias-output.sim"
        aliasOutput.symlink_to(aliasRecording / "statistics.jsonl")
        run(str(args.cli), "-i", str(source), "-o", str(aliasOutput), "-t", "0", "--plain", "--no-count-as-active",
            "--record-dir", str(aliasRecording), expected=1)
        aliasStatistics = aliasRecording / "statistics.jsonl"
        assert not aliasStatistics.exists() or not aliasStatistics.read_bytes()
        for option in ("--stats-every", "--checkpoint-every", "--keep-checkpoints", "--duration-seconds"):
            run(str(args.cli), "-i", str(source), "-o", str(directory / "invalid-option.sim"), "-t", "1", "--plain",
                "--no-count-as-active", "--record-dir", str(directory / "invalid-option"), option, "0", expected=None)
        overflow = run(str(args.cli), "-i", str(source), "-o", str(directory / "overflow.sim"), "-t", str(2**64 - 1),
                       "--plain", "--no-count-as-active", "--record-dir", str(directory / "overflow"), expected=1)
        assert "overflow" in overflow.lower()

        failureDirectory = directory / "checkpoint-failure"
        process = subprocess.Popen([str(args.cli), "-i", str(source), "-o", str(directory / "failed-final.sim"), "-t", "400",
                                    "--plain", "--no-count-as-active", "--record-dir", str(failureDirectory), "--stats-every", "1",
                                    "--checkpoint-every", "100", "--keep-checkpoints", "1"],
                                   text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            firstCheckpoint = failureDirectory / "checkpoints/checkpoint_1_t200.sim"
            deadline = time.monotonic() + 30
            while not firstCheckpoint.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.002)
            assert firstCheckpoint.exists(), "The first checkpoint did not complete"
            (failureDirectory / "checkpoints/checkpoint_2_t300.sim.pending").mkdir()
            output, _ = process.communicate(timeout=30)
            print(output, end="")
            assert process.returncode == 1 and "periodic checkpoint" in output
            run(str(args.fixture), "verify", str(source), str(firstCheckpoint), "100")
            assert not (directory / "failed-final.sim").exists()
            assert not list(failureDirectory.rglob("*.pending"))
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)
        output = run(str(args.cli), "-i", str(directory / "missing.sim"), "-o", str(directory / "invalid.sim"),
                     "-t", "1", "--plain", "--no-count-as-active", expected=1)
        if "Could not read" not in output and "Could not load" not in output:
            raise AssertionError("Missing input did not produce a clear loading error")
        debug = run(str(args.cli), "-i", str(source), "-o", str(directory / "debug.sim"), "-t", "1",
                    "--debug", "--plain", "--no-count-as-active", expected=1)
        if "does not yet implement GPU debug profiling" not in debug:
            raise AssertionError("Unsupported profiling was not rejected explicitly")
    print("Metal CLI load, step, streaming, checkpoint retention, resume, duration, and error checks passed")


if __name__ == "__main__":
    main()
