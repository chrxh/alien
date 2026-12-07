"""Summarize a CLI recording and optionally stream complete samples to CSV."""

import argparse
import csv
import json
from pathlib import Path


CSV_FIELDS = [
    "timestep", "elapsedMs", "realTimeMs", "simulatedTime", "numObjects", "numCellObjects", "numEnergyParticles",
    "totalInternalEnergy", "numLineages", "numCreatures", "numGenomes", "sumGenomeNodes",
    "activeLineageMutations", "activeLineageAttackedEnergy", "activeLineageMuscleActivity",
]


def rejectConstant(value):
    raise ValueError(f"Non-finite JSON value: {value}")


def summarize(path, writer=None):
    header = None
    pending = None
    first = last = None
    samples = checkpoints = 0
    peakObjects = peakCells = 0
    ended = incompleteTail = False
    latestCheckpoint = None
    if writer:
        writer.writeheader()
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            try:
                row = json.loads(line, parse_constant=rejectConstant)
            except json.JSONDecodeError as error:
                if not line.endswith("\n") and source.read(1) == "":
                    incompleteTail = True
                    break
                raise ValueError(f"Invalid JSON at line {number}") from error
            kind = row["recordType"]
            if ended:
                raise ValueError("Unexpected data after the end record")
            if kind == "start":
                if header is not None or row["schemaVersion"] != 1:
                    raise ValueError("Unsupported or repeated recording header")
                header = row
                continue
            if header is None:
                raise ValueError("Missing recording header")
            if kind == "statistics":
                if pending is not None:
                    raise ValueError("A statistics sample is missing its completion marker")
                objects = row["objects"]
                pending = {
                    "timestep": row["timestep"], "elapsedMs": row["elapsedMs"], "realTimeMs": row["realTimeMs"],
                    "simulatedTime": ((row["timestep"] - header["timestep"]) * header["timestepSize"]
                                      if header.get("timestepSize") is not None else None),
                    "numObjects": sum(objects[key] for key in ("numSolidObjects", "numFluidObjects", "numFreeCellObjects", "numCellObjects")),
                    "numCellObjects": objects["numCellObjects"], "numEnergyParticles": objects["numEnergyParticles"],
                    "totalInternalEnergy": objects["totalInternalEnergy"], "numLineages": row["lineageCount"],
                    "numCreatures": 0, "numGenomes": 0, "sumGenomeNodes": 0,
                    "activeLineageMutations": 0, "activeLineageAttackedEnergy": 0, "activeLineageMuscleActivity": 0,
                }
                seen = 0
                lastLineage = None
            elif kind == "lineage":
                if pending is None or row["timestep"] != pending["timestep"]:
                    raise ValueError("Lineage data does not belong to the pending sample")
                if lastLineage is not None and row["lineageId"] <= lastLineage:
                    raise ValueError("Lineage IDs must be unique and ordered")
                lastLineage = row["lineageId"]
                seen += 1
                for key in ("numCreatures", "numGenomes", "sumGenomeNodes"):
                    pending[key] += row[key]
                pending["activeLineageMutations"] += row["totalMutations"]
                pending["activeLineageAttackedEnergy"] += row["totalAttackedEnergy"]
                pending["activeLineageMuscleActivity"] += row["totalMuscleActivity"]
            elif kind == "sampleEnd":
                if (pending is None or row["timestep"] != pending["timestep"]
                        or seen != row["lineageCount"] or seen != pending["numLineages"]):
                    raise ValueError("Incomplete or inconsistent statistics sample")
                if last and (pending["timestep"] <= last["timestep"] or pending["elapsedMs"] < last["elapsedMs"]):
                    raise ValueError("Statistics samples must advance monotonically")
                first = pending if first is None else first
                last = pending
                samples += 1
                peakObjects = max(peakObjects, pending["numObjects"])
                peakCells = max(peakCells, pending["numCellObjects"])
                if writer:
                    writer.writerow(pending)
                pending = None
            elif kind == "checkpoint":
                checkpoints += 1
                latestCheckpoint = row["file"]
            elif kind == "end":
                if pending is not None or last is None or row["timestep"] != last["timestep"] or row["elapsedMs"] < last["elapsedMs"]:
                    raise ValueError("The end record does not match the completed statistics")
                ended = True
            else:
                raise ValueError(f"Unknown recording row type: {kind}")
    if header is None:
        raise ValueError("Missing recording header")
    return {
        "device": header["device"], "worldSize": header["worldSize"], "timestepSize": header.get("timestepSize"),
        "simulationEnded": ended, "incompleteTail": incompleteTail or pending is not None,
        "samples": samples, "checkpointWrites": checkpoints, "latestCheckpoint": latestCheckpoint,
        "peakSampledObjects": peakObjects, "peakSampledCells": peakCells,
        "first": first, "last": last,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Path to statistics.jsonl")
    parser.add_argument("--csv", type=Path, help="Create a new CSV file containing complete samples")
    args = parser.parse_args()
    try:
        if args.csv:
            with args.csv.open("x", newline="", encoding="utf-8") as output:
                result = summarize(args.recording, csv.DictWriter(output, fieldnames=CSV_FIELDS))
        else:
            result = summarize(args.recording)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
