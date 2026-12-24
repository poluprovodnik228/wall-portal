#!/usr/bin/env python3
"""Summarize tracking TSV recordings; timestamps measure pipeline events, not visibility."""
import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path

TRACE_HEADER = "capture_us face_measurement_us body_measurement_us fresh_face held_face body body_measured head_valid candidate_xyz accepted_xyz jump_rejected calibrated inference_ms width height face_roi detector face_xy body_xy matrix".split()
FRAME_HEADER = "capture_us file width height exposure_ns iso focus_diopters af_state ae_mode profile crop_left crop_top crop_right crop_bottom".split()


def rows(path, header):
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames != header:
            raise ValueError(f"{path}: unexpected TSV header")
        for n, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"{path}:{n}: malformed column count")
            yield row


def truth(value):
    return value.strip().lower() == "true"


def summarize(directory, trace_name):
    frames_path, trace_path = directory / "frames.tsv", directory / trace_name
    frames = list(rows(frames_path, FRAME_HEADER))
    trace = list(rows(trace_path, TRACE_HEADER))
    frame_ts = [int(r["capture_us"]) for r in frames]
    trace_rows = len(trace)
    trace = sorted({int(r["capture_us"]): r for r in trace}.values(), key=lambda r: int(r["capture_us"]))
    ts = [int(r["capture_us"]) for r in trace]
    fresh = [truth(r["fresh_face"]) and not truth(r["held_face"]) for r in trace]
    intervals, miss_start, ever_found = [], None, False
    for t, ok in zip(ts, fresh):
        if not ok and ever_found and miss_start is None:
            miss_start = t
        elif ok and miss_start is not None:
            intervals.append(t - miss_start)
            miss_start = None
        ever_found |= ok
    inference = [float(r["inference_ms"]) for r in trace if r["inference_ms"].strip()]
    if any(not math.isfinite(x) or x < 0 for x in inference):
        raise ValueError(f"{trace_path}: invalid inference_ms")
    ordered = sorted(inference)
    percentile = lambda p: ordered[math.ceil(p * len(ordered)) - 1] if ordered else None
    calibrated = lambda r: truth(r["calibrated"]) and bool(r["accepted_xyz"].strip())
    out = {
        "session": directory.name,
        "coverage": "offline replay" if "replay" in trace_path.name.lower() else "live recording",
        "frames": {"captured": None, "saved_rows": len(frames), "processed_rows": trace_rows,
                   "distinct_capture_us": {"saved": len(set(frame_ts)), "processed": len(set(ts))},
                   "missing_processed_timestamps": len(set(frame_ts) - set(ts)),
                   "unmatched_observation_timestamps": len(set(ts) - set(frame_ts)),
                   "duplicate_rows": {"frames": len(frame_ts) - len(set(frame_ts)), "observations": trace_rows - len(ts)}},
        "tracking": {"fresh_face_not_held": sum(fresh),
                     "accepted_geometry": sum(bool(r["accepted_xyz"].strip()) for r in trace),
                     "calibrated_accepted_geometry": sum(calibrated(r) for r in trace),
                     "fresh_body_head_measurements": len({int(r["body_measurement_us"]) for r in trace if truth(r["body_measured"]) and truth(r["head_valid"])}),
                     "held_face_rows": sum(truth(r["held_face"]) for r in trace),
                     "held_body_rows": sum(truth(r["body"]) and not truth(r["body_measured"]) for r in trace),
                     "reacquisitions": {"count": len(intervals), "duration_us": intervals,
                                        "median_ms": statistics.median(intervals) / 1000 if intervals else None,
                                        "p95_ms": sorted(intervals)[math.ceil(.95 * len(intervals)) - 1] / 1000 if intervals else None,
                                        "trailing_loss_censored": miss_start is not None},
                     "inference_ms": {"count": len(ordered), "median": statistics.median(ordered) if ordered else None, "p95": percentile(.95)},
                     "pose_jump_rejections": sum(truth(r["jump_rejected"]) for r in trace),
                     "ground_truth_note": "Face detections are pipeline measurements, not visible-face ground truth; jump rejections are not ground-truth false jumps."},
    }
    summary_path = directory / "summary.txt"
    if summary_path.exists():
        text = summary_path.read_text(encoding="utf-8")
        values = dict(re.findall(r"^(camera_frames|saved_frames|recording_drops|observations|error)=(.*)$", text, re.M))
        out["recording_summary"] = values
        out["frames"]["captured"] = int(values["camera_frames"]) if values.get("camera_frames", "").isdigit() else None
        if values.get("error", ""):
            raise ValueError(f"{summary_path}: recording error: {values['error']}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs="+", type=Path)
    parser.add_argument("--trace", default="observations.tsv", help="trace filename or path relative to each session (e.g. replay-image.tsv)")
    parser.add_argument("--json", action="store_true", help="print JSON summary")
    args = parser.parse_args()
    try:
        results = [summarize(path, args.trace) for path in args.sessions]
    except (OSError, ValueError) as e:
        parser.error(str(e))
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for item in results:
            print(f"{item['session']} ({item['coverage']}): {item['frames']['captured']} captured, {item['frames']['saved_rows']} saved rows, {item['frames']['processed_rows']} processed rows; fresh face {item['tracking']['fresh_face_not_held']}, reacquisitions {item['tracking']['reacquisitions']['count']}; inference median/P95 {item['tracking']['inference_ms']['median']}/{item['tracking']['inference_ms']['p95']} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
