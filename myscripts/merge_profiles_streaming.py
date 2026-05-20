#!/usr/bin/env python3
"""Merge SGLang/PyTorch Chrome traces without loading full trace JSONs in RAM."""

import argparse
import gzip
import json
import os
import re
from pathlib import Path

from sglang.srt.utils.profile_merger import ProfileMerger


CHUNK_SIZE = 1024 * 1024
PID_RE = re.compile(r'("pid"\s*:\s*)(-?\d+|"(?:\\.|[^"\\])*")')


def iter_json_array_items(path: str, key: str):
    """Yield items from a top-level JSON array without loading the full file."""
    decoder = json.JSONDecoder()
    needle = json.dumps(key)
    buf = ""
    eof = False

    def fill(f) -> bool:
        nonlocal buf, eof
        chunk = f.read(CHUNK_SIZE)
        if chunk == "":
            eof = True
            return False
        buf += chunk
        return True

    with gzip.open(path, "rt", encoding="utf-8") as f:
        while needle not in buf:
            if not fill(f):
                return
            if needle not in buf and len(buf) > len(needle) * 2:
                buf = buf[-len(needle) * 2 :]

        pos = buf.index(needle) + len(needle)
        buf = buf[pos:]

        while ":" not in buf:
            if not fill(f):
                raise ValueError(f"Could not find ':' after {key!r} in {path}")
        buf = buf[buf.index(":") + 1 :]

        while "[" not in buf:
            if not fill(f):
                raise ValueError(f"Could not find '[' after {key!r} in {path}")
        buf = buf[buf.index("[") + 1 :]

        while True:
            while True:
                buf = buf.lstrip()
                if buf.startswith(","):
                    buf = buf[1:]
                    continue
                if buf.startswith("]"):
                    return
                if buf:
                    break
                if eof or not fill(f):
                    raise ValueError(f"Unexpected EOF while parsing {key!r} in {path}")

            while True:
                try:
                    item, idx = decoder.raw_decode(buf)
                    buf = buf[idx:]
                    yield item
                    break
                except json.JSONDecodeError:
                    if eof or not fill(f):
                        raise


def iter_json_array_raw_items(path: str, key: str):
    """Yield raw JSON items from a top-level array without decoding each item."""
    needle = json.dumps(key)
    buf = ""
    eof = False

    def fill_initial(f) -> bool:
        nonlocal buf, eof
        chunk = f.read(CHUNK_SIZE)
        if chunk == "":
            eof = True
            return False
        buf += chunk
        return True

    with gzip.open(path, "rt", encoding="utf-8") as f:
        while needle not in buf:
            if not fill_initial(f):
                return
            if needle not in buf and len(buf) > len(needle) * 2:
                buf = buf[-len(needle) * 2 :]

        buf = buf[buf.index(needle) + len(needle) :]

        while ":" not in buf:
            if not fill_initial(f):
                raise ValueError(f"Could not find ':' after {key!r} in {path}")
        buf = buf[buf.index(":") + 1 :]

        while "[" not in buf:
            if not fill_initial(f):
                raise ValueError(f"Could not find '[' after {key!r} in {path}")
        buf = buf[buf.index("[") + 1 :]

        pos = 0

        def read_char() -> str:
            nonlocal buf, pos, eof
            if pos >= len(buf):
                buf = f.read(CHUNK_SIZE)
                pos = 0
                if buf == "":
                    eof = True
                    return ""
            c = buf[pos]
            pos += 1
            return c

        while True:
            c = read_char()
            while c and (c.isspace() or c == ","):
                c = read_char()

            if not c:
                raise ValueError(f"Unexpected EOF while parsing {key!r} in {path}")
            if c == "]":
                return
            if c != "{":
                raise ValueError(f"Expected object in {key!r}, got {c!r} in {path}")

            item = [c]
            depth = 1
            in_string = False
            escaped = False

            while depth:
                c = read_char()
                if not c:
                    raise ValueError(
                        f"Unexpected EOF inside object in {key!r} from {path}"
                    )
                item.append(c)

                if in_string:
                    if escaped:
                        escaped = False
                    elif c == "\\":
                        escaped = True
                    elif c == '"':
                        in_string = False
                else:
                    if c == '"':
                        in_string = True
                    elif c in "{[":
                        depth += 1
                    elif c in "}]":
                        depth -= 1

            yield "".join(item)


def process_event(event, merger: ProfileMerger, rank_info):
    rank_label = merger._create_rank_label(rank_info)

    if event.get("name") == "process_sort_index":
        pid = merger._maybe_cast_int(event.get("pid"))
        if pid is not None and pid < merger.pid_sort_index_threshold:
            event.setdefault("args", {})["sort_index"] = merger._calculate_sort_index(
                rank_info, pid
            )

    if "pid" in event:
        event["pid"] = f"{rank_label} {event['pid']}"
    return event


def process_event_raw(raw_event: str, rank_label: str) -> str:
    def replace_pid(match):
        value = match.group(2)
        if value.startswith('"'):
            value = json.loads(value)
        return f"{match.group(1)}{json.dumps(f'{rank_label} {value}')}"

    return PID_RE.sub(replace_pid, raw_event, count=1)


def copy_trace_events_lines(trace_file: str, out, rank_label: str, first_global: bool):
    """Copy pretty-printed PyTorch traceEvents lines, rewriting pid fields."""
    in_events = False
    wrote_any = False
    event_count = 0

    with gzip.open(trace_file, "rt", encoding="utf-8") as f:
        for line in f:
            if not in_events:
                if '"traceEvents"' in line:
                    in_events = True
                continue

            stripped = line.strip()
            if line.startswith("  ]") and stripped in {"]", "],"}:
                break

            if not wrote_any:
                if not first_global:
                    out.write(",\n")
                wrote_any = True

            if line.startswith("  {"):
                event_count += 1

            out.write(process_event_raw(line, rank_label))

    return (first_global and not wrote_any), event_count


def merge_streaming(output_dir: str, profile_id: str, output: str | None = None) -> str:
    merger = ProfileMerger(output_dir, profile_id)
    trace_files = merger._discover_trace_files()
    if not trace_files:
        raise ValueError(f"No trace files found for profile_id: {profile_id}")

    trace_files = sorted(trace_files, key=merger._get_rank_sort_key)
    out_path = output or merger.merged_trace_path
    tmp_path = f"{out_path}.tmp"

    total_events = 0

    print(f"Found {len(trace_files)} trace files")
    with gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=1) as out:
        out.write('{"traceEvents":[')
        first_global_event = True

        for trace_file in trace_files:
            rank_info = merger._extract_rank_info(trace_file)
            print(f"Processing {Path(trace_file).name} rank={rank_info}", flush=True)

            rank_label = merger._create_rank_label(rank_info)
            first_global_event, file_events = copy_trace_events_lines(
                trace_file, out, rank_label, first_global_event
            )

            total_events += file_events
            print(f"  events: {file_events}", flush=True)

        out.write("]")

        metadata = {"schemaVersion": 1}

        for key, value in metadata.items():
            out.write(",")
            json.dump(key, out, separators=(",", ":"))
            out.write(":")
            json.dump(value, out, separators=(",", ":"))

        out.write("}")

    os.replace(tmp_path, out_path)
    print(f"Merged {total_events} events -> {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", help="Directory containing *.trace.json.gz files")
    parser.add_argument("profile_id", help="Profile id prefix, e.g. 1779090979.682949")
    parser.add_argument("--output", help="Optional output path")
    args = parser.parse_args()
    merge_streaming(args.output_dir, args.profile_id, args.output)


if __name__ == "__main__":
    main()
