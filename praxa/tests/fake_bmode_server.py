"""Stands in for praxa/bmode_server.py in the CPU tests: same pipes, same messages, no simulator.

    fake_bmode_server.py [--delay S] [--fail-after N] [--error TEXT] [--outside-below X]

Each frame is 4 x 3 pixels filled with the low byte of the request's id.
"""

import argparse
import json
import struct
import sys
import time

cli = argparse.ArgumentParser()
cli.add_argument("--delay", type=float, default=0.0, help="seconds each frame takes")
cli.add_argument(
    "--fail-after", type=int, default=-1, help="exit without answering once this many requests are answered"
)
cli.add_argument("--error", default="", help="report this error instead of getting ready")
cli.add_argument("--outside-below", type=float, default=None, help="no frame for poses whose x is below this")
args = cli.parse_args()
out = sys.stdout.buffer


def send(kind: bytes, payload: bytes) -> None:
    out.write(kind + struct.pack("<I", len(payload)) + payload)
    out.flush()


if args.error:
    send(b"E", args.error.encode())
    sys.exit(1)
send(
    b"R",
    json.dumps(
        {"width": 4, "height": 3, "mm_per_pixel": 0.7, "face_row": 0.5, "depth_mm": 180.0, "frequency_mhz": 2.5}
    ).encode(),
)
# ``answered`` counts the requests answered so far.
for answered, line in enumerate(sys.stdin):
    request = json.loads(line)
    if answered == args.fail_after:
        sys.exit(3)
    time.sleep(args.delay)
    if args.outside_below is not None and request["p"][0] < args.outside_below:
        send(b"N", struct.pack("<I", request["id"]) + b"the probe is not over the body")
    else:
        shade = 255 if request["mirror"] else request["id"] % 256
        send(b"F", struct.pack("<IHH", request["id"], 4, 3) + bytes([shade]) * 12)
