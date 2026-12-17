#!/usr/bin/env python3
"""Build the white-balanced Oxford Spires bag of one session, the input of the paper's Oxford Spires runs.

The rosbags of the Oxford Spires release hold the camera images before white balance; the release ships the
white-balanced images separately, as JPEGs in <session>/raw/images.zip. The paper's runs used those. This tool writes
one bag per session:

- every message of the session's raw rosbags, in record-time order, with its record time unchanged;
- on the cam0 topic only the image bytes are replaced, by the JPEG cam0/<sec>.<nsec>.jpg of images.zip whose name is
  the message's header stamp (bytes copied, no re-encoding); header, format and all other topics are unchanged;
- a session recorded in two raw bags (keble-college-04, keble-college-05, christ-church-02) becomes one bag.

It stops if a cam0 frame has no JPEG or a JPEG is not 1440 x 1080. A JSON report is written next to the bag.

Example:
    scripts/oxford/build_wb_bag.py /data/OxfordSpires/sequences/2024-03-12-keble-college-02 \\
        /data/OxfordSpires/wb/2024-03-12-keble-college-02.bag
"""

import argparse
import hashlib
import json
import struct
import zipfile
from pathlib import Path

import rosbag

CAM0_TOPIC = "/alphasense_driver_ros/cam0/debayered/image/compressed"
IMAGE_SIZE = (1440, 1080)


def jpeg_size(data):
    """Width and height from the first start-of-frame marker of a JPEG, or None."""
    offset = 2
    while offset + 9 <= len(data):
        marker = data[offset + 1]
        length = struct.unpack(">H", data[offset + 2:offset + 4])[0]
        if marker in (0xC0, 0xC1, 0xC2):
            height, width = struct.unpack(">HH", data[offset + 5:offset + 9])
            return width, height
        offset += 2 + length
    return None


def cam0_jpegs(archive):
    """Map header stamp in nanoseconds -> member name for the cam0 JPEGs of images.zip."""
    names = {}
    for name in archive.namelist():
        if name.startswith("cam0/") and name.endswith(".jpg"):
            seconds, fraction = name[len("cam0/"):-len(".jpg")].split(".")
            names[int(seconds) * 10**9 + int(fraction.ljust(9, "0"))] = name
    return names


def build(session, output):
    bags = sorted((session / "raw" / "rosbag").glob("*.bag"))
    if not bags:
        raise SystemExit("no raw bags in {}".format(session / "raw" / "rosbag"))
    archive = zipfile.ZipFile(str(session / "raw" / "images.zip"))
    jpegs = cam0_jpegs(archive)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".bag.part")
    replaced, other = 0, 0
    digest = hashlib.sha256()
    readers = [rosbag.Bag(str(path), "r") for path in bags]
    spans = [(reader.get_start_time(), reader.get_end_time()) for reader in readers]
    for (_, end), (start, _) in zip(spans, spans[1:]):
        if start < end - 1.0:
            raise SystemExit("raw bags overlap in time: {}".format(spans))
    with rosbag.Bag(str(partial), "w", compression="lz4") as writer:
        for reader in readers:
            for topic, message, record_time in reader.read_messages():
                if topic == CAM0_TOPIC:
                    stamp = message.header.stamp.to_nsec()
                    if stamp not in jpegs:
                        raise SystemExit("no JPEG in images.zip for cam0 frame {} ({})".format(stamp, reader.filename))
                    data = archive.read(jpegs[stamp])
                    if jpeg_size(data) != IMAGE_SIZE:
                        raise SystemExit("{} is {}, expected {}".format(jpegs[stamp], jpeg_size(data), IMAGE_SIZE))
                    message.data = data
                    digest.update(data)
                    replaced += 1
                else:
                    other += 1
                writer.write(topic, message, record_time)
    for reader in readers:
        reader.close()
    partial.rename(output)
    report = {
        "session": str(session),
        "raw_bags": [str(path) for path in bags],
        "raw_bag_spans": spans,
        "output": str(output),
        "cam0_frames_replaced": replaced,
        "other_messages": other,
        "cam0_jpegs_in_archive": len(jpegs),
        "replaced_jpeg_sha256": digest.hexdigest(),
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=1))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", type=Path, help="<release>/sequences/<session> with raw/rosbag/ and raw/images.zip")
    parser.add_argument("output", type=Path, help="output bag")
    arguments = parser.parse_args()
    print(json.dumps(build(arguments.session, arguments.output)), flush=True)


if __name__ == "__main__":
    main()
