#!/usr/bin/env python3
"""Generate the codec test media and decode its reference outputs offline."""

import argparse
from array import array
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ENCODER_VERSION = "ffmpeg version 7.1.6-0+deb13u1"
REFERENCE_VERSION = "ffmpeg version 7.1 "
CASES = {
    "h264-8bit-aac-rotation": (34, 18, "24", 3, "yuv420p", "mp4", 1),
    "h264-10bit": (32, 16, "30000/1001", 2, "yuv420p10le", "mp4", 0),
    "vp9-alpha": (18, 18, "12", 2, "yuva420p", "webm", 0),
    "av1-average-rate-fallback": (32, 10, "1", 2, "yuv420p10le", "webm", 0),
    "width-non-32-aligned": (34, 32, "25", 2, "yuv420p", "mp4", 0),
    "height-only-nonalignment": (32, 18, "25", 2, "yuv420p", "mp4", 0),
}


def run(tool, *arguments):
    return subprocess.run(
        [str(tool), *map(str, arguments)], check=True, stdout=subprocess.PIPE
    ).stdout


def ffmpeg(tool, *arguments):
    return run(tool, "-nostdin", "-hide_banner", "-loglevel", "error",
               "-cpuflags", "0", "-filter_threads", "1", "-y", *arguments)


def raw_video(path, width, height, frames, pixel_format, seed):
    wide = pixel_format.endswith("10le")
    with path.open("wb") as stream:
        for frame in range(frames):
            for plane in range(4 if pixel_format == "yuva420p" else 3):
                columns = width // 2 if plane in (1, 2) else width
                rows = height // 2 if plane in (1, 2) else height
                for row in range(rows):
                    for column in range(columns):
                        phase = 7 * column + 11 * row + 29 * frame + 37 * plane + seed
                        value = (16 + phase % 220) * (4 if wide else 1)
                        if wide:
                            stream.write(struct.pack("<H", value + phase % 4))
                        else:
                            stream.write(bytes([value]))


def raw_audio(path, seed, channels):
    with path.open("wb") as stream:
        for index in range(8192):
            for channel in range(channels):
                step = (index * (31 + 8 * channel + seed) + seed * 101) % 1024
                stream.write(struct.pack("<h", (step - 512) * 40))


def boxes(data, start, end):
    while start < end:
        length, kind = struct.unpack_from(">I4s", data, start)
        if length < 8 or start + length > end:
            raise ValueError(f"invalid fixture box {kind!r}")
        yield start, start + length, kind
        start += length


def child(data, parent, kind):
    start, end, _ = parent
    return next(box for box in boxes(data, start + 8, end) if box[2] == kind)


def mark_unsupported_audio(path):
    data = bytearray(path.read_bytes())
    movie = child(data, (-8, len(data), b""), b"moov")
    tracks = [box for box in boxes(data, movie[0] + 8, movie[1]) if box[2] == b"trak"]
    if len(tracks) != 5:
        raise ValueError("expected two video and three audio tracks")
    description = tracks[3]
    for level in (b"mdia", b"minf", b"stbl", b"stsd"):
        description = child(data, description, level)
    entry = description[0] + 16
    entry_end = entry + struct.unpack_from(">I", data, entry)[0]
    if data[entry + 4:entry + 8] != b"mp4a" or entry_end != description[1]:
        raise ValueError("middle audio track must contain a single AAC entry")
    # Keep a valid audio track and byte offsets, but remove its AAC decoder configuration.
    data[entry + 4:entry + 8] = b"apac"
    codec_box = next(box for box in boxes(data, entry + 36, entry_end) if box[2] == b"esds")
    data[codec_box[0] + 4:codec_box[0] + 8] = b"free"
    path.write_bytes(data)


def omit_webm_nominal_rate(path):
    data = path.read_bytes()
    # Replace the single 1-second DefaultDuration element with a same-size EBML Void.
    duration_element = b"\x23\xe3\x83\x84\x3b\x9a\xca\x00"
    if data.count(duration_element) != 1:
        raise ValueError("expected exactly one WebM DefaultDuration of one second")
    path.write_bytes(data.replace(duration_element, b"\xec\x86" + bytes(6)))


def generate(encoder, destination, temporary):
    inputs = destination / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    for name, (width, height, rate, frames, pixel_format, container, rotation) in CASES.items():
        source = temporary / "video.raw"
        raw_video(source, width, height, frames, pixel_format, seed=13)
        raw_options = ["-f", "rawvideo", "-pixel_format", pixel_format,
                       "-video_size", f"{width}x{height}", "-framerate", rate, "-i"]
        output = inputs / f"{name}.{container}"
        common = ["-map_metadata", "-1", "-fflags", "+bitexact", "-threads", "1"]
        if container == "mp4":
            h264 = ["-c:v", "libx264", "-x264-params", "asm=0:threads=1",
                    "-g", "12", "-bf", "0", "-pix_fmt", pixel_format]
            if rotation:
                second = temporary / "second.raw"
                raw_video(second, width, height, frames, pixel_format, seed=103)
                audio_options = []
                for index, channels in enumerate((1, 1, 2)):
                    audio = temporary / f"audio-{index}.raw"
                    raw_audio(audio, index + 1, channels)
                    audio_options.extend(["-f", "s16le", "-ar", "48000", "-ac", channels,
                                          "-i", audio])
                base = temporary / "unrotated.mp4"
                ffmpeg(encoder, *raw_options, source, *raw_options, second, *audio_options,
                       "-map", "0:v", "-map", "1:v", "-map", "2:a",
                       "-map", "3:a", "-map", "4:a", *common, *h264, "-c:a", "aac",
                       "-b:a", "96000", "-metadata", "title=Sim codec rotation", base)
                ffmpeg(encoder, "-display_rotation:v:0", "90", "-i", base,
                       "-map", "0", "-c", "copy", "-fflags", "+bitexact",
                       "-movflags", "+faststart", output)
                mark_unsupported_audio(output)
            else:
                ffmpeg(encoder, *raw_options, source, *common, *h264,
                       "-movflags", "+faststart", output)
        elif pixel_format == "yuva420p":
            ffmpeg(encoder, *raw_options, source, *common, "-c:v", "libvpx-vp9",
                   "-pix_fmt", pixel_format, "-row-mt", "0", "-auto-alt-ref", "0",
                   "-lossless", "1", output)
        else:
            ffmpeg(encoder, *raw_options, source, *common, "-c:v", "libaom-av1",
                   "-pix_fmt", pixel_format, "-row-mt", "0", "-cpu-used", "6",
                   "-lag-in-frames", "0", output)
            omit_webm_nominal_rate(output)
    ffmpeg(encoder, "-f", "s16le", "-ar", "48000", "-ac", "2",
           "-i", temporary / "audio-2.raw", "-c:a", "aac",
           "-fflags", "+bitexact", inputs / "missing-video-stream.mp4")
    good = (inputs / "h264-8bit-aac-rotation.mp4").read_bytes()
    (inputs / "truncated.mp4").write_bytes(good[:19])
    (inputs / "malformed.bin").write_bytes(b"not-a-media-container\n")


def probe(tool, path):
    return json.loads(run(tool, "-v", "error", "-count_frames", "-show_streams",
                          "-show_format", "-of", "json", path))


def video_hashes(decoder, path, width, height, frames, alpha, rotation):
    aligned_width = (width + 31) // 32 * 32 if width % 32 else width
    aligned_height = (height + 31) // 32 * 32 if width % 32 else height
    filters = []
    if width % 32:
        filters.extend([
            f"pad={aligned_width}:{aligned_height}:0:0",
            f"fillborders=right={aligned_width - width}:bottom={aligned_height - height}:mode=smear",
        ])
    pixel_format = "gbrapf32le" if alpha else "gbrpf32le"
    filters.append(f"scale=flags=bilinear,format={pixel_format}")
    raw = ffmpeg(decoder, "-noautorotate", "-threads", "1", "-i", path, "-map", "0:v:0",
                 "-vf", ",".join(filters), "-vsync", "0", "-c:v", "rawvideo",
                 "-threads", "1", "-f", "rawvideo", "pipe:1")
    plane_size = aligned_width * aligned_height
    frame_size = plane_size * (4 if alpha else 3) * 4
    if len(raw) != frames * frame_size:
        raise ValueError(f"unexpected decoded frame byte count for {path.name}")
    rgb_output, alpha_output = bytearray(), bytearray()
    for frame in range(frames):
        for row in range(width if rotation else height):
            for column in range(height if rotation else width):
                pixel = column * aligned_width + width - row - 1 if rotation else (
                    row * aligned_width + column
                )
                offset = frame * frame_size + pixel * 4
                for plane in (2, 0, 1, 3) if alpha else (2, 0, 1):
                    start = offset + plane * plane_size * 4
                    output = alpha_output if plane == 3 else rgb_output
                    output.extend(raw[start:start + 4])
    if alpha and len(set(struct.iter_unpack("<f", alpha_output))) <= 1:
        raise ValueError("VP9 fixture did not decode a varying alpha plane")
    return {
        "decoded_video_sha256": sha256(rgb_output).hexdigest(),
        "decoded_alpha_sha256": sha256(alpha_output).hexdigest() if alpha else None,
        "decoded_audio_sha256": None,
    }


def audio_hash(decoder, path):
    samples = 6000
    audio = ffmpeg(decoder, "-threads", "1", "-i", path, "-map", "0:a:2",
                   "-af", f"atrim=end_sample={samples}", "-c:a", "pcm_f32le",
                   "-f", "f32le", "pipe:1")
    if len(audio) != samples * 2 * 4:
        raise ValueError("expected 6000 trimmed samples for each AAC channel")
    waveform = array("I")
    waveform.frombytes(audio)
    planar = waveform[::2] + waveform[1::2]
    return sha256(planar.tobytes()).hexdigest()


def observe(decoder, probe_tool, destination, encoder_version, decoder_version):
    inputs = destination / "inputs"
    outputs = {}
    for name, (width, height, rate, frames, pixel_format, container, rotation) in CASES.items():
        path = inputs / f"{name}.{container}"
        media = probe(probe_tool, path)
        video = [stream for stream in media["streams"] if stream["codec_type"] == "video"]
        if len(video) != (2 if rotation else 1):
            raise ValueError(f"{name} has an unexpected video stream count")
        selected = video[0]
        codec = {"vp9-alpha": "vp9", "av1-average-rate-fallback": "av1"}.get(name, "h264")
        expected_rate = "0/0" if codec == "av1" else str(Fraction(rate).limit_denominator())
        actual_rate = selected["avg_frame_rate"]
        if codec != "av1":
            actual_rate = str(Fraction(actual_rate))
        rotations = [side["rotation"] for side in selected.get("side_data_list", [])
                     if "rotation" in side]
        if (selected["codec_name"], selected["width"], selected["height"], actual_rate,
                int(selected["nb_read_frames"]), rotations) != (
                codec, width, height, expected_rate, frames, [90] if rotation else []):
            raise ValueError(f"{name} has unexpected video stream characteristics")
        if pixel_format == "yuva420p":
            if selected.get("tags", {}).get("alpha_mode") != "1":
                raise ValueError("VP9 WebM is missing its alpha declaration")
        elif selected["pix_fmt"] != pixel_format:
            raise ValueError(f"{name} has unexpected bit depth or pixel format")
        outputs[name] = video_hashes(decoder, path, width, height, frames,
                                     pixel_format == "yuva420p", rotation)
        audio = [stream for stream in media["streams"] if stream["codec_type"] == "audio"]
        if rotation:
            identities = [(stream.get("codec_name"), stream["codec_tag_string"],
                           stream["channels"], stream["sample_rate"]) for stream in audio]
            if identities != [("aac", "mp4a", 1, "48000"), (None, "apac", 1, "48000"),
                              ("aac", "mp4a", 2, "48000")]:
                raise ValueError(f"unexpected audio stream selection controls: {identities}")
            outputs[name]["decoded_audio_sha256"] = audio_hash(decoder, path)
        elif audio:
            raise ValueError(f"{name} has unexpected audio")
    streams = probe(probe_tool, inputs / "missing-video-stream.mp4")["streams"]
    if [(stream["codec_type"], stream["codec_name"]) for stream in streams] != [("audio", "aac")]:
        raise ValueError("missing-video control must contain a decodable AAC stream")
    for filename in ("truncated.mp4", "malformed.bin"):
        result = subprocess.run([str(probe_tool), "-v", "error", inputs / filename],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if result.returncode != 1 or b"Invalid data" not in result.stderr:
            raise ValueError(f"{filename} must fail as invalid data")
    reference = {
        "encoder": encoder_version,
        "decoder": decoder_version,
        "input_sha256": {file.name: sha256(file.read_bytes()).hexdigest()
                         for file in sorted(inputs.iterdir())},
        "outputs": outputs,
    }
    (destination / "reference.json").write_text(json.dumps(reference, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", required=True, type=Path)
    parser.add_argument("--decoder", required=True, type=Path)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("destination", type=Path)
    arguments = parser.parse_args()
    if sys.byteorder != "little":
        raise ValueError("the reference uses little-endian float samples")
    encoder_version = run(arguments.encoder, "-version").decode().splitlines()[0]
    decoder_version = run(arguments.decoder, "-version").decode().splitlines()[0]
    if not encoder_version.startswith(ENCODER_VERSION):
        raise ValueError(f"expected {ENCODER_VERSION}")
    if not decoder_version.startswith(REFERENCE_VERSION):
        raise ValueError(f"expected {REFERENCE_VERSION.strip()}")
    if not run(arguments.probe, "-version").decode().startswith("ffprobe version 7.1 "):
        raise ValueError("expected ffprobe 7.1")
    with tempfile.TemporaryDirectory() as temporary:
        generate(arguments.encoder, arguments.destination, Path(temporary))
    observe(arguments.decoder, arguments.probe, arguments.destination,
            encoder_version, decoder_version)


if __name__ == "__main__":
    main()
