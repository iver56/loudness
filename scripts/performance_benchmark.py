"""
Measure how long various libraries take to calculate integrated loudness on CPU.

Usage:

    python scripts/performance_benchmark.py                      # all libraries
    python scripts/performance_benchmark.py loudness             # only one library
    python scripts/performance_benchmark.py loudness torchaudio  # a selection

The execution times (in seconds) are stored per library and version in
performance_benchmark_results.json, next to this script. A run only updates the
entries for the libraries and versions it measured. The plot is then regenerated from
everything in that file, so remove entries from the file to leave them out of the plot.

Each library is only imported when it gets measured, so it is fine to run this from an
environment that has only some of them installed. audiotools is called
descript-audiotools on PyPI.
"""

import argparse
import importlib.metadata as metadata
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np

SAMPLE_RATE = 48000
DURATION_SECONDS = 300
NUM_RUNS = 5

RESULTS_FILE_PATH = Path(__file__).resolve().with_name(
    "performance_benchmark_results.json"
)
PLOT_FILE_PATH = (
    Path(__file__).resolve().parent.parent / "images" / "execution_time_comparison.png"
)


# Each of these functions imports a library and returns a function that calculates
# integrated loudness with it. This keeps the import time out of the measurements.


def prepare_loudness():
    import loudness

    return lambda audio: loudness.integrated_loudness(audio, SAMPLE_RATE)


def prepare_pyebur128():
    import pyebur128
    from pyebur128 import MeasurementMode, R128State

    def run(audio):
        state = R128State(1, SAMPLE_RATE, MeasurementMode.MODE_I)
        state.add_frames(audio, audio.shape[-1])
        return pyebur128.get_loudness_global(state)

    return run


def prepare_pyloudnorm():
    import pyloudnorm

    return lambda audio: pyloudnorm.Meter(SAMPLE_RATE).integrated_loudness(audio)


def prepare_pyloudness():
    import pyloudness
    from scipy.io.wavfile import write

    def run(audio):
        write("tmp.wav", SAMPLE_RATE, audio)
        loudness_stats = pyloudness.get_loudness("tmp.wav")
        os.unlink("tmp.wav")
        return loudness_stats["Integrated Loudness"]["I"]

    return run


def prepare_torchaudio():
    import torch
    import torchaudio

    def run(audio):
        audio_tensor = torch.from_numpy(audio).unsqueeze(0)
        return torchaudio.functional.loudness(audio_tensor, SAMPLE_RATE)

    return run


def prepare_audiotools():
    import torch
    from audiotools.core.loudness import Meter

    def run(audio):
        # The meter and the tensor both live on the CPU, so audiotools uses its exact
        # IIR filters here, and not the FIR approximation it uses on GPU
        meter = Meter(SAMPLE_RATE).to("cpu")
        return meter.integrated_loudness(torch.from_numpy(audio))

    return run


# Library name -> (distribution name, prepare function)
LIBRARIES = {
    "loudness": ("loudness", prepare_loudness),
    "pyebur128": ("pyebur128", prepare_pyebur128),
    "pyloudnorm": ("pyloudnorm", prepare_pyloudnorm),
    "pyloudness": ("pyloudness", prepare_pyloudness),
    "torchaudio": ("torchaudio", prepare_torchaudio),
    "audiotools": ("descript-audiotools", prepare_audiotools),
}


def get_version(distribution_name):
    """
    Get the installed version. "+local" is appended if the package was installed from a
    local source directory, because the version in pyproject.toml is typically still
    that of the previous release then.
    """
    distribution = metadata.distribution(distribution_name)
    version = distribution.version
    direct_url = json.loads(distribution.read_text("direct_url.json") or "{}")
    if "dir_info" in direct_url and "+" not in version:
        version += "+local"
    return version


def measure(run, audio):
    """Return the median execution time in seconds, and the calculated loudness."""
    execution_times = []
    for _ in range(NUM_RUNS):
        start = time.perf_counter()
        lufs = run(audio)
        execution_times.append(time.perf_counter() - start)
    return statistics.median(execution_times), float(lufs)


def load_results():
    if not RESULTS_FILE_PATH.exists():
        return {}
    return json.loads(RESULTS_FILE_PATH.read_text(encoding="utf-8"))


def store_result(library, version, execution_time):
    results = load_results()
    results.setdefault(library, {})[version] = round(execution_time, 5)
    RESULTS_FILE_PATH.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def plot_results(results):
    import matplotlib.pyplot as plt

    bars = sorted(
        (execution_time, f"{library}\n{version}")
        for library, versions in results.items()
        for version, execution_time in versions.items()
    )
    execution_times, labels = zip(*bars)
    fastest_time = execution_times[0]

    plt.figure(figsize=(max(9, 1.3 * len(bars)), 5))
    colors = ["#FFAF00" if t == fastest_time else "#A0A0A0" for t in execution_times]
    rectangles = plt.bar(labels, execution_times, color=colors)
    plt.ylabel("Execution time (s)")
    plt.title("Execution times for 5 minutes of mono 48 kHz audio")

    for rectangle, execution_time in zip(rectangles, execution_times):
        plt.text(
            rectangle.get_x() + rectangle.get_width() / 2,
            rectangle.get_height(),
            f"{execution_time:.3f}s",
            ha="center",
            va="bottom",
            fontweight="bold" if execution_time == fastest_time else "normal",
        )

    plt.tight_layout()
    plt.savefig(PLOT_FILE_PATH, dpi=200)


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark integrated loudness calculation on CPU"
    )
    parser.add_argument(
        "libraries",
        nargs="*",
        metavar="library",
        help=f"Libraries to measure. Default: all of them ({', '.join(LIBRARIES)})",
    )
    parser.add_argument(
        "--version-label",
        help="Store the result under this version instead of the detected one, e.g."
        " 0.3.0 for a local build of an upcoming release. Requires exactly one library.",
    )
    args = parser.parse_args()
    for library in args.libraries:
        if library not in LIBRARIES:
            parser.error(
                f"unknown library: {library} (choose from {', '.join(LIBRARIES)})"
            )
    if args.version_label and len(args.libraries) != 1:
        parser.error("--version-label requires exactly one library")

    audio = np.random.uniform(-1, 1, (SAMPLE_RATE * DURATION_SECONDS,)).astype(
        "float32"
    )

    for library in args.libraries or LIBRARIES:
        distribution_name, prepare = LIBRARIES[library]
        try:
            version = args.version_label or get_version(distribution_name)
        except metadata.PackageNotFoundError:
            if args.libraries:
                parser.error(f"{distribution_name} is not installed")
            print(f"{library}: skipped, because {distribution_name} is not installed")
            continue

        execution_time, lufs = measure(prepare(), audio)
        store_result(library, version, execution_time)
        print(f"{library} {version}: {execution_time:.4f} s ({lufs:.2f} LUFS)")

    results = load_results()
    if results:
        plot_results(results)


if __name__ == "__main__":
    main()
