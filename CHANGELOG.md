# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

* Add support for Python 3.15
* Add `true_peak`, for calculating the maximum true peak in dBTP
* Add `integrated_loudness_and_true_peak`, which calculates both in parallel. This is faster than calling the two functions separately, except for very short audio.

### Changed

* Speed up `integrated_loudness`, typically by a factor of 8 to 11 on x86-64 CPUs with AVX2. It still runs in a single thread. Audio in channels-first memory layout, e.g. `audio.T`, is no longer copied, which makes the speedup even larger there.
* Improve the numerical precision of the loudness filter
* Raise the minimum supported sample rate from 16 Hz to 4000 Hz. Lower sample rates are not compatible with the loudness filter and the internal buffer sizes.
* Raise the minimum supported NumPy version from 1.22 to 1.23.2, which is the first version with wheels for Python 3.11

### Removed

* Remove support for Python 3.10

## [0.2.0] - 2025-12-26

### Added

* Add support for Python 3.14

### Removed

* Remove support for Python 3.9

## [0.1.0] - 2025-07-21

Initial release
