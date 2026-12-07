#!/usr/bin/env python3
"""Check GPU statistics test constants using exact binary32 rational sums."""

from fractions import Fraction
from pathlib import Path
import re
import struct


def float32(bits):
    return struct.unpack('<f', struct.pack('<I', bits))[0]


def expected_bits(values):
    total = sum((Fraction.from_float(float32(bits)) for bits in values), Fraction())
    return struct.unpack('<Q', struct.pack('<d', float(total)))[0]


def main():
    cases = [
        [0x5a000000, 0x3f800000, 0x35800000],
        [0x5a000000, 0x40400000],
        [0x5a000000, 0x3f800000],
        [0x7f7fffff] * 8193,
        [((i * 2654435761) & 0x7fffff) if i % 17 == 0
         else (((i % 254) + 1) << 23) | ((i * 2246822519) & 0x7fffff)
         for i in range(8193)],
        [(i * 2654435761) & 0x7fffff for i in range(8193)],
    ]
    source = (Path(__file__).resolve().parents[1]
              / 'source/Engine/Impl/Metal/Tests/MetalSimulationWorkerTests.cpp').read_text()
    fixture = re.search(r'std::array<uint64_t, 6> expected\{([^}]+)\}', source)
    if fixture is None:
        raise RuntimeError('Cannot locate GPU statistics energy reference constants')
    recorded = [int(value, 16) for value in re.findall(r'0x([0-9a-f]+)ULL', fixture.group(1))]
    expected = [expected_bits(values) for values in cases]
    if recorded != expected:
        raise AssertionError(f'Energy constants differ: {recorded!r} != {expected!r}')
    print(f'All {len(expected)} energy references match exact rational sums')


if __name__ == '__main__':
    main()
