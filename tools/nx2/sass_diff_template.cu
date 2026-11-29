// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Big straight-line kernel: sass_diff.py overwrites its .text with test programs. `constants` is
// constant bank 3 (64 KiB), which test instructions and replayed programs read instead of their own
// banks.
extern "C" __constant__ unsigned constants[16384];

extern "C" __global__ void k(unsigned* p) {
    unsigned v = p[threadIdx.x] + constants[threadIdx.x];
#pragma unroll
    for (int i = 0; i < 600; ++i) {
        v = v * 2654435761u + (unsigned)i;
        p[(threadIdx.x + i * 37) & 1023] = v;
    }
}
