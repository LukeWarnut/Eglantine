// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Big straight-line kernel: its .text is overwritten with test programs.
extern "C" __global__ void k(unsigned* p) {
    unsigned v = p[threadIdx.x];
#pragma unroll
    for (int i = 0; i < 600; ++i) {
        v = v * 2654435761u + (unsigned)i;
        p[(threadIdx.x + i * 37) & 1023] = v;
    }
}
