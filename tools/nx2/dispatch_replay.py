#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later
"""Replays a captured native compute dispatch on an NVIDIA GPU and compares its result with the
emulator's.

The capture (EDEN_NX2_DISPATCH_CAPTURE, see KeplerCompute::CaptureDispatchBefore) holds the
dispatch's QMD and code, its constant buffers, and the buffers they describe before and after the
emulator ran it. Here the original Ampere code runs as a CUDA kernel (the sass_diff template, its
.text replaced): constant operands are moved to constant bank 3, which holds the captured banks,
and the buffers get CUDA allocations whose addresses replace theirs in the bank data. What the
hardware wrote is then compared with what the emulator wrote, buffer by buffer.

  python3 -I tools/nx2/dispatch_replay.py <template.cubin> <dispatch-*.bin> [--dump <dir>]

Atomics that hand out slots (ATOMG.ADD) can order results differently on each run; differences in
such lists need a second look before they count as a bug.
"""
import argparse
import ctypes
import os
import re
import runpy
import struct
import sys

sass = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sass_diff.py'),
                      run_name='sass_diff')
BANK_BYTES = 0x10000  # the template's constant bank 3


class Capture:
    def __init__(self, path):
        data = open(path, 'rb').read()
        assert data[:4] == b'NXDC', 'not a dispatch capture'
        version, self.program = struct.unpack_from('<IQ', data, 4)
        assert version == 1
        pos = 16
        (self.grid_x, self.grid_y, self.grid_z, self.block_x, self.block_y, self.block_z,
         self.shared) = struct.unpack_from('<7I', data, pos)
        pos += 28
        self.qmd = struct.unpack_from('<64I', data, pos)
        pos += 256
        code_size, = struct.unpack_from('<I', data, pos)
        pos += 4
        self.code = [struct.unpack_from('<4I', data, pos + i) for i in range(0, code_size, 16)]
        pos += code_size
        count, = struct.unpack_from('<I', data, pos)
        pos += 4
        self.banks = {}
        for _ in range(count):
            slot, address, size = struct.unpack_from('<IQI', data, pos)
            pos += 16
            self.banks[slot] = (address, bytearray(data[pos:pos + size]))
            pos += size
        count, = struct.unpack_from('<I', data, pos)
        pos += 4
        self.buffers = []
        for _ in range(count):
            address, size = struct.unpack_from('<QI', data, pos)
            pos += 12
            before = data[pos:pos + size]
            after = data[pos + size:pos + 2 * size]
            pos += 2 * size
            self.buffers.append((address, size, before, after))


def program_length(code):
    """Instructions up to the last before a run of 64 NOP or empty slots."""
    last, empty = -1, 0
    for i, w in enumerate(code):
        if (w[0] & 0xfff) == 0x918 or w == (0, 0, 0, 0):
            empty += 1
            if empty >= 64:
                break
        else:
            last, empty = i, 0
    return last + 1


CONSTANT = re.compile(r'c\[0x([0-9a-f]+)\]\[([^\]]*)\]')


def relocate_constants(template, code, banks):
    """The code with every constant operand in bank 3 at its bank's base, and the bank 3 layout:
    {bank: base}. Raises when an operand can't be moved."""
    texts = sass['disassemble'](template, code)
    used = {}
    for text in texts:
        for match in CONSTANT.finditer(text or ''):
            bank = int(match.group(1), 16)
            offsets = [int(x, 16) for x in re.findall(r'0x[0-9a-f]+', match.group(2))]
            indexed = re.search(r'\bU?R\d+', match.group(2)) is not None
            size = len(banks[bank][1]) if bank in banks else 0
            reach = size if indexed else (max(offsets) + 16 if offsets else 16)
            used[bank] = max(used.get(bank, 0), min(reach, size) if size else reach)
    bases, top = {}, 0
    for bank in sorted(used):
        bases[bank] = top
        top = (top + used[bank] + 255) & ~255
    if top > BANK_BYTES:
        raise SystemExit('constant banks need %#x bytes, bank 3 has %#x' % (top, BANK_BYTES))
    moved = []
    for w, text in zip(code, texts):
        match = CONSTANT.search(text or '')
        if match is None:
            moved.append(w)
            continue
        bank = int(match.group(1), 16)
        offset = (w[1] >> 6) & 0xffff
        new = (w[0], (w[1] & ~((0x1f << 22) | (0xffff << 6))) | (3 << 22) |
               (((offset + bases[bank]) & 0xffff) << 6), w[2], w[3])
        moved.append(new)
    # Check: each moved operand now reads bank 3, at its offset plus its bank's base.
    for old_text, new_text, (bank_match) in zip(texts, sass['disassemble'](template, moved),
                                                 [CONSTANT.search(t or '') for t in texts]):
        if bank_match is None:
            continue
        bank = int(bank_match.group(1), 16)
        expected = re.sub(r'0x[0-9a-f]+', lambda m: hex(int(m.group(0), 16) + bases[bank]),
                          bank_match.group(2), count=1)
        if not re.search(r'0x[0-9a-f]+', bank_match.group(2)):
            expected = bank_match.group(2) if bases[bank] == 0 else None
        want = old_text[:bank_match.start()] + 'c[0x3][%s]' % expected + old_text[bank_match.end():] \
            if expected is not None else None
        if want is None or new_text != want:
            raise SystemExit('could not move %r (got %r)' % (old_text, new_text))
    return moved, bases


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('template')
    parser.add_argument('capture')
    parser.add_argument('--dump', help='write each buffer as hw/emu .bin files here')
    args = parser.parse_args()
    capture = Capture(args.capture)
    template = sass['Template'](args.template)
    code = capture.code[:program_length(capture.code)]
    print('program %#x: %d instructions, grid %dx%dx%d, block %dx%dx%d, shared %#x' % (
        capture.program, len(code), capture.grid_x, capture.grid_y, capture.grid_z, capture.block_x,
        capture.block_y, capture.block_z, capture.shared))
    for slot, (address, data) in sorted(capture.banks.items()):
        print('  bank %d at %#x, %#x bytes' % (slot, address, len(data)))
    code, bases = relocate_constants(template, code, capture.banks)

    cuda = sass['Cuda']()
    lib = cuda.lib
    allocations = []
    for address, size, before, _ in capture.buffers:
        pointer = ctypes.c_uint64()
        cuda.check(lib.cuMemAlloc_v2(ctypes.byref(pointer), ctypes.c_size_t(size)), 'alloc')
        source = ctypes.create_string_buffer(bytes(before), size)
        cuda.check(lib.cuMemcpyHtoD_v2(pointer, source, ctypes.c_size_t(size)), 'upload')
        allocations.append(pointer)
        print('  buffer %#x+%#x -> %#x' % (address, size, pointer.value))

    # Bank 3: each bank at its base, with buffer addresses in it replaced by the copies'.
    bank3 = bytearray(BANK_BYTES)
    relocated = 0
    for bank, base in bases.items():
        if bank not in capture.banks:
            continue
        data = bytearray(capture.banks[bank][1])
        for offset in range(0, len(data) - 7, 8):
            value, = struct.unpack_from('<Q', data, offset)
            for (address, size, _, _), pointer in zip(capture.buffers, allocations):
                if address <= value < address + size:
                    struct.pack_into('<Q', data, offset, pointer.value + value - address)
                    relocated += 1
                    break
        chunk = data[:BANK_BYTES - base]
        bank3[base:base + len(chunk)] = chunk[:min(len(chunk), BANK_BYTES - base)]
    print('  %d buffer addresses relocated in the constant banks' % relocated)

    threads = capture.block_x * capture.block_y * capture.block_z
    registers = max(64, min(255, (65536 // threads) & ~7))
    cubin = template.build(list(code) + [sass['EXIT']], registers)
    module = ctypes.c_void_p()
    cuda.check(lib.cuModuleLoadData(ctypes.byref(module), cubin), 'cuModuleLoadData')
    function = ctypes.c_void_p()
    cuda.check(lib.cuModuleGetFunction(ctypes.byref(function), module, b'k'), 'get function')
    bank, bank_size = ctypes.c_uint64(), ctypes.c_size_t()
    cuda.check(lib.cuModuleGetGlobal_v2(ctypes.byref(bank), ctypes.byref(bank_size), module,
                                       b'constants'), 'constant bank (rebuild the template)')
    if bank_size.value < BANK_BYTES:
        raise SystemExit('the template has %#x bytes of constants: rebuild it' % bank_size.value)
    source = ctypes.create_string_buffer(bytes(bank3), BANK_BYTES)
    cuda.check(lib.cuMemcpyHtoD_v2(bank, source, ctypes.c_size_t(BANK_BYTES)), 'constant upload')
    argument = ctypes.c_uint64(0)
    params = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.byref(argument), ctypes.c_void_p))
    cuda.check(lib.cuLaunchKernel(function, capture.grid_x, capture.grid_y, capture.grid_z,
                                  capture.block_x, capture.block_y, capture.block_z, capture.shared,
                                  None, params, None), 'launch')
    cuda.check(lib.cuCtxSynchronize(), 'synchronize')

    differing_buffers = 0
    for (address, size, before, emulator), pointer in zip(capture.buffers, allocations):
        result = ctypes.create_string_buffer(size)
        cuda.check(lib.cuMemcpyDtoH_v2(result, pointer, ctypes.c_size_t(size)), 'download')
        hardware = result.raw
        words = size // 4
        b = struct.unpack('<%dI' % words, before[:words * 4])
        h = struct.unpack('<%dI' % words, hardware[:words * 4])
        e = struct.unpack('<%dI' % words, emulator[:words * 4])
        hw_changed = sum(x != y for x, y in zip(b, h))
        emu_changed = sum(x != y for x, y in zip(b, e))
        differ = [i for i in range(words) if h[i] != e[i]]
        print('buffer %#x+%#x: hardware changed %d words, emulator %d, %d differ' % (
            address, size, hw_changed, emu_changed, len(differ)))
        if differ:
            differing_buffers += 1
            for i in differ[:12]:
                print('    +%#08x before %08x hw %08x emu %08x' % (i * 4, b[i], h[i], e[i]))
        if args.dump:
            os.makedirs(args.dump, exist_ok=True)
            for tag, blob in (('before', before), ('hw', hardware), ('emu', emulator)):
                with open(os.path.join(args.dump, '%x-%s.bin' % (address, tag)), 'wb') as f:
                    f.write(blob)
    lib.cuModuleUnload(module)
    for pointer in allocations:
        lib.cuMemFree_v2(pointer)
    sys.exit(1 if differing_buffers else 0)


if __name__ == '__main__':
    main()
