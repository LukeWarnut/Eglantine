#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

"""Differential test of the Ampere -> Maxwell lowering against real NVIDIA hardware.

Each test instruction (every ALU and warp instruction of dumped native programs, see
EDEN_NX2_SHADER_DUMP) runs in a small kernel whose prologue loads R0-R79, P0-P6 and UR0-UR15 from
a slot per invocation (32 per workgroup, two workgroups) and whose epilogue stores them back. The
CUDA run on the host GPU gives the reference; the Catch2 test "[sass_diff]" runs the same words
through Eglantine's lowering (the ampere_exec Vulkan harness) and reports every difference:

  nvcc -cubin -arch=sm_89 -maxrregcount=32 tools/nx2/sass_diff_template.cu -o template.cubin
  python3 -I tools/nx2/sass_diff.py smoke template.cubin
  python3 -I tools/nx2/sass_diff.py generate template.cubin <dump dir> cases.bin
  EDEN_SASS_DIFF=cases.bin EDEN_SASS_DIFF_REPORT=report.txt build/bin/tests "[sass_diff]"

Use the host GPU's -arch (sm_86 or newer runs the Ampere encodings). Memory, texture, control
flow, special-register and constant-buffer instructions are left out, as are those touching
registers above R75, UR16 and up, or the uniform predicates. CUDA_BIN overrides the toolkit's
bin directory (nvdisasm).
"""
import ctypes
import os
import random
import re
import struct
import subprocess
import sys
import tempfile

CUDA_BIN = os.environ.get('CUDA_BIN', r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin'
                          if os.name == 'nt' else '/opt/cuda/bin')
NVDISASM = os.path.join(CUDA_BIN, 'nvdisasm.exe' if os.name == 'nt' else 'nvdisasm')

THREADS = 32
GROUPS = 2
SLOT_BYTES = 1024
OUTPUT = 512
GPRS = 80          # R0-R79 in words 0-79
PRED_BASE = 80     # P0-P6 in words 80-86 (staged in R100-R106)
UR_BASE = 88       # UR0-UR15 in words 88-103 (staged in R110-R125)
REGISTER_COUNT = 216

NOP = (0x00007918, 0, 0, 0x000fc000)
EXIT = (0x0000794d, 0, 0x03800000, 0x000fea00)
# Control words: wait on every scoreboard, stall 15; VAR also sets write barrier 0.
CTRL_FIXED = (0x3f << 20) | (7 << 17) | (7 << 14) | (15 << 9)
CTRL_VAR = (0x3f << 20) | (7 << 17) | (0 << 14) | (15 << 9)


def ctrl(inst, value):
    return (inst[0], inst[1], inst[2], (inst[3] & 0xc00001ff) | value)


# Encodings shared with the ampere_exec harness (verified there with nvdisasm).
def s2r(rd, special):
    return ctrl((0x00007919 | (rd << 16), 0, special << 8, 0), CTRL_VAR)


def mov_c0(rd, offset):
    return ctrl((0xff007624 | (rd << 16), offset << 6, 0x078e00ff, 0), CTRL_FIXED)


def mul_imm(rd, ra, imm):
    return ctrl((0x00007824 | (rd << 16) | (ra << 24), imm, 0x078e02ff, 0), CTRL_FIXED)


def add(rd, ra, rb):
    return ctrl((0x00007210 | (rd << 16) | (ra << 24), rb, 0x07ffe0ff, 0), CTRL_FIXED)


def ldg(rd, ra, offset):
    return ctrl((0x00007381 | (rd << 16) | (ra << 24), offset << 8, 0x001e8900, 0), CTRL_VAR)


def stg(ra, offset, rs):
    return ctrl((0x00007386 | (ra << 24), rs | (offset << 8), 0x0010a900, 0), CTRL_FIXED)


# ---------------------------------------------------------------------------------------------
# cubin handling

class Template:
    def __init__(self, path):
        self.data = bytearray(open(path, 'rb').read())
        t = self.data
        shoff, = struct.unpack_from('<Q', t, 0x28)
        shentsize, shnum, shstrndx = struct.unpack_from('<HHH', t, 0x3a)
        strtab, = struct.unpack_from('<Q', t, shoff + shstrndx * shentsize + 24)
        self.text_header = None
        self.info = []
        for i in range(shnum):
            base = shoff + i * shentsize
            name_off, = struct.unpack_from('<I', t, base)
            end = t.index(b'\0', strtab + name_off)
            name = bytes(t[strtab + name_off:end])
            if name.startswith(b'.text.'):
                self.text_header = base
            elif name.startswith(b'.nv.info'):
                self.info.append(base)
        assert self.text_header is not None
        self.text_offset, self.text_size = struct.unpack_from('<QQ', t, self.text_header + 24)

    def build(self, words, registers=REGISTER_COUNT):
        out = bytearray(self.data)
        slots = self.text_size // 16
        assert len(words) <= slots, 'program too long for the template'
        code = list(words) + [NOP] * (slots - len(words))
        for i, w in enumerate(code):
            struct.pack_into('<4I', out, self.text_offset + i * 16, *w)
        # Register count: sh_info's top byte and EIATTR_REGCOUNT (attribute 0x2f).
        info, = struct.unpack_from('<I', out, self.text_header + 44)
        struct.pack_into('<I', out, self.text_header + 44, (info & 0x00ffffff) | (registers << 24))
        for base in self.info:
            off, size = struct.unpack_from('<QQ', out, base + 24)
            pos = off
            while pos + 4 <= off + size:
                fmt, attr, length = struct.unpack_from('<BBH', out, pos)
                if fmt == 0x04:  # EIFMT_SVAL
                    if attr == 0x2f:
                        struct.pack_into('<I', out, pos + 8, registers)
                    pos += 4 + length
                elif fmt in (0x01,):  # EIFMT_NVAL
                    pos += 4
                else:  # EIFMT_HVAL and others: two-byte value in the length slot
                    pos += 4
        return bytes(out)


LINE = re.compile(r'^\s*/\*([0-9a-f]{4,5})\*/\s*(.*;)')


def disassemble(template, words):
    """Text for each instruction (None where nvdisasm refused it)."""
    out = [None] * len(words)

    def run(chunk):
        with tempfile.NamedTemporaryFile(suffix='.cubin', delete=False) as f:
            f.write(template.build(chunk + [EXIT]))
            path = f.name
        try:
            r = subprocess.run([NVDISASM, '-c', path], capture_output=True, text=True)
        finally:
            os.unlink(path)
        return r, [m.group(2).strip() for m in map(LINE.match, r.stdout.splitlines()) if m]

    for start in range(0, len(words), 256):
        chunk = words[start:start + 256]
        r, lines = run(chunk)
        if r.returncode == 0 and len(lines) >= len(chunk):
            out[start:start + len(chunk)] = lines[:len(chunk)]
            continue
        for j, w in enumerate(chunk):
            r, lines = run([w])
            out[start + j] = lines[0] if r.returncode == 0 and lines else None
    return out


def load_dump(path):
    data = open(path, 'rb').read()
    return [struct.unpack_from('<4I', data, i) for i in range(0, len(data) - 15, 16)]


# Helpers found in the dumps (see the 'templates' command), with their fields patched.
def r2ur(ur, r):
    return ctrl((0x000073c2 | (ur << 16) | (r << 24), 0, 0x000e0000, 0), CTRL_VAR)


def isetp_ne(p, r):
    return ctrl((0x0000720c | (r << 24), 0xff, (0x03f05270 & ~(7 << 17)) | (p << 17), 0), CTRL_FIXED)


def mov_ur(rd, ur):
    return ctrl((0x00007c02 | (rd << 16), ur, 0x08000f00, 0), CTRL_FIXED)


def sel_p(rd, p):
    return ctrl((0xff007807 | (rd << 16), 1, p << 23, 0), CTRL_FIXED)


def test_control(w):
    keep = 0xc00001ff | (7 << 14) | (7 << 17)  # encoding bits, write and read barriers
    return (w[0], w[1], w[2], (w[3] & keep) | (0x3f << 20) | (15 << 9))


def program(test, param_offset):
    p = [s2r(200, 0x25), s2r(201, 0x21), mul_imm(200, 200, THREADS), add(200, 200, 201),
         mul_imm(200, 200, SLOT_BYTES), mov_c0(202, param_offset), mov_c0(203, param_offset + 4),
         add(202, 202, 200)]
    p += [ldg(i, 202, 4 * i) for i in range(GPRS)]
    p += [ldg(100 + k, 202, 4 * (PRED_BASE + k)) for k in range(7)]
    p += [ldg(110 + k, 202, 4 * (UR_BASE + k)) for k in range(16)]
    p += [isetp_ne(k, 100 + k) for k in range(7)]
    p += [r2ur(k, 110 + k) for k in range(16)]
    p += [test_control(test)]
    p += [mov_ur(110 + k, k) for k in range(16)]
    p += [sel_p(100 + k, k) for k in range(7)]
    p += [stg(202, OUTPUT + 4 * i, i) for i in range(GPRS)]
    p += [stg(202, OUTPUT + 4 * (PRED_BASE + k), 100 + k) for k in range(7)]
    p += [stg(202, OUTPUT + 4 * (UR_BASE + k), 110 + k) for k in range(16)]
    p.append(EXIT)
    return p


ALLOWED = {
    'IMAD', 'IADD3', 'LOP3', 'SHF', 'PRMT', 'SEL', 'FSEL', 'ISETP', 'FSETP', 'IMNMX', 'FMNMX',
    'POPC', 'FLO', 'BREV', 'BMSK', 'SGXT', 'LEA', 'IABS', 'MOV', 'FADD', 'FMUL', 'FFMA', 'F2I',
    'I2F', 'I2FP', 'F2F', 'FRND', 'F2IP', 'VOTE', 'VOTEU', 'SHFL', 'REDUX', 'R2UR', 'UIADD3',
    'ULOP3', 'USHF', 'UMOV', 'ULEA', 'UFLO', 'UPOPC', 'UBREV', 'UPRMT', 'USEL', 'USGXT', 'UBMSK',
    'PLOP3', 'IMUL', 'ISCADD', 'HADD2', 'HFMA2', 'HMUL2', 'HSETP2', 'HMNMX2', 'FSET', 'ISET',
    'IDP', 'MUFU', 'P2R', 'R2P', 'UIMAD', 'UISETP', 'FSWZADD', 'IMNMX', 'UIMNMX', 'USHL',
    'USHR', 'IADD', 'IMUL', 'LOP', 'I2IP', 'F2FP',
}


def eligible(text):
    if text is None or '[' in text or 'SR_' in text or re.search(r'\bUP[0-6]\b', text):
        return False
    body = re.sub(r'^@!?U?P\w+\s+', '', text)
    if body.startswith('@'):
        return False
    if body.split(' ')[0].split('.')[0] not in ALLOWED:
        return False
    if any(int(r) > 75 for r in re.findall(r'(?<![U\w])R(\d+)', body)):
        return False
    if any(int(r) > 15 for r in re.findall(r'\bUR(\d+)', body)):
        return False
    return True


SPECIALS = [0, 1, 2, 0x3f800000, 0xbf800000, 0x80000000, 0x7fffffff, 0xffffffff, 0x7f800000,
            0xff800000, 0x7fc00000, 0x00800000, 0x007fffff, 0x10000, 0xffff, 0x8000, 0x80, 0xff,
            0x3f000000, 0x40000000, 31, 32, 33, 63, 64]


def value(rng):
    r = rng.random()
    if r < 0.25:
        return rng.randint(-40, 64) & 0xffffffff
    if r < 0.5:
        return rng.getrandbits(32)
    if r < 0.75:
        return struct.unpack('<I', struct.pack('<f', rng.uniform(-1000.0, 1000.0) if rng.random() < 0.5
                                               else rng.random()))[0]
    return rng.choice(SPECIALS)


def inputs(rng):
    lanes = GROUPS * THREADS
    uniform = [value(rng) for _ in range(16)]
    data = bytearray()
    for _ in range(lanes):
        slot = [value(rng) for _ in range(GPRS)]
        slot += [rng.getrandbits(1) for _ in range(7)] + [0]
        slot += uniform
        slot += [0] * (OUTPUT // 4 - len(slot))
        slot += [0xcdcdcdcd] * ((SLOT_BYTES - OUTPUT) // 4)
        data += struct.pack('<%dI' % len(slot), *slot)
    return bytes(data)


class Cuda:
    def __init__(self):
        self.lib = ctypes.WinDLL('nvcuda.dll') if os.name == 'nt' else ctypes.CDLL('libcuda.so.1')
        self.check(self.lib.cuInit(0), 'cuInit')
        self.device = ctypes.c_int()
        self.check(self.lib.cuDeviceGet(ctypes.byref(self.device), 0), 'cuDeviceGet')
        self.context = None
        self.open()

    def check(self, result, what):
        if result != 0:
            raise RuntimeError('%s failed: %d' % (what, result))

    def open(self):
        context = ctypes.c_void_p()
        self.check(self.lib.cuDevicePrimaryCtxRetain(ctypes.byref(context), self.device), 'retain')
        self.check(self.lib.cuCtxSetCurrent(context), 'set current')
        self.context = context

    def reset(self):
        self.lib.cuDevicePrimaryCtxRelease_v2(self.device)
        self.lib.cuDevicePrimaryCtxReset_v2(self.device)
        self.open()

    def run(self, cubin, data):
        lib = self.lib
        module = ctypes.c_void_p()
        self.check(lib.cuModuleLoadData(ctypes.byref(module), cubin), 'cuModuleLoadData')
        try:
            function = ctypes.c_void_p()
            self.check(lib.cuModuleGetFunction(ctypes.byref(function), module, b'k'), 'get function')
            pointer = ctypes.c_uint64()
            self.check(lib.cuMemAlloc_v2(ctypes.byref(pointer), ctypes.c_size_t(len(data) + 0x10000)),
                       'alloc')
            try:
                base = pointer.value
                if (base & 0xffffffff) + len(data) >= 1 << 32:
                    base += 0x10000 - (base & 0xffff)
                buffer = ctypes.create_string_buffer(data, len(data))
                self.check(lib.cuMemcpyHtoD_v2(ctypes.c_uint64(base), buffer, ctypes.c_size_t(len(data))),
                           'upload')
                argument = ctypes.c_uint64(base)
                params = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.byref(argument), ctypes.c_void_p))
                self.check(lib.cuLaunchKernel(function, GROUPS, 1, 1, THREADS, 1, 1, 0, None, params,
                                              None), 'launch')
                self.check(lib.cuCtxSynchronize(), 'synchronize')
                self.check(lib.cuMemcpyDtoH_v2(buffer, ctypes.c_uint64(base), ctypes.c_size_t(len(data))),
                           'download')
                return buffer.raw
            finally:
                lib.cuMemFree_v2(pointer)
        finally:
            lib.cuModuleUnload(module)


def main(template_path, dump_dir, out_path, limit):
    template = Template(template_path)
    candidates = {}
    for name in sorted(os.listdir(dump_dir)):
        words = load_dump(os.path.join(dump_dir, name))
        for w, text in zip(words, disassemble(template, words)):
            if eligible(text):
                candidates.setdefault((w[0], w[1], w[2], w[3] & 0xc00001ff), (w, text))
    print('%d eligible instructions' % len(candidates), file=sys.stderr)
    cuda = Cuda()
    rng = random.Random(1234)
    cases = []
    failed = 0
    for key in sorted(candidates)[:limit]:
        w, text = candidates[key]
        data = inputs(rng)
        try:
            result = cuda.run(template.build(program(w, 0x160)), data)
        except RuntimeError as error:
            failed += 1
            print('CUDA refused %s: %s' % (text, error), file=sys.stderr)
            cuda.reset()
            continue
        cases.append((text, program(w, HARNESS_STORAGE_OFFSET), data, result))
    with open(out_path, 'wb') as f:
        f.write(struct.pack('<4s6I', b'SDIF', 1, len(cases), THREADS, GROUPS, SLOT_BYTES, OUTPUT))
        for text, words, data, result in cases:
            encoded = text.encode()
            f.write(struct.pack('<I', len(encoded)) + encoded)
            f.write(struct.pack('<I', len(words)))
            for w in words:
                f.write(struct.pack('<4I', *w))
            f.write(data)
            f.write(result)
    print('%d cases written, %d refused by CUDA' % (len(cases), failed), file=sys.stderr)


HARNESS_STORAGE_OFFSET = 0x20  # Rig::StorageAddressOffset


def smoke(template_path):
    """A NOP between the prologue and epilogue must hand every register back unchanged."""
    template = Template(template_path)
    data = inputs(random.Random(1))
    result = Cuda().run(template.build(program(NOP, 0x160)), data)
    bad = 0
    for lane in range(GROUPS * THREADS):
        src = struct.unpack_from('<128I', data, lane * SLOT_BYTES)
        dst = struct.unpack_from('<128I', result, lane * SLOT_BYTES + OUTPUT)
        bad += sum(src[i] != dst[i] for i in list(range(GPRS)) + [UR_BASE + k for k in range(16)])
        bad += sum(dst[PRED_BASE + k] != (0 if src[PRED_BASE + k] else 1) for k in range(7))
    print('smoke: %d mismatching words' % bad)
    return bad == 0


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('smoke', help='check the CUDA prologue/epilogue round trip')
    check.add_argument('template')
    generate = commands.add_parser('generate', help='write a case file from dumped programs')
    generate.add_argument('template')
    generate.add_argument('dump_dir')
    generate.add_argument('out')
    generate.add_argument('--limit', type=int, default=1 << 30)
    args = parser.parse_args()
    if args.command == 'smoke':
        sys.exit(0 if smoke(args.template) else 1)
    main(args.template, args.dump_dir, args.out, args.limit)
