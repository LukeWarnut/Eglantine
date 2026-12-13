// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "shader_recompiler/frontend/ampere/translate/impl/impl.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/common_funcs.h"

namespace Shader::Ampere {
namespace {

[[nodiscard]] IR::U32 SafeShiftLeft32(IR::IREmitter& ir, const IR::U32& base, const IR::U32& shift,
                                      bool wrap) {
    if (wrap) {
        return ir.ShiftLeftLogical(base, ir.BitwiseAnd(shift, ir.Imm32(31U)));
    }
    const IR::U1 is_safe = ir.ILessThan(shift, ir.Imm32(32U), false);
    return IR::U32{ir.Select(is_safe, ir.ShiftLeftLogical(base, shift), ir.Imm32(0U))};
}

[[nodiscard]] IR::U32 SafeShiftRight32(IR::IREmitter& ir, const IR::U32& base, const IR::U32& shift,
                                       bool is_signed, bool wrap) {
    const IR::U32 safe_shift = wrap ? ir.BitwiseAnd(shift, ir.Imm32(31U)) : shift;
    const IR::U32 shifted = is_signed ? IR::U32{ir.ShiftRightArithmetic(base, safe_shift)}
                                      : IR::U32{ir.ShiftRightLogical(base, safe_shift)};
    if (wrap) {
        return shifted;
    }
    const IR::U1 is_safe = ir.ILessThan(shift, ir.Imm32(32U), false);
    const IR::U32 clamped =
        is_signed ? IR::U32{ir.ShiftRightArithmetic(base, ir.Imm32(31U))} : ir.Imm32(0U);
    return IR::U32{ir.Select(is_safe, shifted, clamped)};
}

} // Anonymous namespace

void TranslatorVisitor::LOP3(const Instruction& insn) {
    const u32 opcode = insn.Bits(0, 12);
    const bool is_uniform = opcode == 0x292 || opcode == 0x892;
    const u32 dest = insn.Bits(16, 8);
    const u32 lut = insn.Bits(72, 8);
    const u32 pred_target = insn.Bits(81, 3);

    const IR::U32 a = is_uniform ? UR(insn.Bits(24, 8)) : R(insn.Bits(24, 8));
    const IR::U32 c = is_uniform ? UR(insn.Bits(64, 8)) : R(insn.Bits(64, 8));
    IR::U32 b;
    if (opcode == 0x812 || opcode == 0x892) {
        b = ir.Imm32(insn.words[1]);
    } else if (opcode == 0x292) {
        b = UR(insn.Bits(32, 8));
    } else {
        b = AluSourceU32(insn, 1);
    }

    const IR::U32 res = Maxwell::ApplyLUT(ir, a, b, c, lut);
    if (is_uniform) {
        UR(dest, res);
        SetUP(pred_target, ir.INotEqual(res, ir.Imm32(0U)));
    } else {
        R(dest, res);
        SetP(pred_target, ir.INotEqual(res, ir.Imm32(0U)));
    }
}

void TranslatorVisitor::SHF(const Instruction& insn) {
    const u32 opcode = insn.Bits(0, 12);
    const bool is_uniform = opcode == 0x299 || opcode == 0x499 || opcode == 0x899;
    const u32 zero_reg = is_uniform ? 63U : 255U;
    const u32 dest = insn.Bits(16, 8);
    const auto read_reg = [&](u32 reg) { return is_uniform ? UR(reg) : R(reg); };
    const auto write_reg = [&](u32 reg, const IR::U32& val) {
        is_uniform ? UR(reg, val) : R(reg, val);
    };

    const bool wrap = insn.Bits(75, 1) != 0;
    // 0x419/0x499 take the high word as an immediate, 0x619 from a constant buffer, and the shift
    // from Rc.
    const bool cbuf_high = opcode == 0x619;
    const bool imm_high = opcode == 0x419 || opcode == 0x499 || cbuf_high;
    const bool is_imm = opcode == 0x819 || opcode == 0x899;
    const u32 low_reg = insn.Bits(24, 8);
    const u32 high_reg = insn.Bits(64, 8);
    const bool right = insn.Bits(76, 1) != 0;
    const bool high_result = insn.Bits(80, 1) != 0;
    const u32 data_type = insn.Bits(73, 2); // 1=U64, 2=S64, 3=U32
    const bool is_signed = data_type == 2U;
    const bool low_zero = low_reg == zero_reg;
    const bool high_zero = cbuf_high  ? false
                           : imm_high ? insn.words[1] == 0U
                                      : high_reg == zero_reg;

    const IR::U32 low_val = read_reg(low_reg);
    const IR::U32 high_val = cbuf_high  ? ReadCbuf32(insn)
                             : imm_high ? ir.Imm32(insn.words[1])
                                        : read_reg(high_reg);
    const IR::U32 shift = is_imm            ? ir.Imm32(insn.words[1])
                          : imm_high        ? read_reg(high_reg)
                          : opcode == 0xa19 ? ReadCbuf32(insn)
                          : opcode == 0xc19 ? UR(insn.Bits(32, 8))
                                            : read_reg(insn.Bits(32, 8));

    // Fast 32-bit single-word paths when the unused half is RZ/URZ
    if (data_type == 3U && !high_result && high_zero) {
        write_reg(dest, right ? SafeShiftRight32(ir, low_val, shift, false, wrap)
                              : SafeShiftLeft32(ir, low_val, shift, wrap));
        return;
    }
    if ((data_type == 3U || is_signed) && high_result && right && low_zero) {
        write_reg(dest, SafeShiftRight32(ir, high_val, shift, is_signed, wrap));
        return;
    }
    if (data_type == 3U && high_result && !right && low_zero) {
        write_reg(dest, SafeShiftLeft32(ir, high_val, shift, wrap));
        return;
    }
    if (!high_result && right && high_zero) {
        write_reg(dest, SafeShiftRight32(ir, low_val, shift, false, wrap));
        return;
    }
    const bool is_u32 = data_type == 3U;
    if (!high_result && !right) {
        // The low word of a left funnel shift takes no bits from the high word. Kept 32-bit so
        // texture handles indexed this way (NVK: push index << 2) stay computable per draw.
        const IR::U32 amount = wrap && !is_u32 ? ir.BitwiseAnd(shift, ir.Imm32(63U)) : shift;
        write_reg(dest, SafeShiftLeft32(ir, low_val, amount, wrap && is_u32));
        return;
    }

    // General 64-bit funnel shift over (high:low)
    const IR::U64 packed = ir.PackUint2x32(ir.CompositeConstruct(low_val, high_val));
    const IR::U32 safe_shift = wrap ? ir.BitwiseAnd(shift, ir.Imm32(is_u32 ? 31U : 63U))
                                    : ir.UMin(shift, ir.Imm32(is_u32 ? 32U : 63U));
    const IR::U64 shifted = !right      ? ir.ShiftLeftLogical(packed, safe_shift)
                            : is_signed ? ir.ShiftRightArithmetic(packed, safe_shift)
                                        : ir.ShiftRightLogical(packed, safe_shift);
    const IR::Value unpacked = ir.UnpackUint2x32(shifted);
    write_reg(dest, IR::U32{ir.CompositeExtract(unpacked, high_result ? 1U : 0U)});
}

void TranslatorVisitor::BMSK(const Instruction& insn) {
    const IR::U32 position = R(insn.Bits(24, 8));
    const IR::U32 width = AluSourceU32(insn, 1);
    const IR::U32 ones = ir.Imm32(0xffffffffU);
    if (insn.Bits(75, 1) != 0U) {
        // .W wraps position and width to 0-31.
        const IR::U32 field = ir.BitwiseNot(SafeShiftLeft32(ir, ones, width, true));
        R(insn.Bits(16, 8), SafeShiftLeft32(ir, field, position, true));
        return;
    }
    // Clamp: a width of 32 or more fills every bit, a position of 32 or more gives zero.
    const IR::U32 field = ir.BitwiseNot(SafeShiftLeft32(ir, ones, width, false));
    R(insn.Bits(16, 8), SafeShiftLeft32(ir, field, position, false));
}

void TranslatorVisitor::SGXT(const Instruction& insn) {
    const u32 dest = insn.Bits(16, 8);
    const u32 count = insn.words[1];
    const bool is_signed = insn.Bits(73, 1) != 0;
    const IR::U32 src = R(insn.Bits(24, 8));
    if (count == 0U) {
        R(dest, ir.Imm32(0U));
    } else if (count >= 32U) {
        R(dest, src);
    } else {
        R(dest, ir.BitFieldExtract(src, ir.Imm32(0U), ir.Imm32(count), is_signed));
    }
}

void TranslatorVisitor::PRMT(const Instruction& insn) {
    const bool is_uniform = insn.Bits(0, 12) == 0x896;
    const u32 dest = insn.Bits(16, 8);
    const IR::U32 a = is_uniform ? UR(insn.Bits(24, 8)) : R(insn.Bits(24, 8));
    const IR::U32 c = is_uniform ? UR(insn.Bits(64, 8)) : R(insn.Bits(64, 8));
    const u32 sel = insn.words[1] & 0xffffU;

    const auto write_dst = [&](const IR::U32& val) { is_uniform ? UR(dest, val) : R(dest, val); };

    if (sel == 0x5410U) {
        write_dst(ir.BitFieldInsert(a, c, ir.Imm32(16U), ir.Imm32(16U)));
        return;
    }
    if (sel == 0x5432U) {
        write_dst(ir.BitFieldInsert(ir.ShiftRightLogical(a, ir.Imm32(16U)), c, ir.Imm32(16U),
                                    ir.Imm32(16U)));
        return;
    }
    if (sel == 0x7610U) {
        write_dst(ir.BitFieldInsert(c, a, ir.Imm32(0U), ir.Imm32(16U)));
        return;
    }
    if (sel == 0x7632U) {
        write_dst(ir.BitFieldInsert(c, ir.ShiftRightLogical(a, ir.Imm32(16U)), ir.Imm32(0U),
                                    ir.Imm32(16U)));
        return;
    }

    IR::U32 result = ir.Imm32(0U);
    for (u32 i = 0; i < 4U; ++i) {
        const u32 nib = (sel >> (i * 4U)) & 0xfU;
        const IR::U32 source = (nib & 4U) != 0 ? c : a;
        const u32 pos = (nib & 3U) * 8U;
        const IR::U32 byte_val =
            (nib & 8U) != 0
                ? ir.BitFieldExtract(source, ir.Imm32(pos + 7U), ir.Imm32(1U), true)
                : ir.BitFieldExtract(source, ir.Imm32(pos), ir.Imm32(8U), false);
        result = ir.BitFieldInsert(result, byte_val, ir.Imm32(i * 8U), ir.Imm32(8U));
    }
    write_dst(result);
}

void TranslatorVisitor::FLO(const Instruction& insn) {
    const u32 opcode = insn.Bits(0, 12);
    const bool is_uniform = opcode == 0x2bd;
    const u32 dest = insn.Bits(16, 8);
    IR::U32 src = is_uniform ? UR(insn.Bits(32, 8)) : AluSourceU32(insn, 1);
    if (!is_uniform && insn.Bits(63, 1)) {
        src = ir.BitwiseNot(src);
    }
    const bool is_signed = !is_uniform && insn.Bits(73, 1);
    IR::U32 res = is_signed ? ir.FindSMsb(src) : ir.FindUMsb(src);
    if (insn.Bits(74, 1)) {
        const IR::U1 not_found = ir.IEqual(res, ir.Imm32(-1));
        res = IR::U32{ir.Select(not_found, res, ir.BitwiseXor(res, ir.Imm32(31U)))};
    }
    is_uniform ? UR(dest, res) : R(dest, res);
}

void TranslatorVisitor::POPC(const Instruction& insn) {
    const u32 opcode = insn.Bits(0, 12);
    const bool is_uniform = opcode == 0x2bf;
    const u32 dest = insn.Bits(16, 8);
    IR::U32 src = is_uniform ? UR(insn.Bits(32, 8)) : AluSourceU32(insn, 1);
    if (insn.Bits(63, 1)) {
        src = ir.BitwiseNot(src);
    }
    const IR::U32 count = ir.BitCount(src);
    is_uniform ? UR(dest, count) : R(dest, count);
}

void TranslatorVisitor::BREV(const Instruction& insn) {
    const u32 opcode = insn.Bits(0, 12);
    const bool is_uniform = opcode == 0x2be;
    const u32 dest = insn.Bits(16, 8);
    const IR::U32 src = is_uniform ? UR(insn.Bits(32, 8)) : R(insn.words[1]);
    const IR::U32 rev = ir.BitReverse(src);
    is_uniform ? UR(dest, rev) : R(dest, rev);
}

} // namespace Shader::Ampere
