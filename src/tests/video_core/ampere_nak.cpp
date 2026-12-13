// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Encodings Mesa NAK (homebrew on NVK) emits that NVN's compiler does not: each must pass the
// native Ampere frontend's analysis and translate.

#include <algorithm>
#include <array>
#include <exception>
#include <span>
#include <string>
#include <vector>
#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ampere/control_flow.h"
#include "shader_recompiler/frontend/ampere/instruction.h"
#include "shader_recompiler/frontend/ampere/translate_program.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/object_pool.h"
#include "shader_recompiler/program_header.h"

namespace {
using Shader::Ampere::AnalyzeProgram;
using Shader::Ampere::Instruction;

constexpr Instruction EXIT{{0x0000794d, 0, 0x03800000, 0}};

class NakEnv final : public Shader::Environment {
public:
    NakEnv() {
        stage = Shader::Stage::Compute;
        start_address = sizeof(Shader::ProgramHeader);
    }
    u64 ReadInstruction(u32) override { return 0; }
    bool IsNativeProgram() const override { return true; }
    u32 ReadCbufValue(u32, u32) override { return 0; }
    Shader::TextureType ReadTextureType(u32) override { return Shader::TextureType::Color2D; }
    Shader::TexturePixelFormat ReadTexturePixelFormat(u32) override {
        return Shader::TexturePixelFormat::A8B8G8R8_UNORM;
    }
    bool IsTexturePixelFormatInteger(u32) override { return false; }
    u32 ReadViewportTransformState() override { return 1; }
    u32 TextureBoundBuffer() const override { return 2; }
    u32 LocalMemorySize() const override { return 0x100; }
    u32 SharedMemorySize() const override { return 0x100; }
    std::array<u32, 3> WorkgroupSize() const override { return {32, 1, 1}; }
    bool HasHLEMacroState() const override { return false; }
    std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32, u32) override {
        return std::nullopt;
    }
    void Dump(u64, u64) override {}
};

struct Pools {
    Shader::ObjectPool<Shader::IR::Inst> inst;
    Shader::ObjectPool<Shader::IR::Block> block;
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow;
};

Shader::IR::Program Translate(Pools& pools, std::span<const Instruction> code,
                              const Shader::Ampere::ProgramAnalysis& analysis) {
    NakEnv env;
    Shader::HostTranslateInfo host{};
    host.support_int64 = true;
    host.min_ssbo_alignment = 16;
    auto program = Shader::Ampere::TranslateProgram(pools.inst, pools.block, pools.flow, env, code,
                                                    {}, analysis.uses_async_copy,
                                                    &analysis.branch_targets, host);
    Shader::Optimization::VerificationPass(program);
    return program;
}

std::string Try(std::span<const Instruction> code) {
    const auto analysis = AnalyzeProgram(code);
    if (!analysis) {
        return "analysis: " + std::string{analysis.error};
    }
    try {
        Pools pools;
        (void)Translate(pools, code, analysis);
    } catch (const std::exception& e) {
        return std::string{"translate: "} + e.what();
    }
    return {};
}

struct Case {
    const char* name;
    Instruction instruction;
};

TEST_CASE("Ampere frontend accepts Mesa NAK encodings", "[ampere]") {
    const std::array cases{
        Case{"TLD.LL no scalar bit", {{0x04067b66, 0x20400000, 0x059e0f02, 0x00be0400}}},
        Case{"TLD.LL 2D level0 no scalar", {{0x04067b66, 0x20400000, 0x009e0f02, 0x00be0400}}},
        Case{"F2F.F32.F16", {{0x00027304, 0x00000002, 0x00101000, 0x000e0200}}},
        Case{"F2F.F32.F16 H1", {{0x00017304, 0x10000001, 0x00101000, 0x001e0200}}},
        Case{"F2F.F16.F32 cx[1][0x2c] (Chromium NX)",
             {{0x00057b04, 0x00400b00, 0x00200800, 0x000f4200}}},
        Case{"TLD.MS ARRAY_2D (Chromium NX)", {{0x04087b66, 0xa0400100, 0x049e4f02, 0x00604400}}},
        Case{"SHF.R.W.U32.HI imm", {{0xff037819, 0x00000008, 0x00011e01, 0x000fc200}}},
        Case{"SHF.L.W.S32 imm", {{0x01037819, 0x00000008, 0x00000cff, 0x000fc200}}},
        Case{"SHF.L.W.U64 imm", {{0x46497819, 0x00000004, 0x00000aff, 0x000fc600}}},
        Case{"F2I.FTZ.TRUNC no NTZ", {{0x00017305, 0x00000001, 0x0021d100, 0x000e0200}}},
        Case{"F2I.S16.TRUNC no NTZ", {{0x00017305, 0x00000001, 0x0021c900, 0x008ec200}}},
        Case{"F2I.U32 no NTZ", {{0x00007305, 0x00000000, 0x0021d000, 0x000fe200}}},
        Case{"I2F.F32.U32", {{0x00047306, 0x00000004, 0x00201000, 0x002e0200}}},
        Case{"FMUL.DNZ", {{0x01017220, 0x00000003, 0x004010ff, 0x000fc200}}},
        Case{"USHF.R.W.S32.HI", {{0x3f017899, 0x00000008, 0x08011c00, 0x000fc200}}},
        Case{"BMOV.32.CLEAR", {{0x00ff7355, 0x00000000, 0x00100000, 0x000fc200}}},
        Case{"IMAD imm P0 carry", {{0x00007824, 0x000000b0, 0x000e00ff, 0x001fc800}}},
        Case{"UIMAD imm", {{0x000078a4, 0x00000150, 0x080e0001, 0x001fc600}}},
        Case{"IMAD.WIDE.U32 imm", {{0x00027825, 0xaaaaaaab, 0x000e00ff, 0x001fca00}}},
        Case{"IMAD cbuf", {{0x02027a24, 0x00000300, 0x000e0003, 0x000fca00}}},
        Case{"USHF.L.W.I32 imm", {{0x00007899, 0x00000002, 0x08000c3f, 0x001fc800}}},
        Case{"SHF.L.W.I32 reg", {{0x15157219, 0x0000000f, 0x00000cff, 0x000fc800}}},
        Case{"USHF.L.W.I32 reg", {{0x06017299, 0x00000001, 0x08000c3f, 0x001fd200}}},
        Case{"SHF.R.W.U32.HI reg,imm", {{0xff007419, 0x00000e58, 0x00011e00, 0x000fc800}}},
        Case{"SHF.R.W.S32.HI reg,imm", {{0xff3b7419, 0x00000010, 0x00011c39, 0x000fc800}}},
        Case{"SHF.R.W.U64 imm hi", {{0x08007419, 0x06174253, 0x00001a00, 0x000fc200}}},
        Case{"FSWZADD.FTZ", {{0x01017822, 0x00000066, 0x00010000, 0x001fc200}}},
        Case{"I2F.F32.S32 UR", {{0x00007d06, 0x00000001, 0x08201400, 0x000e0400}}},
        // hololive Dreams (Unity on OunceVK)
        Case{"F2I.S32.F16.TRUNC H1 no NTZ", {{0x003b7305, 0x1000003c, 0x0010d000, 0x00228200}}},
        Case{"SHF.R.W.U32.HI reg,cbuf", {{0xff157619, 0x0040c000, 0x00011e14, 0x001fc800}}},
        Case{"SHF.R.W.U32.HI reg,cbuf bank 2", {{0xff1e7619, 0x0080cc00, 0x00011e1d, 0x001fc800}}},
        Case{"F2F.F32.F16 UR H1", {{0x001d7d04, 0x10000004, 0x08101000, 0x002e4200}}},
        Case{"F2I.F16 UR H1", {{0x00337d05, 0x10000004, 0x0810d000, 0x004e0200}}},
        Case{"F2I.F16 UR3 H1", {{0x00347d05, 0x10000003, 0x0810d000, 0x002e4200}}},
        Case{"I2F.F32.S32 cbuf", {{0x00027b06, 0x00800100, 0x00201400, 0x000e8200}}},
        Case{"LDG.E.128 [R.64+URZ]", {{0x2c307981, 0x0000003f, 0x0c1e8d00, 0x00004400}}},
        Case{"LDG !P0 load pred", {{0x04007981, 0x0000003f, 0x0c1ee90f, 0x000fe200}}},
        Case{"STG.E [R.64+URZ]", {{0x02007986, 0x00000000, 0x0c10eb3f, 0x0011c400}}},
        Case{"TLD.B.LZ 2D handle", {{0x02027367, 0x28000004, 0x049e0d04, 0x001e0200}}},
        Case{"TLD4.B.A 2D handle", {{0x02067364, 0x28000000, 0x059e0f04, 0x000e0400}}},
        Case{"SULD.P 2D handle", {{0x10057998, 0x60000000, 0x001ee10c, 0x000e0200}}},
        Case{"SUST.P 2D handle", {{0x0400799c, 0x60000003, 0x0010e102, 0x00c1c400}}},
        Case{"SUATOM.ADD 2D", {{0x08057394, 0x60000005, 0x001ee006, 0x000e0400}}},
        Case{"SURED.MAX 2D", {{0x0aff73a0, 0x60000002, 0x011ee004, 0x0001c400}}},
        Case{"ULDC cx[UR0]", {{0x00027ab9, 0x00000000, 0x08000800, 0x003e0200}}},
        Case{"ISETP cx[UR0]", {{0x01007a0c, 0x00000100, 0x0bf01070, 0x018fc200}}},
        Case{"BMSK.W", {{0xff0e721b, 0x00000008, 0x00000800, 0x000fc200}}},
        Case{"RED.E.OR [R.64+URZ]", {{0x04ff098e, 0x00000008, 0x0f10e13f, 0x0003c200}}},
        Case{"@P1 ATOMG.E.ADD", {{0x080519a8, 0x00000c05, 0x081ee17f, 0x000e0400}}},
        Case{"TLD.LZ.AOFFI ARRAY_2D", {{0x08107b66, 0xa0400005, 0x009e1f0e, 0x00008200}}},
        Case{"ULDC c[0x1c]", {{0x00007ab9, 0x07000200, 0x00000800, 0x000e4200}}},
        Case{"ULDC c[0x1b]", {{0x00017ab9, 0x06c00200, 0x00000800, 0x000e8400}}},
        Case{"LDC cx[UR0][R0+]", {{0x00197582, 0x00004300, 0x08000800, 0x000e4400}}},
        Case{"LDC.64 cx[UR0][R0+]", {{0x00247582, 0x00004600, 0x08000a00, 0x000e0200}}},
        Case{"STL.128 [URZ+0x10]", {{0xff007987, 0x00001020, 0x08100c3f, 0x0005c400}}},
        Case{"STL.64 [URZ]", {{0xff007987, 0x00000016, 0x08100a3f, 0x0005c200}}},
        Case{"STL [R4+UR2+8]", {{0x04007987, 0x00000808, 0x08100802, 0x0005c200}}},
        Case{"LDL [R31+URZ-4]", {{0x1f217983, 0xfffffc3f, 0x08100800, 0x000e0400}}},
        Case{"LDL.64 [R31+URZ-4]", {{0x1f0c7983, 0xfffffc3f, 0x08100a00, 0x000e0400}}},
        Case{"USHF.R.W.U64 imm", {{0x04007499, 0x0000346c, 0x08001a00, 0x000fc800}}},
        Case{"@UP0 USHF.R.W.U64", {{0x04000499, 0x0000346c, 0x08001a00, 0x000fc800}}},
        Case{"USHF.R.S32.HI", {{0x3f027499, 0x00000010, 0x08011401, 0x000fc800}}},
        Case{"USHF.R.U32.HI", {{0x3f027499, 0x00000010, 0x08011601, 0x000fc800}}},
        Case{"FRND.FTZ.FLOOR UR", {{0x00017d07, 0x00000006, 0x08215000, 0x000e0200}}},
        // P.T.'s compute passes: I2F.F32.S32 of a cx[] word.
        Case{"I2F.F32.S32 cx[UR6][0x4]", {{0x000a7b06, 0x00000106, 0x08201400, 0x00ce8200}}},
        Case{"I2F.F32.S32 cx[UR0][0x14]", {{0x00037b06, 0x00000500, 0x08201400, 0x000e4200}}},
    };
    for (const Case& c : cases) {
        INFO(c.name);
        CHECK(Try(std::array{c.instruction, EXIT}) == "");
    }

    // Programs: BRA on a uniform predicate, a NAK loop latch after EXIT, a back-edge ending.
    const std::array<Instruction, 3> bra_u{{
        {{0x08007547, 0x00000011, 0x0b800000, 0x001fc200}},
        EXIT,
        EXIT,
    }};
    const std::array<Instruction, 7> latch{{
        {{0x0f117810, 0xffffffff, 0x07ffe0ff, 0x000fc800}},
        {{0x0f00780c, 0x00000020, 0x03f41070, 0x000fda00}},
        {{0x00002947, 0x00000020, 0x03800000, 0x000fc200}},
        {{0x00007886, 0x00000000, 0x038e0100, 0x000fc400}},
        EXIT,
        {{0x00007947, 0xffffffa0, 0x0383ffff, 0x000fc200}},
        EXIT,
    }};
    const std::array<Instruction, 3> back_edge{{
        {{0x00007947, 0x00000010, 0x03800000, 0x000fc200}},
        EXIT,
        {{0x00007947, 0xffffffe0, 0x0383ffff, 0x000fc200}},
    }};
    for (const auto& [name, code] :
         {std::pair{"@!UP0 BRA.U", std::span<const Instruction>{bra_u}},
          std::pair{"NAK latch after EXIT", std::span<const Instruction>{latch}},
          std::pair{"back-edge ending", std::span<const Instruction>{back_edge}}}) {
        INFO(name);
        CHECK(Try(code) == "");
    }
}

} // namespace

namespace {

TEST_CASE("Ampere cx[] reads bind the constant buffer word holding the handle",
          "[ampere]") {
    // ULDC.64 UR4, c[0x0][0x210]; ULDC UR6, cx[UR4][0x8]; MOV R0, UR6; STS [RZ], R0; EXIT
    const std::array<Instruction, 5> code{{
        {{0x00047ab9, 0x00008400, 0x00000a00, 0x000e2200}},
        {{0x04067ab9, 0x00000200, 0x08000800, 0x000e2200}},
        {{0x00007c02, 0x00000006, 0x08000f00, 0x000fe200}},
        {{0xff007388, 0x00000000, 0x00000800, 0x000fe200}},
        EXIT,
    }};
    const auto analysis = AnalyzeProgram(code);
    INFO(analysis.error);
    REQUIRE(static_cast<bool>(analysis));
    Pools pools;
    const auto program = Translate(pools, code, analysis);
    const auto& buffers = program.info.storage_buffers_descriptors;
    CHECK(std::ranges::any_of(buffers, [](const Shader::StorageBufferDescriptor& desc) {
        return desc.cbuf_index == 0U && desc.cbuf_offset == 0x210U && !desc.is_written;
    }));
}

} // namespace

namespace {

TEST_CASE("Ampere cx[] ALU operands read through the handle", "[ampere]") {
    // ULDC.64 UR6, c[0x0][0x210]; I2F.F32.S32 R10, cx[UR6][0x4]; STS [RZ], R10; EXIT
    const std::array<Instruction, 4> code{{
        {{0x00067ab9, 0x00008400, 0x00000a00, 0x000e2200}},
        {{0x000a7b06, 0x00000106, 0x08201400, 0x00ce8200}},
        {{0xff007388, 0x0000000a, 0x00000800, 0x000fe200}},
        EXIT,
    }};
    const auto analysis = AnalyzeProgram(code);
    INFO(analysis.error);
    REQUIRE(static_cast<bool>(analysis));
    Pools pools;
    const auto program = Translate(pools, code, analysis);
    const auto& buffers = program.info.storage_buffers_descriptors;
    CHECK(std::ranges::any_of(buffers, [](const Shader::StorageBufferDescriptor& desc) {
        return desc.cbuf_index == 0U && desc.cbuf_offset == 0x210U;
    }));
    // The operand must not fall back to the bound c[0] form.
    for (const auto* block : program.blocks) {
        for (const auto& inst : block->Instructions()) {
            const bool cbuf_read = inst.GetOpcode() == Shader::IR::Opcode::GetCbufU32 ||
                                   inst.GetOpcode() == Shader::IR::Opcode::GetCbufF32;
            CHECK_FALSE((cbuf_read && inst.Arg(1).IsImmediate() && inst.Arg(1).U32() == 4U));
        }
    }
}

} // namespace

namespace {

TEST_CASE("Ampere SHF.L low word stays a 32-bit shift", "[ampere]") {
    // P.T. post passes index NVK descriptors with push.x << 2: a 64-bit funnel shift there makes
    // the texture handle uncomputable per draw (stopped at Void) and samples descriptor 0.
    // ULDC UR0, c[0x1f][0x0]; USHF.L.W.S32 UR0, UR0, 0x2, URZ; MOV R0, UR0; STS [RZ], R0; EXIT
    const std::array<Instruction, 5> code{{
        {{0x00007ab9, 0x07c00000, 0x00000800, 0x000e0400}},
        {{0x00007899, 0x00000002, 0x08000c3f, 0x001fcc00}},
        {{0x00007c02, 0x00000000, 0x08000f00, 0x000fca00}},
        {{0xff007388, 0x00000000, 0x00000800, 0x000fe200}},
        EXIT,
    }};
    const auto analysis = AnalyzeProgram(code);
    INFO(analysis.error);
    REQUIRE(static_cast<bool>(analysis));
    Pools pools;
    const auto program = Translate(pools, code, analysis);
    bool shifted_32 = false;
    for (const auto* block : program.blocks) {
        for (const auto& inst : block->Instructions()) {
            CHECK(inst.GetOpcode() != Shader::IR::Opcode::ShiftLeftLogical64);
            CHECK(inst.GetOpcode() != Shader::IR::Opcode::PackUint2x32);
            shifted_32 |= inst.GetOpcode() == Shader::IR::Opcode::ShiftLeftLogical32;
        }
    }
    CHECK(shifted_32);
}

} // namespace

namespace {

TEST_CASE("Ampere indexed LDC offsets are signed", "[ampere]") {
    // ounce-rt's palette[id - 2]: IMAD.U32 R43, R43, 0xc, RZ; LDC R47, c[0x1][R43+-0x18];
    // STS [RZ], R47; EXIT. Read as +0xffe8 the load missed the palette and the spheres went grey.
    const std::array<Instruction, 4> code{{
        {{0x2b2b7824, 0x0000000c, 0x000e00ff, 0x000fc800}},
        {{0x2b2f7b82, 0x007ffa00, 0x00000800, 0x0004c200}},
        {{0xff007388, 0x0000002f, 0x00000800, 0x000fe200}},
        EXIT,
    }};
    const auto analysis = AnalyzeProgram(code);
    INFO(analysis.error);
    REQUIRE(static_cast<bool>(analysis));
    Pools pools;
    const auto program = Translate(pools, code, analysis);
    bool negative = false;
    for (const auto* block : program.blocks) {
        for (const auto& inst : block->Instructions()) {
            if (inst.GetOpcode() != Shader::IR::Opcode::IAdd32) {
                continue;
            }
            for (size_t arg = 0; arg < 2; ++arg) {
                if (inst.Arg(arg).IsImmediate()) {
                    CHECK(inst.Arg(arg).U32() != 0xffe8U);
                    negative |= inst.Arg(arg).U32() == 0xffffffe8U;
                }
            }
        }
    }
    CHECK(negative);
}

} // namespace

namespace {

class RootTableEnv final : public Shader::Environment {
public:
    explicit RootTableEnv(bool homebrew) {
        stage = Shader::Stage::VertexB;
        native_homebrew = homebrew;
    }
    u64 ReadInstruction(u32) override { return 0; }
    u32 ReadCbufValue(u32, u32) override { return 0; }
    Shader::TextureType ReadTextureType(u32) override { return Shader::TextureType::Color2D; }
    Shader::TexturePixelFormat ReadTexturePixelFormat(u32) override {
        return Shader::TexturePixelFormat::A8B8G8R8_UNORM;
    }
    bool IsTexturePixelFormatInteger(u32) override { return false; }
    u32 ReadViewportTransformState() override { return 1; }
    u32 TextureBoundBuffer() const override { return 2; }
    u32 LocalMemorySize() const override { return 0; }
    u32 SharedMemorySize() const override { return 0; }
    std::array<u32, 3> WorkgroupSize() const override { return {1, 1, 1}; }
    bool HasHLEMacroState() const override { return false; }
    std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32, u32) override {
        return std::nullopt;
    }
    void Dump(u64, u64) override {}
};

/// Runs BlitConstantsPass on InstanceId + c[24][0x4] (bank 17 once packed) and reports whether
/// the root table read survived.
bool KeepsBaseInstanceRead(bool homebrew) {
    namespace IR = Shader::IR;
    Shader::ObjectPool<IR::Inst> inst_pool;
    Shader::ObjectPool<IR::Block> block_pool;
    IR::Program program;
    program.stage = Shader::Stage::VertexB;
    IR::Block* const block = block_pool.Create(inst_pool);
    program.blocks.push_back(block);
    program.post_order_blocks.push_back(block);
    IR::IREmitter ir{*block};
    const IR::U32 base_instance = ir.GetCbuf(ir.Imm32(17U), ir.Imm32(4U));
    const IR::U32 instance = ir.IAdd(ir.GetAttributeU32(IR::Attribute::InstanceId), base_instance);
    ir.SetAttribute(IR::Attribute::Generic0X, ir.BitCast<IR::F32>(instance), ir.Imm32(0U));
    RootTableEnv env{homebrew};
    Shader::Optimization::BlitConstantsPass(env, program);
    for (const auto& inst : block->Instructions()) {
        if (inst.GetOpcode() == IR::Opcode::GetCbufU32 && inst.Arg(0).U32() == 17U &&
            inst.Arg(1).U32() == 4U) {
            return true;
        }
    }
    return false;
}

TEST_CASE("Homebrew root table 0 reads are not blit constants", "[ampere]") {
    // NVN's blit block holds the texel height at 0x4; under NVK it is the base instance
    // (hololive Dreams' instanced static meshes lost every transform to 1/height).
    CHECK_FALSE(KeepsBaseInstanceRead(false));
    CHECK(KeepsBaseInstanceRead(true));
}

} // namespace
