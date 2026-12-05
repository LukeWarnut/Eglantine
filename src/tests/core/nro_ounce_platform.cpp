// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstddef>
#include <cstring>
#include <memory>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/common_funcs.h"
#include "common/common_types.h"
#include "core/file_sys/vfs/vfs_vector.h"
#include "core/loader/loader.h"
#include "core/loader/nro.h"

namespace {
constexpr std::size_t Mod0Offset = 0xf0;

void Put32(std::vector<u8>& image, std::size_t offset, u32 value) {
    std::memcpy(image.data() + offset, &value, sizeof(value));
}

/// The start of an NRO as devkitPro's crt0 lays it out: the NRO header, MOD0 at 0xf0, then
/// libnx's LNY0..LNY2 blocks and, from libounce, its OUN0 block.
std::vector<u8> MakeNro(bool ounce, u32 platform) {
    std::vector<u8> image(0x1000);
    Put32(image, 0x4, static_cast<u32>(Mod0Offset));
    Put32(image, 0x10, Common::MakeMagic('N', 'R', 'O', '0'));
    Put32(image, Mod0Offset, Common::MakeMagic('M', 'O', 'D', '0'));
    std::size_t block = Mod0Offset + 0x1c;
    for (const char index : {'0', '1', '2'}) {
        Put32(image, block, Common::MakeMagic('L', 'N', 'Y', index));
        block += 12;
    }
    if (ounce) {
        Put32(image, block, Common::MakeMagic('O', 'U', 'N', '0'));
        Put32(image, block + 4, platform);
        Put32(image, block + 8, 1);
    } else {
        // libnx's crt0 code follows: an ADR whose encoding reads as "OUN0" must not count.
        Put32(image, block, 0xd503201f);
        Put32(image, block + 12, Common::MakeMagic('O', 'U', 'N', '0'));
        Put32(image, block + 16, 2);
    }
    return image;
}

FileSys::VirtualFile AsFile(std::vector<u8> image) {
    return std::make_shared<FileSys::VectorVfsFile>(std::move(image), "test.nro");
}
} // namespace

TEST_CASE("NRO libounce platform record", "[loader]") {
    using Loader::AppLoader_NRO;
    REQUIRE(AppLoader_NRO::ReadOuncePlatform(AsFile(MakeNro(true, 2))) == 2);
    REQUIRE(AppLoader_NRO::ReadOuncePlatform(AsFile(MakeNro(true, 1))) == 1);
    REQUIRE(AppLoader_NRO::ReadOuncePlatform(AsFile(MakeNro(false, 0))) == 0);
    REQUIRE(AppLoader_NRO::ReadOuncePlatform(nullptr) == 0);

    auto not_nro = MakeNro(true, 2);
    Put32(not_nro, 0x10, 0);
    REQUIRE(AppLoader_NRO::ReadOuncePlatform(AsFile(std::move(not_nro))) == 0);

    REQUIRE(Loader::IsSwitch2Homebrew(AsFile(MakeNro(true, 2))));
    REQUIRE_FALSE(Loader::IsSwitch2Homebrew(AsFile(MakeNro(true, 1))));
    REQUIRE_FALSE(Loader::IsSwitch2Homebrew(AsFile(MakeNro(false, 0))));
}
