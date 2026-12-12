// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <filesystem>
#include <catch2/catch_test_macros.hpp>
#include "common/fs/file.h"
#include "common/fs/fs.h"

namespace fs = std::filesystem;
using namespace Common::FS;

TEST_CASE("IOFile: a share-delete file can be deleted and renamed while open", "[common]") {
    const fs::path dir = fs::temp_directory_path() / "eglantine_fs_share_delete";
    fs::remove_all(dir);
    fs::create_directories(dir);
    const fs::path path = dir / "cache_entry";
    const std::array<u8, 4> data{1, 2, 3, 4};

    {
        IOFile writer{path, FileAccessMode::Write, FileType::BinaryFile,
                      FileShareFlag::ShareReadWriteDelete};
        REQUIRE(writer.IsOpen());
        REQUIRE(writer.WriteSpan(std::span<const u8>{data}) == data.size());
    }

    IOFile file{path, FileAccessMode::ReadWrite, FileType::BinaryFile,
                FileShareFlag::ShareReadWriteDelete};
    REQUIRE(file.IsOpen());

    // Rename and delete while open, as the guest's POSIX code does.
    const fs::path moved = dir / "moved";
    REQUIRE(RenameFile(path, moved));
    REQUIRE(RemoveFile(moved));

    // The open file still reads what was written.
    std::array<u8, 4> back{};
    REQUIRE(file.Seek(0));
    REQUIRE(file.ReadSpan(std::span<u8>{back}) == back.size());
    REQUIRE(back == data);
    file.Close();

    REQUIRE(!fs::exists(path));
    REQUIRE(!fs::exists(moved));
    fs::remove_all(dir);
}
