// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "video_core/clear_rect.h"

using VideoCommon::ClearArea;

TEST_CASE("NVK atlas tile clears keep the other tiles", "[video_core][clear_rect]") {
    // hololive Dreams clears each 1024x1024 cascade of its 2048x2048 shadow atlas with
    // vkCmdClearAttachments: use_clear_rect, the scissor off.
    const ClearArea whole{.x = 0, .y = 0, .width = 2048, .height = 2048};
    REQUIRE(VideoCommon::UsesClearRect(true, 0, 1024, 1024, 2048));
    const ClearArea tile = VideoCommon::ClearRectArea(0, 1024, 1024, 2048, false, 2048);
    REQUIRE(VideoCommon::IntersectClearAreas(whole, tile) ==
            ClearArea{.x = 0, .y = 1024, .width = 1024, .height = 1024});
}

TEST_CASE("Clear rects follow the window origin and the scissor", "[video_core][clear_rect]") {
    REQUIRE(VideoCommon::ClearRectArea(10, 30, 0, 20, true, 100) ==
            ClearArea{.x = 10, .y = 80, .width = 20, .height = 20});
    REQUIRE(VideoCommon::ClearRectArea(10, 30, 0, 20, false, 100, 2, 0) ==
            ClearArea{.x = 20, .y = 0, .width = 40, .height = 40});
    const ClearArea scissor{.x = 16, .y = 0, .width = 32, .height = 8};
    REQUIRE(VideoCommon::IntersectClearAreas(scissor, VideoCommon::ClearRectArea(0, 24, 4, 64,
                                                                                false, 64)) ==
            ClearArea{.x = 16, .y = 4, .width = 8, .height = 4});
    REQUIRE(VideoCommon::IntersectClearAreas(scissor, VideoCommon::ClearRectArea(50, 60, 0, 8,
                                                                                false, 64))
                .width == 0);
}

TEST_CASE("Unset clear rects do not bound clears", "[video_core][clear_rect]") {
    REQUIRE_FALSE(VideoCommon::UsesClearRect(false, 0, 1024, 0, 1024));
    REQUIRE_FALSE(VideoCommon::UsesClearRect(true, 0, 0, 0, 0));
}
