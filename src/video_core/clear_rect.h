// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>

#include "common/common_types.h"

namespace VideoCommon {

/// The pixels a clear writes, in render target coordinates: [x, x + width) by [y, y + height).
struct ClearArea {
    s32 x;
    s32 y;
    u32 width;
    u32 height;

    friend constexpr bool operator==(const ClearArea&, const ClearArea&) = default;
};

/// The clear rect registers (CLEAR_RECT_HORIZONTAL/VERTICAL, [min, max) window pixels) as an area,
/// flipped like the scissor for a lower-left window origin and scaled like it when rescaling.
[[nodiscard]] constexpr ClearArea ClearRectArea(u32 x_min, u32 x_max, u32 y_min, u32 y_max,
                                                bool lower_left, s32 clip_height, u32 up_scale = 1,
                                                u32 down_shift = 0) noexcept {
    const auto scale = [up_scale, down_shift](s64 value) {
        return static_cast<s64>((value * up_scale) >> down_shift);
    };
    const s64 min_y = lower_left ? s64{clip_height} - y_max : s64{y_min};
    const s64 max_y = lower_left ? s64{clip_height} - y_min : s64{y_max};
    const s64 x0 = scale(x_min);
    const s64 x1 = scale(x_max);
    const s64 y0 = scale((std::max)(min_y, s64{0}));
    const s64 y1 = scale((std::max)(max_y, s64{0}));
    return {
        .x = static_cast<s32>(x0),
        .y = static_cast<s32>(y0),
        .width = static_cast<u32>((std::max)(x1 - x0, s64{0})),
        .height = static_cast<u32>((std::max)(y1 - y0, s64{0})),
    };
}

/// The part of a covered by b (empty when they do not overlap).
[[nodiscard]] constexpr ClearArea IntersectClearAreas(const ClearArea& a,
                                                      const ClearArea& b) noexcept {
    const s64 x0 = (std::max)(s64{a.x}, s64{b.x});
    const s64 y0 = (std::max)(s64{a.y}, s64{b.y});
    const s64 x1 = (std::min)(s64{a.x} + a.width, s64{b.x} + b.width);
    const s64 y1 = (std::min)(s64{a.y} + a.height, s64{b.y} + b.height);
    if (x1 <= x0 || y1 <= y0) {
        return {.x = static_cast<s32>(x0), .y = static_cast<s32>(y0), .width = 0, .height = 0};
    }
    return {
        .x = static_cast<s32>(x0),
        .y = static_cast<s32>(y0),
        .width = static_cast<u32>(x1 - x0),
        .height = static_cast<u32>(y1 - y0),
    };
}

/// Whether CLEAR_SURFACE_CONTROL.use_clear_rect bounds the clear. Mesa NVK clears each VkClearRect
/// of vkCmdClearAttachments this way, with the scissor off: ignoring the rect clears the whole
/// target, which wipes every other tile of a shadow atlas. Registers never written (all zero) are
/// left out, so a title that sets the bit without a rect still clears as before.
[[nodiscard]] constexpr bool UsesClearRect(bool use_clear_rect, u32 x_min, u32 x_max, u32 y_min,
                                           u32 y_max) noexcept {
    return use_clear_rect && (x_min | x_max | y_min | y_max) != 0;
}

} // namespace VideoCommon
