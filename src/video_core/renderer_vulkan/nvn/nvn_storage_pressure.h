// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>

#include "common/common_types.h"

namespace Vulkan::Nvn {

struct StoragePressure {
    u64 excess{};
    bool hard{};
};

[[nodiscard]] constexpr StoragePressure MeasureStoragePressure(u64 budget, u64 occupied,
                                                               u64 replay_slack) {
    if (budget == 0) {
        return {};
    }
    const bool hard = occupied > budget;
    // The allocator can reuse holes, but they need not fit an image or its memory type.
    // Bound the credit so soft trim still starts before the physical heap fills.
    const u64 credit = hard ? 0 : (std::min)({replay_slack, budget / 16, occupied});
    const u64 used = occupied - credit;
    const u64 threshold = budget - (budget * 15) / 100;
    return {used > threshold ? used - threshold : 0, hard};
}

} // namespace Vulkan::Nvn
