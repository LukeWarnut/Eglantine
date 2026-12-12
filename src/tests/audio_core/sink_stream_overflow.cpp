// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cstddef>
#include <memory>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "audio_core/sink/sink_stream.h"
#include "core/core.h"

namespace {
using AudioCore::Sink::SinkBuffer;
using AudioCore::Sink::SinkStream;
using AudioCore::Sink::StreamType;

class TestStream final : public SinkStream {
public:
    explicit TestStream(Core::System& system_) : SinkStream{system_, StreamType::Out} {
        paused = false;
    }
};

constexpr std::size_t CallbackFrames = 480;

std::vector<s16> Play(SinkStream& stream, std::size_t callbacks) {
    std::vector<s16> played;
    std::vector<s16> callback(CallbackFrames * 2, s16{0x5a5a});
    for (std::size_t i = 0; i < callbacks; ++i) {
        stream.ProcessAudioOutAndRender(callback, CallbackFrames);
        played.insert(played.end(), callback.begin(), callback.end());
    }
    return played;
}
} // namespace

// Spider's hint is one 90112-frame stereo audout buffer, more samples than the 65536-sample ring.
// The ring kept the first 0.68 s and the rest of the buffer replayed the backend's last callback.
TEST_CASE("SinkStream plays a buffer larger than its sample ring", "[audio_core]") {
    Core::System system;
    const auto owned = std::make_unique<TestStream>(system); // the stream holds a 2 MiB queue
    TestStream& stream = *owned;

    constexpr std::size_t Frames = 90112;
    std::vector<s16> samples(Frames * 2);
    for (std::size_t i = 0; i < samples.size(); ++i) {
        samples[i] = static_cast<s16>(i % 30011 + 1);
    }
    const std::vector<s16> expected = samples;
    SinkBuffer buffer{.frames = Frames, .frames_played = 0, .tag = 1, .consumed = false};
    stream.AppendBuffer(buffer, samples);

    const std::size_t callbacks = Frames / CallbackFrames + 4;
    const std::vector<s16> played = Play(stream, callbacks);
    REQUIRE(std::equal(expected.begin(), expected.end(), played.begin()));
}

TEST_CASE("SinkStream keeps buffer order behind an overflowing buffer", "[audio_core]") {
    Core::System system;
    const auto owned = std::make_unique<TestStream>(system); // the stream holds a 2 MiB queue
    TestStream& stream = *owned;

    std::vector<s16> large(80000 * 2, s16{100});
    std::vector<s16> small(960 * 2, s16{200});
    SinkBuffer large_buffer{.frames = 80000, .frames_played = 0, .tag = 1, .consumed = false};
    SinkBuffer small_buffer{.frames = 960, .frames_played = 0, .tag = 2, .consumed = false};
    stream.AppendBuffer(large_buffer, large);
    stream.AppendBuffer(small_buffer, small);

    const std::vector<s16> played = Play(stream, (80000 + 960) / CallbackFrames);
    REQUIRE(std::all_of(played.begin(), played.begin() + large.size(),
                        [](s16 sample) { return sample == 100; }));
    REQUIRE(std::all_of(played.begin() + large.size(), played.end(),
                        [](s16 sample) { return sample == 200; }));
}

TEST_CASE("SinkStream ClearQueue drops samples waiting outside the ring", "[audio_core]") {
    Core::System system;
    const auto owned = std::make_unique<TestStream>(system); // the stream holds a 2 MiB queue
    TestStream& stream = *owned;

    std::vector<s16> large(80000 * 2, s16{100});
    SinkBuffer buffer{.frames = 80000, .frames_played = 0, .tag = 1, .consumed = false};
    stream.AppendBuffer(buffer, large);
    stream.ClearQueue();

    std::vector<s16> next(480 * 2, s16{300});
    SinkBuffer next_buffer{.frames = 480, .frames_played = 0, .tag = 2, .consumed = false};
    stream.AppendBuffer(next_buffer, next);

    const std::vector<s16> played = Play(stream, 1);
    REQUIRE(std::all_of(played.begin(), played.end(), [](s16 sample) { return sample == 300; }));
}
