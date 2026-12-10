/* Copyright (c) 2026 TileXR Project. */
// 以固定槽位缓存设备事件，支持整批导出或追加到调用方持有的 DirectWriter。
// 调用方持有 descriptor 和记录区，等待 stream 完成后读取已提交的记录。
#ifndef TILEXR_PROFILING_DEVICE_H
#define TILEXR_PROFILING_DEVICE_H
#include <tilexr/profiling/device/detail/lane_writer.h>
#include <tilexr/profiling/device/direct_writer.h>

namespace TileXR { namespace Profiling {

template <uint32_t RecordCapacity>
class Recorder {
    static_assert(RecordCapacity > 0U && RecordCapacity <= LOCAL_RECORD_CAPACITY,
        "Profiling recorder capacity must be in [1,256]");
public:
    TILEXR_PROFILE_DEVICE Recorder()
    {
#if TILEXR_PROFILE_ACTIVE
        for (uint32_t i = 0U; i < RecordCapacity; ++i) {
            eventIds_[i] = 0U;
        }
#endif
    }

    template <uint32_t Slot, uint32_t EventId>
    TILEXR_PROFILE_DEVICE void RecordMarker()
    {
        static_assert(Slot < RecordCapacity, "Profiling marker slot exceeds recorder capacity");
        static_assert(EventId != 0U, "Profiling event ID zero is reserved");
#if TILEXR_PROFILE_ACTIVE
#if defined(TILEXR_PROFILE_BASIC_C) && TILEXR_PROFILE_BASIC_C == 1
        timestamps_[Slot] = static_cast<uint64_t>(asc_get_system_cycle());
#else
        timestamps_[Slot] = static_cast<uint64_t>(AscendC::GetSystemCycle());
#endif
        eventIds_[Slot] = EventId;
#endif
    }

    // 动态槽位由调用方分配，重复使用前应先导出本批有效记录。
    TILEXR_PROFILE_DEVICE bool RecordAt(uint32_t slot, uint32_t eventId, uint64_t timestamp)
    {
        if (slot >= RecordCapacity || eventId == 0U) {
            return false;
        }
#if TILEXR_PROFILE_ACTIVE
        timestamps_[slot] = timestamp;
        eventIds_[slot] = eventId;
#endif
        return true;
    }

    // 仅追加有效前缀，writer 的 Initialize 和最终 Publish 由调用方执行。
    // 导出后可从槽位零开始覆盖，recordCount 以外的旧槽位不会再次写出。
    TILEXR_PROFILE_DEVICE bool Flush(DirectWriter &writer, uint32_t recordCount)
    {
        if (recordCount > RecordCapacity) {
            return false;
        }
#if TILEXR_PROFILE_ACTIVE
        for (uint32_t slot = 0U; slot < recordCount; ++slot) {
            if (eventIds_[slot] != 0U) {
                writer.RecordAt(eventIds_[slot], timestamps_[slot]);
            }
        }
#else
        (void)writer;
#endif
        return true;
    }

    TILEXR_PROFILE_DEVICE void Flush(Detail::DeviceArgsAddress descriptor, uint32_t logicalStream,
        uint64_t expectedGeneration = 0)
    {
#if TILEXR_PROFILE_ACTIVE
        Detail::LaneWriter lane;
        if (!lane.Initialize(descriptor, logicalStream, expectedGeneration)) {
            return;
        }
        uint32_t count = 0U;
        uint32_t dropped = 0U;
        for (uint32_t slot = 0U; slot < RecordCapacity; ++slot) {
            if (eventIds_[slot] == 0U) {
                continue;
            }
            if (count == lane.capacity) {
                dropped = Detail::SaturatingAdd(dropped, 1U);
                continue;
            }
            lane.timestamps[count] = timestamps_[slot];
            lane.eventIds[count] = eventIds_[slot];
            ++count;
        }
        lane.Commit(count, dropped);
#else
        (void)descriptor;
        (void)logicalStream;
        (void)expectedGeneration;
#endif
    }
private:
#if TILEXR_PROFILE_ACTIVE
#if defined(TILEXR_PROFILING_VOLATILE_LOCAL) && TILEXR_PROFILING_VOLATILE_LOCAL == 1
    // Explicit benchmark control: keep local-only timestamp stores observable.
    // Use the same setting for local and flush variants when comparing them.
    volatile uint64_t timestamps_[RecordCapacity];
    volatile uint32_t eventIds_[RecordCapacity];
#else
    uint64_t timestamps_[RecordCapacity];
    uint32_t eventIds_[RecordCapacity];
#endif
#endif
};

} } // namespace TileXR::Profiling
#endif
