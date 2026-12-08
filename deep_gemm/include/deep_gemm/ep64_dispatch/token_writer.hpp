#pragma once

#include <cstdint>
#include <hcomm/hcomm.h>

namespace deep_gemm::ep64_dispatch::urma {

// Ordinary Hcomm UBC_CTP operations use a 32-byte-aligned UB workspace.
inline constexpr uint32_t kDispatchWriteWorkspaceAlignment = 32;
inline constexpr uint32_t kDispatchWriteWorkspaceBytes = 512;

class TokenWriter {
    static constexpr uint64_t kWriteLengthLimit = 256ULL * 1024 * 1024;
    static constexpr uint32_t kWritesPerWindowBatch = 4;
    static constexpr uint32_t kMaxDirectRows = 16;
    static constexpr uint32_t kDirectControlWrites = 2;
    static constexpr uint32_t kSdkPollThreshold = 10;
    // UrmaWqeEntry fields are odr, fence, se, cqe, and inlineEn.
    static constexpr AscendC::UrmaWqeEntry kWindowDataConfig{5U, 0U, 0U, 1U, 0U};
    static constexpr AscendC::UrmaWqeEntry kWindowReadyConfig{6U, 0U, 0U, 1U, 0U};

    static constexpr AscendC::UrmaWqeEntry kDirectDataConfig{5U, 0U, 0U, 0U, 0U};
    static constexpr AscendC::UrmaWqeEntry kDirectReadyConfig{6U, 1U, 0U, 1U, 0U};

    struct DirectQueue {
        __gm__ AscendC::ChannelEntity* entity;
        uint32_t sq_depth, cq_depth, cqe_size;
        uint64_t cq_addr, cq_doorbell;
    };

    struct RemoteWindow {
        uint64_t addr;
        uint64_t size;
    };

    AscendC::Hcomm<AscendC::COMM_PROTOCOL_UB_CTP> comm_;
    bool initialized_ = false;

    static __aicore__ bool in_write_range(uint64_t offset, uint64_t bytes, uint64_t size) {
        return bytes != 0 && bytes < kWriteLengthLimit && offset <= size && bytes <= size - offset;
    }

    __aicore__ RemoteWindow remote_window(uint64_t channel) const {
        if (!initialized_ || channel == 0)
            return {};
        const auto* entity = reinterpret_cast<__gm__ AscendC::ChannelEntity*>(channel);
        if (entity->remoteBufferNum != 1 || entity->remoteBufferAddr == nullptr)
            return {};
        const auto addr = entity->remoteBufferAddr[0].bufferInfo.rma.addr;
        const auto size = entity->remoteBufferAddr[0].bufferInfo.rma.size;
        if (addr == 0 || size > UINT64_MAX - addr)
            return {};
        return {addr, size};
    }

    __aicore__ int32_t post_write(uint64_t channel, uint64_t dst, __gm__ const void* src, uint64_t bytes) {
        auto* source = reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ void*>(src));
        return comm_.WriteNbi(channel, reinterpret_cast<__gm__ uint8_t*>(dst), source, bytes);
    }

    template <const AscendC::UrmaWqeEntry& config, bool kCommit = true>
    __aicore__ int32_t post_window_write(uint64_t channel, uint64_t dst, __gm__ const void* src, uint64_t bytes) {
        auto* source = reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ void*>(src));
        return comm_.WriteNbi<kCommit, PIPE_S, PIPE_MTE3, config>(channel, reinterpret_cast<__gm__ uint8_t*>(dst),
                                                            source, bytes);
    }

    static __aicore__ uint32_t direct_wqe_count(uint32_t rows) {
        return rows * 2 + kDirectControlWrites;
    }

    __aicore__ DirectQueue direct_queue(uint64_t channel) const {
        if (!initialized_ || channel == 0)
            return {};
        auto* entity = reinterpret_cast<__gm__ AscendC::ChannelEntity*>(channel);
        constexpr auto qp = AscendC::HCOMM_URMA_DEFAULT_QP_IDX;
        if (entity->sqNum <= qp || entity->cqNum <= qp ||
            entity->sqContextAddr == nullptr || entity->cqContextAddr == nullptr)
            return {};
        const auto sq = entity->sqContextAddr[qp].contextInfo.ubJfs;
        const auto cq = entity->cqContextAddr[qp].contextInfo.ubJfc;
        if (sq.sqDepth <= direct_wqe_count(kMaxDirectRows) + kSdkPollThreshold || sq.sqDepth > 0x10000 ||
            (sq.sqDepth & (sq.sqDepth - 1)) != 0 ||
            cq.cqDepth <= kSdkPollThreshold + 1 || (cq.cqDepth & (cq.cqDepth - 1)) != 0 ||
            cq.cqeSize < sizeof(uint64_t) || cq.cqeSize % sizeof(uint64_t) != 0 || cq.scqVa == 0 || cq.dbVa == 0)
            return {};
        return {entity, sq.sqDepth, cq.cqDepth, cq.cqeSize, cq.scqVa, cq.dbVa};
    }

    static __aicore__ bool valid_direct_window(uint32_t blocks, uint32_t batches) {
        return (blocks & 1) == 0 && blocks >= uint64_t{batches} * direct_wqe_count(1) &&
            blocks <= uint64_t{batches} * direct_wqe_count(kMaxDirectRows);
    }

    static __aicore__ int32_t direct_credit(const DirectQueue& queue, uint32_t needed) {
        const uint32_t blocks = queue.entity->sqHead - queue.entity->sqTail;
        const uint32_t batches = queue.entity->cqHead - queue.entity->cqTail;
        if (blocks >= queue.sq_depth || batches >= queue.cq_depth || !valid_direct_window(blocks, batches))
            return -1;
        return blocks + needed < queue.sq_depth - kSdkPollThreshold &&
            batches + 1 < queue.cq_depth - kSdkPollThreshold;
    }

    // Each committed batch has a CQE only for its terminal ordered write.
    // Its CQE names the SQ entry that also retires every preceding RO write.
    static __aicore__ int32_t reap_direct(const DirectQueue& queue) {
        if (direct_credit(queue, 0) < 0)
            return -1;
        const uint32_t cq_start = queue.entity->cqTail;
        const uint32_t cq_head = queue.entity->cqHead;
        const uint32_t sq_head = queue.entity->sqHead;
        uint32_t cq_tail = cq_start;
        uint32_t sq_tail = queue.entity->sqTail;
        while (cq_tail != cq_head) {
            const uint64_t offset = uint64_t{cq_tail & (queue.cq_depth - 1)} * queue.cqe_size;
            const uint64_t entry = asc_load_dev(reinterpret_cast<__gm__ uint64_t*>(queue.cq_addr + offset));
            const uint32_t header = static_cast<uint32_t>(entry);
            const uint32_t owner = (header >> 2) & 1;
            if (owner == ((cq_tail / queue.cq_depth) & 1))
                break;
            const auto status = static_cast<int32_t>(header >> 16);
            if (status != 0)
                return -status - 1;
            const uint32_t sq_index = static_cast<uint32_t>(entry >> 32) & 0xffffU;
            const uint32_t blocks = ((sq_index - sq_tail) & (queue.sq_depth - 1)) + 1;
            if (!valid_direct_window(blocks, 1) || blocks > sq_head - sq_tail ||
                !valid_direct_window(sq_head - sq_tail - blocks, cq_head - cq_tail - 1))
                return -1;
            sq_tail += blocks;
            ++cq_tail;
        }
        if (cq_tail != cq_start) {
            queue.entity->sqTail = sq_tail;
            queue.entity->cqTail = cq_tail;
            asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(queue.cq_doorbell), cq_tail & 0x00ffffffU);
        }
        return 0;
    }

    __aicore__ int32_t drain_after_posts(uint64_t channel, int32_t post_status) {
        const auto drain_status = comm_.Drain(channel);
        return drain_status == 0 ? post_status : drain_status;
    }

public:
    struct BatchTicket {
        uint32_t cq_end;
        uint32_t sq_end;
    };

    __aicore__ int32_t init(__ubuf__ uint8_t* scratch, uint32_t scratch_bytes) {
        initialized_ = false;
        if (scratch_bytes < kDispatchWriteWorkspaceBytes ||
            reinterpret_cast<uintptr_t>(scratch) % kDispatchWriteWorkspaceAlignment != 0)
            return -1;
        const auto status = comm_.Init(scratch, kDispatchWriteWorkspaceBytes);
        initialized_ = status == 0;
        return status;
    }

    // The caller owns the channel and keeps all three GM inputs valid through
    // Drain. Publish readiness after this method returns success.
    __aicore__ int32_t write_batch(uint64_t channel, uint64_t token_dst_offset, uint64_t scale_dst_offset,
                                   uint64_t map_dst_offset, __gm__ const uint8_t* token_src, uint32_t token_bytes,
                                   __gm__ const int16_t* scale_src, uint32_t scale_count,
                                   __gm__ const uint32_t* map_src, uint32_t map_count) {
        if (token_src == nullptr || scale_src == nullptr || map_src == nullptr)
            return -1;

        const auto remote = remote_window(channel);
        const auto scale_bytes = static_cast<uint64_t>(scale_count) * sizeof(int16_t);
        const auto map_bytes = static_cast<uint64_t>(map_count) * sizeof(uint32_t);
        if (remote.addr == 0 ||
            !in_write_range(token_dst_offset, token_bytes, remote.size) ||
            !in_write_range(scale_dst_offset, scale_bytes, remote.size) ||
            !in_write_range(map_dst_offset, map_bytes, remote.size))
            return -1;

        auto status = post_write(channel, remote.addr + token_dst_offset, token_src, token_bytes);
        if (status != 0)
            return status;

        status = post_write(channel, remote.addr + scale_dst_offset, scale_src, scale_bytes);
        if (status == 0)
            status = post_write(channel, remote.addr + map_dst_offset, map_src, map_bytes);
        return drain_after_posts(channel, status);
    }

    // The same queue carries all data and then the SO epoch write. The caller
    // holds the four source ranges until a checked drain of the send window.
    __aicore__ int32_t post_window_batch(uint64_t channel, uint64_t token_dst_offset, uint64_t scale_dst_offset,
                                         uint64_t map_dst_offset, uint64_t ready_dst_offset,
                                         __gm__ const uint8_t* token_src, uint64_t token_bytes,
                                         __gm__ const int16_t* scale_src, uint64_t scale_count,
                                         __gm__ const uint32_t* map_src, uint64_t map_count,
                                         __gm__ const uint64_t* ready_src) {
        if (!initialized_ || channel == 0)
            return -1;
        // Previous batches may already be in flight when a new batch fails.
        if (token_src == nullptr || scale_src == nullptr || map_src == nullptr || ready_src == nullptr ||
            scale_count >= kWriteLengthLimit / sizeof(int16_t) || map_count >= kWriteLengthLimit / sizeof(uint32_t))
            return drain_after_posts(channel, -1);
        const auto remote = remote_window(channel);
        const uint64_t scale_bytes = scale_count * sizeof(int16_t);
        const uint64_t map_bytes = map_count * sizeof(uint32_t);
        constexpr uint64_t ready_bytes = sizeof(uint64_t);
        if (remote.addr == 0 ||
            !in_write_range(token_dst_offset, token_bytes, remote.size) ||
            !in_write_range(scale_dst_offset, scale_bytes, remote.size) ||
            !in_write_range(map_dst_offset, map_bytes, remote.size) ||
            !in_write_range(ready_dst_offset, ready_bytes, remote.size))
            return drain_after_posts(channel, -1);

        auto status = post_window_write<kWindowDataConfig>(channel, remote.addr + token_dst_offset, token_src, token_bytes);
        if (status == 0)
            status = post_window_write<kWindowDataConfig>(channel, remote.addr + scale_dst_offset, scale_src, scale_bytes);
        if (status == 0)
            status = post_window_write<kWindowDataConfig>(channel, remote.addr + map_dst_offset, map_src, map_bytes);
        if (status == 0)
            status = post_window_write<kWindowReadyConfig>(channel, remote.addr + ready_dst_offset, ready_src, ready_bytes);
        return status == 0 ? 0 : drain_after_posts(channel, status);
    }

    __aicore__ int32_t drain_window(uint64_t channel) {
        if (!initialized_ || channel == 0)
            return -1;
        return comm_.Drain(channel);
    }

    __aicore__ bool can_post_direct(uint64_t channel) const {
        const auto queue = direct_queue(channel);
        return queue.entity != nullptr && queue.entity->sqHead == queue.entity->sqTail &&
            queue.entity->cqHead == queue.entity->cqTail;
    }

    __aicore__ int32_t poll_direct_drain(uint64_t channel) const {
        const auto queue = direct_queue(channel);
        if (queue.entity == nullptr)
            return -1;
        const auto status = reap_direct(queue);
        return status < 0 ? status : queue.entity->sqHead == queue.entity->sqTail;
    }

    // Stage one WQE per X and SF row, plus the existing contiguous route map.
    // Only the ordered ready WQE commits the batch and requests a CQE.
    // Return 0 for backpressure without posting any WQE.
    __aicore__ int32_t try_post_direct_batch(
            uint64_t channel, uint64_t packet_dst, uint64_t ready_dst, uint32_t rows,
            uint32_t map_header_bytes, uint64_t map_bytes, uint32_t token_bytes,
            uint32_t scale_count, uint32_t topk, uint32_t num_tokens,
            __gm__ const uint32_t* routes, __gm__ const uint8_t* tokens, __gm__ const int16_t* scales,
            __gm__ uint64_t* ready_src, uint64_t stamp) {
        const auto remote = remote_window(channel);
        const auto queue = direct_queue(channel);
        if (remote.addr == 0 || queue.entity == nullptr || rows == 0 || rows > kMaxDirectRows ||
                routes == nullptr || tokens == nullptr || scales == nullptr || ready_src == nullptr || topk == 0)
            return -1;
        const uint64_t scale_bytes = uint64_t{scale_count} * sizeof(int16_t);
        const uint64_t route_bytes = rows * sizeof(uint32_t);
        if (map_header_bytes + route_bytes > map_bytes || token_bytes == 0 || scale_bytes == 0 ||
            !in_write_range(packet_dst, map_bytes + uint64_t{rows} * (token_bytes + scale_bytes), remote.size) ||
            !in_write_range(ready_dst, sizeof(uint64_t), remote.size))
            return -1;
        const uint32_t needed = direct_wqe_count(rows);
        auto credit = direct_credit(queue, needed);
        if (credit == 0) {
            const auto reclaimed = reap_direct(queue);
            if (reclaimed < 0)
                return reclaimed;
            credit = direct_credit(queue, needed);
        }
        if (credit <= 0)
            return credit;

        uint32_t source_tokens[kMaxDirectRows];
        for (uint32_t row = 0; row < rows; ++row) {
            source_tokens[row] = asc_load_dev(const_cast<__gm__ uint32_t*>(routes + row)) / topk;
            if (source_tokens[row] >= num_tokens)
                return -1;
        }
        asc_store_dev(ready_src, stamp);
        asc_sync_data_barrier(DSB_DDR);
        const uint64_t x_dst = remote.addr + packet_dst + map_bytes;
        const uint64_t sf_dst = x_dst + uint64_t{rows} * token_bytes;
        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t source = source_tokens[row];
            auto status = post_window_write<kDirectDataConfig, false>(channel, x_dst + uint64_t{row} * token_bytes,
                tokens + uint64_t{source} * token_bytes, token_bytes);
            if (status == 0)
                status = post_window_write<kDirectDataConfig, false>(channel, sf_dst + uint64_t{row} * scale_bytes,
                    scales + uint64_t{source} * scale_count, scale_bytes);
            if (status != 0)
                return -1;
        }
        auto status = post_window_write<kDirectDataConfig, false>(channel, remote.addr + packet_dst + map_header_bytes,
            routes, route_bytes);
        if (status == 0)
            status = post_window_write<kDirectReadyConfig>(channel, remote.addr + ready_dst, ready_src, sizeof(uint64_t));
        return status == 0 ? static_cast<int32_t>(rows) : -1;
    }

    // Adjacent packets already form one GM range. The final packet's prefix
    // stamp remains in GM until the same queue finishes reading it.
    __aicore__ int32_t post_contiguous_batch(uint64_t channel, uint64_t payload_dst_offset, uint64_t ready_dst_offset,
                                             __gm__ const uint8_t* payload, uint64_t payload_bytes,
                                             __gm__ const uint64_t* ready_src) {
        if (!initialized_ || channel == 0)
            return -1;
        const auto remote = remote_window(channel);
        if (payload == nullptr || ready_src == nullptr || remote.addr == 0 ||
            !in_write_range(payload_dst_offset, payload_bytes, remote.size) ||
            !in_write_range(ready_dst_offset, sizeof(uint64_t), remote.size))
            return drain_after_posts(channel, -1);
        auto status = post_window_write<kWindowDataConfig>(channel, remote.addr + payload_dst_offset, payload, payload_bytes);
        if (status == 0)
            status = post_window_write<kWindowReadyConfig>(channel, remote.addr + ready_dst_offset, ready_src, sizeof(uint64_t));
        return status == 0 ? 0 : drain_after_posts(channel, status);
    }

    // Gather the three source ranges into one contiguous receive packet.
    // Submit the ordered readiness write separately on the same queue.
    __aicore__ int32_t post_merged_batch(uint64_t channel, uint64_t payload_dst_offset, uint64_t ready_dst_offset,
                                         __gm__ const uint32_t* header_and_map, uint64_t map_bytes,
                                         __gm__ const uint8_t* token_src, uint64_t token_bytes,
                                         __gm__ const int16_t* scale_src, uint64_t scale_count,
                                         __gm__ const uint64_t* ready_src) {
        if (!initialized_ || channel == 0)
            return -1;
        if (header_and_map == nullptr || token_src == nullptr || scale_src == nullptr || ready_src == nullptr ||
            map_bytes == 0 || map_bytes >= kWriteLengthLimit || token_bytes == 0 || token_bytes >= kWriteLengthLimit ||
            scale_count == 0 || scale_count >= kWriteLengthLimit / sizeof(int16_t))
            return drain_after_posts(channel, -1);
        const auto remote = remote_window(channel);
        const uint64_t scale_bytes = scale_count * sizeof(int16_t);
        if (remote.addr == 0 ||
            !in_write_range(payload_dst_offset, map_bytes + token_bytes + scale_bytes, remote.size) ||
            !in_write_range(ready_dst_offset, sizeof(uint64_t), remote.size))
            return drain_after_posts(channel, -1);

        const AscendC::BufDesc sources[] = {
            {reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ uint32_t*>(header_and_map)), static_cast<uint32_t>(map_bytes)},
            {const_cast<__gm__ uint8_t*>(token_src), static_cast<uint32_t>(token_bytes)},
            {reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ int16_t*>(scale_src)), static_cast<uint32_t>(scale_bytes)},
        };
        auto status = comm_.write_nbi<true, PIPE_S, PIPE_MTE3, kWindowDataConfig>(
            channel, reinterpret_cast<__gm__ uint8_t*>(remote.addr + payload_dst_offset), sources, 3);
        if (status == 0)
            status = post_window_write<kWindowReadyConfig>(channel, remote.addr + ready_dst_offset, ready_src, sizeof(uint64_t));
        return status == 0 ? 0 : drain_after_posts(channel, status);
    }

    // The ordinary P257 UB_CTP sender keeps its cursors in ChannelEntity.
    // Leave room beyond the full batch budget for the SDK's queue-full
    // polling threshold, so successful posts need not poll the CQ.
    __aicore__ bool can_track_pending_batches(uint64_t channel, uint32_t max_batches) const {
        if (!initialized_ || channel == 0)
            return false;
        const auto entity = reinterpret_cast<__gm__ AscendC::ChannelEntity*>(channel);
        constexpr auto qp = AscendC::HCOMM_URMA_DEFAULT_QP_IDX;
        if (entity->sqNum <= qp or entity->cqNum <= qp or
            entity->sqContextAddr == nullptr or entity->cqContextAddr == nullptr)
            return false;
        const auto sq = entity->sqContextAddr[qp].contextInfo.ubJfs;
        const auto cq = entity->cqContextAddr[qp].contextInfo.ubJfc;
        constexpr uint32_t sdk_poll_threshold = 10;
        const uint32_t headroom = kWritesPerWindowBatch * max_batches + sdk_poll_threshold;
        return sq.sqDepth >= 32 and sq.sqDepth > headroom and (sq.sqDepth & (sq.sqDepth - 1)) == 0 and
               cq.cqDepth >= 32 and cq.cqDepth > headroom and (cq.cqDepth & (cq.cqDepth - 1)) == 0 and
               cq.cqeSize >= sizeof(uint64_t) and cq.cqeSize % sizeof(uint64_t) == 0 and
               cq.scqVa != 0 and cq.dbVa != 0 and entity->cqHead == entity->cqTail and entity->sqHead == entity->sqTail;
    }

    __aicore__ BatchTicket batch_ticket(uint64_t channel) const {
        const auto entity = reinterpret_cast<__gm__ AscendC::ChannelEntity*>(channel);
        return {entity->cqHead, entity->sqHead};
    }

    // Return 1 when the batch is reclaimable, 0 when its next CQE is absent,
    // and a negative error on invalid bookkeeping or failed completion.
    // Never consume a CQE belonging to the next batch.
    template <bool kMergedPayload = false>
    __aicore__ int32_t poll_batch(uint64_t channel, BatchTicket ticket) const {
        const auto entity = reinterpret_cast<__gm__ AscendC::ChannelEntity*>(channel);
        constexpr auto qp = AscendC::HCOMM_URMA_DEFAULT_QP_IDX;
        const auto sq = entity->sqContextAddr[qp].contextInfo.ubJfs;
        const auto cq = entity->cqContextAddr[qp].contextInfo.ubJfc;
        const uint32_t start = entity->cqTail;
        uint32_t cq_tail = start;
        uint32_t sq_tail = entity->sqTail;
        constexpr uint32_t max_completions = kMergedPayload ? 2 : kWritesPerWindowBatch;
        const uint32_t remaining = ticket.cq_end - start;
        // In the merged case the first CQE covers two SQ blocks, the flag
        // covers one. A retry can begin with only the flag left to consume.
        const auto blocks_left = [](uint32_t completions) __aicore__ {
            return completions + (kMergedPayload && completions == 2 ? 1 : 0);
        };
        if (remaining > max_completions || ticket.sq_end - sq_tail != blocks_left(remaining))
            return -1;
        while (cq_tail != ticket.cq_end) {
            const uint64_t offset = static_cast<uint64_t>(cq_tail & (cq.cqDepth - 1)) * cq.cqeSize;
            const auto cqe = reinterpret_cast<__gm__ uint64_t*>(cq.scqVa + offset);
            const uint64_t entry = asc_load_dev(cqe);
            const uint32_t header = static_cast<uint32_t>(entry);
            const uint32_t owner = (header >> 2) & 1;
            if (owner == ((cq_tail / cq.cqDepth) & 1))
                break;
            const auto status = static_cast<int32_t>(header >> 16);
            if (status != 0)
                return -status - 1;
            const uint32_t sq_index = static_cast<uint32_t>(entry >> 32) & 0xffffU;
            const uint32_t entries = ((sq_index - sq_tail) & (sq.sqDepth - 1)) + 1;
            const uint32_t pending = ticket.cq_end - cq_tail;
            if (entries != blocks_left(pending) - blocks_left(pending - 1))
                return -1;
            sq_tail += entries;
            ++cq_tail;
        }
        if (cq_tail != start) {
            entity->cqTail = cq_tail;
            entity->sqTail = sq_tail;
            asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(cq.dbVa), cq_tail & 0x00ffffffu);
        }
        return cq_tail == ticket.cq_end ? 1 : 0;
    }
};

} // namespace deep_gemm::ep64_dispatch::urma
