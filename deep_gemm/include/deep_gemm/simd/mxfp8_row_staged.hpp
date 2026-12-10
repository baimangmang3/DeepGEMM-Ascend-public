#pragma once

#include <deep_gemm/ascend.hpp>

namespace deep_gemm::mega_moe {

__simd_callee__ inline void store_quant_256(vector_bfloat16_t even, vector_bfloat16_t odd, vector_bfloat16_t factor,
                                            __ubuf__ uint8_t* dst) {
    const auto all16 = asc_create_mask_b16(PAT_ALL);
    const auto all32 = asc_create_mask_b32(PAT_ALL);
    const auto all8 = asc_create_mask_b8(PAT_ALL);
    asc_mul(even, even, factor, all16);
    asc_mul(odd, odd, factor, all16);
    asc_max_scalar(even, even, static_cast<bfloat16_t>(-448.0f), all16);
    asc_min_scalar(even, even, static_cast<bfloat16_t>(448.0f), all16);
    asc_max_scalar(odd, odd, static_cast<bfloat16_t>(-448.0f), all16);
    asc_min_scalar(odd, odd, static_cast<bfloat16_t>(448.0f), all16);
    vector_float values[4];
    asc_bfloat162float(values[0], even, all16, ASC_POSITION_EVEN);
    asc_bfloat162float(values[1], odd, all16, ASC_POSITION_EVEN);
    asc_bfloat162float(values[2], even, all16, ASC_POSITION_ODD);
    asc_bfloat162float(values[3], odd, all16, ASC_POSITION_ODD);
    vector_fp8_e4m3fn_t q[4];
    asc_float2e4m3_rn_sat(q[0], values[0], all32, ASC_DISPERSE_FIRST_QUARTER);
    asc_float2e4m3_rn_sat(q[1], values[1], all32, ASC_DISPERSE_SECOND_QUARTER);
    asc_float2e4m3_rn_sat(q[2], values[2], all32, ASC_DISPERSE_THIRD_QUARTER);
    asc_float2e4m3_rn_sat(q[3], values[3], all32, ASC_DISPERSE_FOURTH_QUARTER);
    vector_uint8_t lo, hi;
    asc_or(lo, reinterpret_cast<vector_uint8_t&>(q[0]), reinterpret_cast<vector_uint8_t&>(q[1]), all8);
    asc_or(hi, reinterpret_cast<vector_uint8_t&>(q[2]), reinterpret_cast<vector_uint8_t&>(q[3]), all8);
    asc_or(lo, lo, hi, all8);
    asc_storealign(dst, lo, all8);
}

// Each load deinterleaves 256 BF16 inputs. Pairwise max plus datablock max
// reduces exactly eight adjacent MX32 groups. Reuse the 256-byte scale
// scratch first for group maxima, then for their BF16 reciprocal powers of two.
template <uint32_t Channels, bool kUnroll>
__simd_callee__ inline void quant_slab(__ubuf__ bfloat16_t* src, __ubuf__ uint8_t* dst,
                                      __ubuf__ uint8_t* final_scales, __ubuf__ uint16_t* scratch) {
    constexpr uint32_t groups = Channels / 32;
    static_assert(Channels % 256 == 0 && groups <= 128);
    const auto all16 = asc_create_mask_b16(PAT_ALL);
    uint32_t count = groups;
    const auto active = asc_update_mask_b16(count);
    vector_uint16_t exponent, bias, zero, nan_scale, nan_recip;
    asc_duplicate_scalar(exponent, uint16_t{0x7f80});
    asc_duplicate_scalar(bias, uint16_t{0x7f00});
    asc_duplicate_scalar(zero, uint16_t{0});
    asc_duplicate_scalar(nan_scale, uint16_t{255});
    asc_duplicate_scalar(nan_recip, uint16_t{0x7fc0});
    auto write = scratch;
    vector_store_unalign partial;
    for (uint16_t i = 0; i < Channels / 256; ++i) {
        vector_uint16_t even, odd, maxima;
        asc_loadalign_deintlv(even, odd, reinterpret_cast<__ubuf__ uint16_t*>(src + i * 256));
        asc_and(even, even, exponent, all16);
        asc_and(odd, odd, exponent, all16);
        asc_max(maxima, even, odd, all16);
        asc_reduce_max_datablock(maxima, maxima, all16);
        asc_storeunalign_postupdate(write, partial, maxima, 8);
    }
    asc_storeunalign_post(write, partial, 0);
    asc_mem_bar(VST_VLD);
    vector_uint16_t maxima, shared, codes, recip;
    asc_loadalign(maxima, scratch);
    asc_max_scalar(shared, maxima, uint16_t{8 << 7}, active);
    asc_add_scalar(shared, shared, uint16_t{0xfc00}, active); // subtract 8 from the biased exponent
    asc_shiftright_scalar(codes, shared, 7, active);
    const auto nonfinite = asc_eq(maxima, exponent, active);
    asc_select(codes, nan_scale, codes, nonfinite);
    asc_sub(recip, bias, shared, active);
    asc_select(recip, zero, recip, asc_eq(maxima, zero, active));
    asc_select(recip, nan_recip, recip, nonfinite);
    asc_storealign(scratch, recip, active);
    asc_mem_bar(VST_VLD);

    auto read = scratch;
    constexpr uint16_t batch = kUnroll ? 4 : 1;
    static_assert((Channels / 256) % batch == 0);
    for (uint16_t i = 0; i < Channels / 256; i += batch) {
        vector_bfloat16_t even[batch], odd[batch], factor[batch];
        #pragma unroll
        for (uint16_t j = 0; j < batch; ++j) {
            asc_loadalign_deintlv(even[j], odd[j], src + (i + j) * 256);
            asc_loadalign_brc_elem2datablock_postupdate(reinterpret_cast<vector_uint16_t&>(factor[j]), read, 8);
        }
        #pragma unroll
        for (uint16_t j = 0; j < batch; ++j)
            store_quant_256(even[j], odd[j], factor[j], dst + (i + j) * 256);
    }
    // For the first slab final_scales overlaps the BF16 input. All its loads
    // must retire before the codes go to their final wire address.
    asc_mem_bar(VLD_VST);
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint16_t*>(final_scales), codes, active);
}

// The wire tail starts with 1024 data bytes, followed by all 160 scale bytes.
template <bool kUnroll = false>
__simd_callee__ inline void quantize_staged_slabs(__ubuf__ bfloat16_t* x, __ubuf__ uint8_t* head,
                                                __ubuf__ uint8_t* tail, __ubuf__ uint8_t* tmp) {
    auto scratch = reinterpret_cast<__ubuf__ uint16_t*>(tmp);
    quant_slab<4096, kUnroll>(x, head, tail + 1024, scratch);
    quant_slab<1024, kUnroll>(x + 4096, tail, tail + 1024 + 128, scratch);
}

template <bool kUnroll = false>
__simd_vf__ inline void vf_quantize_staged(__ubuf__ bfloat16_t* x, __ubuf__ uint8_t* out, __ubuf__ uint8_t* tmp) {
    quantize_staged_slabs<kUnroll>(x, out, out + 4096, tmp);
}

template <bool kUnroll>
__simd_vf__ inline void vf_quantize_staged_to(__ubuf__ bfloat16_t* x, __ubuf__ uint8_t* head,
                                              __ubuf__ uint8_t* tail, __ubuf__ uint8_t* tmp) {
    quantize_staged_slabs<kUnroll>(x, head, tail, tmp);
}

} // namespace deep_gemm::mega_moe
