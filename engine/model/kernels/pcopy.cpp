// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// mm3 (Exit the Moat Ep6): page copy src page i -> dst page i for i in [i0, i0 + n), one data-movement kernel (read
// into an L1 scratch CB, write out). With one tile row per sequence, the SDPA output [1, NH, 32, HD] and the concat
// heads result [1, 1, 32, NH * HD] have the same tile pages in the same order, so this is concat_heads (bit-exact),
// written straight into the sharded layout the next DS matmul reads.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_x = 0;

void kernel_main() {
    constexpr uint32_t BATCH = get_compile_time_arg_val(0);
    constexpr auto s_a = TensorAccessorArgs<1>();
    constexpr auto d_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    const uint32_t i0 = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    const uint32_t tb = get_tile_size(cb_x);
    const auto Sx = TensorAccessor(s_a, get_arg_val<uint32_t>(2), tb);
    const auto Dx = TensorAccessor(d_a, get_arg_val<uint32_t>(3), tb);
    Noc noc;
    CircularBuffer cx(cb_x);
    for (uint32_t b0 = 0; b0 < n; b0 += BATCH) {
        const uint32_t nb = (n - b0) < BATCH ? (n - b0) : BATCH;
        cx.reserve_back(nb);
        for (uint32_t j = 0; j < nb; j++) {
            noc.async_read(Sx, cx, tb, {.page_id = i0 + b0 + j}, {.offset_bytes = j * tb});
        }
        noc.async_read_barrier();
        auto src = use<CircularBuffer::AddrSelector::WRITE_PTR>(cx);
        for (uint32_t j = 0; j < nb; j++) {
            noc.async_write(src, Dx, tb, {.offset_bytes = j * tb}, {.page_id = i0 + b0 + j});
        }
        noc.async_write_barrier();
    }
}
