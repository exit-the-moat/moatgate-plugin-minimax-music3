// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// mm3 (Exit the Moat Ep6): fused GLU, writer: tiles i0 .. i0 + n to the interleaved output.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = 16;

void kernel_main() {
    constexpr uint32_t BATCH = get_compile_time_arg_val(0);
    constexpr auto o_a = TensorAccessorArgs<1>();
    const uint32_t i0 = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    const uint32_t tb = get_tile_size(cb_out);
    const auto O = TensorAccessor(o_a, get_arg_val<uint32_t>(2), tb);
    Noc noc;
    CircularBuffer co(cb_out);
    for (uint32_t b0 = 0; b0 < n; b0 += BATCH) {
        const uint32_t nb = (n - b0) < BATCH ? (n - b0) : BATCH;
        co.wait_front(nb);
        auto src = use<CircularBuffer::AddrSelector::READ_PTR>(co);
        for (uint32_t j = 0; j < nb; j++) {
            noc.async_write(src, O, tb, {.offset_bytes = j * tb}, {.page_id = i0 + b0 + j});
        }
        noc.async_write_barrier();
        co.pop_front(nb);
    }
}
