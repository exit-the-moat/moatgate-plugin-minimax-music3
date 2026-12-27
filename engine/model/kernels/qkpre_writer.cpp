// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// mm3 (Exit the Moat Ep6): fused decode attention pre-step, writer: the 4 packed tiles of CFG row b to pages
// 4 b .. 4 b + 3 of the destination (q: the SDPA decode input in the rope memory layout; k / v: the height-sharded
// inputs of paged_fused_update_cache). q / k come from compute (cb 16), v straight from the reader (cb 5).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t CB = get_compile_time_arg_val(0);
    constexpr auto d_a = TensorAccessorArgs<1>();
    const uint32_t b = get_arg_val<uint32_t>(0);
    constexpr uint32_t tb = 2048;
    const auto D = TensorAccessor(d_a, get_arg_val<uint32_t>(1), tb);
    Noc noc;
    CircularBuffer co(CB);
    co.wait_front(4);
    auto s = use<CircularBuffer::AddrSelector::READ_PTR>(co);
    for (uint32_t j = 0; j < 4; j++) {
        noc.async_write(s, D, tb, {.offset_bytes = j * tb}, {.page_id = 4 * b + j});
    }
    noc.async_write_barrier();
    co.pop_front(4);
}
