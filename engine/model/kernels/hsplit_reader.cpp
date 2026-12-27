// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// mm3 (Exit the Moat Ep6): head split without rope (MiniMax-Music3 depth decoder: 16 heads x 256 = 8 tiles per head),
// reader. qkv [MT x NT tiles] interleaved TILE. Item it (row tile R = it / (3 NH), part p = (it / NH) % 3, head
// h = it % NH): the HT tiles of that head, pages R * NT + (p * NH + h) * HT + c. Pure data movement (bit-exact).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_x = 0;

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t NH = get_compile_time_arg_val(1);
    constexpr uint32_t HT = get_compile_time_arg_val(2);
    constexpr auto x_a = TensorAccessorArgs<3>();
    const uint32_t i0 = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    const uint32_t tb = get_tile_size(cb_x);
    const auto X = TensorAccessor(x_a, get_arg_val<uint32_t>(2), tb);
    Noc noc;
    CircularBuffer cx(cb_x);
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t it = i0 + i;
        const uint32_t R = it / (3 * NH), p = (it / NH) % 3, h = it % NH;
        const uint32_t col = (p * NH + h) * HT;
        cx.reserve_back(HT);
        for (uint32_t c = 0; c < HT; c++) {
            noc.async_read(X, cx, tb, {.page_id = R * NT + col + c}, {.offset_bytes = c * tb});
        }
        noc.async_read_barrier();
        cx.push_back(HT);
    }
}
