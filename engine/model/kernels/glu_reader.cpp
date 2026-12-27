// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// mm3 (Exit the Moat Ep6): fused GLU silu(g) * v for the MiniMax-Music3 DiT, reader. g, v interleaved TILE (BFP8),
// tiles i0 .. i0 + n, BATCH tiles per barrier.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_g = 0, cb_v = 1;

void kernel_main() {
    constexpr uint32_t BATCH = get_compile_time_arg_val(0);
    constexpr auto g_a = TensorAccessorArgs<1>();
    constexpr auto v_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    const uint32_t i0 = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    const uint32_t tb = get_tile_size(cb_g);
    const auto G = TensorAccessor(g_a, get_arg_val<uint32_t>(2), tb);
    const auto V = TensorAccessor(v_a, get_arg_val<uint32_t>(3), tb);
    Noc noc;
    CircularBuffer cg(cb_g), cv(cb_v);
    for (uint32_t b0 = 0; b0 < n; b0 += BATCH) {
        const uint32_t nb = (n - b0) < BATCH ? (n - b0) : BATCH;
        cg.reserve_back(nb);
        cv.reserve_back(nb);
        for (uint32_t j = 0; j < nb; j++) {
            noc.async_read(G, cg, tb, {.page_id = i0 + b0 + j}, {.offset_bytes = j * tb});
            noc.async_read(V, cv, tb, {.page_id = i0 + b0 + j}, {.offset_bytes = j * tb});
        }
        noc.async_read_barrier();
        cg.push_back(nb);
        cv.push_back(nb);
    }
}
