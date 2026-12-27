// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// mm3 (Exit the Moat Ep6): all-reduce tail fused with the residual add (TP=2), reader. g = the all_gather output
// [1, NP, 32, W] (interleaved, page s * WT + c), r = the residual [1, 1, 32, W] (any layout; page c). Tiles c in
// [i0, i0 + n): the NP partial tiles and the residual tile.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_g = 0, cb_r = 1;

void kernel_main() {
    constexpr uint32_t WT = get_compile_time_arg_val(0);
    constexpr uint32_t NP = get_compile_time_arg_val(1);
    constexpr auto g_a = TensorAccessorArgs<2>();
    constexpr auto r_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    const uint32_t i0 = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    const uint32_t tb = get_tile_size(cb_g);
    const auto G = TensorAccessor(g_a, get_arg_val<uint32_t>(2), tb);
    const auto R = TensorAccessor(r_a, get_arg_val<uint32_t>(3), tb);
    Noc noc;
    CircularBuffer cg(cb_g), cr(cb_r);
    // all of this core's tiles in one go (one read barrier): the reads are latency-bound, not bandwidth-bound
    cg.reserve_back(NP * n);
    cr.reserve_back(n);
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t c = i0 + i;
        for (uint32_t s = 0; s < NP; s++) {
            noc.async_read(G, cg, tb, {.page_id = s * WT + c}, {.offset_bytes = (i * NP + s) * tb});
        }
        noc.async_read(R, cr, tb, {.page_id = c}, {.offset_bytes = i * tb});
    }
    noc.async_read_barrier();
    cg.push_back(NP * n);
    cr.push_back(n);
}
