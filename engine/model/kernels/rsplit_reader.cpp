// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// mm3 (Exit the Moat Ep6): fused head split + RoPE for the MiniMax-Music3 DiT, reader. qkv [M, 3 * H * 64] bf16 TILE
// (MT x NT tiles, page R * NT + C). Item i (part p = i / (MT * NH), head h = (i / MT) % NH, row tile R = i % MT):
// the two tiles of head h of part p (q = 0, k = 1, v = 2). The cos / sin tables [RB tile rows x 2] are read once.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_x = 0, cb_cos = 1, cb_sin = 2, cb_v = 3;

void kernel_main() {
    constexpr uint32_t MT = get_compile_time_arg_val(0);   // tile rows of qkv (both CFG rows)
    constexpr uint32_t NT = get_compile_time_arg_val(1);   // tile cols of qkv
    constexpr uint32_t NH = get_compile_time_arg_val(2);   // heads per part
    constexpr uint32_t RB = get_compile_time_arg_val(3);   // tile rows per CFG row (cos / sin rows)
    constexpr auto x_a = TensorAccessorArgs<4>();
    constexpr auto c_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto s_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    const uint32_t i0 = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    const uint32_t tb = get_tile_size(cb_x);
    const auto X = TensorAccessor(x_a, get_arg_val<uint32_t>(2), tb);
    const auto CS = TensorAccessor(c_a, get_arg_val<uint32_t>(3), tb);
    const auto SN = TensorAccessor(s_a, get_arg_val<uint32_t>(4), tb);
    Noc noc;
    CircularBuffer cx(cb_x), cc(cb_cos), cs(cb_sin), cv(cb_v);
    constexpr uint32_t BATCH = 4;
    uint32_t Rprev = 0xFFFFFFFFu;
    for (uint32_t b0 = 0; b0 < n;) {
        const uint32_t it0 = i0 + b0;
        const uint32_t R0 = it0 / (3 * NH), p0 = (it0 / NH) % 3;
        uint32_t nb = (n - b0) < BATCH ? (n - b0) : BATCH;
        const uint32_t to_bound = NH - (it0 % NH);           // a batch stays inside one (R, part)
        if (nb > to_bound) nb = to_bound;
        if (p0 < 2 && R0 != Rprev) {                         // this row tile's cos / sin (2 tiles each), once per R
            const uint32_t r = R0 % RB;
            cc.reserve_back(2);
            cs.reserve_back(2);
            for (uint32_t c = 0; c < 2; c++) {
                noc.async_read(CS, cc, tb, {.page_id = r * 2 + c}, {.offset_bytes = c * tb});
                noc.async_read(SN, cs, tb, {.page_id = r * 2 + c}, {.offset_bytes = c * tb});
            }
            noc.async_read_barrier();
            cc.push_back(2);
            cs.push_back(2);
            Rprev = R0;
        }
        CircularBuffer& cb = (p0 == 2) ? cv : cx;
        cb.reserve_back(2 * nb);
        for (uint32_t j = 0; j < nb; j++) {
            const uint32_t it = it0 + j;
            const uint32_t h = it % NH;
            const uint32_t col = p0 * NH * 2 + h * 2;
            noc.async_read(X, cb, tb, {.page_id = R0 * NT + col}, {.offset_bytes = (2 * j) * tb});
            noc.async_read(X, cb, tb, {.page_id = R0 * NT + col + 1}, {.offset_bytes = (2 * j + 1) * tb});
        }
        noc.async_read_barrier();
        cb.push_back(2 * nb);
        b0 += nb;
    }
}
