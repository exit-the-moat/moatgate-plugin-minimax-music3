// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// mm3 (Exit the Moat Ep6): fused decode attention pre-step for the MiniMax-Music3 backbone (heads + q/k RMSNorm +
// Meta-interleaved RoPE), reader. One core per (part, CFG row b): row b of the NHP heads of this part (4 tiles of 128
// dims each) from the qkv DS matmul output (width-sharded L1; page = tile column) packed into 4 tiles where row h =
// head h (the decode heads layout), other rows zero. q / k cores also read the norm weight (4 tiles, rows
// replicated), cos / sin of row b (4 tiles each, row 0 used), the 32 x 32 rope pair-swap matrix and a ones tile.
// Ports the idea of tt-kernels attention_gated/qwen38 attnp (Ep2) to head_dim 128 with full Meta rope.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_cs = 2, cb_tr = 3, cb_ones = 4, cb_v = 5;

constexpr uint32_t rowoff(uint32_t r, uint32_t c) { return (r >> 4) * 1024 + c * 512 + (r & 15) * 32; }

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);   // 0 q, 1 k, 2 v
    constexpr uint32_t NHP = get_compile_time_arg_val(1);    // heads of this part on this card
    constexpr uint32_t OFF = get_compile_time_arg_val(2);    // first tile column of the part in qkv
    constexpr auto x_a = TensorAccessorArgs<3>();
    constexpr auto w_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto c_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto s_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto t_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<t_a.next_compile_time_args_offset()>();
    const uint32_t b = get_arg_val<uint32_t>(0);
    constexpr uint32_t tb = 2048;
    const auto X = TensorAccessor(x_a, get_arg_val<uint32_t>(1), tb);
    Noc noc;
    CircularBuffer cx(ROLE == 2 ? cb_v : cb_x);
    cx.reserve_back(4);
    const uint32_t px = cx.get_write_ptr();
    volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(px);
    for (uint32_t i = 0; i < 4 * tb / 4; i++) z[i] = 0;
    for (uint32_t h = 0; h < NHP; h++) {
        for (uint32_t j = 0; j < 4; j++) {
            const uint32_t page = OFF + h * 4 + j;
            noc_async_read(X.get_noc_addr(page, rowoff(b, 0)), px + j * tb + rowoff(h, 0), 32);
            noc_async_read(X.get_noc_addr(page, rowoff(b, 1)), px + j * tb + rowoff(h, 1), 32);
        }
    }
    if constexpr (ROLE < 2) {
        const auto W = TensorAccessor(w_a, get_arg_val<uint32_t>(2), tb);
        const auto C = TensorAccessor(c_a, get_arg_val<uint32_t>(3), tb);
        const auto S = TensorAccessor(s_a, get_arg_val<uint32_t>(4), tb);
        const auto Tr = TensorAccessor(t_a, get_arg_val<uint32_t>(5), tb);
        const auto On = TensorAccessor(o_a, get_arg_val<uint32_t>(6), tb);
        CircularBuffer cw(cb_w), ccs(cb_cs), ctr(cb_tr), con(cb_ones);
        cw.reserve_back(4);
        ccs.reserve_back(8);
        ctr.reserve_back(1);
        con.reserve_back(1);
        for (uint32_t j = 0; j < 4; j++) {
            noc.async_read(W, cw, tb, {.page_id = j}, {.offset_bytes = j * tb});
            noc.async_read(C, ccs, tb, {.page_id = b * 4 + j}, {.offset_bytes = j * tb});
            noc.async_read(S, ccs, tb, {.page_id = b * 4 + j}, {.offset_bytes = (4 + j) * tb});
        }
        noc.async_read(Tr, ctr, tb, {.page_id = 0}, {.offset_bytes = 0});
        noc.async_read(On, con, tb, {.page_id = 0}, {.offset_bytes = 0});
        noc.async_read_barrier();
        cx.push_back(4);
        cw.push_back(4);
        ccs.push_back(8);
        ctr.push_back(1);
        con.push_back(1);
    } else {
        noc.async_read_barrier();
        cx.push_back(4);
    }
}
