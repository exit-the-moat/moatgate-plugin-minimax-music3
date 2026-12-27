// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// mm3 (Exit the Moat Ep6): fused depth-code draw (top-50 mask by the guided logits + Gumbel + argmax), reader.
// g (guided logits) and n (noise): [1, 1, 1, 1024] fp32 TILE (32 tiles, row 0 used). Row 0 of tile t is gathered into
// row t of one dense fp32 tile per input (64-byte reads: face 0 and face 1 of row 0), so code = 32 t + column.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_g = 0, cb_n = 1;

// byte offset of (row r, column half h) in an fp32 tile: faces of 16 x 16 x 4 bytes
constexpr uint32_t off32(uint32_t r, uint32_t h) { return (r >> 4) * 2048 + h * 1024 + (r & 15) * 64; }

void kernel_main() {
    constexpr uint32_t WT = get_compile_time_arg_val(0);
    constexpr auto g_a = TensorAccessorArgs<1>();
    constexpr auto n_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    constexpr uint32_t tb = 4096;
    const auto G = TensorAccessor(g_a, get_arg_val<uint32_t>(0), tb);
    const auto N = TensorAccessor(n_a, get_arg_val<uint32_t>(1), tb);
    CircularBuffer cg(cb_g), cn(cb_n);
    cg.reserve_back(1);
    cn.reserve_back(1);
    const uint32_t pg = cg.get_write_ptr(), pn = cn.get_write_ptr();
    for (uint32_t t = 0; t < WT; t++) {
        for (uint32_t h = 0; h < 2; h++) {
            noc_async_read(G.get_noc_addr(t, h * 1024), pg + off32(t, h), 64);
            noc_async_read(N.get_noc_addr(t, h * 1024), pn + off32(t, h), 64);
        }
    }
    noc_async_read_barrier();
    cg.push_back(1);
    cn.push_back(1);
}
