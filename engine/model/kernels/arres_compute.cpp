// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// mm3 (Exit the Moat Ep6): all-reduce tail fused with the residual add, compute: out = r + p0 + p1 (+ ...), the sums
// on the SFPU in fp32 DST (no dest-reuse truncation), rounded to bf16 once at the pack.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_g = 0, cb_r = 1, cb_out = 16;

void kernel_main() {
    constexpr uint32_t NP = get_compile_time_arg_val(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(cb_g, cb_r, cb_out);
    CircularBuffer cg(cb_g), cr(cb_r), co(cb_out);
    cg.wait_front(NP * n);
    cr.wait_front(n);
    for (uint32_t i = 0; i < n; i++) {
        co.reserve_back(1);
        tile_regs_acquire();
        copy_init(cb_r);
        copy_tile(cb_r, i, 0);
        copy_init(cb_g);
        for (uint32_t s = 0; s < NP; s++) copy_tile(cb_g, i * NP + s, 1 + s);
        add_binary_tile_init();
        for (uint32_t s = 0; s < NP; s++) add_binary_tile(0, 1 + s, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        co.push_back(1);
    }
    cg.pop_front(NP * n);
    cr.pop_front(n);
}
