// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// mm3 (Exit the Moat Ep6): fused GLU, compute: out = silu(g) * v, 4 tiles per DST acquire: silu on the SFPU in DST, the multiply by v on the FPU (DST reused as srcA).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_g = 0, cb_v = 1, cb_out = 16;

void kernel_main() {
    constexpr uint32_t BATCH = get_compile_time_arg_val(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(cb_g, cb_v, cb_out);
    CircularBuffer cg(cb_g), cv(cb_v), co(cb_out);
    for (uint32_t b0 = 0; b0 < n; b0 += BATCH) {
        const uint32_t nb = (n - b0) < BATCH ? (n - b0) : BATCH;
        cg.wait_front(nb);
        cv.wait_front(nb);
        co.reserve_back(nb);
        for (uint32_t j0 = 0; j0 < nb; j0 += 4) {
            const uint32_t m = (nb - j0) < 4 ? (nb - j0) : 4;
            tile_regs_acquire();
            copy_init(cb_g);
            for (uint32_t j = 0; j < m; j++) copy_tile(cb_g, j0 + j, j);
            silu_tile_init();
            for (uint32_t j = 0; j < m; j++) silu_tile(j);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_v);   // FPU: DST * v
            for (uint32_t j = 0; j < m; j++) mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_v, j0 + j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < m; j++) pack_tile(j, cb_out);
            tile_regs_release();
        }
        cg.pop_front(nb);
        cv.pop_front(nb);
        co.push_back(nb);
    }
}
