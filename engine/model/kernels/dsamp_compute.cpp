// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// mm3 (Exit the Moat Ep6): fused depth-code draw, compute: s = g + n on the dense tile in fp32 (SFPU add, inputs
// unpacked to DST as fp32: the same add as ttnn.add on fp32 tensors).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_g = 0, cb_n = 1, cb_s = 16;

void kernel_main() {
    compute_kernel_hw_startup(cb_g, cb_n, cb_s);
    CircularBuffer cg(cb_g), cn(cb_n), cs(cb_s);
    cg.wait_front(1);
    cn.wait_front(1);
    cs.reserve_back(1);
    tile_regs_acquire();
    copy_init(cb_g);
    copy_tile(cb_g, 0, 0);
    copy_init(cb_n);
    copy_tile(cb_n, 0, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_s);
    tile_regs_release();
    cs.push_back(1);
    cn.pop_front(1);       // cb_g stays: the writer reads the g keys from it
}
