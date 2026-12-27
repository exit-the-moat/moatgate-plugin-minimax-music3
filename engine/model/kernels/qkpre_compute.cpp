// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// mm3 (Exit the Moat Ep6): fused decode attention pre-step, compute (q / k cores) on the packed heads X (4 tiles,
// row h = head h, 128 dims):
//   R = rsqrt(rowsum(X * X) / 128 + eps) (row sums as (X * X) @ ones: every column carries its row's sum),
//   N = X * R * w (w broadcast over the rows), P = N @ T per tile (T = the Meta rope pair swap: P[2i] = -N[2i+1],
//   P[2i+1] = N[2i]), E = N * cos + P * sin (cos / sin row 0 broadcast over the rows). Intermediates fp32.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_cs = 2, cb_tr = 3, cb_ones = 4, cb_out = 16;
constexpr uint32_t cb_sq = 24, cb_r = 25, cb_t = 26, cb_n = 27, cb_p = 28;

void kernel_main() {
    constexpr uint32_t INV_D = get_compile_time_arg_val(0);          // 1 / 128 (fp32 bits)
    constexpr uint32_t NORM_EPS_BITS = get_compile_time_arg_val(1);  // 1e-6 (fp32 bits)

    compute_kernel_hw_startup(cb_x, cb_x, cb_out);
    CircularBuffer x(cb_x), w(cb_w), cs(cb_cs), tr(cb_tr), ones(cb_ones), out(cb_out);
    CircularBuffer sq(cb_sq), r(cb_r), t(cb_t), n(cb_n), p(cb_p);
    x.wait_front(4);
    w.wait_front(4);
    cs.wait_front(8);
    tr.wait_front(1);
    ones.wait_front(1);

    // X * X
    sq.reserve_back(4);
    reconfig_data_format(cb_x, cb_x);
    pack_reconfig_data_format(cb_sq);
    mul_tiles_init(cb_x, cb_x);
    for (uint32_t j = 0; j < 4; j++) {
        tile_regs_acquire();
        mul_tiles(cb_x, cb_x, j, j, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
    }
    sq.push_back(4);
    sq.wait_front(4);
    // R = rsqrt(rowsum / 128 + eps)
    r.reserve_back(1);
    reconfig_data_format<SrcOrder::Reverse>(cb_sq, cb_ones);
    pack_reconfig_data_format(cb_r);
    matmul_init(cb_sq, cb_ones, 0);
    tile_regs_acquire();
    for (uint32_t j = 0; j < 4; j++) {
        matmul_tiles(cb_sq, cb_ones, j, 0, 0);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(0, INV_D);
    add_unary_tile(0, NORM_EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_r);
    tile_regs_release();
    r.push_back(1);
    sq.pop_front(4);
    r.wait_front(1);
    // T = X * R
    t.reserve_back(4);
    reconfig_data_format(cb_x, cb_r);
    pack_reconfig_data_format(cb_t);
    mul_tiles_init(cb_x, cb_r);
    for (uint32_t j = 0; j < 4; j++) {
        tile_regs_acquire();
        mul_tiles(cb_x, cb_r, j, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_t);
        tile_regs_release();
    }
    t.push_back(4);
    t.wait_front(4);
    // N = T * w (rows)
    n.reserve_back(4);
    reconfig_data_format(cb_t, cb_w);
    pack_reconfig_data_format(cb_n);
    mul_bcast_rows_init_short(cb_t, cb_w);
    for (uint32_t j = 0; j < 4; j++) {
        tile_regs_acquire();
        mul_tiles_bcast_rows(cb_t, cb_w, j, j, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_n);
        tile_regs_release();
    }
    n.push_back(4);
    t.pop_front(4);
    x.pop_front(4);
    r.pop_front(1);
    n.wait_front(4);
    // P = N @ T (pair swap with sign)
    p.reserve_back(4);
    reconfig_data_format<SrcOrder::Reverse>(cb_n, cb_tr);
    pack_reconfig_data_format(cb_p);
    matmul_init(cb_n, cb_tr, 0);
    for (uint32_t j = 0; j < 4; j++) {
        tile_regs_acquire();
        matmul_tiles(cb_n, cb_tr, j, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_p);
        tile_regs_release();
    }
    p.push_back(4);
    p.wait_front(4);
    // E = N * cos + P * sin (cs: cos 0..3, sin 4..7)
    out.reserve_back(4);
    pack_reconfig_data_format(cb_out);
    for (uint32_t j = 0; j < 4; j++) {
        tile_regs_acquire();
        reconfig_data_format(cb_n, cb_cs);
        mul_bcast_rows_init_short(cb_n, cb_cs);
        mul_tiles_bcast_rows(cb_n, cb_cs, j, j, 0);
        reconfig_data_format(cb_p, cb_cs);
        mul_bcast_rows_init_short(cb_p, cb_cs);
        mul_tiles_bcast_rows(cb_p, cb_cs, j, 4 + j, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
    }
    out.push_back(4);
    n.pop_front(4);
    p.pop_front(4);
    w.pop_front(4);
    cs.pop_front(8);
    tr.pop_front(1);
    ones.pop_front(1);
}
