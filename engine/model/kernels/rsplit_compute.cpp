// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// mm3 (Exit the Moat Ep6): fused head split + RoPE for the MiniMax-Music3 DiT, compute. The head dims are permuted on
// the host so the rotated pairs sit in the same column of the head's two tiles: o0 = x0 c0 - x1 s0, o1 = x1 c1 + x0 s1
// (pass-through dims have c = 1, s = 0). fp32 in DST (SFPU binaries), bf16 out. v tiles are copied.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_binary.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_cos = 1, cb_sin = 2, cb_out = 16;

void kernel_main() {
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t NH = get_compile_time_arg_val(1);
    constexpr uint32_t RB = get_compile_time_arg_val(2);
    constexpr uint32_t COPYONLY = get_compile_time_arg_val(3);   // timing probe: no rope math
    const uint32_t i0 = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(cb_x, cb_cos, cb_out);
    CircularBuffer cx(cb_x), cc(cb_cos), cs(cb_sin), co(cb_out);
    constexpr uint32_t BATCH = 4;
    uint32_t Rprev = 0xFFFFFFFFu;
    for (uint32_t b0 = 0; b0 < n;) {
        const uint32_t it0 = i0 + b0;
        const uint32_t R0 = it0 / (3 * NH), p0 = (it0 / NH) % 3;
        uint32_t nb = (n - b0) < BATCH ? (n - b0) : BATCH;
        const uint32_t to_bound = NH - (it0 % NH);
        if (nb > to_bound) nb = to_bound;
        if (p0 == 2) {                                       // v: reader -> writer, nothing to do here
            b0 += nb;
            continue;
        }
        if (R0 != Rprev) {
            if (Rprev != 0xFFFFFFFFu) {
                cc.pop_front(2);
                cs.pop_front(2);
            }
            cc.wait_front(2);
            cs.wait_front(2);
            Rprev = R0;
        }
        cx.wait_front(2 * nb);
        co.reserve_back(2 * nb);
        for (uint32_t j = 0; j < nb; j++) {
            const uint32_t x0 = 2 * j;
            // o0 = x0 c0 - x1 s0 (DST 0), o1 = x1 c1 + x0 s1 (DST 2): FPU products, SFPU sum / difference (fp32)
            tile_regs_acquire();
            mul_tiles_init(cb_x, cb_cos);
            mul_tiles(cb_x, cb_cos, x0, 0, 0);
            mul_tiles(cb_x, cb_cos, x0 + 1, 1, 2);
            mul_tiles_init(cb_x, cb_sin);
            mul_tiles(cb_x, cb_sin, x0 + 1, 0, 1);
            mul_tiles(cb_x, cb_sin, x0, 1, 3);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            add_binary_tile_init();
            add_binary_tile(2, 3, 2);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            pack_tile(2, cb_out);
            tile_regs_release();
        }
        cx.pop_front(2 * nb);
        co.push_back(2 * nb);
        b0 += nb;
    }
    if (Rprev != 0xFFFFFFFFu) {
        cc.pop_front(2);
        cs.pop_front(2);
    }
}
