// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// mm3 (Exit the Moat Ep6): head split without rope, writer: item (R, p, h) -> q / k / v [B, NH, RB * 32, HT * 32],
// pages ((b * NH + h) * RB + r) * HT + c with b = R / RB, r = R % RB.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_x = 0;

void kernel_main() {
    constexpr uint32_t NH = get_compile_time_arg_val(0);
    constexpr uint32_t HT = get_compile_time_arg_val(1);
    constexpr uint32_t RB = get_compile_time_arg_val(2);
    constexpr auto q_a = TensorAccessorArgs<3>();
    constexpr auto k_a = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto v_a = TensorAccessorArgs<k_a.next_compile_time_args_offset()>();
    const uint32_t i0 = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    const uint32_t tb = get_tile_size(cb_x);
    const auto Q = TensorAccessor(q_a, get_arg_val<uint32_t>(2), tb);
    const auto K = TensorAccessor(k_a, get_arg_val<uint32_t>(3), tb);
    const auto V = TensorAccessor(v_a, get_arg_val<uint32_t>(4), tb);
    Noc noc;
    CircularBuffer cx(cb_x);
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t it = i0 + i;
        const uint32_t R = it / (3 * NH), p = (it / NH) % 3, h = it % NH;
        const uint32_t page = ((R / RB * NH + h) * RB + R % RB) * HT;
        cx.wait_front(HT);
        auto src = use<CircularBuffer::AddrSelector::READ_PTR>(cx);
        for (uint32_t c = 0; c < HT; c++) {
            if (p == 0) {
                noc.async_write(src, Q, tb, {.offset_bytes = c * tb}, {.page_id = page + c});
            } else if (p == 1) {
                noc.async_write(src, K, tb, {.offset_bytes = c * tb}, {.page_id = page + c});
            } else {
                noc.async_write(src, V, tb, {.offset_bytes = c * tb}, {.page_id = page + c});
            }
        }
        noc.async_write_barrier();
        cx.pop_front(HT);
    }
}
