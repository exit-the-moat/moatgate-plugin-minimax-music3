// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// mm3 (Exit the Moat Ep6): fused head split + RoPE, writer: item (p, h, R) -> the two tiles of head h, CFG row
// b = R / RB, row tile r = R % RB of q / k / v [B, NH, RB * 32, 64] (page ((b * NH + h) * RB + r) * 2 + c).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = 16, cb_v = 3;

void kernel_main() {
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t NH = get_compile_time_arg_val(1);
    constexpr uint32_t RB = get_compile_time_arg_val(2);
    constexpr auto q_a = TensorAccessorArgs<3>();
    constexpr auto k_a = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto v_a = TensorAccessorArgs<k_a.next_compile_time_args_offset()>();
    const uint32_t i0 = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    const uint32_t tb = get_tile_size(cb_out);
    const auto Q = TensorAccessor(q_a, get_arg_val<uint32_t>(2), tb);
    const auto K = TensorAccessor(k_a, get_arg_val<uint32_t>(3), tb);
    const auto V = TensorAccessor(v_a, get_arg_val<uint32_t>(4), tb);
    Noc noc;
    CircularBuffer co(cb_out), cv(cb_v);
    constexpr uint32_t BATCH = 4;
    for (uint32_t b0 = 0; b0 < n;) {
      const uint32_t it0 = i0 + b0;
      const bool isv = ((it0 / NH) % 3) == 2;
      uint32_t nb = (n - b0) < BATCH ? (n - b0) : BATCH;
      const uint32_t to_bound = NH - (it0 % NH);
      if (nb > to_bound) nb = to_bound;
      CircularBuffer& cb = isv ? cv : co;
      cb.wait_front(2 * nb);
      auto src0 = use<CircularBuffer::AddrSelector::READ_PTR>(cb);
      for (uint32_t j = 0; j < nb; j++) {
        const uint32_t it = it0 + j;
        const uint32_t R = it / (3 * NH), p = (it / NH) % 3, h = it % NH;
        const uint32_t b = R / RB, r = R % RB;
        const uint32_t page = ((b * NH + h) * RB + r) * 2;
        auto src = src0;
        for (uint32_t c = 0; c < 2; c++) {     // interleaved pages: one write per page (different banks)
            const uint32_t off = (2 * j + c) * tb;
            if (p == 0) {
                noc.async_write(src, Q, tb, {.offset_bytes = off}, {.page_id = page + c});
            } else if (p == 1) {
                noc.async_write(src, K, tb, {.offset_bytes = off}, {.page_id = page + c});
            } else {
                noc.async_write(src, V, tb, {.offset_bytes = off}, {.page_id = page + c});
            }
        }
      }
      noc.async_write_barrier();
      cb.pop_front(2 * nb);
      b0 += nb;
    }
}
