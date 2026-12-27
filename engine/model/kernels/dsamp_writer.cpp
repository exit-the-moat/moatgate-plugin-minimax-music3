// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// mm3 (Exit the Moat Ep6): fused depth-code draw, writer = the selection, in integer ops on order-preserving keys of
// the fp32 bits (no floating point on the RISC-V), on the dense g / s tiles (code = 32 row + column):
//   thr = the K-th largest g (top-K kept by insertion; duplicates counted), keep = g >= thr,
//   code = the first index of the largest s = g + n among the kept (the stock chain: where(keep, g, -1e9) + n,
//   argmax; a dropped entry is about -1e9 and never wins). Writes the code (uint32) to page 0 of the output.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_g = 0, cb_s = 16, cb_tmp = 3;

static inline uint32_t key(uint32_t b) { return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }
// word index of (row r, column c) in a dense fp32 tile
static inline uint32_t widx(uint32_t r, uint32_t c) { return (r >> 4) * 512 + (c >> 4) * 256 + (r & 15) * 16 + (c & 15); }

void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr uint32_t PROBE = get_compile_time_arg_val(1);   // 1: skip the selection (timing probe)
    constexpr auto o_a = TensorAccessorArgs<2>();
    const auto O = TensorAccessor(o_a, get_arg_val<uint32_t>(0), 32);
    CircularBuffer cg(cb_g), cs(cb_s), ct(cb_tmp);
    ct.reserve_back(1);
    cs.wait_front(1);
    const uint32_t* s = reinterpret_cast<const uint32_t*>(cs.get_read_ptr());
    const uint32_t* g = reinterpret_cast<const uint32_t*>(cg.get_read_ptr());   // compute keeps cb_g at the front
    // one pass: the top-(K+1) of the g keys with their s keys and indices as a min-heap in local memory: the root
    // is the (K+1)-th largest, the smaller of its children the K-th (= thr)
    constexpr uint32_t H = K + 1;
    uint32_t tk[H], tsk[H], ti[H];
    uint32_t cnt = 0;
    for (uint32_t i = 0; i < (PROBE ? 0u : 1024u); i++) {
        const uint32_t w = widx(i >> 5, i & 31);
        const uint32_t k = key(g[w]);
        if (cnt < H) {                                  // sift up
            uint32_t j = cnt++;
            const uint32_t sk = key(s[w]);
            while (j > 0) {
                const uint32_t p = (j - 1) >> 1;
                if (tk[p] <= k) break;
                tk[j] = tk[p]; tsk[j] = tsk[p]; ti[j] = ti[p]; j = p;
            }
            tk[j] = k; tsk[j] = sk; ti[j] = i;
        } else if (k > tk[0]) {                         // replace the root, sift down
            const uint32_t sk = key(s[w]);
            uint32_t j = 0;
            while (true) {
                uint32_t c = 2 * j + 1;
                if (c >= H) break;
                if (c + 1 < H && tk[c + 1] < tk[c]) c++;
                if (tk[c] >= k) break;
                tk[j] = tk[c]; tsk[j] = tsk[c]; ti[j] = ti[c]; j = c;
            }
            tk[j] = k; tsk[j] = sk; ti[j] = i;
        }
    }
    uint32_t best = 0;
    if (!PROBE) {
        const uint32_t thr = (H > 2 && tk[2] < tk[1]) ? tk[2] : tk[1];
        if (tk[0] < thr) {          // no tie at the threshold outside the heap: the kept set is everything but the root
            uint32_t bk = 0, bi = 0xFFFFFFFFu;
            for (uint32_t j = 1; j < H; j++) {
                if (tsk[j] > bk || (tsk[j] == bk && ti[j] < bi) || bi == 0xFFFFFFFFu) { bk = tsk[j]; bi = ti[j]; }
            }
            best = bi;
        } else {                    // rare: values equal to thr beyond the list: the full scan (as before)
            uint32_t bk = 0;
            bool any = false;
            for (uint32_t i = 0; i < 1024; i++) {
                const uint32_t w = widx(i >> 5, i & 31);
                if (key(g[w]) >= thr) {
                    const uint32_t sk = key(s[w]);
                    if (!any || sk > bk) { best = i; bk = sk; any = true; }
                }
            }
        }
    }
    volatile tt_l1_ptr uint32_t* outw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ct.get_write_ptr());
    outw[0] = best;
    noc_async_write(ct.get_write_ptr(), O.get_noc_addr(0), 4);
    noc_async_write_barrier();
    cs.pop_front(1);
}
