#pragma once
#include "hyper_sm120_core.h"

namespace hyper {
struct Implicit3x3 {
    const bf16 *input, *bias_in, *temb, *gamma, *beta;
    const float* stats;
    const bf16* gain;
    uint32_t signs;
    const uint8_t *weights, *sw;
    const bf16 *bias, *residual;
    bf16* output;
    int h, w, cin, cout, k;
    int producers, wide64;
};
void prepare_implicit7(const uint8_t*,const uint8_t*,uint8_t*,uint8_t*,int,int,int,cudaStream_t);
void launch_implicit3x3(Implicit3x3 x, int batch, int tile_n, cudaStream_t stream);
}
