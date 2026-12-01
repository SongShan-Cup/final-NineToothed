#include "h3_nt_attention.h"
#include "h3_nt_gated_residual.h"

int launch_h3_nt_gated_bf16(void *, H3NTTensor, H3NTTensor, H3NTTensor, H3NTTensor, float);

extern "C" int h3_nt_gated_residual(void *stream, const void *residual, const void *gate,
                                   const void *branch, void *output, int rows, int width,
                                   int64_t gate_stride) {
    const auto view = [=](const void *data, int64_t stride) {
        return H3NTTensor{const_cast<void *>(data), {1, 1, rows, width}, {0, 0, stride, 1}};
    };
    return launch_h3_nt_gated_bf16(stream, view(residual, width), view(gate, gate_stride),
                                  view(branch, width), view(output, width), 0);
}
