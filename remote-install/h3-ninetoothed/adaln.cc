#include "h3_nt_attention.h"
#include "h3_nt_adaln.h"

int launch_h3_nt_adaln_bf16(void *, H3NTTensor, H3NTTensor, H3NTTensor, H3NTTensor, float);

extern "C" int h3_nt_adaln(void *stream, const void *normalized, const void *scale,
                           const void *shift, void *output, int rows, int width,
                           int64_t scale_stride, int64_t shift_stride) {
    const auto view = [=](const void *data, int64_t stride) {
        return H3NTTensor{const_cast<void *>(data), {1, 1, rows, width}, {0, 0, stride, 1}};
    };
    return launch_h3_nt_adaln_bf16(stream, view(normalized, width), view(scale, scale_stride),
                                   view(shift, shift_stride), view(output, width), 0);
}
