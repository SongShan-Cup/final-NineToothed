#pragma once
#include <cstdint>

extern "C" int h3_nt_adaln(void *stream, const void *normalized, const void *scale,
                           const void *shift, void *output, int rows, int width,
                           int64_t scale_stride, int64_t shift_stride);
