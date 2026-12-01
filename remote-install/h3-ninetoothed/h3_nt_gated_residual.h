#pragma once
#include <cstdint>

extern "C" int h3_nt_gated_residual(void *stream, const void *residual, const void *gate,
                                    const void *branch, void *output, int rows, int width,
                                    int64_t gate_stride);
