#include "h3_nt_attention.h"
#include <hip/hip_runtime.h>
#include <atomic>
#include <cstdint>
namespace {
std::atomic<uint64_t> counts[64]{};
}
extern "C" uint64_t h3_nt_qwen_pv_count(int device) {
    return device >= 0 && device < 64 ? counts[device].load(std::memory_order_relaxed) : 0;
}
int launch_h3_nt_qwen_pv(void *, H3NTTensor, H3NTTensor, H3NTTensor, H3NTTensor, float);
// The validated causal attention matrix product only; batch=1, contiguous inner axes.
// Shape and element-stride checks belong at the caller. Each CTA writes a unique tile.
extern "C" int h3_nt_qwen_pv(void *stream, const void *prob, const void *value, void *output) {
    H3NTTensor p{const_cast<void *>(prob), {5664,708,1,1},{708,1,0,0}};
    H3NTTensor v{const_cast<void *>(value),{708,128,1,1},{128,1,0,0}};
    H3NTTensor y{output,{5664,128,1,1},{128,1,0,0}};
    int device;
    auto rc = hipGetDevice(&device);
    if (rc != hipSuccess) return rc;
    int status = launch_h3_nt_qwen_pv(stream,p,v,{},y,0);
    if (status == 0 && device >= 0 && device < 64)
        counts[device].fetch_add(1, std::memory_order_relaxed);
    return status;
}
