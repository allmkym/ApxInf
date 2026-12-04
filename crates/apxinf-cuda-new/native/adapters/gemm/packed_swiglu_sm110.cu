#include "../../kernels/gemm/packed_swiglu_sm110.cuh"

extern "C" cudaError_t apxinf_packed_swiglu_fill_sm110(
    unsigned short* lut, cudaStream_t stream) {
    packed_swiglu_gate::fill<<<256, 256, 0, stream>>>(lut);
    return cudaGetLastError();
}

extern "C" cudaError_t apxinf_packed_swiglu_m10_k768_n3072_sm110(
    const __nv_bfloat16* input, const uint4* gate_up, const uint4* down,
    const unsigned short* lut, const __nv_bfloat16* gate_bias,
    const __nv_bfloat16* up_bias, const __nv_bfloat16* down_bias,
    __nv_bfloat16* product, float* partial, const __nv_bfloat162* residual,
    const __nv_bfloat162* gate_style, const __nv_bfloat162* scale,
    const __nv_bfloat162* shift, __nv_bfloat162* hidden,
    __nv_bfloat162* modulated, float eps, cudaStream_t stream) {
    packed_swiglu_gate::gate_up_codec<false><<<96, 128, 0, stream>>>(
        {input, gate_up, lut}, gate_bias, up_bias, product, nullptr, nullptr);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    cudaLaunchAttribute dependency{};
    dependency.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    dependency.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(24, 3);
    config.blockDim = dim3(64);
    config.stream = stream;
    config.attrs = &dependency;
    config.numAttrs = 1;
    status = cudaLaunchKernelEx(&config, packed_swiglu_down::down_codec,
        packed_swiglu_down::Plan{product, down}, partial);
    if (status != cudaSuccess) return status;
    using namespace packed_swiglu_down;
    finish_gated_modulation<true><<<kResidualRows, kResidualThreads, 0, stream>>>(
        partial, down_bias, nullptr, residual, gate_style + kResidualWidth,
        scale, shift, hidden, modulated, eps);
    return cudaGetLastError();
}

extern "C" cudaError_t apxinf_gated_rms_modulated_sm110(
    const __nv_bfloat162* branch, const __nv_bfloat162* residual,
    const __nv_bfloat162* gate_style, const __nv_bfloat162* scale,
    const __nv_bfloat162* shift, __nv_bfloat162* hidden, __nv_bfloat162* modulated,
    float eps, cudaStream_t stream) {
    using namespace packed_swiglu_down;
    finish_gated_modulation<false><<<kResidualRows, kResidualThreads, 0, stream>>>(
        nullptr, nullptr, branch, residual, gate_style + kResidualWidth,
        scale, shift, hidden, modulated, eps);
    return cudaGetLastError();
}
