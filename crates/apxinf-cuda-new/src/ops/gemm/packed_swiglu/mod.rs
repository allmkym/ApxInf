//! Fixed BF16 biased SwiGLU with down projection and a residual/RMS epilogue.
//! The N8-major activation and FP32 down planes stay private to the operator.
//! Unsupported devices use the caller's ordinary GEMMs.
#[cfg(apxinf_segmented_attention_sm110)]
use super::packed_bf16_layout as layout;

use apxinf_core::{Error, Result, Tensor};

use crate::{CudaBuffer, CudaContext};

#[cfg(apxinf_segmented_attention_sm110)]
use {
    crate::{ffi::raw::cuda_runtime as raw, workspace},
    apxinf_core::{DType, Shape},
    std::ffi::c_void,
};

#[cfg(apxinf_segmented_attention_sm110)]
unsafe extern "C" {
    fn apxinf_packed_swiglu_fill_sm110(
        lut: *mut c_void,
        stream: raw::cudaStream_t,
    ) -> raw::cudaError_t;
    fn apxinf_packed_swiglu_m10_k768_n3072_sm110(
        input: *const c_void,
        gate_up: *const c_void,
        down: *const c_void,
        lut: *const c_void,
        gate_bias: *const c_void,
        up_bias: *const c_void,
        down_bias: *const c_void,
        product: *mut c_void,
        partial: *mut c_void,
        residual: *const c_void,
        gate_style: *const c_void,
        scale: *const c_void,
        shift: *const c_void,
        hidden: *mut c_void,
        modulated: *mut c_void,
        eps: f32,
        stream: raw::cudaStream_t,
    ) -> raw::cudaError_t;
}

/// Immutable packed images can only be constructed from validated BF16 weights.
pub struct PackedSwiGluWeights {
    #[cfg(apxinf_segmented_attention_sm110)]
    gate_up: CudaBuffer,
    #[cfg(apxinf_segmented_attention_sm110)]
    down: CudaBuffer,
}

/// One activation table per loaded model. Construct before preparation/capture.
pub struct PackedSwiGlu {
    #[cfg(apxinf_segmented_attention_sm110)]
    lut: CudaBuffer,
}

/// Epilogue inputs for the staged BF16 residual and non-affine RMS modulation.
pub struct ResidualRmsModulation<'a> {
    pub residual: &'a Tensor,
    /// `[1, 3, 768]` style in shift, scale, gate order. Only the gate row is read.
    pub gate_style: &'a Tensor,
    /// The next projection's pre-rounded `1 + scale`, expanded to `[10, 768]`.
    pub scale: &'a Tensor,
    /// The next projection's shift, expanded to `[10, 768]`.
    pub shift: &'a Tensor,
    pub eps: f32,
}

impl PackedSwiGlu {
    /// The initial implementation supports the fixed 10×768 input and 3072-wide hidden path.
    pub fn supports(ctx: &CudaContext, rows: usize, width: usize, inner: usize) -> bool {
        cfg!(apxinf_segmented_attention_sm110) && ctx.caps().sm == 110
            && (rows, width, inner) == (10, 768, 3072)
    }

    pub fn new(ctx: &CudaContext) -> Result<Self> {
        if !Self::supports(ctx, 10, 768, 3072) {
            return Err(Error::Other("packed SwiGLU requires a native SM110 build".into()));
        }
        #[cfg(apxinf_segmented_attention_sm110)]
        {
            if workspace::is_capturing() {
                return Err(Error::Other("prepare packed SwiGLU before capture".into()));
            }
            let lut = CudaBuffer::alloc(65536 * 2, ctx.device_id()).map_err(Error::Cuda)?;
            let stream = ctx.stream();
            stream.with_current_device(|| unsafe {
                raw::check_cuda(apxinf_packed_swiglu_fill_sm110(lut.ptr(), stream.handle()))
            }).map_err(Error::Cuda)?;
            // The immutable table is ready even when the caller prepares on another stream.
            ctx.synchronize().map_err(Error::Cuda)?;
            Ok(Self { lut })
        }
        #[cfg(not(apxinf_segmented_attention_sm110))]
        unreachable!()
    }

    /// Pack validated CPU checkpoint weights in [out, in] order. Decline images
    /// that are no smaller than dense storage rather than keeping both copies.
    pub fn try_pack(
        &self, ctx: &CudaContext, gate: &Tensor, up: &Tensor, down: &Tensor,
    ) -> Result<Option<PackedSwiGluWeights>> {
        #[cfg(apxinf_segmented_attention_sm110)]
        {
            use apxinf_core::Device;
            use layout::{pack, Layout};
            if !Self::supports(ctx, 10, 768, 3072) || workspace::is_capturing() {
                return Err(Error::Other("pack SwiGLU weights before capture on SM110".into()));
            }
            for (tensor, shape) in [(gate, [3072, 768]), (up, [3072, 768]), (down, [768, 3072])] {
                if tensor.device() != Device::Cpu || tensor.dtype() != DType::BF16 || tensor.shape().dims() != shape {
                    return Err(Error::Other("packed SwiGLU expects BF16 CPU checkpoint weights in [out, in] order".into()));
                }
            }
            let codes = |t: &Tensor| -> Result<Vec<u16>> {
                Ok(t.as_bf16()?.iter().map(|v| v.to_bits()).collect())
            };
            let gate_up = pack(Layout::GateUp { gate: &codes(gate)?, up: &codes(up)? });
            let down_image = pack(Layout::Down { weight: &codes(down)? });
            let (Some(gate_up), Some(down_image)) = (gate_up, down_image) else {
                return Err(Error::Other("packed SwiGLU layout size mismatch".into()));
            };
            if gate_up.len() * 4 + down_image.len() * 4 >= gate.size_in_bytes() + up.size_in_bytes() + down.size_in_bytes() {
                return Ok(None);
            }
            let upload = |image: Vec<u32>| -> Result<CudaBuffer> {
                let bytes: Vec<_> = image.into_iter().flat_map(u32::to_le_bytes).collect();
                let out = CudaBuffer::alloc(bytes.len(), ctx.device_id()).map_err(Error::Cuda)?;
                out.copy_from_host(&bytes).map_err(Error::Cuda)?;
                Ok(out)
            };
            Ok(Some(PackedSwiGluWeights { gate_up: upload(gate_up)?, down: upload(down_image)? }))
        }
        #[cfg(not(apxinf_segmented_attention_sm110))]
        {
            let _ = (ctx, gate, up, down);
            Ok(None)
        }
    }

    /// Return the updated residual and the normalized/modulated next input,
    /// both as contiguous BF16 tensors on the current context stream.
    pub fn run(
        &self, ctx: &CudaContext, input: &Tensor, weights: &PackedSwiGluWeights,
        bias: [&Tensor; 3], epilogue: ResidualRmsModulation<'_>,
    ) -> Result<(Tensor, Tensor)> {
        #[cfg(apxinf_segmented_attention_sm110)]
        {
            if !Self::supports(ctx, 10, 768, 3072) || input.shape().dims() != [10, 768]
                || input.dtype() != DType::BF16
            {
                return Err(Error::Other("invalid packed SwiGLU input".into()));
            }
            for (b, cols) in bias.into_iter().zip([3072, 3072, 768]) {
                if b.shape().dims() != [cols] || b.dtype() != DType::BF16 {
                    return Err(Error::Other("invalid packed SwiGLU bias".into()));
                }
            }
            let ResidualRmsModulation { residual, gate_style, scale, shift, eps } = epilogue;
            for (tensor, shape) in [(residual, &[10, 768][..]), (gate_style, &[1, 3, 768]),
                                    (scale, &[10, 768]), (shift, &[10, 768])] {
                if tensor.dtype() != DType::BF16 || tensor.shape().dims() != shape {
                    return Err(Error::Other("invalid packed SwiGLU residual or modulation operand".into()));
                }
            }
            if !eps.is_finite() || eps <= 0.0 {
                return Err(Error::Other("packed SwiGLU RMS epsilon must be finite and positive".into()));
            }
            let stream = ctx.stream();
            workspace::validate_capture_target(ctx.device_id(), stream.handle() as usize)?;
            let buffer = |t: &Tensor| CudaBuffer::from_tensor(t).map_err(Error::Cuda);
            let (a, gb, ub, db) = (buffer(input)?, buffer(bias[0])?, buffer(bias[1])?, buffer(bias[2])?);
            let residual = buffer(residual)?;
            let gate_style = buffer(gate_style)?;
            let scale = buffer(scale)?;
            let shift = buffer(shift)?;
            let bindings = [(&a, 16), (&gb, 4), (&ub, 4), (&db, 2), (&self.lut, 2),
                            (&weights.gate_up, 16), (&weights.down, 16), (&residual, 4),
                            (&gate_style, 4), (&scale, 4), (&shift, 4)];
            for (b, align) in bindings {
                if b.device() != ctx.device_id() || b.ptr() as usize % align != 0 {
                    return Err(Error::Other("invalid packed SwiGLU device or alignment".into()));
                }
            }
            let product = workspace::output_buffer(ctx, 10 * 3072 * 2)?;
            let partial = workspace::output_buffer(ctx, 3 * 10 * 768 * 4)?;
            let hidden = ctx.allocate_output(Shape::new(vec![10, 768]), DType::BF16)?;
            let modulated = ctx.allocate_output(Shape::new(vec![10, 768]), DType::BF16)?;
            let hidden_buffer = buffer(&hidden)?;
            let modulated_buffer = buffer(&modulated)?;
            // Keep graph pointers valid without extending arena suballocation leases.
            for b in bindings.into_iter().map(|(buffer, _)| buffer)
                .chain([&product, &partial, &hidden_buffer, &modulated_buffer]) {
                workspace::retain_buffer(&b.retained_for_execution());
            }
            stream.with_current_device(|| unsafe {
                raw::check_cuda(apxinf_packed_swiglu_m10_k768_n3072_sm110(
                    a.ptr(), weights.gate_up.ptr(), weights.down.ptr(), self.lut.ptr(),
                    gb.ptr(), ub.ptr(), db.ptr(), product.ptr(), partial.ptr(), residual.ptr(),
                    gate_style.ptr(), scale.ptr(), shift.ptr(), hidden_buffer.ptr(),
                    modulated_buffer.ptr(), eps, stream.handle(),
                ))
            }).map_err(Error::Cuda)?;
            Ok((hidden, modulated))
        }
        #[cfg(not(apxinf_segmented_attention_sm110))]
        {
            let _ = (ctx, input, weights, bias, epilogue);
            Err(Error::Other("packed SwiGLU is not compiled for this build".into()))
        }
    }
}
