use crate::{AudireError, Result};
use candle_core::Device;
use clap::ValueEnum;

/// Hardware selection shared by every Candle-backed model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum DevicePreference {
    /// Prefer a compiled GPU backend and fall back to CPU.
    #[default]
    Auto,
    Cpu,
    Cuda,
    Metal,
}

impl DevicePreference {
    pub(crate) fn resolve(self) -> Result<Device> {
        match self {
            Self::Auto => auto_device(),
            Self::Cpu => Ok(Device::Cpu),
            Self::Cuda => cuda_device(),
            Self::Metal => metal_device(),
        }
    }
}

fn auto_device() -> Result<Device> {
    #[cfg(feature = "cuda")]
    if let Ok(device) = Device::new_cuda(0) {
        return Ok(device);
    }
    #[cfg(feature = "metal")]
    if let Ok(device) = Device::new_metal(0) {
        return Ok(device);
    }
    Ok(Device::Cpu)
}

#[cfg(feature = "cuda")]
fn cuda_device() -> Result<Device> {
    Device::new_cuda(0).map_err(backend_error)
}

#[cfg(not(feature = "cuda"))]
fn cuda_device() -> Result<Device> {
    Err(AudireError::Backend(
        "CUDA support is not compiled in; rebuild with --features cuda".into(),
    ))
}

#[cfg(feature = "metal")]
fn metal_device() -> Result<Device> {
    Device::new_metal(0).map_err(backend_error)
}

#[cfg(not(feature = "metal"))]
fn metal_device() -> Result<Device> {
    Err(AudireError::Backend(
        "Metal support is not compiled in; rebuild with --features metal".into(),
    ))
}

#[cfg(any(feature = "cuda", feature = "metal"))]
fn backend_error(error: candle_core::Error) -> AudireError {
    AudireError::Backend(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_is_always_available() {
        assert!(matches!(
            DevicePreference::Cpu.resolve().unwrap(),
            Device::Cpu
        ));
    }
}
