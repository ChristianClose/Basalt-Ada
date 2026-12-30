use super::*;

#[test]
fn cuda_version_decodes_nvml_encoding() {
    // NVML packs CUDA as major*1000 + minor*10; 13030 is CUDA 13.3.
    assert_eq!(format_cuda_version(13030), "13.3");
    assert_eq!(format_cuda_version(12080), "12.8");
    assert_eq!(format_cuda_version(12020), "12.2");
}

#[test]
fn throttle_names_the_set_reason_bits() {
    assert_eq!(throttle_reasons(Some(0x20)).as_deref(), Some("thermal"));
    assert_eq!(
        throttle_reasons(Some(0x4 | 0x80)).as_deref(),
        Some("power cap, power brake")
    );
    // nothing holding the clocks down is an empty string, not None
    assert_eq!(throttle_reasons(Some(0)).as_deref(), Some(""));
    // NVML unable to say is None
    assert_eq!(throttle_reasons(None), None);
}

#[test]
fn nvml_str_stops_at_the_nul() {
    assert_eq!(
        nvml_str(b"NVIDIA GeForce RTX 4080 SUPER\0\0"),
        "NVIDIA GeForce RTX 4080 SUPER"
    );
    assert_eq!(nvml_str(&[0u8; 4]), "");
    // an unterminated buffer yields all of it (lenient, like Python's decode)
    assert_eq!(nvml_str(b"abc"), "abc");
}

#[test]
fn the_nvml_memory_v2_struct_is_forty_bytes() {
    // Python's test_nvml_abi_assertions pins this: the v2 layout must stay 40 bytes or the
    // version tag NVML reads is wrong.
    assert_eq!(std::mem::size_of::<NvmlMemoryV2>(), 40);
}

#[test]
fn the_reader_sees_a_real_gpu() {
    let nv = Nvml::new(0);
    if !nv.ok() {
        return; // no GPU or no driver on this host
    }
    // The reader must produce the figures telemetry expects, live.
    let readings = nv.read();
    assert!(
        readings.mem_total.unwrap_or(0) > 0,
        "a live card must report its total memory, got {readings:?}"
    );
    assert!(nv.name().is_some(), "a live card must report its name");
    assert!(nv.cuda_version().is_some(), "a live driver must report CUDA");
    assert!(nv.driver_version().is_some(), "a live driver must report its version");
    assert!(nv.throttle().is_some(), "a live card must report its clock reasons");
}
