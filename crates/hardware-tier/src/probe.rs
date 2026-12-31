//! Fast, zero-permission cross-platform system hardware probe (<5 ms).

use std::path::{Path, PathBuf};

use shared_types::{GpuAccelerationClass, HardwareProfile};

const GIB: u64 = 1024 * 1024 * 1024;

/// Probes the current host's RAM, CPU cores, GPU class, chip name, and available disk space
/// around Bugle's cache directory without requesting any OS privacy permissions.
pub fn probe_host_hardware() -> HardwareProfile {
    let probe_path = dirs::cache_dir()
        .or_else(dirs::home_dir)
        .unwrap_or_else(std::env::temp_dir);
    probe_host_hardware_at(&probe_path)
}

pub fn probe_host_hardware_at(disk_path: &Path) -> HardwareProfile {
    let logical_cores = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(4);
    let physical_cores = probe_physical_cores().unwrap_or(logical_cores).max(1);
    let total_ram_bytes = probe_total_ram_bytes().unwrap_or(8 * GIB);
    let free_disk_bytes = probe_free_disk_bytes(disk_path).unwrap_or(10 * GIB);
    let chip_name = probe_chip_name();
    let apple_silicon = cfg!(all(target_os = "macos", target_arch = "aarch64"));
    let gpu_class = probe_gpu_class(apple_silicon);

    HardwareProfile {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        total_ram_bytes,
        total_ram_gb: bytes_to_rounded_gb(total_ram_bytes),
        logical_cores,
        physical_cores,
        gpu_class,
        apple_silicon,
        free_disk_bytes,
        free_disk_gb: (free_disk_bytes / GIB) as u32,
        chip_name,
    }
}

pub(crate) fn bytes_to_rounded_gb(bytes: u64) -> u32 {
    if bytes == 0 {
        return 0;
    }
    ((bytes as f64) / (GIB as f64)).round().max(1.0) as u32
}

#[cfg(target_os = "macos")]
fn sysctl_u64(name: &str) -> Option<u64> {
    use std::ffi::CString;
    let cname = CString::new(name).ok()?;
    let mut val: u64 = 0;
    let mut size = std::mem::size_of::<u64>();
    let rc = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            (&mut val as *mut u64).cast::<libc::c_void>(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && size == std::mem::size_of::<u64>()).then_some(val)
}

#[cfg(target_os = "macos")]
fn sysctl_u32(name: &str) -> Option<u32> {
    use std::ffi::CString;
    let cname = CString::new(name).ok()?;
    let mut val: u32 = 0;
    let mut size = std::mem::size_of::<u32>();
    let rc = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            (&mut val as *mut u32).cast::<libc::c_void>(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && size == std::mem::size_of::<u32>()).then_some(val)
}

#[cfg(target_os = "macos")]
fn sysctl_string(name: &str) -> Option<String> {
    use std::ffi::CString;
    let cname = CString::new(name).ok()?;
    let mut size: usize = 0;
    let rc = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            std::ptr::null_mut(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || size == 0 || size > 512 {
        return None;
    }
    let mut buf = vec![0u8; size];
    let rc = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            buf.as_mut_ptr().cast::<libc::c_void>(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return None;
    }
    while buf.last() == Some(&0) {
        buf.pop();
    }
    String::from_utf8(buf)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

#[cfg(target_os = "macos")]
fn probe_total_ram_bytes() -> Option<u64> {
    sysctl_u64("hw.memsize")
}

#[cfg(target_os = "macos")]
fn probe_physical_cores() -> Option<u32> {
    sysctl_u32("hw.physicalcpu")
}

#[cfg(target_os = "macos")]
fn probe_chip_name() -> Option<String> {
    sysctl_string("machdep.cpu.brand_string")
}

#[cfg(target_os = "linux")]
fn probe_total_ram_bytes() -> Option<u64> {
    let raw = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_linux_memtotal_bytes(&raw)
}

#[cfg(any(target_os = "linux", test))]
pub(crate) fn parse_linux_memtotal_bytes(meminfo: &str) -> Option<u64> {
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn probe_physical_cores() -> Option<u32> {
    let raw = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let mut pairs = std::collections::HashSet::new();
    let mut phys_id: Option<u32> = None;
    let mut core_id: Option<u32> = None;
    for line in raw.lines() {
        if line.trim().is_empty() {
            if let (Some(p), Some(c)) = (phys_id.take(), core_id.take()) {
                pairs.insert((p, c));
            }
            continue;
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            if key == "physical id" {
                phys_id = v.trim().parse().ok();
            } else if key == "core id" {
                core_id = v.trim().parse().ok();
            }
        }
    }
    if let (Some(p), Some(c)) = (phys_id, core_id) {
        pairs.insert((p, c));
    }
    if !pairs.is_empty() {
        Some(pairs.len() as u32)
    } else {
        None
    }
}

#[cfg(target_os = "linux")]
fn probe_chip_name() -> Option<String> {
    let raw = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    for line in raw.lines() {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("model name") {
                let name = v.trim();
                if !name.is_empty() {
                    return Some(name.to_string());
                }
            }
        }
    }
    None
}

#[cfg(target_os = "windows")]
fn probe_total_ram_bytes() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    (ok != 0 && status.ull_total_phys > 0).then_some(status.ull_total_phys)
}

#[cfg(target_os = "windows")]
fn probe_physical_cores() -> Option<u32> {
    None
}

#[cfg(target_os = "windows")]
fn probe_chip_name() -> Option<String> {
    std::env::var("PROCESSOR_IDENTIFIER")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
fn probe_total_ram_bytes() -> Option<u64> {
    None
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
fn probe_physical_cores() -> Option<u32> {
    None
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
fn probe_chip_name() -> Option<String> {
    None
}

#[cfg(unix)]
fn probe_free_disk_bytes(path: &Path) -> Option<u64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let existing = first_existing_ancestor(path)?;
    let cpath = CString::new(existing.as_os_str().as_bytes()).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(cpath.as_ptr(), &mut stat) };
    if rc != 0 {
        return None;
    }
    let avail = u64::from(stat.f_bavail);
    let frsize = if stat.f_frsize > 0 {
        stat.f_frsize as u64
    } else {
        stat.f_bsize as u64
    };
    Some(avail.saturating_mul(frsize))
}

#[cfg(target_os = "windows")]
fn probe_free_disk_bytes(path: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    extern "system" {
        fn GetDiskFreeSpaceExW(
            lp_directory_name: *const u16,
            lp_free_bytes_available_to_caller: *mut u64,
            lp_total_number_of_bytes: *mut u64,
            lp_total_number_of_free_bytes: *mut u64,
        ) -> i32;
    }
    let existing = first_existing_ancestor(path)?;
    let mut wide: Vec<u16> = existing.as_os_str().encode_wide().collect();
    wide.push(0);
    let mut free_avail: u64 = 0;
    let mut total: u64 = 0;
    let mut total_free: u64 = 0;
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut free_avail,
            &mut total,
            &mut total_free,
        )
    };
    (ok != 0).then_some(free_avail)
}

#[cfg(not(any(unix, target_os = "windows")))]
fn probe_free_disk_bytes(_path: &Path) -> Option<u64> {
    None
}

fn first_existing_ancestor(path: &Path) -> Option<PathBuf> {
    let mut cur = Some(path);
    while let Some(p) = cur {
        if p.exists() {
            return Some(p.to_path_buf());
        }
        cur = p.parent();
    }
    None
}

fn probe_gpu_class(apple_silicon: bool) -> GpuAccelerationClass {
    if apple_silicon {
        return GpuAccelerationClass::AppleSiliconUnified;
    }
    #[cfg(target_os = "linux")]
    {
        // Fast, zero-subprocess check for NVIDIA/AMD discrete DRM devices in sysfs.
        if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
            for entry in entries.flatten() {
                let vendor_path = entry.path().join("device/vendor");
                if let Ok(vendor) = std::fs::read_to_string(&vendor_path) {
                    let v = vendor.trim().to_ascii_lowercase();
                    // 0x10de = NVIDIA, 0x1002 = AMD
                    if v == "0x10de" || v == "0x1002" {
                        return GpuAccelerationClass::DiscreteGpu;
                    }
                }
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        // Presence of NVIDIA driver DLL in System32 is a fast (<1ms) zero-subprocess signal for CUDA.
        if let Ok(root) = std::env::var("SystemRoot") {
            let nv = Path::new(&root).join("System32").join("nvcuda.dll");
            if nv.exists() {
                return GpuAccelerationClass::DiscreteGpu;
            }
        }
    }
    GpuAccelerationClass::CpuOnly
}
