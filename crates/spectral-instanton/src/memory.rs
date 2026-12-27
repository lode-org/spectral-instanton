//! Memory that a calculation can still take, to refuse one that is too large before it starts.
//!
//! The system hands out more memory than it has, and ends the process once it is used. A
//! refusal that names the cause has to come before that.

use crate::error::SiError;

/// Refuses an allocation of `needed` bytes in all, for `what`, when the system has less.
pub(crate) fn require(needed: usize, what: impl FnOnce() -> String) -> Result<(), SiError> {
    require_of(available(), needed, what)
}

fn require_of(
    available: Option<usize>,
    needed: usize,
    what: impl FnOnce() -> String,
) -> Result<(), SiError> {
    match available {
        Some(available) if needed > available => Err(SiError::Memory {
            what: what().into(),
            needed,
            available,
        }),
        _ => Ok(()),
    }
}

/// Bytes that the process can still take, or `None` where the system does not say.
fn available() -> Option<usize> {
    [free_memory(), left_in_the_group(), left_of_the_limit()]
        .into_iter()
        .flatten()
        .min()
}

/// The number after `key` in a file of the kernel, in the unit of the file.
fn entry(path: &str, key: &str) -> Option<usize> {
    let text = std::fs::read_to_string(path).ok()?;
    let line = text.lines().find_map(|line| line.strip_prefix(key))?;
    line.split_whitespace().next()?.parse().ok()
}

/// What Linux can hand out, with the swap space.
fn free_memory() -> Option<usize> {
    let memory = entry("/proc/meminfo", "MemAvailable:")?;
    let swap = entry("/proc/meminfo", "SwapFree:").unwrap_or(0);
    memory.checked_add(swap)?.checked_mul(1024)
}

/// What the control group of a container or of a batch job leaves. Files that the kernel
/// keeps in memory count as used there, and it drops the inactive ones when it needs to.
fn left_in_the_group() -> Option<usize> {
    let groups = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let own = groups.lines().find_map(|line| line.strip_prefix("0::"))?;
    let mut path = own.trim_end_matches('/');
    let mut left = None;
    loop {
        let folder = format!("/sys/fs/cgroup{path}");
        let largest = entry(&format!("{folder}/memory.max"), "");
        let used = entry(&format!("{folder}/memory.current"), "");
        if let (Some(largest), Some(used)) = (largest, used) {
            let dropped = entry(&format!("{folder}/memory.stat"), "inactive_file ").unwrap_or(0);
            let here = largest.saturating_sub(used.saturating_sub(dropped));
            left = Some(left.map_or(here, |left: usize| left.min(here)));
        }
        match path.rfind('/') {
            Some(parent) => path = &path[..parent],
            None => return left,
        }
    }
}

/// What the limit of the address space of the process leaves.
#[cfg(target_os = "linux")]
fn left_of_the_limit() -> Option<usize> {
    let mut limit = libc::rlimit {
        rlim_cur: libc::RLIM_INFINITY,
        rlim_max: libc::RLIM_INFINITY,
    };
    // SAFETY: `limit` is a valid place for the answer, and the call has no other effect.
    let failed = unsafe { libc::getrlimit(libc::RLIMIT_AS, &mut limit) } != 0;
    if failed || limit.rlim_cur == libc::RLIM_INFINITY {
        return None;
    }
    let used = entry("/proc/self/status", "VmSize:")?.checked_mul(1024)?;
    Some(usize::try_from(limit.rlim_cur).ok()?.saturating_sub(used))
}

#[cfg(not(target_os = "linux"))]
fn left_of_the_limit() -> Option<usize> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn more_than_the_system_has_is_refused_with_the_cause_and_both_sizes() {
        let what = || "a path of 3000 coordinates".to_string();
        let refused = require_of(Some(2_000_000_000), 7_500_000_000, what).unwrap_err();
        assert_eq!(
            refused.to_string(),
            "a path of 3000 coordinates needs 7.5 GB of memory, and 2.0 GB are free"
        );
        assert!(require_of(Some(2_000_000_000), 2_000_000_000, what).is_ok());
        assert!(require_of(None, usize::MAX, what).is_ok());
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn linux_says_how_much_is_free() {
        assert!(available().is_some_and(|bytes| bytes > 0));
        assert!(require(usize::MAX, String::new).is_err());
    }
}
