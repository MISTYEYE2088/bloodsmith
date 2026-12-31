//! Subprocess execution with bounded pipe capture and strict wall-clock timeouts.

use anyhow::{bail, Context, Result};
use std::io::Read;
use std::process::{Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

const MAX_CAPTURE_BYTES: usize = 256 * 1024;
const DIAGNOSTIC_TAIL_BYTES: usize = 4096;

/// Captured result from a completed subprocess.
#[derive(Debug)]
pub(crate) struct CommandOutput {
    pub(crate) status: ExitStatus,
    pub(crate) stdout: Vec<u8>,
    pub(crate) stderr: Vec<u8>,
}

struct PipeCapture {
    bytes: Vec<u8>,
}

fn spawn_pipe_reader<R: Read + Send + 'static>(mut reader: R) -> mpsc::Receiver<PipeCapture> {
    let (tx, rx) = mpsc::sync_channel(1);
    thread::spawn(move || {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 8192];
        loop {
            match reader.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    buf.extend_from_slice(&chunk[..n]);
                    if buf.len() > MAX_CAPTURE_BYTES * 2 {
                        let excess = buf.len() - MAX_CAPTURE_BYTES;
                        buf.drain(..excess);
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        if buf.len() > MAX_CAPTURE_BYTES {
            let excess = buf.len() - MAX_CAPTURE_BYTES;
            buf.drain(..excess);
        }
        let _ = tx.send(PipeCapture { bytes: buf });
    });
    rx
}

#[cfg(unix)]
fn kill_process_group(pid: u32) {
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    const SIGKILL: i32 = 9;
    if let Ok(pgid) = i32::try_from(pid) {
        if pgid > 0 {
            // SAFETY: sends SIGKILL to the dedicated process group (-pgid) created via
            // `CommandExt::process_group(0)` so compiler/linker descendants cannot leak.
            unsafe {
                let _ = kill(-pgid, SIGKILL);
            }
        }
    }
}

/// Runs `cmd` with stdin detached, isolates it in its own POSIX process group,
/// concurrently drains stdout/stderr into bounded buffers, and enforces `timeout`.
pub(crate) fn run_command_with_timeout(
    cmd: &mut Command,
    timeout: Duration,
    label: &str,
) -> Result<CommandOutput> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }

    // Retry transient Linux ETXTBSY (os error 26) caused when a concurrent thread forks while
    // another thread just closed a freshly written executable wrapper or test script.
    let mut child = {
        let mut attempt = 0u32;
        loop {
            match cmd.spawn() {
                Ok(c) => break c,
                Err(err)
                    if (err.kind() == std::io::ErrorKind::ExecutableFileBusy
                        || err.raw_os_error() == Some(26))
                        && attempt < 6 =>
                {
                    attempt += 1;
                    thread::sleep(Duration::from_millis(10 * u64::from(attempt)));
                }
                Err(err) => {
                    return Err(err).with_context(|| format!("failed to spawn command ({label})"));
                }
            }
        }
    };

    let pid = child.id();
    let stdout_rx = child.stdout.take().map(spawn_pipe_reader);
    let stderr_rx = child.stderr.take().map(spawn_pipe_reader);

    let deadline = Instant::now() + timeout;
    let mut poll_sleep = Duration::from_millis(5);

    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let stdout = stdout_rx
                    .and_then(|rx| rx.recv_timeout(Duration::from_secs(2)).ok())
                    .map(|c| c.bytes)
                    .unwrap_or_default();
                let stderr = stderr_rx
                    .and_then(|rx| rx.recv_timeout(Duration::from_secs(2)).ok())
                    .map(|c| c.bytes)
                    .unwrap_or_default();
                return Ok(CommandOutput {
                    status,
                    stdout,
                    stderr,
                });
            }
            Ok(None) => {
                let now = Instant::now();
                if now >= deadline {
                    #[cfg(unix)]
                    kill_process_group(pid);
                    let _ = child.kill();
                    let _ = child.wait();
                    let stderr = stderr_rx
                        .and_then(|rx| rx.recv_timeout(Duration::from_millis(250)).ok())
                        .map(|c| c.bytes)
                        .unwrap_or_default();
                    let tail = format_tail(&stderr);
                    if tail.is_empty() {
                        bail!(
                            "command timed out after {:.1}s ({label})",
                            timeout.as_secs_f64()
                        );
                    } else {
                        bail!(
                            "command timed out after {:.1}s ({label}); stderr tail:\n{tail}",
                            timeout.as_secs_f64()
                        );
                    }
                }
                let remaining = deadline.saturating_duration_since(now);
                thread::sleep(poll_sleep.min(remaining));
                poll_sleep = (poll_sleep * 2).min(Duration::from_millis(50));
            }
            Err(err) => {
                #[cfg(unix)]
                kill_process_group(pid);
                let _ = child.kill();
                let _ = child.wait();
                return Err(err).with_context(|| format!("failed waiting on command ({label})"));
            }
        }
    }
}

/// Formats a bounded diagnostic snippet from stderr/stdout for error reporting.
pub(crate) fn format_failure_diagnostics(out: &CommandOutput) -> String {
    let stderr_tail = format_tail(&out.stderr);
    let stdout_tail = format_tail(&out.stdout);
    match (stderr_tail.is_empty(), stdout_tail.is_empty()) {
        (false, false) => format!("stderr:\n{stderr_tail}\nstdout:\n{stdout_tail}"),
        (false, true) => format!("stderr:\n{stderr_tail}"),
        (true, false) => format!("stdout:\n{stdout_tail}"),
        (true, true) => String::from("<no output>"),
    }
}

fn format_tail(bytes: &[u8]) -> String {
    let slice = if bytes.len() > DIAGNOSTIC_TAIL_BYTES {
        &bytes[bytes.len() - DIAGNOSTIC_TAIL_BYTES..]
    } else {
        bytes
    };
    String::from_utf8_lossy(slice).trim().to_string()
}
