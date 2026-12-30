#[allow(unused_imports)]
use super::*;

/// The encoder's scratch directory: images in, embeddings out, shared with the encoder process by path. The Windows
/// Low-integrity labeled folder applies only when `os.name == "nt"`, so the ordinary private folder is all this needs
/// here. `_vision_dir` in `vision.py`.
pub(super) fn vision_dir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("basalt-vision-{}", uuid::Uuid::new_v4().simple()));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// How to start the `basalt-vision` encoder: its command line and its environment. The restart tuple — Python's
/// `spawn` is `(args, log, env)`; the log is the encoder's stderr, which this build sends to `/dev/null`.
#[derive(Clone, Debug)]
pub struct SpawnSpec {
    /// The encoder's command line: the binary and its arguments, exactly as it will be `exec`'d.
    pub args: Vec<String>,
    /// The encoder's whole environment, replacing the server's; `None` inherits it. `vision_env` builds it.
    pub env: Option<BTreeMap<String, String>>,
}

/// The pipe to the `basalt-vision` encoder. One implementation talks to the real subprocess
/// (`SubprocessPipe`); the tests swap in an in-memory fake. Python's `Vision.proc` stdin/stdout.
pub trait SidecarPipe {
    /// One line to the encoder's stdin, flushed. `Err` when the pipe is broken: the encoder has stopped.
    fn write(&mut self, line: &str) -> Result<(), ()>;
    /// One line back from the encoder, waiting at most `timeout`. `Ok(None)` is end of output; `Err` is a silent
    /// encoder (a timeout), which the caller kills.
    fn read(&mut self, timeout: Duration) -> Result<Option<String>, ()>;
    /// Whether the encoder process is still running.
    fn alive(&mut self) -> bool;
    /// Close the encoder's stdin: it sees end of input and finishes its work.
    fn close_stdin(&mut self);
    /// Wait up to `timeout` for the encoder to exit on its own; `true` when it did.
    fn wait_exit(&mut self, timeout: Duration) -> bool;
    /// Kill, reap and close the encoder: its pipes go with it.
    fn cleanup(&mut self);
}

/// The real `basalt-vision` subprocess: its stdin is written to, its stdout is read a line at a time by a helper
/// thread (so a read can time out), and its life is the process's.
pub(super) struct SubprocessPipe {
    pub(super) child: Option<std::process::Child>,
    pub(super) stdin: Option<std::process::ChildStdin>,
    pub(super) rx: Option<std::sync::mpsc::Receiver<String>>,
}

impl SubprocessPipe {
    /// Start the encoder and hand back its pipe. Its stdout is pumped into a channel by a helper thread, so
    /// `read` can time out; the thread ends when the encoder's output does.
    pub(super) fn spawn(spec: &SpawnSpec) -> Result<Self, String> {
        let mut command = std::process::Command::new(
            spec.args
                .first()
                .ok_or("the vision encoder has no command")?,
        );
        command.args(&spec.args[1..]);
        if let Some(env) = &spec.env {
            command.env_clear();
            for (name, value) in env {
                command.env(name, value);
            }
        }
        command
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null());
        let mut child = crate::lifeline::spawn_anchored(command)
            .map_err(|e| format!("the vision encoder did not start: {}", e))?;
        let stdout = child.stdout.take();
        let stdin = child.stdin.take();
        let (tx, rx) = std::sync::mpsc::channel::<String>();
        if let Some(stdout) = stdout {
            std::thread::spawn(move || {
                let mut reader = std::io::BufReader::new(stdout);
                loop {
                    let mut line = String::new();
                    match std::io::BufRead::read_line(&mut reader, &mut line) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {
                            let line = line.trim_end_matches(['\n', '\r']).to_string();
                            if tx.send(line).is_err() {
                                break;
                            }
                        }
                    }
                }
            });
        }
        Ok(SubprocessPipe {
            child: Some(child),
            stdin,
            rx: Some(rx),
        })
    }
}

impl SidecarPipe for SubprocessPipe {
    fn write(&mut self, line: &str) -> Result<(), ()> {
        let stdin = self.stdin.as_mut().ok_or(())?;
        stdin.write_all(line.as_bytes()).map_err(|_| ())?;
        stdin.flush().map_err(|_| ())
    }
    fn read(&mut self, timeout: Duration) -> Result<Option<String>, ()> {
        let rx = match self.rx.as_ref() {
            Some(rx) => rx,
            None => return Ok(None),
        };
        match rx.recv_timeout(timeout) {
            Ok(line) => Ok(Some(line)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => Err(()),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => Ok(None),
        }
    }
    fn alive(&mut self) -> bool {
        match self.child.as_mut() {
            Some(child) => matches!(child.try_wait(), Ok(None)),
            None => false,
        }
    }
    fn close_stdin(&mut self) {
        // Dropping the only stdin handle closes the pipe: the encoder sees end of input.
        self.stdin = None;
    }
    fn wait_exit(&mut self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            let exited = match self.child.as_mut() {
                Some(child) => match child.try_wait() {
                    Ok(Some(_)) | Err(_) => true,
                    Ok(None) => false,
                },
                None => true,
            };
            if exited {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    fn cleanup(&mut self) {
        if let Some(child) = self.child.as_mut() {
            let _ = child.kill();
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let done = match self.child.as_mut() {
                Some(child) => matches!(child.try_wait(), Ok(Some(_)) | Err(_)),
                None => true,
            };
            if done || Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        self.child = None;
        self.stdin = None;
        self.rx = None;
    }
}

/// The `basalt-vision` encoder subprocess and its life: the `READY`/`VIDEO` start handshake, the `ENC`/`ENCV`
/// round trips, and the `QUIT`/restart/unload lifecycle. `Vision.proc` and its `_start`/`_enc`/`_encv`/`_quit`
/// methods in `vision.py`; a `Vision` carrying one delegates its encoder to it.
pub struct Sidecar {
    /// How to start the encoder, kept for `restart`.
    pub(super) spawn: SpawnSpec,
    /// The encoder's pipe, None when it is not running.
    pub(super) pipe: Option<Box<dyn SidecarPipe>>,
    /// Whether the encoder has been stopped deliberately; `alive` is False until a fresh `start`.
    pub(super) stopped: bool,
    /// Whether the encoder reads video, from its `VIDEO` start line: "on ..." or "off ...", None before it has
    /// said.
    pub(super) video: Option<String>,
    /// How long the last start took to answer `READY`, in seconds.
    pub(super) ready_s: f64,
}

impl Sidecar {
    /// A sidecar that has not started: `spawn` is kept for `restart`, and there is no pipe yet.
    pub fn new(spawn: SpawnSpec) -> Self {
        Sidecar {
            spawn,
            pipe: None,
            stopped: true,
            video: None,
            ready_s: 0.0,
        }
    }

    #[cfg(test)]
    pub(super) fn with_pipe(spawn: SpawnSpec, pipe: Box<dyn SidecarPipe>) -> Self {
        Sidecar {
            spawn,
            pipe: Some(pipe),
            stopped: true,
            video: None,
            ready_s: 0.0,
        }
    }

    /// Start the encoder and wait for `READY`. `Vision._start`.
    pub fn start(&mut self) -> Result<(), String> {
        let pipe = SubprocessPipe::spawn(&self.spawn)?;
        self.start_with(Box::new(pipe))
    }

    /// The start handshake over an already-spawned `pipe`: read its first line, take a `VIDEO ...` line if it
    /// leads, and require `READY`. Any failure stops the sidecar and cleans the pipe up. `Vision._start`.
    pub(super) fn start_with(&mut self, pipe: Box<dyn SidecarPipe>) -> Result<(), String> {
        let started = Instant::now();
        self.pipe = Some(pipe);
        let mut line = match self.read_line(
            Duration::from_secs_f64(VISION_READY_S),
            "the vision encoder did not start",
        ) {
            Ok(line) => line,
            Err(message) => {
                self.fail();
                return Err(message);
            }
        };
        if line.starts_with("VIDEO ") {
            self.video = Some(line[6..].trim().to_string());
            line = match self.read_line(
                Duration::from_secs_f64(VISION_READY_S),
                "the vision encoder did not start",
            ) {
                Ok(line) => line,
                Err(message) => {
                    self.fail();
                    return Err(message);
                }
            };
        }
        if !line.starts_with("READY") {
            self.fail();
            return Err(format!("the vision encoder did not start: {}", line.trim()));
        }
        self.ready_s = started.elapsed().as_secs_f64();
        self.stopped = false;
        Ok(())
    }

    /// One line from the encoder, waiting at most `timeout`. End of output is an empty line; a silent encoder is
    /// an `Err` carrying the message Python's `_readline` raises after killing it. `Vision._readline`.
    pub(super) fn read_line(&mut self, timeout: Duration, what: &str) -> Result<String, String> {
        let pipe = match self.pipe.as_mut() {
            Some(pipe) => pipe,
            None => return Ok(String::new()),
        };
        match pipe.read(timeout) {
            Ok(Some(line)) => Ok(line),
            Ok(None) => Ok(String::new()),
            Err(()) => Err(format!(
                "{}: it said nothing for {} s",
                what,
                timeout.as_secs()
            )),
        }
    }

    /// One ENC round trip with the sidecar: its `OK <n> ...` or `ERR ...` line. `Vision._enc`.
    pub fn enc(&mut self, img: &Path, out: &Path) -> Result<String, String> {
        if self.pipe.is_none() {
            self.stopped = true;
            return Ok(String::new());
        }
        let (img, out) = match self.quote_paths(img, out) {
            Some(paths) => paths,
            None => return self.stopped_empty(),
        };
        self.round_trip(
            format!("ENC {} {}\n", img, out),
            "the image could not be read",
        )
    }

    /// One ENCV round trip with the sidecar: its `OK <groups> ...` or `ERR ...` line. `Vision._encv`.
    pub fn encv(&mut self, vid: &Path, out: &Path, words: &str) -> Result<String, String> {
        if self.pipe.is_none() {
            self.stopped = true;
            return Ok(String::new());
        }
        let (vid, out) = match self.quote_paths(vid, out) {
            Some(paths) => paths,
            None => return self.stopped_empty(),
        };
        let line = format!("ENCV {} {} {}", vid, out, words);
        self.round_trip(
            format!("{}\n", line.trim_end()),
            "the video could not be read",
        )
    }

    /// Write one line and read the encoder's answer to it — the shared shape of `enc` and `encv`.
    pub(super) fn round_trip(&mut self, line: String, what: &str) -> Result<String, String> {
        if !self.write_line(&line) {
            return self.stopped_empty();
        }
        let answer = match self.read_line(Duration::from_secs_f64(VISION_ENCODE_S), what) {
            Ok(line) => line,
            Err(message) => {
                self.fail();
                return Err(message);
            }
        };
        let line = answer.trim().to_string();
        if line.is_empty() {
            self.stopped = true;
            self.cleanup();
        }
        Ok(line)
    }

    /// The two paths quoted for an encoder line, or None when a path cannot be quoted — Python's `_enc`/`_encv`
    /// catch that `ValueError` and report it as a stopped encoder.
    pub(super) fn quote_paths(&self, first: &Path, second: &Path) -> Option<(String, String)> {
        let first_lossy = first.to_string_lossy();
        let second_lossy = second.to_string_lossy();
        let first = enc_path(&first_lossy).ok()?;
        let second = enc_path(&second_lossy).ok()?;
        Some((first, second))
    }

    /// Write one line to the encoder's stdin; False when the pipe is broken and the encoder has stopped.
    pub(super) fn write_line(&mut self, line: &str) -> bool {
        match self.pipe.as_mut() {
            Some(pipe) => pipe.write(line).is_ok(),
            None => false,
        }
    }

    /// Report a stopped encoder: an empty line, with the pipe cleaned up — what Python's `_enc` returns when the
    /// write fails or a path cannot be quoted.
    pub(super) fn stopped_empty(&mut self) -> Result<String, String> {
        self.stopped = true;
        self.cleanup();
        Ok(String::new())
    }

    /// Mark the encoder stopped and clean its pipe up, as every failure path in `vision.py` does.
    pub(super) fn fail(&mut self) {
        self.stopped = true;
        self.cleanup();
    }

    /// Kill, reap and drop the encoder's pipe. `Vision._cleanup_proc`.
    pub(super) fn cleanup(&mut self) {
        if let Some(mut pipe) = self.pipe.take() {
            pipe.cleanup();
        }
    }

    /// Ask the encoder to finish and exit, then clean it up. `Vision._quit`.
    pub(super) fn quit(&mut self) {
        let mut pipe = match self.pipe.take() {
            Some(pipe) => pipe,
            None => return,
        };
        if pipe.alive() {
            let _ = pipe.write("QUIT\n");
            pipe.close_stdin();
            let _ = pipe.wait_exit(Duration::from_secs(10));
        }
        pipe.cleanup();
    }

    /// Whether the encoder is running: not stopped, and its process is up. `Vision.alive`.
    pub fn alive(&mut self) -> bool {
        !self.stopped && self.pipe.as_mut().map_or(false, |pipe| pipe.alive())
    }

    /// Whether the encoder reads video ("on ..." / "off ..."); None before it has said. `Vision.video_state`.
    pub fn video_state(&self) -> Option<String> {
        self.video.clone()
    }

    /// Stop the encoder; encoded images stay cached on disk. `Vision.unload`.
    pub fn unload(&mut self) {
        self.quit();
        self.stopped = true;
    }

    /// Start the encoder again, keeping the cache. `Vision.restart`.
    pub fn restart(&mut self) -> Result<(), String> {
        self.cleanup();
        self.start()
    }
}
