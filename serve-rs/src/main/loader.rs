#[allow(unused_imports)]
use super::*;


/// server.py:653-654: the `--host`/`--port` words that name something other than the table
/// default and other than the inherited socket's own address — the ones `--listen-fd` leaves
/// unused, reported as a warning beside the socket's address.
pub(crate) fn ignored_listen_flags(
    given_host: &str,
    given_port: u16,
    actual_host: &str,
    actual_port: u16,
) -> Vec<String> {
    let mut ignored = Vec::new();
    if given_host != DEFAULT_HOST && given_host != actual_host {
        ignored.push(format!("--host {given_host}"));
    }
    if given_port != DEFAULT_PORT && given_port != actual_port {
        ignored.push(format!("--port {given_port}"));
    }
    ignored
}

/// handler.py:942-965: the listening TCP socket already open on descriptor `fd` (`--listen-fd`,
/// as systemd socket activation passes one), adopted instead of binding `--host`/`--port`. A
/// descriptor that holds something else — or a socket that is not listening — is refused, never
/// assumed. Python clears the inheritable bit so no process the server starts holds the API's
/// socket; the processes this server spawns inherit it anyway, as they do today.
#[cfg(unix)]
pub(crate) fn listen_socket(fd: i64) -> Result<std::net::TcpListener, String> {
    use std::os::fd::FromRawFd;
    if fd < 0 || fd > i32::MAX as i64 {
        return Err(format!("--listen-fd {fd}: not a socket"));
    }
    let fd = fd as libc::c_int;
    let mut sock_type: libc::c_int = 0;
    let mut len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
    let rc = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_TYPE,
            &mut sock_type as *mut libc::c_int as *mut libc::c_void,
            &mut len,
        )
    };
    if rc != 0 || sock_type != libc::SOCK_STREAM {
        return Err(format!("--listen-fd {fd}: not a socket"));
    }
    let mut accepting: libc::c_int = 0;
    let mut len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
    let rc = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_ACCEPTCONN,
            &mut accepting as *mut libc::c_int as *mut libc::c_void,
            &mut len,
        )
    };
    if rc != 0 || accepting == 0 {
        return Err(format!("--listen-fd {fd}: not a listening TCP socket"));
    }
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
    if flags >= 0 {
        let _ = unsafe { libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) };
    }
    // Adopted: the listener owns the descriptor from here, as Python's `socket(fileno=fd)` does.
    Ok(unsafe { std::net::TcpListener::from_raw_fd(fd) })
}

#[cfg(not(unix))]
pub(crate) fn listen_socket(fd: i64) -> Result<std::net::TcpListener, String> {
    Err(format!("--listen-fd {fd}: not supported on this platform"))
}

/// server.py:422: `vision.cache_limit = a.vision_cache_mib << 20` — the table's default is 1024
/// (data/flags.toml :525), which is what the encoder's own default
/// ([`vision::VISION_CACHE_BYTES`]) already holds; a launch's value replaces it either way.
pub(crate) fn vision_cache_limit(mib: i64) -> usize {
    (mib.max(0) as usize) << 20
}

/// server.py:103-120's opener: Python's `webbrowser.open`, which on Linux runs `xdg-open`. A
/// start that cannot open a browser is not broken — the page simply stays unopened.
pub(crate) fn open_page(url: &str) {
    let _ = std::process::Command::new("xdg-open")
        .arg(url)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
}

/// Print each model's full engine command line (used by `--print-engine-args`).
pub(crate) fn print_engine_commands(
    engine_bin: &Path,
    planned: &[(config::ConfiguredModel, Vec<String>, config::VisionPlan)],
) {
    for (model, args, _) in planned {
        let mut line = engine_bin.to_string_lossy().into_owned();
        line.push_str(" --serve");
        for arg in args {
            line.push(' ');
            line.push_str(arg);
        }
        println!("# {}", model.model_name);
        println!("{line}");
    }
}

/// The engine binary: `--engine-bin` when given, else `bin/basalt` beside the config file.
pub(crate) fn resolve_engine_bin(cli_value: &Option<String>, config_dir: &Path) -> PathBuf {
    match cli_value {
        Some(path) => PathBuf::from(path),
        None => config_dir.join(ENGINE_BIN_RELPATH),
    }
}

/// The encoder a model's vision plan implies (server.py:416-422): `None` when vision is off, the
/// engine's own encoder for `--vision dynamic` (attached to the engine that will drive it, which
/// `Engine`'s `VisionEngine` impl encodes over its pipe), or a started `basalt-vision` sidecar for
/// `cpu` or a GPU number. The sidecar's spec was resolved at config time; starting it here is the
/// one step that can still fail, and a failure stops the server as any other start-up fault does.
pub(crate) fn build_vision(
    plan: config::VisionPlan,
    engine: &engine::Engine,
    media_cache: bool,
) -> Result<Option<vision::Vision>, String> {
    match plan {
        config::VisionPlan::Off => Ok(None),
        config::VisionPlan::Dynamic => {
            let mut v = vision::Vision::engine(media_cache);
            v.attach(Box::new(engine.clone()));
            Ok(Some(v))
        }
        config::VisionPlan::Sidecar(spawn) => {
            let mut v = vision::Vision::new(media_cache);
            v.install_sidecar(spawn)?;
            Ok(Some(v))
        }
    }
}

/// Read the tokenizer out of a model's pack (its vocab and token types). Exits on failure: a model whose
/// tokens cannot be decoded cannot be served.
pub(crate) fn load_tokenizer(model: &config::ConfiguredModel) -> tokenizer::Tokenizer {
    let model_file = match model_file::ModelFile::open(&model.pack) {
        Ok(model_file) => model_file,
        Err(error) => {
            eprintln!("[server] error: {}: {error}", model.model_name);
            std::process::exit(2)
        }
    };
    match tokenizer::Tokenizer::from_pack(&model_file) {
        Ok(tokenizer) => tokenizer,
        Err(error) => {
            eprintln!("[server] error: {}: {error}", model.model_name);
            std::process::exit(2)
        }
    }
}

/// The model's dialect, selected from its pack the way server.py does (server.py:464-467): the
/// architecture and chat protocol from its `meta`, its chat template (the bundled one when the pack
/// carries none), and the three to `dialect_for`.
pub(crate) fn load_dialect(model: &config::ConfiguredModel) -> Box<dyn dialect::Dialect + Send + Sync> {
    let model_file = match model_file::ModelFile::open(&model.pack) {
        Ok(model_file) => model_file,
        Err(error) => {
            eprintln!("[server] error: {}: {error}", model.model_name);
            std::process::exit(2)
        }
    };
    match dialect::dialect_for_pack(&model_file) {
        Ok(dialect) => dialect,
        Err(error) => {
            eprintln!("[server] error: {}: {error}", model.model_name);
            std::process::exit(2)
        }
    }
}

/// The `effort_end` every production service renders with: Python's `Service.__init__` sets
/// `self.effort_end = False` (`serve/service_core.py:343`) and no configuration ever changes it,
/// so the reasoning effort is always rendered where the model's own template puts it.
pub(crate) const EFFORT_END: bool = false;

/// The model's chat template (Python's server.py:464-466): the pack's exported
/// `tokenizer/chat_template.jinja`, else the bundled `serve/chat_template.jinja` — the same source
/// `dialect_for_pack` reads for the dialect. [`chat_template::ChatTemplate::new`] compiles it the
/// way Python's `Lazy(lambda: dialect.template(template))` renders it at first use.
pub(crate) fn load_chat_template(
    model: &config::ConfiguredModel,
    uses_template_source: bool,
) -> chat_template::ChatTemplate {
    let model_file = match model_file::ModelFile::open(&model.pack) {
        Ok(model_file) => model_file,
        Err(error) => {
            eprintln!("[server] error: {}: {error}", model.model_name);
            std::process::exit(2)
        }
    };
    let source = match model_file.read_str(dialect::CHAT_TEMPLATE_SECTION) {
        Ok(source) => source,
        Err(_) => {
            // Python's server.py:468-470: the bundled template's warning, for a dialect that
            // renders through the template source. (Python additionally checks the pack declares
            // a tokenizer; every pack that reaches here does — `load_tokenizer` has read it.)
            if uses_template_source {
                println!(
                    "{}",
                    console::tagged(
                        "model",
                        &format!(
                            "{}: no chat template in pack; using bundled template",
                            model.model_name
                        ),
                    )
                );
            }
            match std::fs::read_to_string(
                config::root()
                    .join("serve")
                    .join("chat_template.jinja"),
            ) {
                Ok(source) => source,
                Err(error) => {
                    eprintln!(
                        "[server] error: {}: the pack carries no chat template and the bundled one will not read: {error}",
                        model.model_name
                    );
                    std::process::exit(2)
                }
            }
        }
    };
    match chat_template::ChatTemplate::new(&source) {
        Ok(template) => template,
        Err(error) => {
            eprintln!("[server] error: {}: {error}", model.model_name);
            std::process::exit(2)
        }
    }
}
