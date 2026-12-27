//! Port of `serve/doctor.py` — the pure package-checking half of `basalt doctor`.
//!
//! This first phase ports the **pure** surface: the `uv.lock` reader (`locked_versions`) and the environment
//! comparison (`package_problem`, `sync_fix`) with their constants. The rest of `doctor.py` — `serves_basalt`
//! (an HTTP probe), `externally_managed` / `environment_problems` (Python's `sysconfig` and `sys`), and the
//! `main`/`settings_checks`/`json_report` flow (the config parser and the server's listeners) — lands in a later
//! phase, as `doctor.py` itself couples them to `serve.config` and `serve.server`.
//!
//! DEVIATIONS: Python's `sys.executable` (the running interpreter) is `std::env::current_exe()` here, and
//! `sync_fix`'s `ROOT` (doctor.py's grandparent folder) is the current directory. Neither appears in the tests'
//! assertions, which read substrings of the line, so the behaviour is unchanged.

#![allow(dead_code)] // staged module: most of doctor.py's coupled half is not ported yet.

use std::collections::BTreeMap;
use toml::Value as Toml;

/// The Python the server needs, as `doctor.MIN_PYTHON`.
pub const MIN_PYTHON: (u32, u32) = (3, 12);
/// The uv installation page `sync_fix` names, as `doctor.UV_URL`.
pub const UV_URL: &str = "https://docs.astral.sh/uv/getting-started/installation/";
/// Less free space than this where the models live is a warning, as `doctor.DISK_WARN_BYTES`.
pub const DISK_WARN_BYTES: u64 = 10 << 30;
/// The exit code that says the problems were named, as `doctor.PROBLEMS`.
pub const PROBLEMS: i32 = 3;

/// One field of a TOML table, `None` when the value is absent or not a table.
fn field<'a>(value: &'a Toml, key: &str) -> Option<&'a Toml> {
    value.as_table().and_then(|t| t.get(key))
}

/// `run \`uv sync\` in <root> (uv: <url>)` — the fix `package_problem` names for an ordinary environment.
/// `sync_fix` in `doctor.py`.
pub fn sync_fix(root: &str) -> String {
    format!("run `uv sync` in {root} (uv: {UV_URL})")
}

/// The current directory as the text `sync_fix` would carry — this port's stand-in for `doctor.ROOT`.
fn root() -> String {
    std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| ".".to_string())
}

/// The project's own dependencies (not the test group's) and the version `uv.lock` pins for each, by package name.
/// `locked_versions` in `doctor.py`. A lock with no entry for the project itself is a `ValueError` (the `Err`).
pub fn locked_versions(lock_text: &str) -> Result<BTreeMap<String, String>, String> {
    let lock: Toml = toml::from_str(lock_text).map_err(|e| e.to_string())?;
    let packages: Vec<Toml> = field(&lock, "package")
        .and_then(|p| p.as_array())
        .cloned()
        .unwrap_or_default();
    let mut versions: BTreeMap<String, String> = BTreeMap::new();
    for p in &packages {
        if let Some(name) = field(p, "name").and_then(|n| n.as_str()) {
            let version = field(p, "version").and_then(|v| v.as_str()).unwrap_or("");
            versions.insert(name.to_string(), version.to_string());
        }
    }
    // the project itself: the package whose source is virtual "."
    let project = packages
        .iter()
        .find(|p| field(p, "source").and_then(|s| field(s, "virtual")).and_then(|v| v.as_str()) == Some("."));
    let project = project.ok_or("uv.lock has no entry for the project itself")?;
    let mut out: BTreeMap<String, String> = BTreeMap::new();
    if let Some(deps) = field(project, "dependencies").and_then(|d| d.as_array()) {
        for d in deps {
            if let Some(name) = field(d, "name").and_then(|n| n.as_str()) {
                out.insert(name.to_string(), versions.get(name).cloned().unwrap_or_default());
            }
        }
    }
    Ok(out)
}

/// One line for every locked package that is missing or at another version, or `None`. `installed(name)` is the
/// version installed, `None` when the package is not. For an externally managed interpreter (`managed`) only a
/// missing package is a problem, and the fix is the system's package manager. `package_problem` in `doctor.py`.
pub fn package_problem(
    wanted: &BTreeMap<String, String>,
    installed: &dyn Fn(&str) -> Option<String>,
    managed: bool,
) -> Option<String> {
    let mut missing: Vec<String> = Vec::new();
    let mut other: Vec<String> = Vec::new();
    // Python's `sorted(wanted.items())`; a BTreeMap is already in key order.
    for (name, version) in wanted {
        match installed(name) {
            None => missing.push(name.clone()),
            Some(have) => {
                if !version.is_empty() && have != *version && !managed {
                    other.push(format!("{name} {have} (uv.lock: {version})"));
                }
            }
        }
    }
    if missing.is_empty() && other.is_empty() {
        return None;
    }
    let mut parts: Vec<String> = Vec::new();
    if !missing.is_empty() {
        parts.push(format!("lacks {}", missing.join(", ")));
    }
    if !other.is_empty() {
        parts.push(format!("has {}", other.join(", ")));
    }
    let fix = if managed {
        "install them with the system's package manager (the interpreter is externally managed), or name another \
         with --python"
            .to_string()
    } else {
        sync_fix(&root())
    };
    let executable = std::env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "python".to_string());
    Some(format!(
        "the Python environment of {executable} {}: {fix}",
        parts.join(" and ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    fn repo(file: &str) -> String {
        std::fs::read_to_string(format!("{}/../{file}", env!("CARGO_MANIFEST_DIR")))
            .unwrap_or_else(|e| panic!("{}: {e}", env!("CARGO_MANIFEST_DIR")))
    }

    // test_doctor.py::Lock::test_the_projects_own_dependencies_with_their_versions
    #[test]
    fn the_projects_own_dependencies_with_their_versions() {
        let wanted = locked_versions(&repo("uv.lock")).unwrap();
        assert!(wanted.contains_key("numpy"));
        let numpy = wanted["numpy"].clone();
        assert!(
            numpy.starts_with(|c: char| c.is_ascii_digit()) && numpy.contains('.'),
            "numpy's locked version {numpy:?} is not x.y…"
        );
        // the test group is not the server's
        assert!(!wanted.contains_key("pytest"));
    }

    // test_doctor.py::Lock::test_every_locked_package_is_pinned_in_pyproject
    #[test]
    fn every_locked_package_is_pinned_in_pyproject() {
        let project: Toml = toml::from_str(&repo("pyproject.toml")).unwrap();
        let deps = field(&project, "project")
            .and_then(|p| field(p, "dependencies"))
            .and_then(|d| d.as_array())
            .expect("project.dependencies");
        let mut pins: BTreeMap<String, String> = BTreeMap::new();
        for d in deps {
            // d.split()[0], then d.split("==")
            let first = d.as_str().unwrap().split_whitespace().next().unwrap();
            let mut parts = first.split("==");
            let name = parts.next().unwrap();
            let version = parts.next().unwrap_or("");
            pins.insert(name.to_string(), version.to_string());
        }
        assert_eq!(pins, locked_versions(&repo("uv.lock")).unwrap());
    }

    // test_doctor.py::Lock::test_a_lock_without_the_project
    #[test]
    fn a_lock_without_the_project() {
        let lock = "version = 1\n[[package]]\nname = \"numpy\"\nversion = \"2.0\"\n";
        assert_eq!(
            locked_versions(lock).unwrap_err(),
            "uv.lock has no entry for the project itself"
        );
    }

    // a synthetic lock: the project's dependencies, each with its locked version, a missing one as ""
    #[test]
    fn locked_versions_reads_the_projects_dependencies() {
        let lock = r#"
version = 1
[[package]]
name = "numpy"
version = "2.5.3"
[[package]]
name = "pytest"
version = "8.0"
[[package]]
name = "basalt"
version = "0"
source = { virtual = "." }
dependencies = [
    { name = "numpy" },
    { name = "missing-pkg" },
]
"#;
        let wanted = locked_versions(lock).unwrap();
        assert_eq!(wanted.get("numpy").map(String::as_str), Some("2.5.3"));
        assert_eq!(wanted.get("missing-pkg").map(String::as_str), Some(""));
        assert!(!wanted.contains_key("pytest")); // not a project dependency
    }

    // test_doctor.py::Packages
    fn wanted() -> BTreeMap<String, String> {
        map(&[("numpy", "2.5.3"), ("pillow", "12.3.0"), ("regex", "2026.9.10")])
    }

    // test_doctor.py::Packages::test_all_there
    #[test]
    fn all_there() {
        let w = wanted();
        let installed = |name: &str| w.get(name).cloned();
        assert_eq!(package_problem(&w, &installed, false), None);
    }

    // test_doctor.py::Packages::test_missing_and_other_versions_in_one_line_with_the_fix
    #[test]
    fn missing_and_other_versions_in_one_line_with_the_fix() {
        let w = wanted();
        let have = map(&[("numpy", "2.4.0"), ("regex", "2026.9.10")]);
        let installed = |name: &str| have.get(name).cloned();
        let line = package_problem(&w, &installed, false).unwrap();
        assert!(line.contains("lacks pillow"), "{line}");
        assert!(line.contains("has numpy 2.4.0 (uv.lock: 2.5.3)"), "{line}");
        assert!(line.contains("uv sync"), "{line}");
        assert!(!line.contains("regex"), "{line}");
        assert!(!line.contains('\n'), "{line}");
    }

    // test_doctor.py::Packages::test_an_externally_managed_python_takes_other_versions
    #[test]
    fn an_externally_managed_python_takes_other_versions() {
        let w = wanted();
        let have = map(&[("numpy", "2.4.0"), ("pillow", "12.0.0"), ("regex", "2026.9.10")]);
        let installed = |name: &str| have.get(name).cloned();
        assert_eq!(package_problem(&w, &installed, true), None);
    }

    // test_doctor.py::Packages::test_an_externally_managed_python_names_the_package_manager
    #[test]
    fn an_externally_managed_python_names_the_package_manager() {
        let w = wanted();
        let have = map(&[("numpy", "2.4.0"), ("regex", "2026.9.10")]);
        let installed = |name: &str| have.get(name).cloned();
        let line = package_problem(&w, &installed, true).unwrap();
        assert!(line.contains("lacks pillow"), "{line}");
        assert!(!line.contains("numpy"), "{line}");
        assert!(line.contains("system's package manager"), "{line}");
        assert!(!line.contains("uv sync"), "{line}");
    }
}