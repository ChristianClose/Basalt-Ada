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
