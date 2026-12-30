use super::*;

/// Stands in for the Service `Registry.ready` registers: it carries the names and the model name.
struct FakeService {
    model: String,
    names: Vec<String>,
}
impl Served for FakeService {
    fn served_names(&self) -> Vec<String> {
        self.names.clone()
    }
    fn model(&self) -> &str {
        &self.model
    }
}
fn fake(name: &str) -> Arc<dyn Served> {
    Arc::new(FakeService { model: name.to_string(), names: vec![name.to_string()] })
}
fn entries(list: &[(&str, &str, Option<u64>)]) -> Vec<(String, String, Option<u64>)> {
    list.iter().map(|(n, f, c)| (n.to_string(), f.to_string(), *c)).collect()
}

#[test]
fn wait_outcomes() {
    // test_startup.py::RegistryRules::test_wait_outcomes
    let r = Registry::new(entries(&[("A", "a", None), ("B", "b", None)]));
    assert_eq!(r.wait("A", 0.05).0, STARTING); // still starting, the wait ran out
    r.failed(0, "x");
    assert_eq!(r.wait("A", 0.05).0, FAILED);
    assert_eq!(r.wait("nope", 0.05).0, STARTING); // may be the real name of a model not read yet
    r.ready(1, fake("B"));
    r.finish();
    assert_eq!(r.wait("nope", 0.05).0, "unknown"); // done, and no slot has it
    assert_eq!(r.wait("B", 0.05).0, READY);
}

#[test]
fn placeholder_reports_context_and_omits_an_unknown_one() {
    // test_startup.py::RegistryRules::test_placeholder_and_loading_model_entry_report_context
    // (the placeholder half) + test_a_model_not_checked_yet_lists_no_kv
    let r = Registry::new(entries(&[("A", "a", Some(524288)), ("B", "b", None)]));
    let row0 = r.placeholder(0, 0);
    assert_eq!(row0["id"], "A");
    assert_eq!(row0["object"], "model");
    assert_eq!(row0["status"]["value"], STARTING);
    assert_eq!(row0["meta"]["n_ctx"].as_u64(), Some(524288));
    assert_eq!(row0["context_length"].as_u64(), Some(524288));
    assert!(row0.get("kv").is_none()); // a model not checked yet lists no kv
    let row1 = r.placeholder(1, 0);
    assert_eq!(row1["meta"]["n_ctx"].as_u64(), Some(0));
    assert!(row1.get("context_length").is_none()); // an unknown context is omitted, not zero-filled
}

#[test]
fn a_failed_slots_row_carries_its_reason() {
    let r = Registry::new(entries(&[("A", "a", None)]));
    r.failed(0, "Alpha.basalt: no such pack");
    let row = r.placeholder(0, 0);
    assert_eq!(row["status"]["value"], FAILED);
    assert_eq!(row["status"]["error"], "Alpha.basalt: no such pack");
}

#[test]
fn status_counts_checked_and_lists_failed() {
    // the pure shape Up::test_status_says_how_many_are_checked asserts over HTTP
    let r = Registry::new(entries(&[("Alpha", "a.basalt", None), ("Beta", "b.basalt", None)]));
    let s = r.status();
    assert_eq!(s["state"], "starting");
    assert_eq!(s["total"].as_u64(), Some(2));
    assert_eq!(s["checked"].as_u64(), Some(0));
    assert_eq!(s["failed"].as_array().unwrap().len(), 0);
    r.ready(0, fake("Alpha"));
    r.failed(1, "no such flag");
    r.finish();
    let s = r.status();
    assert_eq!(s["state"], "ready");
    assert_eq!(s["checked"].as_u64(), Some(2));
    let failed = s["failed"].as_array().unwrap();
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0]["model"], "Beta");
    assert_eq!(failed[0]["error"], "no such flag");
}

#[test]
fn answers_to_matches_name_file_and_served_names() {
    // Slot.answers_to, pure
    let r = Registry::new(entries(&[("Alpha", "a.basalt", None)]));
    let slot = r.slots().remove(0);
    assert!(slot.answers_to("Alpha"));
    assert!(slot.answers_to("a.basalt"));
    assert!(!slot.answers_to("Beta"));
    // once registered, the service's model name and served names also answer; the file still does
    r.ready(
        0,
        Arc::new(FakeService {
            model: "real.model".to_string(),
            names: vec!["Alias".to_string(), "real.model".to_string()],
        }),
    );
    let slot = r.slots().remove(0);
    assert_eq!(slot.name, "real.model");
    assert!(slot.answers_to("real.model"));
    assert!(slot.answers_to("Alias"));
    assert!(slot.answers_to("a.basalt"));
    assert!(!slot.answers_to("Beta"));
}

#[test]
fn slot_for_finds_by_any_name() {
    let r = Registry::new(entries(&[("Alpha", "a.basalt", None)]));
    assert_eq!(r.slot_for("Alpha"), Some(0));
    assert_eq!(r.slot_for("a.basalt"), Some(0));
    assert_eq!(r.slot_for("nope"), None);
}

#[test]
fn abort_marks_the_whole_start_fatal_and_done() {
    let r = Registry::new(entries(&[("A", "a", None)]));
    r.abort("no engine");
    assert_eq!(r.fatal().as_deref(), Some("no engine"));
    // done is set: a name no slot has now reports unknown rather than waiting
    assert_eq!(r.wait("zzz", 0.05).0, "unknown");
}
