use super::*;

fn entry(toml_text: &str) -> Toml {
    toml::from_str(toml_text).unwrap()
}

// spelling
#[test]
fn spelling_adds_dashes_but_keeps_a_short_option() {
    assert_eq!(spelling("max-new"), "--max-new");
    assert_eq!(spelling("-t"), "-t");
}

// facts / takes_value
#[test]
fn facts_is_the_flag_table_and_takes_value_reads_it() {
    let e = entry("flag = {value = \"N\", type = \"int\"}\n");
    assert!(facts(&e).is_some());
    assert!(takes_value(&e));
    // a switch: no flag table at all, no value
    let switch = entry("help = \"a switch\"\n");
    assert!(facts(&switch).is_none());
    assert!(!takes_value(&switch));
}

// risky — three ways a flag is risky (source: flag_table.risky)
#[test]
fn a_path_flag_is_risky() {
    // `path = true`
    let e = entry("flag = {scope = \"model-entry\", path = true}\n");
    assert!(risky("model", &e));
}

#[test]
fn a_value_that_names_a_path_or_a_bare_p_is_risky() {
    let file = entry("flag = {value = \"FILE\"}\n");
    assert!(risky("tokens-file", &file)); // FILE matches, and so does the "-file" in the name
    let bare_p = entry("flag = {value = \"P\"}\n");
    assert!(risky("expert-profile", &bare_p)); // ^P$
    let host = entry("flag = {value = \"HOST[:PORT]\"}\n");
    assert!(risky("image-url-host", &host));
}

#[test]
fn a_ordinary_flag_is_not_risky() {
    let e = entry("flag = {value = \"N\", type = \"int\"}\n");
    assert!(!risky("max-new", &e));
    assert!(!risky("vision-cache-mib", &entry("flag = {value = \"MIB\"}\n")));
    // "mock-engine" IS risky: its name carries "mock", a diagnostic word
    assert!(RISKY_NAME.is_match("mock-engine"));
    assert!(risky("mock-engine", &entry("help = \"a switch\"\n")));
}

// by_hand — the explicit value wins, a risky unmarked flag is by hand
#[test]
fn by_hand_honours_an_explicit_value() {
    // model: path = true (risky) but by_hand = false
    let model = entry("flag = {scope = \"model-entry\", path = true, by_hand = false}\n");
    assert!(risky("model", &model));
    assert!(!by_hand("model", &model));
    // mock-engine: by_hand = true
    let mock = entry("flag = {action = \"switch\", by_hand = true}\n");
    assert!(by_hand("mock-engine", &mock));
}

#[test]
fn by_hand_falls_back_to_risky() {
    // no by_hand, but the name is risky ("...-file")
    let e = entry("flag = {value = \"PATH\"}\n");
    assert!(by_hand("tokens-file", &e));
    // no by_hand, not risky
    let plain = entry("flag = {value = \"N\"}\n");
    assert!(!by_hand("max-new", &plain));
}

// help_blocks — a string is one block under "--key VALUE"; a list is the blocks
#[test]
fn a_string_help_is_one_block_under_the_flag_and_its_value() {
    let e = entry("flag = {value = \"N\"}\nhelp = \"the most slots\"\n");
    let blocks = help_blocks("max-running", &e);
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0].usage, "--max-running N");
    assert_eq!(blocks[0].text, "the most slots");
    assert_eq!(blocks[0].pad, None);
}

#[test]
fn a_switch_help_is_one_block_under_just_the_flag() {
    let e = entry("help = \"a switch\"\n");
    let blocks = help_blocks("mock-engine", &e);
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0].usage, "--mock-engine");
}

#[test]
fn a_list_help_is_the_blocks_themselves() {
    let e = entry("help = [\n  {usage = \"--kv FORMAT\", text = \"first\"},\n  {usage = \"--kv N\", text = \"second\"}\n]\n");
    let blocks = help_blocks("kv", &e);
    assert_eq!(blocks.len(), 2);
    assert_eq!(blocks[0].usage, "--kv FORMAT");
    assert_eq!(blocks[1].text, "second");
}

#[test]
fn no_help_is_no_blocks() {
    let e = entry("flag = {value = \"N\"}\n");
    assert!(help_blocks("max-running", &e).is_empty());
}

// load_from + the real table
#[test]
fn load_from_reads_sections_and_entries() {
    let text = "[server]\nmock-engine.flag = {action = \"switch\", by_hand = true}\nmock-engine.help = \"run a scripted engine\"\n";
    let table = load_from(text).unwrap();
    let sec = table.get("server").expect("server section");
    let e = sec.get("mock-engine").expect("mock-engine");
    assert!(by_hand("mock-engine", e));
    assert_eq!(help_blocks("mock-engine", e)[0].usage, "--mock-engine");
}

#[test]
fn the_real_table_loads_and_the_server_section_has_the_known_flags() {
    let table = load();
    let server = table.get("server").expect("server section");
    // `model` is a real server flag: path = true, by_hand = false
    let model = server.get("model").expect("model entry");
    assert!(risky("model", model));
    assert!(!by_hand("model", model));
    // model's flag table has no `value`, so takes_value is false even though it takes a path
    assert!(facts(model).is_some());
    assert!(!takes_value(model));
    // the four sections are present
    for section in SECTIONS {
        assert!(table.contains_key(section), "section {section}");
    }
}

// tools/flags/table.py: problems + built_in_models — the test authority is
// tools/test_flag_table.py (FlagTable::test_a_broken_entry_is_named and the validity half of
// test_the_table_is_valid_and_its_files_are_written).
#[test]
fn a_broken_entry_is_named() {
    let models: Vec<String> = ["one", "two"].iter().map(|s| s.to_string()).collect();
    let cases = [
        (
            "a flag with a value needs a type",
            "[engine]\nx.flag = {value = \"N\"}\n",
        ),
        (
            "type str is not one of",
            "[engine]\nx.flag = {value = \"N\", type = \"str\"}\n",
        ),
        ("models names three", "[engine]\nx.flag = {models = [\"three\"]}\n"),
        (
            "a choice names its choices",
            "[engine]\nx.flag = {value = \"M\", type = \"choice\"}\n",
        ),
        (
            "the help says {default}",
            "[engine]\nx.flag = {value = \"N\", type = \"int\"}\nx.help = \"n (default {default})\"\n",
        ),
        ("help_in names y", "[engine]\nx.help_in = \"y\"\n"),
        (
            "forward, and the engine has no --x",
            "[server]\nx.flag = {forward = true}\n",
        ),
        ("not a program", "[cli]\n"),
    ];
    for (why, text) in cases {
        let table = load_from(text).unwrap();
        let found = problems(&table, &models);
        assert!(
            found.iter().any(|line| line.contains(why)),
            "{why:?} not named in {found:?}"
        );
    }
}

#[test]
fn the_real_table_has_no_problems() {
    assert_eq!(problems(load(), &built_in_models()), Vec::<String>::new());
}
