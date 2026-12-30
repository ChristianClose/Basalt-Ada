use super::*;

const GRAY: &str = TRUECOLOR.dim;
const BOLD: &str = TRUECOLOR.label;
const GREEN: &str = TRUECOLOR.ok;
const RED: &str = TRUECOLOR.err;
const YELLOW: &str = TRUECOLOR.warn;
const ACCENT: &str = TRUECOLOR.accent;
const PREFIX: &str = "\x1b[38;2;126;137;147m[server]\x1b[0m ";

fn strip_sgr(text: &str) -> String {
    static RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\x1b\[[0-9;]*m").unwrap());
    RE.replace_all(text, "").into_owned()
}

/// Mirrors `tagged`: the label is padded to eight columns, then a space, then the text.
#[test]
fn tagged_pads_the_label_to_eight_columns() {
    assert_eq!(tagged("warning", "low RAM"), "[server] warning  low RAM");
    assert_eq!(tagged("legend", "pp=prompt read"), "[server] legend   pp=prompt read");
    assert_eq!(tagged("ready", "url"), "[server] ready    url");
}

/// `palette` returns truecolour only for COLORTERM truecolor/24bit (case-insensitive).
#[test]
fn palette_picks_truecolor_only_for_truecolor_or_24bit() {
    assert_eq!(palette_for("truecolor").ok, TRUECOLOR.ok);
    assert_eq!(palette_for("24bit").ok, TRUECOLOR.ok);
    assert_eq!(palette_for("TrueColor").ok, TRUECOLOR.ok);
    assert_eq!(palette_for("").ok, ANSI.ok);
    assert_eq!(palette_for("xterm").ok, ANSI.ok);
}

/// `color_on` stays plain for NO_COLOR, TERM=dumb, or a non-terminal; otherwise it follows the tty.
#[test]
fn color_on_respects_no_color_and_dumb_term() {
    assert!(color_on_env(true, Some(String::new()), Some("xterm".into())));
    assert!(color_on_env(true, None, None));
    assert!(!color_on_env(true, Some("1".into()), Some("xterm".into())));
    assert!(!color_on_env(true, Some(String::new()), Some("dumb".into())));
    assert!(!color_on_env(false, Some(String::new()), Some("xterm".into())));
}

/// The done line colours the slot, the outcome word and the `end=` value; stripping SGR restores it.
#[test]
fn done_line_colors_by_outcome() {
    let line = "[server] s1 done  pp=128/0c  tg=20 42.3t/s  ttft=0.5s  end=stop";
    let styled = style_line(line, &TRUECOLOR, false);
    assert_eq!(strip_sgr(&styled), line);
    assert!(styled.contains(&format!("{}s1{} {}", BOLD, RESET, GREEN)), "slot+done: {styled}");
    assert!(styled.contains(&format!("{}end={}{}stop{}", GRAY, RESET, GREEN, RESET)));
    assert!(styled.contains(&format!("{}42.3t/s{}", BOLD, RESET)));

    // length -> warn (yellow), error -> err (red), an unknown reason -> label (bold).
    let length = style_line(
        "[server] s1 done  pp=1/0c  tg=5 1t/s  end=length",
        &TRUECOLOR,
        false,
    );
    assert!(length.contains(&format!("{}length{}", YELLOW, RESET)));
    let error = style_line(
        "[server] s1 done  pp=1/0c  tg=5 1t/s  end=error",
        &TRUECOLOR,
        false,
    );
    assert!(error.contains(&format!("{}error{}", RED, RESET)));
    let cancelled = style_line(
        "[server] s1 done  pp=1/0c  tg=5 1t/s  end=cancelled",
        &TRUECOLOR,
        false,
    );
    assert!(cancelled.contains(&format!("{}cancelled{}", BOLD, RESET)));
    assert_eq!(strip_sgr(&cancelled), "[server] s1 done  pp=1/0c  tg=5 1t/s  end=cancelled");
}

/// The read line colours the slot, the `read` word and the `pp=` field and rate.
#[test]
fn read_line_colors_slot_and_fields() {
    let line = "[server] s1 read  pp=1024 850t/s 1s";
    let styled = style_line(line, &TRUECOLOR, false);
    assert_eq!(strip_sgr(&styled), line);
    let expected = format!(
        "{PREFIX}{BOLD}s1{RESET} {ACCENT}read{RESET}  {GRAY}pp={RESET}1024 {BOLD}850t/s{RESET} 1s"
    );
    assert_eq!(styled, expected);
}

/// The live line colours `live`, the slot ids and the rates.
#[test]
fn live_line_colors_slots_and_rates() {
    let line = "[server] live | s1 tg=920/20000 920.6t/s | total 921t/s";
    let styled = style_line(line, &TRUECOLOR, false);
    assert_eq!(strip_sgr(&styled), line);
    let expected = format!(
        "{PREFIX}{ACCENT}live{RESET} | {BOLD}s1{RESET} {GRAY}tg={RESET}920/20000 {BOLD}920.6t/s{RESET} | total {BOLD}921t/s{RESET}"
    );
    assert_eq!(styled, expected);
}

/// Without COLORTERM the same live line is styled with the 16-colour fallback.
#[test]
fn ansi_fallback_styles_live_line() {
    let line = "[server] live | s1 tg=10/100 50.0t/s | total 50t/s";
    let styled = style_line(line, &ANSI, false);
    let want = format!(
        "{}[server]{} {}live{} | {}s1{} {}tg={}10/100 {}50.0t/s{} | total {}50t/s{}",
        ANSI.dim,
        RESET,
        ANSI.accent,
        RESET,
        ANSI.label,
        RESET,
        ANSI.dim,
        RESET,
        ANSI.label,
        RESET,
        ANSI.label,
        RESET,
    );
    assert_eq!(styled, want);
    assert_eq!(strip_sgr(&styled), line);
}

/// A `loaded` destination line dims each `name=` whose value is a size.
#[test]
fn loaded_line_dims_destination_keys() {
    let line = tagged("loaded", "5.0GiB 1.2s  cuda0=2.0GiB n-gram table=3.0GiB");
    let styled = style_line(&line, &TRUECOLOR, false);
    assert_eq!(strip_sgr(&styled), line);
    assert!(styled.contains(&format!("{}loaded{}", GREEN, RESET)));
    assert!(styled.contains(&format!(
        "{}cuda0={}2.0GiB {}n-gram table={}3.0GiB",
        GRAY, RESET, GRAY, RESET
    )));
}

/// Tagged startup lines: ready/loaded are green, everything else keeps the plain label colour.
#[test]
fn tagged_lines_color_ready_loaded_ok_and_others_label() {
    let ready = style_line(&tagged("ready", "url"), &TRUECOLOR, false);
    assert_eq!(ready, format!("{PREFIX}{GREEN}ready{RESET}    url"));

    let loaded = style_line(&tagged("loaded", "30GiB"), &TRUECOLOR, false);
    assert_eq!(loaded, format!("{PREFIX}{GREEN}loaded{RESET}   30GiB"));

    let planning = style_line("[server] planning weight allocation", &TRUECOLOR, false);
    assert_eq!(planning, format!("{PREFIX}{BOLD}planning{RESET} weight allocation"));

    let legend = style_line(&tagged("legend", "pp=prompt read"), &TRUECOLOR, false);
    assert_eq!(legend, format!("{PREFIX}{BOLD}legend{RESET}   {GRAY}pp={RESET}prompt read"));
}

/// A model startup line colours its name and its `key=` fields.
#[test]
fn model_line_colors_name_and_fields() {
    let line = "[server] Model   disk-cache=0MiB top_p=0.95 alias=s1 flag";
    let styled = style_line(line, &TRUECOLOR, false);
    assert_eq!(strip_sgr(&styled), line);
    assert!(styled.contains(&format!("{}Model{}", ACCENT, RESET)));
    assert!(styled.contains(&format!("{}disk-cache={}0MiB {}", GRAY, RESET, GRAY)));
    assert!(styled.contains(&format!("{}top_p={}0.95 {}", GRAY, RESET, GRAY)));
    assert!(styled.contains(&format!("{}alias={}s1", GRAY, RESET)));
}

/// The engine log path stays plain even when it contains `=`.
#[test]
fn engine_log_line_keeps_the_path_plain() {
    let line = "[server] engine log: /tmp/run a=b.log";
    let styled = style_line(line, &TRUECOLOR, false);
    assert_eq!(styled, format!("{PREFIX}{BOLD}engine log:{RESET} /tmp/run a=b.log"));
}

/// Any other `[server]` line dims the prefix and any `key=` fields.
#[test]
fn other_server_lines_dim_the_prefix_and_fields() {
    let line = "[server] something happened  foo=bar";
    let styled = style_line(line, &TRUECOLOR, false);
    assert_eq!(strip_sgr(&styled), line);
    assert!(styled.starts_with(PREFIX));
    assert!(styled.contains(&format!("{}foo={}bar", GRAY, RESET)));
}

/// A non-server line is returned untouched.
#[test]
fn non_server_lines_pass_through() {
    let line = "basalt serve: warning: slow";
    assert_eq!(style_line(line, &TRUECOLOR, false), line);
}

/// A load bar line paints the bar, the count and the rate; stripping SGR restores it.
#[test]
fn load_bar_line_styles_bar_and_rate() {
    let line = "[server] loading model weights: cuda0 [====>    ] 1.0/4.0 GiB  123 MB/s";
    let styled = style_line(line, &TRUECOLOR, false);
    assert_eq!(strip_sgr(&styled), line);
    assert!(styled.contains(&format!("{}loading{}", ACCENT, RESET)));
    assert!(styled.contains(&format!("{}====>    {}", ACCENT, RESET)));
    assert!(styled.contains(&format!("{}  123 MB/s{}", TRUECOLOR.secondary, RESET)));
}
