use super::*;

/// `serve/util/text.py`'s `ByteTokenizer`: one id per UTF-8 byte, specials as ids >= 256. A cut
/// changes nothing; a special whose position falls inside a plain span stays text.
struct ByteTokenizer;

const SPECIALS: [&str; 7] = [
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|vision_start|>",
    "<|image_pad|>",
    "<|vision_end|>",
    "<|video_pad|>",
];

impl PromptTokenizer for ByteTokenizer {
    fn encode(&self, text: &str, parse_special: bool, plain: &[(i64, i64)], _cuts: &[i64]) -> Vec<u32> {
        let chars: Vec<char> = text.chars().collect();
        let mut out: Vec<u32> = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            let mut matched = false;
            for (k, special) in SPECIALS.iter().enumerate() {
                let special_chars: Vec<char> = special.chars().collect();
                let at_i = chars[i..].starts_with(&special_chars[..]);
                let in_plain = plain.iter().any(|&(a, b)| a <= i as i64 && (i as i64) < b);
                if parse_special && at_i && !in_plain {
                    out.push(256 + k as u32);
                    i += special_chars.len();
                    matched = true;
                    break;
                }
            }
            if !matched {
                let mut buf = [0u8; 4];
                for byte in chars[i].encode_utf8(&mut buf).as_bytes() {
                    out.push(*byte as u32);
                }
                i += 1;
            }
        }
        out
    }
}

fn prompt(text: &str, plain: Vec<(i64, i64)>) -> PromptText {
    PromptText::new(
        Box::new(ByteTokenizer),
        text.to_string(),
        plain,
        String::new(),
        false,
        Vec::new(),
    )
}

// -- byte_spans ---------------------------------------------------------

#[test]
fn no_plain_spans_give_no_byte_spans() {
    assert_eq!(prompt("hello", vec![]).byte_spans(), Vec::<(usize, usize)>::new());
}

/// The expected byte span of a character pair (a, b): the UTF-8 byte length of the first `a` and
/// `b` characters, with Python slice-bound normalization (negatives count back from the end,
/// beyond-the-end clamps). Computed independently of the implementation's `char_to_byte`.
fn expected_spans(body: &str, plain: &[(i64, i64)]) -> Vec<(usize, usize)> {
    let chars: Vec<char> = body.chars().collect();
    let n = chars.len() as i64;
    let norm = |p: i64| -> usize {
        if p >= 0 && p <= n {
            p as usize
        } else if p > n {
            n as usize
        } else {
            (n + p).max(0) as usize
        }
    };
    let bytes_to = |p: usize| chars[..p].iter().map(|c| c.len_utf8()).sum();
    plain
        .iter()
        .map(|&(a, b)| (bytes_to(norm(a)), bytes_to(norm(b))))
        .collect()
}

#[test]
fn byte_spans_handles_ascii_non_ascii_unsorted_overlapping_and_edge_indices() {
    // Mirrors test_text_prompt.py's byte_spans cases.
    let cases: Vec<(&str, Vec<(i64, i64)>)> = vec![
        (
            "plain ascii <think> and </think> text",
            vec![(12, 19), (24, 32), (0, 0), (19, 12), (10, 26), (-4, 100), (-100, -1), (32, 24)],
        ),
        (
            "héllo 你好 🚀 <think> wörld </think> 終わり",
            vec![(18, 11), (0, 1), (11, 18), (6, 12), (25, 33), (25, 33), (10, 10), (-5, 200), (-999, 3), (34, 37)],
        ),
        ("🚀🚀🚀🚀🚀", vec![(15, 20), (0, 5), (3, 12), (10, 10), (-3, -1)]),
    ];
    for (body, plain) in cases {
        let got = prompt(body, plain.clone()).byte_spans();
        assert_eq!(got, expected_spans(body, &plain), "body: {body:?}");
    }
}

#[test]
fn the_multibyte_prompt_spans_match_the_python_server() {
    // test_text_prompt.py's GENT case: "héllo <think> world\n<|im_end|>" with a plain span
    // around <think>. "héllo " is 6 characters but 7 UTF-8 bytes, so the character span 6..13
    // is bytes 7..14.
    let text = "héllo <think> world\n<|im_end|>";
    let start = text
        .find("<think>")
        .map(|byte| text[..byte].chars().count())
        .unwrap() as i64;
    assert_eq!(start, 6);
    let p = prompt(text, vec![(start, start + 7)]);
    assert_eq!(p.byte_spans(), vec![(7, 14)]);
    assert_eq!(p.header_words(), " plain=7:14");
}

// -- ids / tail / add / len --------------------------------------------

#[test]
fn ids_and_the_forced_opening_are_tokenized_like_the_id_path() {
    // Mirrors test_text_prompt.py's ids/tail/add/len case.
    let body = "x<|im_start|>y";
    let tail = "<|im_end|>z";
    let tok = ByteTokenizer;
    let mut expected = tok.encode(body, true, &[], &[]);
    expected.extend(tok.encode(tail, true, &[], &[]));

    let mut p = PromptText::new(
        Box::new(ByteTokenizer),
        format!("{body}{tail}"),
        vec![],
        tail.to_string(),
        false,
        vec![],
    );
    assert_eq!(p.ids(), expected);
    let mut extended = expected.clone();
    extended.push(1);
    assert_eq!(p.add_ids(&[1]), extended);
    assert_eq!(p.len(), expected.len() as i64);
    assert!(p.tokens_known());
}

#[test]
fn a_special_inside_a_plain_span_stays_text() {
    let tok = ByteTokenizer;
    // "<|im_start|>" at character 0; a plain span covering it keeps it text (its bytes), while
    // the bare path reads it as one special id (256).
    let plain_ids = tok.encode("<|im_start|>x", true, &[(0, 11)], &[]);
    let bare_ids = tok.encode("<|im_start|>x", true, &[], &[]);
    assert_ne!(plain_ids, bare_ids);
    assert_eq!(bare_ids[0], 256);
    assert_eq!(plain_ids[0], b'<' as u32);
}

// -- settle / clip / shortening ----------------------------------------

#[test]
fn clip_cuts_the_cap_to_the_room_and_logs_the_shortening() {
    // Mirrors test_text_prompt.py's clip case: "a b c" counts as 3 tokens, room = 4096 - 8 - 3.
    let mut p = prompt("a b c", vec![]);
    p.clip = true;
    p.asked_max_new = Some(100000);
    let settled = p.settle(3, 100000, 4096).unwrap();
    assert_eq!(settled, 4096 - 8 - 3);
    assert_eq!(p.max_new, Some(4085));
    assert_eq!(p.n, Some(3));
    assert_eq!(
        shortening_message(100000, 4085, 3, 4096),
        "[server] max_tokens 100000 shortened to 4085: the prompt (3 tokens) leaves that much of the context (4096)"
    );
}

#[test]
fn a_prompt_that_does_not_fit_is_refused() {
    // Non-clip: max_new over the room is an overflow refusal.
    let mut p = prompt("hi", vec![]);
    let err = p.settle(4090, 16, 4096).unwrap_err();
    assert!(
        err.message
            .starts_with("request exceeds the context window: prompt (4090 tokens) + max tokens (16)"),
        "{}",
        err.message
    );
    // Clip with no room at all is a room refusal.
    let mut p = prompt("hi", vec![]);
    p.clip = true;
    let err = p.settle(4090, 16, 4096).unwrap_err();
    assert!(
        err.message
            .starts_with("request exceeds the context window: prompt (4090 tokens) leaves no room"),
        "{}",
        err.message
    );
}

#[test]
fn resolve_returns_the_ids_and_the_settled_cap() {
    let mut p = prompt("hi", vec![]);
    p.clip = true;
    let (ids, cap) = p.resolve(100000, 4096).unwrap();
    // "hi" is 2 bytes = 2 ids; room = 4096 - 8 - 2 = 4086.
    assert_eq!(ids, vec![b'h' as u32, b'i' as u32]);
    assert_eq!(cap, 4086);
    assert_eq!(p.n, Some(2));
}

// -- explain ------------------------------------------------------------

#[test]
fn a_coded_context_error_comes_back_in_the_servers_words() {
    let mut p = prompt("hi", vec![]);
    let explained = p.explain(
        "context_overflow prompt=4001 max_new=16 context=4096: prompt (4001 tokens) + max_new (16) exceeds the context (4096)",
    );
    assert!(explained.contains("request exceeds the context window"));
    assert!(explained.contains("prompt (4001 tokens) + max tokens (16)"));
    assert_eq!(p.n, Some(4001));

    let mut p = prompt("hi", vec![]);
    let explained = p.explain(
        "context_no_room prompt=4090 context=4096: prompt (4090 tokens) leaves no room to answer in the context (4096)",
    );
    assert!(explained.contains("prompt (4090 tokens) leaves no room"));
    assert_eq!(p.n, Some(4090));

    let mut p = prompt("hi", vec![]);
    let explained = p.explain("context_kv_room prompt=100: the KV pool has no room");
    assert_eq!(
        explained,
        "request exceeds the context window: the KV pool has no room; requests are never truncated"
    );
    assert_eq!(p.n, Some(100));
}

#[test]
fn an_uncoded_error_is_shown_as_the_engine_worded_it() {
    let mut p = prompt("hi", vec![]);
    assert_eq!(p.explain("ppl: text only"), "ppl: text only");
    assert_eq!(p.n, None);
}

// -- header_words -------------------------------------------------------

#[test]
fn header_words_carry_the_plain_and_cut_words() {
    let mut p = prompt("hello world", vec![(6, 11)]);
    p.cuts = vec![5, 0]; // unsorted: byte_cuts sorts and dedups
    assert_eq!(p.header_words(), " plain=6:11 cut=0,5");
}
