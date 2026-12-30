use super::*;
use serde_json::json;

/// The straightforward linear-scan reference. Python's `_ref_stop_run`.
fn ref_stop_run(stops: &[&str], chunks: &[&str]) -> (Vec<String>, String, Option<String>) {
    let mut held = String::new();
    let mut hit: Option<String> = None;
    let mut out: Vec<String> = Vec::new();
    for text in chunks {
        if hit.is_some() {
            out.push(String::new());
            continue;
        }
        let buf: String = if !held.is_empty() {
            format!("{held}{text}")
        } else {
            text.to_string()
        };
        let mut first: Option<(usize, &str)> = None;
        for s in stops {
            if let Some(i) = buf.find(s) {
                match first {
                    None => first = Some((i, s)),
                    Some((fi, _)) if i < fi => first = Some((i, s)),
                    _ => {}
                }
            }
        }
        if let Some((start, s)) = first {
            held = String::new();
            hit = Some(s.to_string());
            out.push(buf[..start].to_string());
            continue;
        }
        let buf_chars: Vec<char> = buf.chars().collect();
        let mut keep = 0usize;
        for s in stops {
            let s_chars: Vec<char> = s.chars().collect();
            let max_k = (s_chars.len() - 1).min(buf_chars.len());
            let mut k = max_k;
            while k > keep {
                let prefix: String = s_chars[..k].iter().collect();
                if buf.ends_with(&prefix) {
                    keep = k;
                    break;
                }
                k -= 1;
            }
        }
        if keep > 0 {
            let cut = buf_chars.len() - keep;
            held = buf_chars[cut..].iter().collect();
            out.push(buf_chars[..cut].iter().collect());
        } else {
            held = String::new();
            out.push(buf);
        }
    }
    (out, std::mem::take(&mut held), hit)
}

fn check(stops: &[&str], chunks: &[&str]) {
    let mut m = StopMatcher::new(stops);
    let got: Vec<String> = chunks.iter().map(|c| m.push(c)).collect();
    let got_flush = m.flush();
    let got_hit = m.hit().map(|s| s.to_string());
    let (ref_out, ref_flush, ref_hit) = ref_stop_run(stops, chunks);
    let hit_some = got_hit.is_some();
    assert_eq!((got, got_flush, got_hit), (ref_out, ref_flush, ref_hit), "stops={stops:?} chunks={chunks:?}");
    assert_eq!(m.flush(), "");
    if hit_some {
        assert_eq!(m.push("trailing"), "");
    }
}

#[test]
fn matcher_holds_back_only_a_possible_prefix() {
    let mut m = StopMatcher::new(&["</s>"]);
    assert_eq!(m.push("a <"), "a ");
    assert_eq!(m.push("b"), "<b");
    assert_eq!(m.push("c </"), "c ");
    assert_eq!(m.push("s> d"), "");
    assert_eq!(m.hit(), Some("</s>"));
    assert_eq!(m.push("more"), "");
}

#[test]
fn overlapping_and_tie_breaking() {
    let stop_sets: Vec<Vec<&str>> = vec![
        vec![],
        vec!["a"],
        vec!["a", "ab"],
        vec!["ab", "a"],
        vec!["ab", "abc"],
        vec!["abc", "ab"],
        vec!["b", "ab"],
        vec!["ab", "b"],
        vec!["aba", "bab"],
        vec!["abcd", "bcde"],
        vec!["ab", "ab", "abc"],
        vec![".*", "[a]+", "(x)?", r"\n", "^$", "a|b"],
        vec!["\n", "\n\n", "\n\nUser:"],
    ];
    let texts = [
        "",
        "xabc",
        "xab",
        "ababa",
        "babab",
        "xabcdy",
        "xbcdey",
        "pre.*post",
        "pre[a]+post",
        "pre(x)?post",
        r"pre\npost",
        "pre^$post",
        "prea|bpost",
        "line1\nline2\n\nUser: hi",
        "no stop matches here at all",
    ];
    for stops in &stop_sets {
        for text in texts {
            for width in [1usize, 2, 3, text.chars().count().max(1)] {
                let chunks: Vec<String> = if text.is_empty() {
                    vec![String::new()]
                } else {
                    text.chars()
                        .collect::<Vec<char>>()
                        .chunks(width)
                        .map(|c| c.iter().collect())
                        .collect()
                };
                let refs: Vec<&str> = chunks.iter().map(|c| c.as_str()).collect();
                check(stops, &refs);
                let mut padded = vec![""];
                padded.extend(refs.iter());
                padded.push("");
                check(stops, &padded);
            }
        }
    }
}

/// A small deterministic RNG (the crate has no `rand`).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[test]
fn randomized_parity() {
    let alphabet: Vec<char> = "abcde\n<>/ ".chars().collect();
    let mut rng = Rng(17);
    for _ in 0..80 {
        let n_stops = 1 + rng.below(10);
        let mut stops: Vec<String> = Vec::new();
        for _ in 0..n_stops {
            let k = 1 + rng.below(6);
            let s: String = (0..k).map(|_| alphabet[rng.below(alphabet.len() as u64) as usize]).collect();
            stops.push(s);
        }
        let n = rng.below(81);
        let text: String = (0..n).map(|_| alphabet[rng.below(alphabet.len() as u64) as usize]).collect();
        let mut chunks: Vec<String> = Vec::new();
        let mut pos = 0usize;
        while pos < text.len() {
            let step = rng.below(6) as usize;
            let a = &text.as_bytes()[pos..pos + step.min(text.len() - pos)];
            chunks.push(String::from_utf8_lossy(a).to_string());
            pos += step;
        }
        let stop_refs: Vec<&str> = stops.iter().map(|s| s.as_str()).collect();
        let chunk_refs: Vec<&str> = chunks.iter().map(|c| c.as_str()).collect();
        check(&stop_refs, &chunk_refs);
    }
}

#[test]
fn stop_strings_extracts_and_drops_empties() {
    let req = json!({"stop": "END"});
    assert_eq!(stop_strings(Some(&req)).unwrap(), vec!["END"]);
    let req = json!({"stop": ["a", "b"]});
    assert_eq!(stop_strings(Some(&req)).unwrap(), vec!["a", "b"]);
    let req = json!({"stop": ["a", "", "b"]});
    assert_eq!(stop_strings(Some(&req)).unwrap(), vec!["a", "b"]);
    let req = json!({"stop": ""});
    assert_eq!(stop_strings(Some(&req)).unwrap(), Vec::<String>::new());
    let req = json!({"stop_sequences": ["END", ""]});
    assert_eq!(stop_strings(Some(&req)).unwrap(), vec!["END"]);
}

#[test]
fn stop_strings_bad_values() {
    let req = json!({"stop": 5});
    assert_eq!(
        stop_strings(Some(&req)).unwrap_err(),
        "stop must be a string or a list of strings"
    );
    let req = json!({"stop": ["a", "b", "c", "d", "e"]});
    assert_eq!(stop_strings(Some(&req)).unwrap_err(), "stop takes at most 4 strings");
    let req = json!({"stop_sequences": "END"});
    assert_eq!(
        stop_strings(Some(&req)).unwrap_err(),
        "stop_sequences must be a list of strings"
    );
    let req = json!({"stop_sequences": [1]});
    assert_eq!(
        stop_strings(Some(&req)).unwrap_err(),
        "stop_sequences must be a list of strings"
    );
}

#[test]
fn stop_strings_absent_and_precedence() {
    assert_eq!(stop_strings(None).unwrap(), Vec::<String>::new());
    let req = json!({});
    assert_eq!(stop_strings(Some(&req)).unwrap(), Vec::<String>::new());
    let req = json!({"stop": null});
    assert_eq!(stop_strings(Some(&req)).unwrap(), Vec::<String>::new());
    // "stop" wins over "stop_sequences" when both are present.
    let req = json!({"stop": ["a"], "stop_sequences": ["b"]});
    assert_eq!(stop_strings(Some(&req)).unwrap(), vec!["a"]);
}

#[test]
fn valid_think_close_range() {
    assert!(valid_think_close(&json!(-1)));
    assert!(valid_think_close(&json!(0)));
    assert!(valid_think_close(&json!(2147483647)));
    assert!(valid_think_close(&json!(2.0)));
    assert!(!valid_think_close(&json!(-2)));
    assert!(!valid_think_close(&json!(2147483648i64)));
    assert!(!valid_think_close(&json!(2.5)));
    assert!(!valid_think_close(&json!(true)));
    assert!(!valid_think_close(&json!("5")));
    assert!(!valid_think_close(&json!(null)));
}

#[test]
fn valid_think_close_seq_format() {
    assert!(valid_think_close_seq(&json!("5")));
    assert!(valid_think_close_seq(&json!("007")));
    assert!(valid_think_close_seq(&json!("1,2,3,4")));
    assert!(valid_think_close_seq(&json!("2147483647")));
    assert!(!valid_think_close_seq(&json!("1,2,3,4,5"))); // five groups
    assert!(!valid_think_close_seq(&json!("12345678901"))); // eleven digits
    assert!(!valid_think_close_seq(&json!("1,,2"))); // empty group
    assert!(!valid_think_close_seq(&json!("1,"))); // trailing comma
    assert!(!valid_think_close_seq(&json!("abc")));
    assert!(!valid_think_close_seq(&json!("2147483648"))); // above the max
    assert!(!valid_think_close_seq(&json!(5))); // not a string
    assert!(!valid_think_close_seq(&json!("")));
}

// ---------------------------------------------------------- ByteTokenizer

/// Builds a token string from raw bytes via the byte alphabet (the inverse of `unicode_to_byte`),
/// so a test vocabulary does not depend on source-file encoding.
fn token_of(bytes: &[u32]) -> String {
    bytes
        .iter()
        .map(|&b| match b {
            0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => char::from_u32(b).unwrap(),
            0x00..=0x20 => char::from_u32(b + 0x100).unwrap(),
            0x7F..=0xA0 => char::from_u32(b + 0xA2).unwrap(),
            0xAD => '\u{143}',
            _ => unreachable!(),
        })
        .collect()
}

#[test]
fn byte_tokenizer_is_one_id_per_byte() {
    let bt = ByteTokenizer;
    assert_eq!(bt.encode_simple("ab", false), vec![b'a' as u32, b'b' as u32]);
    // 中 is U+4E2D = E4 B8 AD.
    assert_eq!(bt.encode_simple("中", false), vec![0xE4, 0xB8, 0xAD]);
}

#[test]
fn byte_tokenizer_specials_need_parse_special() {
    let bt = ByteTokenizer;
    // <|im_start|> is special 0 -> id 256.
    assert_eq!(bt.encode_simple("<|im_start|>", true)[0], 256);
    // Without parse_special it is the literal bytes.
    let expected: Vec<u32> = "<|im_start|>".bytes().map(|b| b as u32).collect();
    assert_eq!(bt.encode_simple("<|im_start|>", false), expected);
}

#[test]
fn byte_tokenizer_plain_ranges_keep_specials_literal() {
    let bt = ByteTokenizer;
    // The special at character index 0 sits inside the plain range (0, 12): literal bytes.
    let ids = bt.encode("<|im_start|>x", true, &[(0, 12)]);
    assert_eq!(bt.decode(&ids), "<|im_start|>x");
    // Outside the plain range it is parsed.
    let ids = bt.encode("x<|im_start|>", true, &[(0, 1)]);
    assert_eq!(ids.last(), Some(&256u32));
}

#[test]
fn byte_tokenizer_round_trips_text_and_specials() {
    let bt = ByteTokenizer;
    let text = "Grüße aus Zürich! 你好，世界 🌊";
    let ids = bt.encode_simple(text, false);
    assert_eq!(bt.decode(&ids), text);
    // A special decodes from its id.
    assert_eq!(bt.decode(&[256, 257]), "<|im_start|><|im_end|>");
}

#[test]
fn byte_tokenizer_control_tokens_are_the_specials() {
    let bt = ByteTokenizer;
    assert_eq!(bt.control_tokens(), ByteTokenizer::SPECIALS.to_vec());
}

#[test]
fn byte_tokenizer_control_literals_are_the_specials() {
    // Mirrors test_server.py:558 — ByteTokenizer names its control tokens through the same
    // `control_literals` entry point the real tokenizer uses (Python's `control_tokens` attribute path).
    let bt = ByteTokenizer;
    assert_eq!(
        control_literals(&bt),
        ByteTokenizer::SPECIALS
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>()
    );
}

// ---------------------------------------------------------- Detokenizer

#[test]
fn detokenizer_incremental_holds_a_split_character() {
    // Token 0 = bytes E4 B8 (the first two bytes of 中), token 1 = byte AD (stored as U+0143).
    let mut vocab = HashMap::new();
    vocab.insert(token_of(&[0xE4, 0xB8]), 0u32);
    vocab.insert(token_of(&[0xAD]), 1u32);
    let tk = Tokenizer::from_vocab(vocab, vec![1u8, 1]);
    assert_eq!(tk.decode(&[0, 1]), "中");

    let mut d = Detokenizer::new(tk, HashMap::new());
    assert!(!d.pending());
    assert_eq!(d.push(0), ""); // E4 B8 is incomplete: held back
    assert!(d.pending());
    assert_eq!(d.push(1), "中"); // the third byte completes it
    assert!(!d.pending());
}

#[test]
fn detokenizer_incremental_path_matches_the_whole_redecode() {
    // A vocabulary with multi-byte characters split across tokens, streamed against a whole re-decode.
    let mut vocab = HashMap::new();
    vocab.insert("ok".to_string(), 0u32);
    vocab.insert(token_of(&[0xE4, 0xB8]), 1u32); // 中 first two bytes
    vocab.insert(token_of(&[0xAD]), 2u32); // 中 third byte
    vocab.insert(token_of(&[0xF0, 0x9F, 0x8C]), 3u32); // 🌊 first three bytes
    vocab.insert(token_of(&[0x8A]), 4u32); // 🌊 fourth byte
    let tk = Tokenizer::from_vocab(vocab, vec![1u8, 1, 1, 1, 1]);

    let ids = [0u32, 1, 2, 3, 4];
    let whole = tk.decode(&ids);
    assert_eq!(whole, "ok中🌊");

    let mut d = Detokenizer::new(tk, HashMap::new());
    let mut out = String::new();
    for &t in &ids {
        out.push_str(&d.push(t));
    }
    assert_eq!(out, whole);
}

#[test]
fn detokenizer_whole_decode_path_matches_for_a_byte_tokenizer() {
    // ByteTokenizer has no token_bytes, so the Detokenizer re-decodes; the stream must still match.
    let bt = ByteTokenizer;
    let text = "Grüße aus Zürich! 你好，世界 🌊";
    let ids = bt.encode_simple(text, false);
    let mut d = Detokenizer::new(bt, HashMap::new());
    let mut out = String::new();
    for &t in &ids {
        out.push_str(&d.push(t));
    }
    assert_eq!(out, text);
    assert_eq!(out, bt.decode(&ids));
}

#[test]
fn detokenizer_writes_a_mark_for_a_control_token() {
    let mut vocab = HashMap::new();
    vocab.insert("ok".to_string(), 0u32);
    vocab.insert("X".to_string(), 1u32); // the control token; its bytes are replaced by the mark
    let tk = Tokenizer::from_vocab(vocab, vec![1u8, 3]);
    let mut marks = HashMap::new();
    marks.insert(1u32, "!".to_string());

    let mut d = Detokenizer::new(tk, marks);
    assert_eq!(d.push(0), "ok");
    assert_eq!(d.push(1), "!"); // the mark stands in for the control token
}

#[test]
fn detokenizer_a_mark_cuts_a_split_character_there() {
    // A split character before the mark is flushed (lossy) and the mark follows.
    let mut vocab = HashMap::new();
    vocab.insert(token_of(&[0xE4, 0xB8]), 0u32); // 中 first two bytes (held)
    vocab.insert("X".to_string(), 1u32); // the control token
    let tk = Tokenizer::from_vocab(vocab, vec![1u8, 3]);
    let mut marks = HashMap::new();
    marks.insert(1u32, "!".to_string());

    let mut d = Detokenizer::new(tk, marks);
    assert_eq!(d.push(0), ""); // E4 B8 held back
    assert!(d.pending());
    // The mark flushes the held bytes (one replacement for the incomplete sequence) + the mark.
    assert_eq!(d.push(1), "\u{FFFD}!");
}
