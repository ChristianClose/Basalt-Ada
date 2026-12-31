mod tests {
    use super::super::*;

    #[test]
    fn byte_alphabet_inverse_is_exact() {
        // Printable ASCII maps to itself.
        assert_eq!(unicode_to_byte(b'A' as u32), Some(b'A'));
        assert_eq!(unicode_to_byte(b'~' as u32), Some(b'~'));
        // The re-mapped control bytes.
        assert_eq!(unicode_to_byte(0x120), Some(0x20)); // Ġ -> space
        assert_eq!(unicode_to_byte(0x10A), Some(0x0A)); // Ċ -> newline
        assert_eq!(unicode_to_byte(0x100), Some(0x00));
        assert_eq!(unicode_to_byte(0x143), Some(0xAD));
        // Characters outside the byte alphabet.
        assert_eq!(unicode_to_byte(0x144), None);
        assert_eq!(unicode_to_byte(0x20), None); // a literal space is NOT in the alphabet
    }

    #[test]
    fn decodes_a_synthetic_vocabulary() {
        let mut vocab = HashMap::new();
        vocab.insert("hello".to_string(), 0u32);
        vocab.insert("Ġworld".to_string(), 1u32); // Ġ = space
        vocab.insert("<think>".to_string(), 2u32);
        let types = vec![1u8, 1, TYPE_CONTROL];
        let tk = Tokenizer::from_vocab(vocab, types);

        assert_eq!(tk.decode(&[0, 1]), "hello world");
        assert_eq!(tk.decode(&[2]), "<think>");
        assert_eq!(tk.decode(&[0, 1, 2]), "hello world<think>");
        assert_eq!(tk.vocab_size(), 3);
    }

    #[test]
    fn splits_a_multibyte_character_across_tokens() {
        // "中" is U+4E2D = bytes E4 B8 AD; store it as two tokens split mid-character.
        // Build the token strings from explicit code points so the test does not depend on
        // source-file encoding. Bytes 0xE4 and 0xB8 are kept verbatim (U+00E4, U+00B8); byte
        // 0xAD is one of the re-mapped bytes, so it is stored as U+0143.
        let to_token = |bytes: &[u32]| -> String {
            bytes.iter().map(|&c| char::from_u32(c).unwrap()).collect()
        };
        let mut vocab = HashMap::new();
        vocab.insert(to_token(&[0xE4, 0xB8]), 0u32);
        vocab.insert(to_token(&[0x143]), 1u32);
        let tk = Tokenizer::from_vocab(vocab, vec![1, 1]);
        assert_eq!(tk.decode(&[0, 1]), "中");

        // Streaming: the first token leaves an incomplete tail; the second completes it.
        let mut tail = Utf8Tail::new();
        assert_eq!(tail.push(tk.token_bytes(0)), ""); // E4 B8 is incomplete
        assert_eq!(tail.push(tk.token_bytes(1)), "中"); // the third byte completes it
        assert_eq!(tail.flush(), "");
    }

    #[test]
    fn utf8_tail_decodes_complete_text_and_holds_an_incomplete_tail() {
        let mut tail = Utf8Tail::new();
        assert_eq!(tail.push(b"A"), "A");
        assert_eq!(tail.push(&[0xE4, 0xB8]), ""); // first two bytes of 中, held back
        assert_eq!(tail.push(&[0xAD]), "中"); // the third byte completes it
        assert_eq!(tail.flush(), "");
    }

    #[test]
    fn utf8_tail_recovers_after_invalid_byte_and_keeps_streaming() {
        let mut tail = Utf8Tail::new();
        assert_eq!(tail.push(&[b'A', 0xFF, b'B']), "A\u{FFFD}B");
        assert!(!tail.held());
        assert_eq!(tail.push(&[0xE4, 0xB8]), "");
        assert_eq!(tail.push(&[0xAD, 0x80, b'C']), "中\u{FFFD}C");
        assert_eq!(tail.flush(), "");
    }

    /// Loads the real pack (path from `BASALT_TEST_PACK`) and decodes its control tokens.
    /// Run with: `BASALT_TEST_PACK=/path/to/pack.basalt cargo test -- --ignored`.
    #[test]
    #[ignore]
    fn decodes_real_pack_control_tokens() {
        let path = std::env::var("BASALT_TEST_PACK").expect("set BASALT_TEST_PACK to a .basalt pack");
        let mf = ModelFile::open(std::path::Path::new(&path)).unwrap();
        let tk = Tokenizer::from_pack(&mf).unwrap();
        assert!(tk.vocab_size() > 200_000, "vocab looks too small: {}", tk.vocab_size());

        // <think> = 248068, </think> = 248069 in the Qwen4 pack.
        assert_eq!(tk.decode(&[248068]), "<think>");
        assert_eq!(tk.decode(&[248069]), "</think>");

        // A space-led word: look the id up in the pack's own vocabulary, then decode it back.
        let vocab: HashMap<String, u32> =
            serde_json::from_str(&mf.read_str("tokenizer/vocab.json").unwrap()).unwrap();
        let the_id = *vocab.get("Ġthe").expect("the pack has no 'Ġthe' token");
        assert_eq!(tk.decode(&[the_id]), " the");
    }

    #[test]
    fn byte_to_unicode_inverts_unicode_to_byte() {
        for b in 0u32..256 {
            let ch = byte_to_unicode(b as u8);
            assert_eq!(unicode_to_byte(ch as u32), Some(b as u8), "byte {b}");
        }
        assert_eq!(byte_to_unicode(0x41), 'A');
        assert_eq!(byte_to_unicode(0x20), '\u{120}'); // space -> Ġ
        assert_eq!(byte_to_unicode(0x0A), '\u{10A}'); // newline -> Ċ
        assert_eq!(byte_to_unicode(0xAD), '\u{143}');
    }

    fn test_ranks() -> MergeRanks {
        MergeRanks::interned([
            ("a".to_string(), "b".to_string()),
            ("ab".to_string(), "c".to_string()),
            ("x".to_string(), "y".to_string()),
        ])
    }

    #[test]
    fn bpe_scan_and_heap_agree() {
        let ranks = test_ranks();
        for word in ["", "a", "abc", "ab", "abcabc", "abxy", "xyz", "abcabcxyz", "aabbcc", "qqq"] {
            assert_eq!(bpe_scan(word, &ranks), bpe_heap(word, &ranks), "word {word:?}");
        }
    }

    #[test]
    fn bpe_merges_the_lowest_rank_first() {
        let ranks = test_ranks();
        // "abc": (a,b) rank 0 merges before (ab,c) rank 1 -> one symbol.
        assert_eq!(bpe_scan("abc", &ranks), vec!["abc".to_string()]);
        // "abx": (a,b) merges; (ab,x) has no rank -> ["ab", "x"].
        assert_eq!(bpe_scan("abx", &ranks), vec!["ab".to_string(), "x".to_string()]);
        // "xy": (x,y) rank 2 -> ["xy"].
        assert_eq!(bpe_scan("xy", &ranks), vec!["xy".to_string()]);
        // No merge applies -> the characters stand.
        assert_eq!(bpe_scan("az", &ranks), vec!["a".to_string(), "z".to_string()]);
    }

    #[test]
    fn bpe_ties_keep_the_leftmost_pair() {
        let ranks = MergeRanks::interned([
            ("a".to_string(), "b".to_string()),
            ("c".to_string(), "d".to_string()),
        ]);
        // "abcd": both (a,b) and (c,d) have rank 0; the leftmost merges first, then (c,d).
        assert_eq!(bpe_scan("abcd", &ranks), vec!["ab".to_string(), "cd".to_string()]);
        assert_eq!(bpe_heap("abcd", &ranks), vec!["ab".to_string(), "cd".to_string()]);
    }

    #[test]
    fn bpe_symbols_collapses_chained_merges_above_heap_min() {
        let alphabet: Vec<String> = (0x100..0x100 + 80)
            .map(|c| char::from_u32(c).unwrap().to_string())
            .collect();
        let mut merge_pairs = Vec::new();
        let mut prefix = alphabet[0].clone();
        for sym in &alphabet[1..] {
            merge_pairs.push((prefix.clone(), sym.clone()));
            prefix.push_str(sym);
        }
        let ranks = MergeRanks::interned(merge_pairs);
        assert_eq!(bpe_symbols(&alphabet, &ranks), vec![prefix]);
    }

    /// The rank lookups in the BPE hot path must not allocate. The old
    /// `HashMap<(String, String), usize>` table forced two `String`s per lookup, and
    /// `bpe_scan`'s scan makes that O(n^2) per word: a 200-symbol word with no merges
    /// allocated ~599 times (200 symbols + 2 per lookup). The interned rank table looks
    /// pairs up by id, so the only allocations are the n symbol strings themselves.
    #[test]
    fn rank_lookups_do_not_allocate_strings() {
        let ranks = test_ranks();
        let word = "q".repeat(200); // 'q' is in no merge pair, so every lookup misses
        counting_alloc::enable();
        let out = bpe_scan(&word, &ranks);
        let allocs = counting_alloc::count_and_disable();
        assert_eq!(out.len(), 200);
        // 200 symbol strings + the parts Vec and at most a few growth steps.
        assert!(
            allocs <= 208,
            "bpe_scan allocated {allocs} times for a 200-symbol word with no merges; the per-lookup Strings alone used to add 398"
        );
    }

    /// The same guarantee for the heap path, whose setup loop looks up every adjacent pair.
    #[test]
    fn rank_lookups_do_not_allocate_strings_on_the_heap_path() {
        let ranks = test_ranks();
        let word = "q".repeat(200); // above HEAP_MIN, so bpe_word takes the heap path
        counting_alloc::enable();
        let out = bpe_word(&word, &ranks);
        let allocs = counting_alloc::count_and_disable();
        assert_eq!(out.len(), 200);
        // 200 symbol strings + the parts/nxt/prv vectors and their growth.
        assert!(
            allocs <= 216,
            "bpe_heap allocated {allocs} times for a 200-symbol word with no merges; the per-lookup Strings alone used to add 398"
        );
    }

    /// Throughput of the heap BPE over a 200-symbol chain where every intermediate merge is
    /// ranked (199 merge steps collapse it to one symbol). Run:
    /// `cargo test -- --ignored --nocapture bpe_heap_throughput`. Prints ns per merge step
    /// so the interned rank table can be compared against the
    /// `HashMap<(String, String), usize>` table it replaced.
    #[test]
    #[ignore]
    fn bpe_heap_throughput() {
        let alphabet: Vec<char> = (0x100..0x100 + 200).map(|c| char::from_u32(c).unwrap()).collect();
        // rank i merges the i-symbol prefix with the next symbol: the chain collapses to one.
        let mut merge_pairs: Vec<(String, String)> = Vec::new();
        let mut prefix = alphabet[0].to_string();
        for i in 1..alphabet.len() {
            merge_pairs.push((prefix.clone(), alphabet[i].to_string()));
            prefix.push(alphabet[i]);
        }
        let ranks = MergeRanks::interned(merge_pairs);
        let word: String = alphabet.iter().collect();
        let iters = 2_000;
        let start = std::time::Instant::now();
        let mut len = 0;
        for _ in 0..iters {
            len = bpe_heap(&word, &ranks).len();
        }
        let elapsed = start.elapsed();
        assert_eq!(len, 1);
        let per_iter = elapsed.as_nanos() as f64 / iters as f64;
        println!(
            "bpe_heap: {per_iter:.0} ns/word, {:.1} ns per merge step ({iters} iters)",
            per_iter / 199.0
        );
    }
}

mod pretok_tests {
    use super::super::*;

    fn corpus() -> Vec<String> {
    vec![
        "".to_string(),
        "Hello, world!".to_string(),
        "  leading and trailing  ".to_string(),
        "a\u{a}\u{a}\u{a}b".to_string(),
        "def f(x):\u{a}\u{9}return x  # comment\u{a}".to_string(),
        "\u{4f60}\u{597d}\u{ff0c}\u{4e16}\u{754c}".to_string(),
        "\u{645}\u{631}\u{62d}\u{628}\u{627}".to_string(),
        "\u{1f600}\u{1f680}\u{1f1fa}\u{1f1f8}".to_string(),
        "e\u{301}\u{301} combining".to_string(),
        "\u{0}\u{1}\u{7f} control".to_string(),
        "1234567890".to_string(),
        "MixedCASE_and-dashes".to_string(),
        "\u{d}\u{a}\u{d}\u{a}".to_string(),
        "it's we're I'll they'd".to_string(),
        "x".repeat(500),
        "<|im_start|>system\u{a}You are an agent.<|im_end|>\u{a}<|im_start|>user\u{a}read a.py<|im_end|>\u{a}".to_string(),
        "<|im_start|>assistant\u{a}<think>\u{a}I should read the file.\u{a}</think>\u{a}<tool_call>\u{a}<function=read>\u{a}<parameter=path>a.py</parameter>\u{a}</function>\u{a}</tool_call><|im_end|>\u{a}".to_string(),
        "<tool_response>\u{a}{\"ok\": true, \"lines\": [1, 2, 3]}\u{a}</tool_response>".to_string(),
        "int main(int argc, char** argv) {\u{a}    for (int i = 0; i < argc; ++i) printf(\"%s\\n\", argv[i]);\u{a}}\u{a}".to_string(),
    ]
}

    fn qwen_texts() -> Vec<String> {
    let mut v: Vec<String> = corpus().into_iter().filter(|t| !t.contains('<') && !t.contains('\0')).collect();
    v.push("The quick brown fox, hello world.".to_string());
    v.push("hello hello  world\u{a}\u{a}Hello".to_string());
    v.push("tokenizer tokenization tokenizers".to_string());
    v.push("x = a + b * 2".to_string());
    v
}

    fn pt(pre: &str) -> PreTokenizer {
        PreTokenizer::for_pre(pre).expect("the pattern set compiles")
    }

    #[test]
    fn glm4_split() {
        let tk = pt("glm4");
        assert!(ignores_merges("glm4"));
        assert_eq!(tk.split("1234567890"), vec!["123", "456", "789", "0"]);
        assert_eq!(tk.split("it's here"), vec!["it", "'s", " here"]);
        assert_eq!(tk.split("  blank  "), vec![" ", " blank", "  "]);
    }

    #[test]
    fn glm5_is_the_same_pre_tokenizer() {
        let (g4, g5) = (pt("glm4"), pt("glm5"));
        assert!(ignores_merges("glm5"));
        for t in corpus() {
            assert_eq!(g4.split(&t), g5.split(&t), "{t:?}");
        }
    }

    #[test]
    fn tekken_matches_mistral5() {
        let (m5, tk) = (pt("mistral5"), pt("tekken"));
        assert!(ignores_merges("tekken"));
        let extra = ["100.86.208.53", "2026-12-19", "1234567890", "it's here", "  blank  "];
        for t in corpus().into_iter().chain(extra.iter().map(|s| s.to_string())) {
            assert_eq!(m5.split(&t), tk.split(&t), "{t:?}");
        }
        assert_eq!(tk.split("100.86.208.53"), vec!["100", ".", "86", ".", "208", ".", "53"]);
        assert_eq!(tk.split("2026-12-19"), vec!["2", "026", "-", "12", "-", "19"]);
    }

    #[test]
    fn gpt4o_matches_inkling2() {
        let (ink, g4o) = (pt("inkling2"), pt("gpt-4o"));
        assert!(ignores_merges("gpt-4o"));
        let extra = ["100.86.208.53", "2026-12-19", "1234567890", "it's here", "  blank  "];
        for t in corpus().into_iter().chain(extra.iter().map(|s| s.to_string())) {
            assert_eq!(ink.split(&t), g4o.split(&t), "{t:?}");
        }
    }

    #[test]
    fn ernie55_split() {
        let tk = pt("ernie55");
        assert!(!ignores_merges("ernie55"));
        let cases: Vec<(&str, Vec<&str>)> = vec![
            ("", vec![]),
            ("7", vec!["7"]),
            ("123", vec!["123"]),
            ("1234", vec!["1", "234"]),
            ("12345", vec!["12", "345"]),
            ("123456", vec!["123", "456"]),
            ("1234567", vec!["1", "234", "567"]),
            ("ERNIE 5.5 has 280000 params", vec!["ERNIE", " ", "5", ".", "5", " has", " ", "280", "000", " params"]),
            ("Hello\u{4e16}\u{754c}12345!", vec!["Hello", "\u{4e16}\u{754c}", "12", "345", "!"]),
            ("foo.bar", vec!["foo", ".bar"]),
            ("\u{30c6}\u{30b9}\u{30c8}12345", vec!["\u{30c6}\u{30b9}\u{30c8}", "12", "345"]),
        ];
        for (text, want) in cases {
            assert_eq!(tk.split(text), want, "{text:?}");
        }
    }

    #[test]
    fn qwen4_split_is_qwen35s() {
        let (q4, q35) = (pt("qwen4"), pt("qwen35"));
        assert!(ignores_merges("qwen4") && !ignores_merges("qwen35"));
        for s in qwen_texts() {
            assert_eq!(q4.split(&s), q35.split(&s), "{s:?}");
        }
    }

    #[test]
    fn every_pre_tokenizer_covers_the_corpus() {
        for pre in ["qwen35", "qwen4", "glm4", "glm5", "mistral5", "tekken", "inkling2", "gpt-4o",
                    "joyai-llm", "hy_v4", "ernie55", "gemma4", "museglimmer", "unknown-pre"] {
            let tk = pt(pre);
            for t in corpus() {
                assert_eq!(tk.split(&t).concat(), t, "{pre}: {t:?}");
            }
        }
    }
}

mod encode_tests {
    use super::super::*;

    /// A small coherent tokenizer: the single characters a/b/c/u/< >, the merge `a b` -> `ab`, the whole
    /// entry `abc` (reachable only through ignore_merges, never through a merge), the specials `<u>`
    /// (type 4, USER_DEFINED) and `<c>` (type 3, CONTROL), and `Ã©` (id 10) — the byte-alphabet spelling
    /// of the two-byte character `é`, so a cut can land on a non-ASCII boundary.
    ///
    /// id: 0=a 1=b 2=ab 3=c 4=u 5=< 6=> 7=<u>(t4) 8=<c>(t3) 9=abc 10=Ã© ; merges: ["a b"].
    fn test_tokenizer(pre: &str) -> Tokenizer {
        let tokens = ["a", "b", "ab", "c", "u", "<", ">", "<u>", "<c>", "abc", "\u{c3}\u{a9}"];
        let mut vocab: HashMap<String, u32> = HashMap::new();
        for (i, t) in tokens.iter().enumerate() {
            vocab.insert(t.to_string(), i as u32);
        }
        let merges = vec!["a b".to_string()];
        let token_types = vec![1u8, 1, 1, 1, 1, 1, 1, 4, 3, 1, 1];
        Tokenizer::from_full(vocab, token_types, &merges, pre).expect("the test tokenizer builds")
    }

    #[test]
    fn the_service_view_encodes_and_clones() {
        use crate::service_core::CoreTokenizer;
        let tk = test_tokenizer("qwen35");
        // The service's encode view delegates to the plain encode (empty plain/cuts spans).
        let ids = CoreTokenizer::encode(&tk, "abc", false, &[], &[]);
        assert!(!ids.is_empty());
        assert_eq!(tk.decode(&ids), "abc");
        // The CoreTokenizer bound is Clone + Send + Sync: a clone shares the compiled state and encodes alike.
        let clone = tk.clone();
        assert_eq!(CoreTokenizer::encode(&clone, "abc", false, &[], &[]), ids);
        fn assert_service_tokenizer<T: Clone + Send + Sync>() {}
        assert_service_tokenizer::<Tokenizer>();
    }

    #[test]
    fn the_service_view_of_a_decode_only_tokenizer_encodes_to_nothing() {
        use crate::service_core::CoreTokenizer;
        let mut vocab = HashMap::new();
        vocab.insert("hello".to_string(), 0u32);
        let tk = Tokenizer::from_vocab(vocab, vec![1u8]);
        // No encoder: the service view defaults to an empty encoding rather than raising.
        assert!(CoreTokenizer::encode(&tk, "hello", false, &[], &[]).is_empty());
    }

    #[test]
    fn round_trip() {
        for pre in ["qwen35", "qwen4"] {
            let tk = test_tokenizer(pre);
            for s in ["a", "b", "ab", "c", "abc", "cab", "bac", "abcabc", "aabb", "abcabcabc"] {
                let ids = tk.encode(s, false, &[], &[]).expect("encodes");
                assert_eq!(tk.decode(&ids), s, "{pre}: {s:?}");
            }
        }
    }

    #[test]
    fn merge_produces_the_merged_token() {
        // "ab" merges a+b through the rank; the id is the merged token, on both the BPE and ignore_merges paths.
        assert_eq!(test_tokenizer("qwen35").encode("ab", false, &[], &[]).unwrap(), vec![2u32]);
        assert_eq!(test_tokenizer("qwen4").encode("ab", false, &[], &[]).unwrap(), vec![2u32]);
    }

    #[test]
    fn encode_plain_deduplicates_and_caches_repeated_cold_misses() {
        let tk = test_tokenizer("qwen35");
        let ids = tk.encode("ab<u>ab<u>ab", false, &[], &[]).unwrap();
        assert_eq!(ids, vec![2, 7, 2, 7, 2]);
        let ids2 = tk.encode("ab<u>ab<u>ab", false, &[], &[]).unwrap();
        assert_eq!(ids, ids2);
        assert_eq!(tk.decode(&ids), "ab<u>ab<u>ab");
    }

    #[test]
    fn encode_plain_mixed_hit_and_miss_preserves_exact_order() {
        let tk = test_tokenizer("qwen35");
        // Warm cache with "ab" only, then encode a string mixing cached ("ab") and cold ("c", "<", ">") pieces.
        assert_eq!(tk.encode("ab", false, &[], &[]).unwrap(), vec![2]);
        let mixed = "ab<c>ab<c>ab";
        let got = tk.encode(mixed, false, &[], &[]).unwrap();
        // "ab" -> [2], "<" -> [5], "c" -> [3], ">" -> [6]
        assert_eq!(got, vec![2, 5, 3, 6, 2, 5, 3, 6, 2]);
        assert_eq!(tk.decode(&got), mixed);
    }

    #[test]
    fn encode_plain_warm_cache_avoids_per_piece_allocations() {
        let tk = test_tokenizer("qwen35");
        let input = "ab<c>".repeat(100); // 400 pieces ("ab", "<", "c", ">" x 100)
        let expected = tk.encode(&input, false, &[], &[]).unwrap();
        let pre = PreTokenizer::for_pre("qwen35").unwrap();
        super::super::counting_alloc::enable();
        let _pieces = pre.split(&input);
        let pretok_allocs = super::super::counting_alloc::count_and_disable();
        // Second call is 100% warm-cache: encode_plain itself must add O(1) allocs, not O(N) per piece.
        super::super::counting_alloc::enable();
        let got = tk.encode(&input, false, &[], &[]).unwrap();
        let total_allocs = super::super::counting_alloc::count_and_disable();
        assert_eq!(got, expected);
        let encode_overhead = total_allocs.saturating_sub(pretok_allocs);
        assert!(
            encode_overhead < 16,
            "warm-cache encode_plain overhead was {encode_overhead} allocs (total={total_allocs}, pretok={pretok_allocs}) for 400 pieces"
        );
    }

    #[test]
    fn ignore_merges_uses_a_whole_entry() {
        // "abc" is a whole vocabulary entry that no merge produces: qwen4 (ignore_merges) takes it directly...
        let q4 = test_tokenizer("qwen4");
        assert_eq!(q4.encode("abc", false, &[], &[]).unwrap(), vec![9u32]);
        // ...while qwen35 BPE-merges it to ab+c. Both round-trip.
        let q35 = test_tokenizer("qwen35");
        assert_eq!(q35.encode("abc", false, &[], &[]).unwrap(), vec![2u32, 3u32]);
        assert_eq!(q4.decode(&q4.encode("abc", false, &[], &[]).unwrap()), "abc");
        assert_eq!(q35.decode(&q35.encode("abc", false, &[], &[]).unwrap()), "abc");
    }

    #[test]
    fn specials_are_single_ids() {
        let tk = test_tokenizer("qwen35");
        // type 4 (<u>) always matches; type 3 (<c>) matches only with parse_special.
        assert_eq!(tk.encode("a<u>", false, &[], &[]).unwrap(), vec![0u32, 7u32]);
        assert_eq!(tk.encode("a<u>", true, &[], &[]).unwrap(), vec![0u32, 7u32]);
        assert_eq!(tk.encode("a<c>", true, &[], &[]).unwrap(), vec![0u32, 8u32]);
        // without parse_special, <c> is ordinary text (BPE-ed to < c >), and still round-trips.
        assert_eq!(tk.encode("a<c>", false, &[], &[]).unwrap(), vec![0u32, 5u32, 3u32, 6u32]);
        let ids = tk.encode("a<c><u>b", true, &[], &[]).unwrap();
        assert_eq!(tk.decode(&ids), "a<c><u>b");
    }

    #[test]
    fn cuts_pre_tokenize_each_side() {
        let tk = test_tokenizer("qwen35");
        // A cut between the a and b stops the merge: each side encodes on its own.
        assert_eq!(tk.encode("ab", false, &[], &[1]).unwrap(), vec![0u32, 1u32]);
        // With no cut the pair merges.
        assert_eq!(tk.encode("ab", false, &[], &[]).unwrap(), vec![2u32]);
        // A cut still round-trips a longer text.
        let ids = tk.encode("abcabc", false, &[], &[3]).unwrap();
        assert_eq!(tk.decode(&ids), "abcabc");
    }

    #[test]
    fn plain_span_keeps_a_literal_as_text() {
        let tk = test_tokenizer("qwen35");
        let no_plain = tk.encode("a<u>", true, &[], &[]).unwrap();
        let with_plain = tk.encode("a<u>", true, &[(1, 3)], &[]).unwrap();
        assert_eq!(no_plain, vec![0u32, 7u32]);
        // The plain span covers <u>, so it BPE-ed as text (< u >) instead of the special.
        assert_eq!(with_plain, vec![0u32, 5u32, 4u32, 6u32]);
        assert_eq!(tk.decode(&with_plain), "a<u>");
    }

    #[test]
    fn repeated_encoding_is_stable() {
        // The piece cache must not change the ids: the same text encodes the same way twice.
        let tk = test_tokenizer("qwen35");
        let first = tk.encode("abcabcabc", false, &[], &[]).unwrap();
        let second = tk.encode("abcabcabc", false, &[], &[]).unwrap();
        assert_eq!(first, second);
        assert_eq!(tk.decode(&first), "abcabcabc");
    }

    #[test]
    fn encode_without_an_encoder_errors() {
        let mut vocab: HashMap<String, u32> = HashMap::new();
        vocab.insert("a".to_string(), 0);
        let tk = Tokenizer::from_vocab(vocab, vec![1u8]);
        assert!(tk.encode("a", false, &[], &[]).is_err());
    }

    #[test]
    fn multibyte_cut_offsets_are_byte_exact() {
        // "é" is two UTF-8 bytes; a cut at CHARACTER offset 1 must land on BYTE offset 2, splitting "é" from "a".
        let tk = test_tokenizer("qwen4");
        let ids = tk.encode("\u{e9}a", false, &[], &[1]).unwrap();
        assert_eq!(ids, vec![10u32, 0u32]);
        assert_eq!(tk.decode(&ids), "\u{e9}a");
    }

    #[test]
    fn control_literals_are_the_type3_tokens() {
        // Mirrors test_server.py::test_the_real_tokenizer_names_its_control_tokens: a vocabulary of the 256
        // byte tokens plus <think>/</think> (type 4) and <|im_end|> (type 3). Only the type-3 literal is a
        // control token — the type-4 ones encode identically with or without parse_special, so they drop out.
        let mut tokens: Vec<String> = (0u32..256).map(|b| byte_to_unicode(b as u8).to_string()).collect();
        tokens.push("<think>".to_string());
        tokens.push("</think>".to_string());
        tokens.push("<|im_end|>".to_string());
        let mut types = vec![1u8; 256];
        types.extend([TYPE_USER_DEFINED, TYPE_USER_DEFINED, TYPE_CONTROL]);
        let mut vocab: HashMap<String, u32> = HashMap::new();
        for (i, t) in tokens.iter().enumerate() {
            vocab.insert(t.clone(), i as u32);
        }
        let tk = Tokenizer::from_full(vocab, types, &[], "qwen35").expect("builds");
        assert_eq!(crate::text::control_literals(&tk), vec!["<|im_end|>".to_string()]);
    }
}
