#[allow(unused_imports)]
use super::*;

// ---- an edit and a file that changed under it ----

/// `COMMA` in `serve/config_text.py`: the comma at a line's end, with the whitespace and comment
/// after it.
pub(super) static COMMA_TRAIL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r",(\s*(?://.*)?)$").unwrap());

/// `_same` in `serve/config_text.py`: lines without the comma after them, which comes and goes
/// with the line below.
pub(super) fn same(lines: &[String]) -> Vec<String> {
    lines
        .iter()
        .map(|line| COMMA_TRAIL.replace(line, "$1").into_owned())
        .collect()
}

/// `KEY` in `serve/config_text.py`: the quoted key a line sets, if it sets one.
pub(super) static KEY: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"^\s*("(?:[^"\\\n]|\\.)*")\s*:"#).unwrap()
});

/// A key a line sets: the quoted key itself, or a sentinel for a keyless line that is never equal
/// to another (Python's `object()`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) enum KeyTok {
    /// The quoted key the line sets.
    Key(String),
    /// A keyless line: a unique id, never pairing with another sentinel.
    Unique(u64),
}

/// The ids the keyless sentinels carry, unique across every [`keys`] call, as `object()` is.
pub(super) static UNIQUE: AtomicU64 = AtomicU64::new(0);

/// `keys` in `_hunks`: the keys a set of lines sets, a unique sentinel for the keyless ones.
pub(super) fn keys(lines: &[String]) -> Vec<KeyTok> {
    lines
        .iter()
        .map(|line| match KEY.captures(line) {
            Some(caps) => KeyTok::Key(caps.get(1).expect("a KEY match has a key").as_str().to_string()),
            None => KeyTok::Unique(UNIQUE.fetch_add(1, Ordering::Relaxed)),
        })
        .collect()
}

/// One hunk of [`hunks`]: `base[start..stop]` became `lines` on `side`.
#[derive(Debug, Clone)]
pub(super) struct Hunk {
    /// The first line of the run in `base`.
    pub(super) start: usize,
    /// The line after the run in `base`.
    pub(super) stop: usize,
    /// 0 for the disk's text, 1 for the edit's.
    pub(super) side: usize,
    /// The lines `new` has for that run.
    pub(super) lines: Vec<String>,
}

/// One stretch of changed lines as hunks: where both sides have as many, a hunk of its own per
/// line; otherwise one hunk for the whole stretch.
pub(super) fn differ(out: &mut Vec<Hunk>, new: &[String], side: usize, i: usize, i2: usize, j: usize, j2: usize) {
    if i2 - i == j2 - j {
        for k in 0..(i2 - i) {
            out.push(Hunk {
                start: i + k,
                stop: i + k + 1,
                side,
                lines: vec![new[j + k].clone()],
            });
        }
    } else if i < i2 || j < j2 {
        out.push(Hunk {
            start: i,
            stop: i2,
            side,
            lines: new[j..j2].to_vec(),
        });
    }
}

/// `_hunks` in `serve/config_text.py`: what `new` changes in `base` — (from, to, side, lines), the
/// lines base[from:to] became. In a run of changed lines one that sets the same key on both sides
/// is a hunk of its own, and so is each line where both sides have as many.
pub(super) fn hunks(base: &[String], new: &[String], side: usize) -> Vec<Hunk> {
    let mut out: Vec<Hunk> = Vec::new();
    let mut sm = SequenceMatcher::new(same(base), same(new), false);
    for (op, i, i2, j, j2) in sm.get_opcodes() {
        if op == Op::Equal {
            continue;
        }
        let (mut a, mut b) = (i, j);
        let mut sm2 = SequenceMatcher::new(keys(&base[i..i2]), keys(&new[j..j2]), false);
        for m in sm2.get_matching_blocks() {
            differ(&mut out, new, side, a, i + m.a0, b, j + m.b0);
            differ(&mut out, new, side, i + m.a0, i + m.a0 + m.size, j + m.b0, j + m.b0 + m.size);
            a = i + m.a0 + m.size;
            b = j + m.b0 + m.size;
        }
    }
    out
}

/// `_applied` in `serve/config_text.py`: the lines of `base` with one side's hunks put in.
pub(super) fn applied(base: &[String], hunks: &[Hunk], start: usize, stop: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut at = start;
    for h in hunks {
        out.extend_from_slice(&base[at..h.start]);
        out.extend_from_slice(&h.lines);
        at = h.stop;
    }
    out.extend_from_slice(&base[at..stop]);
    out
}

/// One part of [`merge`]: settled lines, or the two versions of a place both texts changed.
#[derive(Debug, Clone)]
pub enum Part {
    /// Lines that stand in the merged text: ("" in Python).
    Same(Vec<String>),
    /// A place both texts changed: the disk's lines, then the edit's ("?" in Python).
    Both(Vec<String>, Vec<String>),
}

impl Part {
    /// The marker: "" for settled lines, "?" for a place both texts changed.
    pub fn marker(&self) -> &str {
        match self {
            Part::Same(_) => "",
            Part::Both(..) => "?",
        }
    }

    /// The lines of a settled part (and the disk's of an open place).
    #[allow(dead_code)] // staged: the config editor's diff view reads a part's lines once it is wired.
    pub fn lines(&self) -> &[String] {
        match self {
            Part::Same(lines) => lines,
            Part::Both(theirs, _) => theirs,
        }
    }
}

/// `merge` in `serve/config_text.py`: the lines of `base` with the changes of both texts —
/// a settled part, or a `?` part where both changed the same ones. What both add at one place
/// stays, the disk's first.
pub fn merge(base: &str, mine: &str, disk: &str) -> Vec<Part> {
    let a: Vec<String> = base.split('\n').map(str::to_string).collect();
    let mut hs: Vec<Hunk> = hunks(&a, &disk.split('\n').map(str::to_string).collect::<Vec<_>>(), 0);
    hs.extend(hunks(&a, &mine.split('\n').map(str::to_string).collect::<Vec<_>>(), 1));
    // Python sorts the hunks by (from, to, side) with a stable sort, so same-key hunks keep the
    // disk's before the edit's.
    hs.sort_by(|x, y| (x.start, x.stop, x.side).cmp(&(y.start, y.stop, y.side)));
    let mut out: Vec<Part> = Vec::new();
    let mut at = 0usize;
    let mut qi = 0usize;
    while qi < hs.len() {
        let start = hs[qi].start;
        let mut stop = hs[qi].stop;
        let mut group: Vec<Hunk> = vec![hs[qi].clone()];
        qi += 1;
        while qi < hs.len() && (hs[qi].start < stop || (hs[qi].start == start && hs[qi].stop == stop)) {
            stop = stop.max(hs[qi].stop);
            group.push(hs[qi].clone());
            qi += 1;
        }
        out.push(Part::Same(a[at..start].to_vec()));
        let theirs = applied(
            &a,
            &group.iter().filter(|h| h.side == 0).cloned().collect::<Vec<_>>(),
            start,
            stop,
        );
        let ours = applied(
            &a,
            &group.iter().filter(|h| h.side == 1).cloned().collect::<Vec<_>>(),
            start,
            stop,
        );
        let sides: HashSet<usize> = group.iter().map(|h| h.side).collect();
        if sides.len() == 1 {
            out.push(Part::Same(if sides.contains(&1) { ours } else { theirs }));
        } else if same(&ours) == same(&theirs) {
            out.push(Part::Same(theirs));
        } else if start == stop {
            let mut both = theirs;
            both.extend(ours);
            out.push(Part::Same(both));
        } else {
            out.push(Part::Both(theirs, ours));
        }
        at = stop;
    }
    out.push(Part::Same(a[at..].to_vec()));
    out
}

/// `_settled` in `serve/config_text.py`: (the text, None) once `picks` (True: mine) answer every
/// "?" of [`merge`]'s parts in order, else ("", the lines to show: [" ", line], both versions of an
/// open place as "-" the disk's and "+" mine, and ["?", its number] after them).
pub fn settled(parts: &[Part], picks: &[bool]) -> (String, Option<Vec<Vec<String>>>) {
    let mut left: Vec<bool> = picks.to_vec();
    let mut lines: Vec<String> = Vec::new();
    let mut view: Vec<Vec<String>> = Vec::new();
    let mut open = 0usize;
    for part in parts {
        match part {
            Part::Both(theirs, ours) => {
                if left.is_empty() {
                    for x in theirs {
                        view.push(vec!["-".to_string(), x.clone()]);
                    }
                    for x in ours {
                        view.push(vec!["+".to_string(), x.clone()]);
                    }
                    view.push(vec!["?".to_string(), open.to_string()]);
                    open += 1;
                    continue;
                }
                let got = if left.remove(0) { ours } else { theirs };
                lines.extend(got.iter().cloned());
                for x in got {
                    view.push(vec![" ".to_string(), x.clone()]);
                }
            }
            Part::Same(settled_lines) => {
                lines.extend(settled_lines.iter().cloned());
                for x in settled_lines {
                    view.push(vec![" ".to_string(), x.clone()]);
                }
            }
        }
    }
    if open > 0 {
        (String::new(), Some(view))
    } else {
        (commas(&lines.join("\n")), None)
    }
}

