#[allow(unused_imports)]
use super::*;

// ---- _Block: the members of the JSON object or list that opens at `at` ----

/// One member of a block: its name (`None` for a list's members), where it starts, and where its
/// value starts and ends. Mirrors `_Block`'s `(name, i, start, stop)` tuples.
#[derive(Debug, Clone)]
pub(crate) struct Member {
    pub(crate) name: Option<String>,
    pub(crate) start: usize,
    pub(crate) value_start: usize,
    pub(crate) value_end: usize,
}

/// The members of the JSON object or list opening at `at`, as positions in `blank` (the text
/// without comments). A list's members have no name and start at their value.
#[derive(Debug, Clone)]
pub(crate) struct Block {
    pub(crate) open: usize,
    pub(crate) close: usize,
    pub(crate) members: Vec<Member>,
}

pub(crate) fn block_of(chars: &[char], at: usize) -> Block {
    let mut members = Vec::new();
    let keyed = chars[at] == '{';
    let mut i = skip_ws(chars, at + 1);
    loop {
        if i >= chars.len() {
            break;
        }
        let c = chars[i];
        if c == ']' || c == '}' {
            break;
        }
        let mut name = None;
        let member_start = i;
        let value_start;
        if keyed {
            let (n, end) = decode_string(chars, i);
            name = Some(n);
            // Over the colon: whitespace, then `:`, then whitespace, to the value.
            let after_key = skip_ws(chars, end);
            let after_colon = if after_key < chars.len() && chars[after_key] == ':' {
                after_key + 1
            } else {
                after_key
            };
            value_start = skip_ws(chars, after_colon);
        } else {
            value_start = i;
        }
        let value_end = decode_value(chars, value_start);
        members.push(Member {
            name,
            start: member_start,
            value_start,
            value_end,
        });
        i = skip_ws(chars, value_end);
        if i < chars.len() && chars[i] == ',' {
            i = skip_ws(chars, i + 1);
        }
    }
    Block {
        open: at,
        close: i,
        members,
    }
}

impl Block {
    /// The indices of the members whose name, run through `same`, equals `name`.
    pub(super) fn find<F>(&self, name: &str, same: F) -> Vec<usize>
    where
        F: Fn(&str) -> String,
    {
        self.members
            .iter()
            .enumerate()
            .filter(|(_, m)| m.name.as_deref().map(|n| same(n) == name).unwrap_or(false))
            .map(|(i, _)| i)
            .collect()
    }
}

/// The `"models"` list block of the root (its last occurrence's value).
pub(super) fn entries_block(blank: &[char], root: &Block) -> Block {
    let found = root.find("models", |s| s.to_string());
    let idx = *found.last().expect("the config has no \"models\" block");
    block_of(blank, root.members[idx].value_start)
}

// ---- serialisation helpers (_dump/_member/_object_text) ----

/// `json.dumps(value, ensure_ascii=False)`.
pub(super) fn dump(value: &Value) -> String {
    serde_json::to_string(value).unwrap()
}

/// `f"{_dump(key)}: {_dump(value)}"`.
pub(super) fn member(key: &str, value: &Value) -> String {
    format!("{}: {}", dump(&Value::String(key.to_string())), dump(value))
}

/// `"{ " + ", ".join(_member(k, v)) + " }"`.
pub(super) fn object_text(entry: &[(String, Value)]) -> String {
    let parts: Vec<String> = entry.iter().map(|(k, v)| member(k, v)).collect();
    format!("{{ {} }}", parts.join(", "))
}

// ---- line helpers (_line_start/_indent) ----

/// The index just past the last newline before `at` (0 when there is none).
pub(super) fn line_start(chars: &[char], at: usize) -> usize {
    chars[..at]
        .iter()
        .rposition(|c| *c == '\n')
        .map(|p| p + 1)
        .unwrap_or(0)
}

/// The run of spaces and tabs a line starts with.
pub(super) fn indent_of(chars: &[char], at: usize) -> String {
    let mut s = String::new();
    let mut i = line_start(chars, at);
    while i < chars.len() && (chars[i] == ' ' || chars[i] == '\t') {
        s.push(chars[i]);
        i += 1;
    }
    s
}

/// The index of `ch` at or after `from` (`str.find(ch, from)`).
pub(super) fn find_char_from(chars: &[char], ch: char, from: usize) -> Option<usize> {
    chars[from..].iter().position(|c| *c == ch).map(|p| from + p)
}

/// Whether the text holds a CRLF (`"\r\n" in text`).
pub(super) fn has_crlf(text: &[char]) -> bool {
    text.windows(2).any(|w| w[0] == '\r' && w[1] == '\n')
}

/// Whether a run of characters is all whitespace (`s.strip()` coming up empty).
pub(super) fn blank_run(chars: &[char]) -> bool {
    chars.iter().all(|c| c.is_whitespace())
}

// ---- the edits (_insert/_remove) ----

/// `text` with a new last member in `block`: on a line of its own when the last one has one, else
/// beside it. Mirrors `_insert`.
pub(super) fn insert(text: &[char], blank: &[char], block: &Block, item: &str) -> Vec<char> {
    let crlf = has_crlf(text);
    let inside_open = block.open + 1;
    let inside_close = block.close;
    if block.members.is_empty() {
        let ind = indent_of(text, block.open);
        if text[inside_open..inside_close].contains(&'\n') {
            let mut out = text[..inside_open].to_vec();
            if crlf {
                out.extend_from_slice(&['\r', '\n']);
            } else {
                out.push('\n');
            }
            out.extend(ind.chars());
            out.extend("  ".chars());
            out.extend(item.chars());
            out.extend_from_slice(&text[inside_open..]);
            return out;
        }
        let open_char = text[block.open];
        if open_char == '[' && text.contains(&'\n') {
            let mut out = text[..inside_open].to_vec();
            if crlf {
                out.extend_from_slice(&['\r', '\n']);
            } else {
                out.push('\n');
            }
            out.extend(ind.chars());
            out.extend("  ".chars());
            out.extend(item.chars());
            if crlf {
                out.extend_from_slice(&['\r', '\n']);
            } else {
                out.push('\n');
            }
            out.extend(ind.chars());
            out.extend_from_slice(&text[block.close..]);
            return out;
        }
        let pad: &[char] = if open_char == '{' { &[' '] } else { &[] };
        let mut out = text[..inside_open].to_vec();
        out.extend_from_slice(pad);
        out.extend(item.chars());
        out.extend_from_slice(pad);
        out.extend_from_slice(&text[block.close..]);
        return out;
    }
    let last = block.members.last().unwrap();
    let at = last.start;
    let end = last.value_end;
    if !blank_run(&blank[line_start(blank, at)..at]) {
        let mut out = text[..end].to_vec();
        out.extend(", ".chars());
        out.extend(item.chars());
        out.extend_from_slice(&text[end..]);
        return out;
    }
    let eol = match find_char_from(blank, '\n', end) {
        None => end,
        Some(e) => {
            if !blank_run(&blank[end..e]) {
                end
            } else if e >= 1 && text[e - 1] == '\r' {
                e - 1
            } else {
                e
            }
        }
    };
    let ind = indent_of(text, at);
    let mut out = text[..end].to_vec();
    out.push(',');
    out.extend_from_slice(&text[end..eol]);
    if crlf {
        out.extend_from_slice(&['\r', '\n']);
    } else {
        out.push('\n');
    }
    out.extend(ind.chars());
    out.extend(item.chars());
    out.extend_from_slice(&text[eol..]);
    out
}

/// `text` without one member of `obj` and its comma; a line that held nothing else goes whole.
/// Mirrors `_remove`.
pub(super) fn remove(text: &[char], blank: &[char], obj: &Block, i: usize) -> Vec<char> {
    let m = &obj.members[i];
    let at0 = m.start;
    let end = m.value_end;
    let last = i == obj.members.len() - 1;
    let stop = if last {
        end
    } else {
        find_char_from(blank, ',', end).expect("a member but no comma after it") + 1
    };
    let start = line_start(blank, at0);
    let eol = find_char_from(blank, '\n', stop);
    let (at, stop2) = {
        let before_empty = blank_run(&blank[start..at0]);
        let after_empty = match eol {
            Some(e) => blank_run(&blank[stop..e]),
            None => false,
        };
        if before_empty && eol.is_some() && after_empty {
            (start, eol.unwrap() + 1)
        } else if last {
            let n = text[..at0]
                .iter()
                .rev()
                .take_while(|c| **c == ' ' || **c == '\t')
                .count();
            (at0 - n, stop)
        } else {
            let n = text[stop..]
                .iter()
                .take_while(|c| **c == ' ' || **c == '\t')
                .count();
            (at0, stop + n)
        }
    };
    let mut out: Vec<char> = text[..at].to_vec();
    out.extend_from_slice(&text[stop2..]);
    if last && i > 0 {
        let comma = find_char_from(blank, ',', obj.members[i - 1].value_end)
            .expect("the previous member has no comma");
        out.remove(comma);
    }
    out
}

// ---- _root/_entries/_entry_like ----

/// The comment-free text and its root object block (`_root`).
pub(super) fn root_of(text: &str) -> (Vec<char>, Block) {
    let blank: Vec<char> = without_comments(text).chars().collect();
    let at = find_char_from(&blank, '{', 0).expect("the config has no opening brace");
    let root = block_of(&blank, at);
    (blank, root)
}

/// A model entry's text in the shape of the one before it: a line for each key where that one has
/// them so (`_entry_like`).
pub(super) fn entry_like(text: &[char], blank: &[char], entries: &Block, entry: &[(String, Value)]) -> String {
    let last = entries.members.last().map(|m| m.value_start).unwrap_or(0);
    let keys: Vec<Member> = if !entries.members.is_empty() {
        block_of(blank, last).members
    } else {
        Vec::new()
    };
    if keys.is_empty() || !blank[last..keys[0].start].contains(&'\n') {
        return object_text(entry);
    }
    let crlf = has_crlf(text);
    let nl: &str = if crlf { "\r\n" } else { "\n" };
    let indent0 = indent_of(text, keys[0].start);
    let indent = format!("{nl}{indent0}");
    let members: Vec<String> = entry.iter().map(|(k, v)| member(k, v)).collect();
    let joined = members.join(&format!(",{indent}"));
    let last_indent = indent_of(text, last);
    let mut out = String::from("{");
    out.push_str(&indent);
    out.push_str(&joined);
    out.push_str(nl);
    out.push_str(&last_indent);
    out.push('}');
    out
}

// ---- the public edits ----

/// The config's text with `changes` made in one block: `"engine"`, `"server"` or the index of a
/// model entry; [`Target::New`] adds an entry of them. Everything else keeps its bytes. Mirrors
/// `config_edit.edit_text`.
pub fn edit_text(text: &str, target: &Target, changes: &[(String, Value)]) -> String {
    let mut text = text.to_string();
    if *target == Target::New {
        let (blank, root) = root_of(&text);
        let entries = entries_block(&blank, &root);
        let text_chars: Vec<char> = text.chars().collect();
        let item = entry_like(&text_chars, &blank, &entries, changes);
        text = insert(&text_chars, &blank, &entries, &item).into_iter().collect();
        return text;
    }
    for (key, value) in changes {
        loop {
            let (blank, root) = root_of(&text);
            let text_chars: Vec<char> = text.chars().collect();
            let value_start = match target {
                Target::Index(i) => {
                    let entries = entries_block(&blank, &root);
                    entries.members[*i].value_start
                }
                Target::Block(name) => {
                    let found = root.find(name, |s| s.to_string());
                    match found.last() {
                        Some(&idx) => root.members[idx].value_start,
                        None => usize::MAX,
                    }
                }
                Target::New => unreachable!("handled above"),
            };
            if value_start == usize::MAX {
                // The block is not there: add it, holding the one key, unless the value removes it.
                if !value.is_null() {
                    let name = match target {
                        Target::Block(n) => n.clone(),
                        _ => unreachable!("a missing block is named"),
                    };
                    let item = format!(
                        "{}: {}",
                        dump(&Value::String(name.clone())),
                        object_text(&[(key.clone(), value.clone())])
                    );
                    text = insert(&text_chars, &blank, &root, &item).into_iter().collect();
                }
                break;
            }
            let block = block_of(&blank, value_start);
            let found = block.find(key, |s| config_name(s));
            if !found.is_empty() && (value.is_null() || found.len() > 1) {
                // Of a key set twice (or a removal) the first one goes, and the loop runs again.
                text = remove(&text_chars, &blank, &block, found[0]).into_iter().collect();
                continue;
            }
            if !found.is_empty() {
                let m = &block.members[found[0]];
                let head: String = text_chars[..m.value_start].iter().collect();
                let tail: String = text_chars[m.value_end..].iter().collect();
                text = format!("{head}{}{tail}", dump(value));
            } else if !value.is_null() {
                let item = member(key, value);
                text = insert(&text_chars, &blank, &block, &item).into_iter().collect();
            }
            break;
        }
    }
    text
}

/// The config's text without one model entry, or without its `"engine"` or `"server"` block.
/// Mirrors `config_edit.remove_block`.
pub fn remove_block(text: &str, target: &Target) -> String {
    let mut text = text.to_string();
    match target {
        Target::Index(i) => {
            let (blank, root) = root_of(&text);
            let entries = entries_block(&blank, &root);
            let text_chars: Vec<char> = text.chars().collect();
            text = remove(&text_chars, &blank, &entries, *i).into_iter().collect();
        }
        Target::Block(name) => loop {
            let (blank, root) = root_of(&text);
            let found = root.find(name, |s| s.to_string());
            if found.is_empty() {
                break;
            }
            let text_chars: Vec<char> = text.chars().collect();
            text = remove(&text_chars, &blank, &root, found[0]).into_iter().collect();
        },
        Target::New => {}
    }
    text
}


