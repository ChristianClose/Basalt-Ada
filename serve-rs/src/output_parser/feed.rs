#[allow(unused_imports)]
use super::*;

impl OutputParser {
    /// Feed the model's text delta; return the events it completes. `final_: true` on the last
    /// delta resolves every held tag.
    pub fn feed(&mut self, delta: &str, final_: bool) -> Vec<Event> {
        // ── Phase 1: absorb the delta, holding a call body until its close is known ──
        if self.state == ParserState::Call {
            if !delta.is_empty() {
                let chunk_end = format!("{}{}", self.call_tail, delta);
                let got_call_end = chunk_end.contains(&self.call_close);
                if got_call_end {
                    self.call_has_end = true;
                    self.call_check = true;
                }
                self.call_tail = tail(&chunk_end, &self.call_close).to_string();
                let chunk_open = format!("{}{}", self.call_open_tail, delta);
                let got_call_start = chunk_open.contains(&self.call_open);
                if self.call_has_end && got_call_start {
                    self.call_check = true;
                }
                self.call_open_tail = tail(&chunk_open, &self.call_open).to_string();
                self.buf.push_str(delta);
                if self.stream_tools {
                    if self.param_wait_tags {
                        let pchunk = format!("{}{}", self.param_tail, delta);
                        let got_param_end = pchunk.contains(PARAM_END);
                        self.param_tail = tail(&pchunk, PARAM_END).to_string();
                        if got_param_end || got_call_end || got_call_start {
                            self.param_wait_tags = false;
                        }
                    } else if self.ss == ScanState::Raw {
                        if !self.param_has_end {
                            let pchunk = format!("{}{}", self.param_tail, delta);
                            if pchunk.contains(PARAM_END) {
                                self.param_has_end = true;
                            }
                            self.param_tail = tail(&pchunk, PARAM_END).to_string();
                        }
                    } else if self.scan_tail.is_some() {
                        let st = self.scan_tail.take().unwrap_or_default();
                        self.scan_tail = Some(format!("{}{}", st, delta));
                    }
                }
                if !self.stream_tools && !final_ && !self.call_check {
                    return Vec::new();
                }
            } else if !self.stream_tools && !final_ && !self.call_check {
                return Vec::new();
            }
        } else {
            // Python's non-call branch merges any call parts the subclass held first.
            self.flush_call_parts();
            self.buf.push_str(delta);
        }

        // ── Phase 2: resolve tags into events ──
        let mut out: Vec<Event> = Vec::new();
        loop {
            if self.state == ParserState::Reasoning || (self.state == ParserState::Content && self.think_open) {
                if self.lead {
                    let stripped = self.buf.trim_start_matches('\n').to_string();
                    if stripped.is_empty() {
                        self.buf = String::new();
                        return out;
                    }
                    self.buf = stripped;
                    self.lead = false;
                }
                let i = self.buf.find(&self.think_close);
                let c = self.buf.find(&self.call_open);
                if let Some(c_idx) = c {
                    let call_first = match i {
                        None => true,
                        Some(i_val) => c_idx < i_val,
                    };
                    if call_first {
                        // A call the model wrote inside its thinking ends the thinking, as Qwen's
                        // own parsers take one: at the start of a line, outside code, with the
                        // `<function=` behind it.
                        let snap = self.tracker.snap();
                        let head = self.buf[..c_idx].to_string();
                        self.tracker.track(&head);
                        let opens = !self.tracker.in_code(true) && self.tracker.line().trim().is_empty();
                        self.tracker.restore(&snap);
                        let rest: String = if opens {
                            self.buf[c_idx + self.call_open.len()..].trim_start().to_string()
                        } else {
                            String::new()
                        };
                        if opens
                            && rest.chars().count() < FUNC_START.chars().count()
                            && FUNC_START.starts_with(&rest)
                        {
                            return out; // the name has not arrived: hold until it does
                        }
                        if !(opens && rest.starts_with(FUNC_START)) {
                            let cut = c_idx + self.call_open.len();
                            let head = self.buf[..cut].to_string();
                            let evt = self.reasoning(&head);
                            out.push(evt);
                            self.buf = self.buf[cut..].to_string();
                            continue;
                        }
                        if c_idx > 0 {
                            let head = self.buf[..c_idx].to_string();
                            let evt = self.reasoning(&head);
                            out.push(evt);
                        }
                        self.state = ParserState::Content;
                        self.lead = false;
                        self.think_open = true;
                        self.tracker.reset_track(false);
                        self.open_call(c_idx);
                        continue;
                    }
                }
                let i_idx = match i {
                    None => {
                        let keep = self.hold(&self.buf, &[&self.think_close, &self.call_open]);
                        if self.buf.len() > keep {
                            let cut = self.buf.len() - keep;
                            let head = self.buf[..cut].to_string();
                            let evt = self.reasoning(&head);
                            out.push(evt);
                            self.buf = self.buf[cut..].to_string();
                        }
                        return out;
                    }
                    Some(v) => v,
                };
                let quoted: Option<bool> = if self.by_id {
                    Some(false)
                } else {
                    self.quoted_think_end(i_idx)
                };
                if quoted.is_none() {
                    if i_idx > 0 {
                        let head = self.buf[..i_idx].to_string();
                        let evt = self.reasoning(&head);
                        out.push(evt);
                        self.buf = self.buf[i_idx..].to_string();
                    }
                    return out;
                }
                if quoted == Some(true) {
                    let cut = i_idx + self.think_close.len();
                    let head = self.buf[..cut].to_string();
                    let evt = self.reasoning(&head);
                    out.push(evt);
                    self.buf = self.buf[cut..].to_string();
                    continue;
                }
                // A real `</think>`: the thinking ends here.
                if i_idx > 0 {
                    let head = self.buf[..i_idx].to_string();
                    let evt = self.reasoning(&head);
                    out.push(evt);
                }
                let cut = i_idx + self.think_close.len();
                self.buf = self.buf[cut..].to_string();
                self.state = ParserState::Content;
                self.lead = self.trim_newlines;
                self.think_open = false;
                self.tracker.track("\n");
                self.tracker.reset_track(true);
            } else if self.state == ParserState::Content {
                if self.lead {
                    let stripped = self.buf.trim_start_matches('\n').to_string();
                    if stripped.is_empty() {
                        self.buf = String::new();
                        return out;
                    }
                    self.buf = stripped;
                    self.lead = false;
                }
                let i_idx = match self.buf.find(&self.call_open) {
                    None => {
                        // Hold a partial tag and the newlines before it: a following call drops them.
                        let mut j = self.buf.len() - self.hold(&self.buf, &[&self.call_open]);
                        while self.trim_newlines && j > 0 && self.buf[..j].chars().next_back() == Some('\n') {
                            j -= 1;
                        }
                        if j > 0 {
                            let head = self.buf[..j].to_string();
                            self.tracker.track(&head);
                            out.push(Event::content(head));
                            self.buf = self.buf[j..].to_string();
                        }
                        return out;
                    }
                    Some(v) => v,
                };
                if !self.by_id {
                    // An opener inside a code fence or inline code is a quoted example: text.
                    let snap = self.tracker.snap();
                    let head = self.buf[..i_idx].to_string();
                    self.tracker.track(&head);
                    let in_code = self.tracker.in_code(true);
                    self.tracker.restore(&snap);
                    if in_code {
                        let cut = i_idx + self.call_open.len();
                        let head = self.buf[..cut].to_string();
                        self.tracker.track(&head);
                        out.push(Event::content(head));
                        self.buf = self.buf[cut..].to_string();
                        continue;
                    }
                    let rest = self.buf[i_idx + self.call_open.len()..].trim_start().to_string();
                    if rest.chars().count() < FUNC_START.chars().count() && FUNC_START.starts_with(&rest) {
                        return out; // the name has not arrived: hold until it does
                    }
                    if !rest.starts_with(FUNC_START) {
                        // A tag the answer names but no call follows: the text it writes.
                        let cut = i_idx + self.call_open.len();
                        let head = self.buf[..cut].to_string();
                        self.tracker.track(&head);
                        out.push(Event::content(head));
                        self.buf = self.buf[cut..].to_string();
                        continue;
                    }
                }
                if i_idx > 0 && (!self.buf[..i_idx].trim().is_empty() || !self.trim_newlines) {
                    let head = if self.trim_newlines {
                        self.buf[..i_idx].trim_end_matches('\n').to_string()
                    } else {
                        self.buf[..i_idx].to_string()
                    };
                    self.tracker.track(&head);
                    out.push(Event::content(head));
                }
                self.open_call(i_idx);
            } else {
                // Inside a call: wait for its close, then parse the body.
                let i: Option<usize> = if self.call_has_end && (final_ || self.call_check) {
                    self.call_end_at(final_)
                } else {
                    None
                };
                if i.is_none() && !final_ {
                    self.call_check = false;
                }
                if self.stream_tools {
                    if let Some(i_idx) = i {
                        let whole = self.buf.clone();
                        let cut = i_idx + self.call_close.len();
                        self.buf = whole[..cut].to_string();
                        self.scan_tail = None;
                        self.param_has_end = true;
                        self.param_wait_tags = false;
                        out.extend(self.scan(true));
                        out.extend(self.close_scan());
                        self.buf = whole;
                    } else {
                        out.extend(self.scan(final_));
                    }
                }
                let i_idx = match i {
                    None => return out,
                    Some(v) => v,
                };
                let body = self.buf[..i_idx].to_string();
                let cut = i_idx + self.call_close.len();
                self.buf = self.buf[cut..].to_string();
                let body_trimmed = body.trim().to_string();
                let after_prefix: String = body_trimmed.chars().skip(FUNC_START.chars().count()).collect();
                let name = match after_prefix.split_once('>') {
                    Some((before, _)) => before.to_string(),
                    None => after_prefix,
                };
                match parse_tool_call(&body, self.schemas.get(&name)) {
                    Ok(mut call) => {
                        if let Some(scall) = &self.scall {
                            call.id = scall.id.clone();
                        }
                        out.push(Event::with_call(EventKind::ToolCall, String::new(), Some(call)));
                        self.reset_scan();
                        self.state = ParserState::Content;
                        self.lead = true;
                    }
                    Err(_) => {
                        // A call that does not parse is the text the model wrote about.
                        let text = format!("{}{}{}", self.call_open, body, self.call_close);
                        let evt = if self.think_open {
                            Event::reasoning(text)
                        } else {
                            Event::content(text)
                        };
                        out.push(evt);
                        self.reset_scan();
                        self.state = ParserState::Content;
                        self.lead = true;
                    }
                }
            }
        }
    }

    /// End of generation: flush what is held. An unterminated call becomes content; an announced
    /// one is left unfinished with no `tool_call`. `capped`: the token cap ended the output, so an
    /// unterminated call is cut, not text, and is dropped.
    pub fn finish(&mut self, capped: bool) -> Vec<Event> {
        let mut out = self.feed("", true);
        if self.state == ParserState::Call && self.stream_tools {
            if let Some(scall) = self.scall.clone() {
                if self.ss == ScanState::Done {
                    // Only the `</tool_call>` is missing: the body is whole.
                    let call = match parse_tool_call(&self.buf, self.schemas.get(&scall.name)) {
                        Ok(mut c) => {
                            c.id = scall.id.clone();
                            c
                        }
                        Err(_) => scall.clone(),
                    };
                    out.push(Event::with_call(EventKind::ToolCall, String::new(), Some(call)));
                }
                self.buf = String::new();
                self.reset_scan();
                return out;
            }
        }
        if self.state == ParserState::Call && capped {
            self.buf = String::new();
            self.state = ParserState::Content;
            self.reset_scan();
            return out;
        }
        let thinks =
            self.state == ParserState::Reasoning || (self.state == ParserState::Content && self.think_open);
        if thinks && self.buf == self.think_close {
            // The output ends on a held tag: the thinking's end.
            self.buf = String::new();
            self.state = ParserState::Content;
            self.think_open = false;
        }
        if !self.buf.is_empty() {
            let text = if self.state != ParserState::Call {
                self.buf.clone()
            } else {
                format!("{}{}", self.call_open, self.buf)
            };
            let evt = if thinks { Event::reasoning(text) } else { Event::content(text) };
            out.push(evt);
            self.buf = String::new();
        }
        out
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────
//
// Ported from the Python suite: `serve/tests/test_quoted_think_end.py` (the quote / mention
// detection frozen expectations) and `serve/tests/test_streaming_pipeline_parity.py`
// (CodeTracker and whole-vs-chunked parity). Each asserts the same frozen strings the Python
// tests pin, at the same feed widths, so a port defect shows up as a mismatch.
