#[allow(unused_imports)]
use super::*;

impl GlimmerParser {
    /// Python's `_header`: consume one message header.
    pub(super) fn header(&mut self) -> bool {
        let b = self.buf.clone();
        if b.starts_with(M_START) {
            self.header_prefix = ROLE.to_string();
            self.buf = b[M_START.len()..].to_string();
            return true;
        }
        let Some(at) = b.find(M_MESSAGE) else {
            // a header that cannot be one (an end, or too long): the text is the answer's
            let mut stray: Option<usize> = None;
            for mark in [M_EOM, M_EOT] {
                if let Some(i) = b.find(mark) {
                    stray = Some(stray.map_or(i, |s: usize| s.min(i)));
                }
            }
            if stray.is_some() || b.chars().count() > BARE_HEADER_MAX {
                self.state = State::Content;
                self.recipient = "user".to_string();
                return true;
            }
            return false;
        };
        let head = b[..at].trim().to_string();
        let head = if head.starts_with(ROLE) {
            head[ROLE.len()..].trim().to_string()
        } else {
            head
        };
        let recipient = if let Some(after_to) = head.strip_prefix("to=") {
            after_to.split(CONSTRAINT).next().unwrap_or(after_to).trim().to_string()
        } else {
            head
        };
        self.buf = b[at + M_MESSAGE.len()..].to_string();
        self.recipient = recipient.clone();
        self.prev_word = false;
        if recipient == "self" || (recipient == "commentary" && self.json_answer) {
            self.state = State::Reasoning;
        } else if recipient == "user" || recipient == "commentary" || recipient.is_empty()
            || self.tools.is_empty()
        {
            self.state = State::Content;
        } else {
            self.state = State::Call;
            self.reset_call();
        }
        true
    }

    /// Python's `_text`: a text (reasoning/content) message's body.
    pub(super) fn text(&mut self, out: &mut Vec<Event>) -> bool {
        let (i, n) = self.end();
        let kind = self.state;
        if i >= 0 {
            let i = i as usize;
            let n = n.max(0) as usize;
            if i > 0 {
                out.push(Event::with_call(
                    kind.as_event_kind(),
                    self.buf[..i].replace(M_MESSAGE, MESSAGE),
                    None,
                ));
            }
            self.buf = self.buf[i + n..].to_string();
            self.state = State::Header;
            self.prev_word = false;
            self.header_prefix = format!("{START}{ROLE}");
            return true;
        }
        let keep = bare_tail(&self.buf, self.prev_word);
        if self.buf.chars().count() > keep {
            let split = byte_of_char(&self.buf, self.buf.chars().count() - keep);
            let chunk = self.buf[..split].to_string();
            out.push(Event::with_call(
                kind.as_event_kind(),
                chunk.replace(M_MESSAGE, MESSAGE),
                None,
            ));
            self.prev_word = chunk.chars().last().is_some_and(is_word);
            self.buf = self.buf[split..].to_string();
        }
        false
    }

    /// Python's `_emit_calls`.
    pub(super) fn emit_calls(&mut self, out: &mut Vec<Event>, body: &str) {
        let Some(calls) = parse_calls(body, &self.tools) else {
            // a message to a tool with no call in it: text
            if !body.is_empty() {
                out.push(Event::content(body.to_string()));
            }
            return;
        };
        for (name, args) in calls {
            let call = ToolCall::new(name, args);
            if self.stream_tools {
                let piece = json_compact(&Value::Object(call.arguments.clone()));
                out.push(Event::with_call(EventKind::ToolStart, String::new(), Some(call.clone())));
                out.push(Event::with_call(EventKind::ToolArgs, piece, Some(call.clone())));
            }
            out.push(Event::with_call(EventKind::ToolCall, String::new(), Some(call)));
        }
    }

    /// Python's `_call`: a tool message's body.
    pub(super) fn call(&mut self, out: &mut Vec<Event>) -> bool {
        if !self.stream_tools {
            let (i, n) = self.end();
            if i < 0 {
                return false;
            }
            let i = i as usize;
            let n = n.max(0) as usize;
            let body = self.buf[..i].replace(M_MESSAGE, MESSAGE);
            self.emit_calls(out, &body);
            self.buf = self.buf[i + n..].to_string();
            self.state = State::Header;
            self.reset_call();
            self.header_prefix = format!("{START}{ROLE}");
            return true;
        }

        if self.sub == Sub::Value {
            let Some(end) = self.buf.find(PARAM_END) else {
                let keep = hold_back(&self.buf, &[PARAM_END]);
                let text = self.buf[..self.buf.len() - keep].to_string();
                self.buf = self.buf[self.buf.len() - keep..].to_string();
                self.raw.push_str(&text);
                if self.text_value {
                    self.args_event(out, &escaped_inner(&text));
                }
                return false;
            };
            let chunk = self.buf[..end].to_string();
            self.raw.push_str(&chunk);
            let value = decode_param(&self.raw, self.schema.as_ref());
            self.args.insert(self.key.clone(), value.clone());
            if self.text_value {
                let piece = format!("{}\"", escaped_inner(&chunk));
                self.args_event(out, &piece);
            } else {
                self.args_event(out, &json_compact(&value));
            }
            self.buf = self.buf[end + PARAM_END.len()..].to_string();
            self.sub = Sub::Invoke;
            self.raw = String::new();
            return true;
        }

        if self.after_calls {
            return self.end_message(out);
        }
        let s = self.buf.trim_start().to_string();
        if self.sub == Sub::Between {
            if s.starts_with(CALLS_END) && self.block_called {
                self.buf = s[CALLS_END.len()..].to_string();
                self.after_calls = true;
                return true;
            }
            let mut rest = s.clone();
            let mut m = INVOKE_HEAD.captures(&rest);
            if m.is_none() && rest.starts_with(CALLS) {
                rest = rest[CALLS.len()..].trim_start().to_string();
                m = INVOKE_HEAD.captures(&rest);
            }
            if let Some(m) = m {
                let name = unattr(m.get(1).unwrap().as_str());
                self.call = Some(ToolCall::new(name, Map::new()));
                self.args = Map::new();
                self.first = true;
                self.sub = Sub::Invoke;
                self.block_called = true;
                self.buf = rest[m.get(0).unwrap().end()..].to_string();
                return true;
            }
            return self.end_message(out);
        }

        if s.starts_with(INVOKE_END) {
            self.buf = s[INVOKE_END.len()..].to_string();
            self.emit_call_end(out);
            return true;
        }
        if s.starts_with(CALLS_END) {
            self.close_cut(out, "");
            self.buf = s[CALLS_END.len()..].to_string();
            self.after_calls = true;
            return true;
        }
        if let Some(pm) = PARAM_HEAD.captures(&s) {
            if let Some(call) = self.call.clone() {
                self.key = unattr(pm.get(1).unwrap().as_str());
                let props = tool_properties(self.tools.get(&call.name));
                self.schema = props.get(&self.key).cloned();
                let (text, null) = text_kinds(self.schema.as_ref());
                self.text_value = text && !null;
                self.raw = String::new();
                if !self.started {
                    out.push(Event::with_call(EventKind::ToolStart, String::new(), Some(call.clone())));
                    self.args_event(out, "{");
                    self.started = true;
                }
                let key_json = serde_json::to_string(&self.key).unwrap_or_default();
                self.args_event(out, &format!("{}{}:", if self.first { "" } else { "," }, key_json));
                self.first = false;
                if self.text_value {
                    self.args_event(out, "\"");
                }
                self.buf = s[pm.get(0).unwrap().end()..].to_string();
                self.sub = Sub::Value;
                return true;
            }
        }
        if s.is_empty()
            || INVOKE_END.starts_with(&s)
            || CALLS_END.starts_with(&s)
            || partial_tag(&s, PARAM_START)
        {
            return self.end_message(out);
        }
        if self.call.is_some() && !self.first {
            let mut marks: Vec<(usize, &'static str)> = Vec::new();
            for (tag, needle) in [
                (PARAM_START, PARAM_START),
                (INVOKE_END, INVOKE_END),
                (CALLS_END, CALLS_END),
                (M_EOM, M_EOM),
                (M_EOT, M_EOT),
                (M_START, M_START),
            ] {
                if let Some(i) = self.buf.find(needle) {
                    marks.push((i, tag));
                }
            }
            if !marks.is_empty() {
                let (i, tag) = *marks.iter().min_by_key(|m| m.0).unwrap();
                if tag == M_EOM || tag == M_EOT || tag == M_START {
                    if self.end_message(out) {
                        return true;
                    }
                } else if i > 0 {
                    self.buf = self.buf[i..].to_string();
                    return true;
                }
            }
            let keep = hold_back(
                &self.buf,
                &[PARAM_START, INVOKE_END, CALLS_END, M_EOM, M_EOT, M_START],
            );
            let old = self.buf.clone();
            self.buf = if keep > 0 {
                self.buf[self.buf.len() - keep..].to_string()
            } else {
                String::new()
            };
            return self.buf != old;
        }
        self.close_cut(out, "");
        if INVOKE_HEAD.is_match(&s) || partial_tag(&s, INVOKE_START) {
            self.buf = s;
            self.sub = Sub::Between;
        } else {
            self.buf = String::new();
            self.sub = Sub::Between;
        }
        true
    }

    /// Python's `feed`: one delta of the reply.
    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        self.buf.push_str(delta);
        let mut out: Vec<Event> = Vec::new();
        loop {
            let more = match self.state {
                State::Header => self.header(),
                State::Call => self.call(&mut out),
                _ => self.text(&mut out),
            };
            if !more {
                return out;
            }
        }
    }

    /// Python's `finish`: end of generation — the message in flight ends here.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        if self.state == State::Call {
            if !self.stream_tools {
                let body = self.buf.replace(M_MESSAGE, MESSAGE);
                if parse_calls(&body, &self.tools).is_some() {
                    self.emit_calls(&mut out, &body);
                }
            } else if self.call.is_some() {
                let tail = self.buf.clone();
                self.close_cut(&mut out, &tail);
            }
        } else if self.state == State::Reasoning || self.state == State::Content {
            if !self.buf.is_empty() {
                out.push(Event::with_call(self.state.as_event_kind(), self.buf.clone(), None));
            }
        } else if !self.buf.trim().is_empty() && !self.buf.contains(M_MESSAGE) {
            let mut text = self.buf.clone();
            if text.starts_with(M_START) {
                text = text[M_START.len()..].to_string();
            }
            let trimmed = text.trim().to_string();
            if !trimmed.is_empty() && !(trimmed.starts_with("to=") || trimmed.starts_with(ROLE)) {
                out.push(Event::content(text));
            }
        }
        self.buf = String::new();
        out
    }
}

// ─── the template renderer ────────────────────────────────────────────────────────────────────────────────────────
