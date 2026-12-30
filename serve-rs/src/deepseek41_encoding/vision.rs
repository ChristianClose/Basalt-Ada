#[allow(unused_imports)]
use super::*;

// ============================================================
// Vision message preprocessing
// ============================================================

/// Python's `parse_tagged_text`: `<image>path</image>` text to standard content blocks.
pub fn parse_tagged_text(text: &str) -> Result<Value, String> {
    pub(super) static PATTERN: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        // `re.DOTALL`: the dot crosses newlines.
        regex::Regex::new(r"<image>(.*?)</image>").unwrap()
    });
    let matches: Vec<regex::Captures> = PATTERN.captures_iter(text).collect();
    let remaining = PATTERN.replace_all(text, "").into_owned();
    if remaining.contains("<image>") || remaining.contains("</image>") {
        return Err("Malformed <image>path</image> tag".to_string());
    }
    if matches.is_empty() {
        return Ok(Value::String(text.to_string()));
    }
    let mut blocks: Vec<Value> = Vec::new();
    let mut cursor = 0usize;
    for m in &matches {
        let start = m.get(0).map(|s| s.start()).unwrap_or(0);
        let end = m.get(0).map(|s| s.end()).unwrap_or(0);
        if start > cursor {
            blocks.push(json!({"type": "text", "text": &text[cursor..start]}));
        }
        let path = m.get(1).map(|s| s.as_str()).unwrap_or("");
        if path.is_empty() {
            return Err("Image path must not be empty".to_string());
        }
        blocks.push(json!({"type": "image_url", "image_url": {"url": path}}));
        cursor = end;
    }
    if cursor < text.len() {
        blocks.push(json!({"type": "text", "text": &text[cursor..]}));
    }
    Ok(Value::Array(blocks))
}

/// Python's `_is_image_block`.
pub(super) fn is_image_block(block: &Value) -> bool {
    matches!(field_str(block, "type"), "image" | "image_url")
}

/// Python's `_extract_image`: normalize a supported image block into an internal image record.
pub(super) fn extract_image(block: &Value) -> Result<Value, String> {
    let mut record = Map::new();
    record.insert("type".to_string(), json!("image"));
    if field_str(block, "type") == "image_url" {
        let image_url = block.get("image_url");
        let url = match image_url {
            Some(Value::String(s)) => s.clone(),
            Some(other) => other
                .get("url")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            None => String::new(),
        };
        record.insert("url".to_string(), json!(url));
    } else {
        for key in ["source", "url", "data"] {
            if let Some(v) = block.get(key) {
                record.insert(key.to_string(), v.clone());
            }
        }
    }
    let has_source = ["source", "url", "data"]
        .iter()
        .any(|key| record.get(*key).map(py_truthy).unwrap_or(false));
    if !has_source {
        return Err("Image block does not contain a valid source".to_string());
    }
    Ok(Value::Object(record))
}

/// Python's `_process_image_blocks`: replace image blocks and collect their records in one ordered pass.
pub(super) fn process_image_blocks(blocks: &[Value], image_placeholder: &str) -> Result<(Vec<Value>, Vec<Value>), String> {
    let mut new_blocks: Vec<Value> = Vec::new();
    let mut images: Vec<Value> = Vec::new();
    for block in blocks {
        if !block.is_object() {
            new_blocks.push(block.clone());
            continue;
        }
        let btype = field_str(block, "type");
        if is_image_block(block) {
            new_blocks.push(json!({"type": "text", "text": image_placeholder}));
            images.push(extract_image(block)?);
        } else if btype == "tool_result" && block.get("content").map(|c| c.is_array()).unwrap_or(false) {
            let mut b = block.clone();
            let nested = block.get("content").and_then(Value::as_array).cloned().unwrap_or_default();
            let (new_content, nested_images) = process_image_blocks(&nested, image_placeholder)?;
            if let Some(map) = b.as_object_mut() {
                map.insert("content".to_string(), Value::Array(new_content));
            }
            new_blocks.push(b);
            images.extend(nested_images);
        } else if btype == "text" {
            let text = block.get("text").and_then(Value::as_str).unwrap_or("");
            if text.contains(image_placeholder) {
                let head: String = text.chars().take(100).collect();
                return Err(format!(
                    "Text block contains image placeholder '{image_placeholder}': '{head}'. \
                     Images should be separate content blocks."
                ));
            }
            new_blocks.push(block.clone());
        } else {
            new_blocks.push(block.clone());
        }
    }
    Ok((new_blocks, images))
}

/// Python's `_validate_no_image_sp_tokens`: reject user-supplied image placeholder tokens in textual fields.
pub(super) fn validate_no_image_sp_tokens(msg: &Value) -> Result<(), String> {
    if let Some(content) = msg.get("content").filter(|c| c.is_string()) {
        if content.as_str().unwrap_or("").contains(IMAGE_PLACEHOLDER) {
            return Err(format!(
                "Message content contains image special token '{IMAGE_PLACEHOLDER}'. \
                 Images should be provided as image content blocks."
            ));
        }
    }
    if let Some(rc) = msg.get("reasoning_content").filter(|c| c.is_string()) {
        if rc.as_str().unwrap_or("").contains(IMAGE_PLACEHOLDER) {
            return Err(format!(
                "reasoning_content contains image special token '{IMAGE_PLACEHOLDER}'"
            ));
        }
    }
    Ok(())
}

/// Python's `_process_owned_images`: normalize private message copies in place, leaving the caller's blocks alone.
pub(super) fn process_owned_images(messages: Vec<Value>) -> Result<(Vec<Value>, Vec<Value>), String> {
    let mut images: Vec<Value> = Vec::new();
    let mut messages = messages;
    for msg in messages.iter_mut() {
        validate_no_image_sp_tokens(msg)?;
        // A list `content` with no `content_blocks` becomes the blocks.
        let list_content_no_blocks = msg
            .get("content")
            .map(|c| c.is_array())
            .unwrap_or(false)
            && !msg.get("content_blocks").is_some();
        if list_content_no_blocks {
            if let Some(map) = msg.as_object_mut() {
                if let Some(content) = map.shift_remove("content") {
                    map.insert("content_blocks".to_string(), content);
                }
            }
        }
        if msg.get("content_blocks").map(py_truthy).unwrap_or(false) {
            let blocks = msg.get("content_blocks").and_then(Value::as_array).cloned().unwrap_or_default();
            let (new_blocks, message_images) = process_image_blocks(&blocks, IMAGE_PLACEHOLDER)?;
            images.extend(message_images);
            // Capture whether `content` is a string before mutably borrowing `msg`.
            let content_is_string = msg.get("content").map(|c| c.is_string()).unwrap_or(false);
            if let Some(map) = msg.as_object_mut() {
                map.insert("content_blocks".to_string(), Value::Array(new_blocks.clone()));
                if !content_is_string {
                    let texts: Vec<String> = new_blocks
                        .iter()
                        .filter(|b| field_str(b, "type") == "text")
                        .map(|b| b.get("text").and_then(Value::as_str).unwrap_or("").to_string())
                        .collect();
                    map.insert("content".to_string(), json!(texts.join("\n\n")));
                }
            }
        }
    }
    Ok((messages, images))
}

/// Python's `process_image_messages`: normalize image blocks and return their records in prompt order.
pub fn process_image_messages(messages: &[Value]) -> Result<(Vec<Value>, Vec<Value>), String> {
    let owned: Vec<Value> = messages.iter().cloned().collect();
    process_owned_images(owned)
}

/// Python's `_read_until_stop`: read text from `index` until one of the stop strings is found. Returns
/// `(new_index, content_before_stop, matched_stop)`; the matched stop is "" when none was found (Python's None).
pub fn read_until_stop(index: usize, text: &str, stop: &[&str]) -> (usize, String, String) {
    let mut min_pos = text.len();
    let mut matched_stop = String::new();
    for s in stop {
        if let Some(pos) = text[index..].find(*s) {
            let pos = index + pos;
            if pos < min_pos {
                min_pos = pos;
                matched_stop = (*s).to_string();
            }
        }
    }
    if !matched_stop.is_empty() {
        let content = &text[index..min_pos];
        let new_index = min_pos + matched_stop.len();
        (new_index, content.to_string(), matched_stop)
    } else {
        let content = &text[index..];
        (text.len(), content.to_string(), String::new())
    }
}
