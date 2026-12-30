#[allow(unused_imports)]
use super::*;

pub(super) fn render_model_engine(
    b: &mut Builder,
    m: &Value,
    p: &PromSnapshot,
    ml: &[(String, String)],
    empty: &Map<String, Value>,
) -> (Value, Vec<Value>, Vec<Value>) {
    let _ = p;
        let conv = obj(m, "conversation").unwrap_or(&empty);
        if let Some(v) = int_field(conv, "parked") {
            b.add(
                "basalt_conversation_cache_parked",
                "gauge",
                "Number of conversations currently parked in the conversation cache.",
                &ml,
                v,
            );
        }
        if let Some(v) = int_field(conv, "bytes") {
            b.add(
                "basalt_conversation_cache_bytes",
                "gauge",
                "Bytes currently held in the conversation cache.",
                &ml,
                v,
            );
        }
        if let Some(v) = int_field(conv, "evictions") {
            b.add(
                "basalt_conversation_cache_evictions_total",
                "counter",
                "Conversations evicted from the conversation cache since the engine started.",
                &ml,
                v,
            );
        }
        if let Some(v) = int_field(conv, "refused") {
            b.add(
                "basalt_conversation_parking_refused_total",
                "counter",
                "Conversation-cache parkings refused by RAM admission since the engine started.",
                &ml,
                v,
            );
        }
        // The park path's decisions in the CONV line's own words: `refused=` above stays the
        // RAM-admission total, and these name the gate that decided each one - the two paths that
        // never asked admission among them.
        for decision in [
            "refused_no_telemetry",
            "refused_guard",
            "refused_short",
            "not_stored",
            "yield_short",
        ] {
            if let Some(v) = int_field(conv, decision) {
                b.add(
                    "basalt_conversation_parking_decisions_total",
                    "counter",
                    "Conversation-cache parks by the decision that ended them, in the engine's CONV \
                     words: which admission gate refused, or the path that never asked admission.",
                    &with_label(&ml, "decision", decision),
                    v,
                );
            }
        }
        // The page-lock's own figures, in bytes from the line's MiB: a park whose lock was refused
        // still parked, only slower to bring back, and without these two numbers the difference
        // between the two is invisible.
        if let Some(v) = conv.get("locked_mib").filter(|v| !v.is_null()) {
            if let Some(n) = int_val(v) {
                b.add(
                    "basalt_conversation_cache_locked_bytes",
                    "gauge",
                    "Bytes of parked K/V the conversation cache holds page-locked right now.",
                    &ml,
                    PromValue::Int(n.saturating_mul(MIB_BYTES)),
                );
            }
        }
        if let Some(v) = conv.get("lock_skipped_mib").filter(|v| !v.is_null()) {
            if let Some(n) = int_val(v) {
                b.add(
                    "basalt_conversation_cache_lock_skipped_bytes_total",
                    "counter",
                    "Bytes of parked K/V the lock cap or the OS left unlocked since the engine \
                     started.",
                    &ml,
                    PromValue::Int(n.saturating_mul(MIB_BYTES)),
                );
            }
        }
        // The disk tier's own figures: a write or a read that went to disk is not the RAM tier's
        // business, and a counter that mixes the two cannot tell a tier that is working from one
        // that is being refused.
        // Python emits `disk_bytes` beside `disk_files`, raising KeyError if it is absent; the
        // engine always emits both, so a 0 stands in for the missing figure here.
        if let Some(v) = int_field(conv, "disk_files") {
            b.add(
                "basalt_conversation_disk_conversations",
                "gauge",
                "Conversations of this model the disk tier keeps.",
                &ml,
                v,
            );
            let bytes = int_field(conv, "disk_bytes").unwrap_or(PromValue::Int(0));
            b.add(
                "basalt_conversation_disk_bytes",
                "gauge",
                "Bytes of this model's conversation files on disk.",
                &ml,
                bytes,
            );
        }
        for (key, name, help) in [
            (
                "disk_counted",
                "basalt_conversation_disk_counted_bytes",
                "Bytes the disk tier's budget holds, every setting's files included.",
            ),
            (
                "disk_budget",
                "basalt_conversation_disk_budget_bytes",
                "The disk tier's byte budget (--conversation-cache-disk-mib).",
            ),
            (
                "disk_written",
                "basalt_conversation_disk_writes_total",
                "Conversations the disk tier wrote since the engine started.",
            ),
            (
                "disk_written_bytes",
                "basalt_conversation_disk_written_bytes_total",
                "Bytes the disk tier's writes put in its folder since the engine started.",
            ),
            (
                "disk_whole_bytes",
                "basalt_conversation_disk_whole_bytes_total",
                "Bytes those conversations hold, the shared files they reuse counted in full.",
            ),
            (
                "disk_read_bytes",
                "basalt_conversation_disk_read_bytes_total",
                "Bytes read back from the disk tier since the engine started.",
            ),
            (
                "disk_restored",
                "basalt_conversation_disk_restores_total",
                "Conversations the disk tier read back since the engine started.",
            ),
            (
                "disk_evicted",
                "basalt_conversation_disk_evictions_total",
                "Conversations the disk tier evicted for its budget since the engine started.",
            ),
            (
                "disk_dropped",
                "basalt_conversation_disk_dropped_total",
                "Conversation files the disk tier dropped since the engine started.",
            ),
            (
                "disk_streamed",
                "basalt_conversation_disk_streamed_writes_total",
                "Of the disk tier's writes, those written a piece at a time from the session, with \
                 no image of the conversation in RAM.",
            ),
            (
                "disk_streamed_bytes",
                "basalt_conversation_disk_streamed_written_bytes_total",
                "Bytes those streamed writes put in the disk tier's folder.",
            ),
            (
                "disk_kv_in_files",
                "basalt_conversation_disk_kv_in_files_reads_total",
                "Of the disk tier's reads, those whose K/V stayed in its files until the model took \
                 it.",
            ),
        ] {
            if let Some(v) = int_field(conv, key) {
                b.add(name, "counter", help, &ml, v);
            }
        }
        for gate in ["budget", "volume", "queue"] {
            if let Some(v) = int_field(conv, &format!("disk_refused_{}", gate)) {
                b.add(
                    "basalt_conversation_disk_refusals_total",
                    "counter",
                    "Times a disk-tier gate refused a write before it began, by gate: the budget, \
                     the volume's free space, or the write queue.",
                    &with_label(&ml, "gate", gate),
                    v,
                );
            }
        }
        if let Some(ct) = &p.conversation_totals {
            b.add(
                "basalt_conversation_cache_restores_total",
                "counter",
                "Conversation-cache restores since the engine started.",
                &ml,
                PromValue::Int(ct.restores),
            );
            b.add(
                "basalt_conversation_cache_restored_tokens_total",
                "counter",
                "Total tokens restored from the conversation cache since the engine started.",
                &ml,
                PromValue::Int(ct.restored_tokens),
            );
            b.add(
                "basalt_conversation_cache_restore_seconds_total",
                "counter",
                "Total time spent restoring from the conversation cache in seconds since the \
                 engine started.",
                &ml,
                PromValue::Float(ct.restored_ms / 1000.0),
            );
        }

        if let Some(gaps) = obj(m, "gaps") {
            if let Some(counts) = obj_map(gaps, "counts") {
                for (cause, count) in counts {
                    if let Some(n) = int_val(count) {
                        b.add(
                            "basalt_decode_gaps_over_bar_total",
                            "counter",
                            "Decode gaps over the bar by cause since the engine started.",
                            &with_label(&ml, "cause", cause),
                            PromValue::Int(n),
                        );
                    }
                }
            }
            if let Some(slots) = obj_map(gaps, "slots") {
                for (slot, gap) in slots {
                    if let Some(g) = gap.as_f64() {
                        b.add(
                            "basalt_decode_gap_last_ms",
                            "gauge",
                            "The slot's last decode gap in milliseconds.",
                            &with_label(&ml, "slot", slot),
                            PromValue::Float(g),
                        );
                    }
                }
            }
            b.add(
                "basalt_decode_gap_max_ms",
                "gauge",
                "The largest decode gap over the bar since the engine started, in milliseconds.",
                &ml,
                PromValue::Float(float_or(gaps, "gap_max_ms", 0.0)),
            );
            b.add(
                "basalt_engine_decode_busy_seconds_total",
                "counter",
                "Engine time inside the model's decode calls, in seconds: the decode windows only \
                 (no prompt reads, no first window of a request, no waits or writes). With \
                 basalt_engine_decode_tokens_total it gives the decode rate of the windows.",
                &ml,
                PromValue::Float(float_or(gaps, "decode_busy_s", 0.0)),
            );
            b.add(
                "basalt_engine_decode_tokens_total",
                "counter",
                "Tokens from the windows counted in basalt_engine_decode_busy_seconds_total.",
                &ml,
                PromValue::Int(int_or(gaps, "decode_tokens", 0)),
            );
        }

        // ---- Per-model GPU memory breakdown and expert slots ----
        let hw = obj(m, "hardware").unwrap_or(&empty);
        let hw_static_gpus: Vec<Value> = obj(m, "hardware_static")
            .and_then(|hs| hs.get("gpus"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let gpus: Vec<Value> = hw
            .get("gpus")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        for (i, g) in gpus.iter().enumerate() {
            let gname = gpu_name(g, &hw_static_gpus, i);
            let mgl = with_label(&with_label(&ml, "gpu", &i.to_string()), "name", &gname);
            // A GPU's figures live in its object; a GPU that is not one carries none.
            if let Some(gobj) = g.as_object() {
                if let Some(v) = int_field(gobj, "expert_slots") {
                    b.add(
                        "basalt_gpu_expert_slots",
                        "gauge",
                        "Number of routed expert slots currently held on the GPU.",
                        &mgl,
                        v,
                    );
                }
                if let Some(vp) = obj_map(gobj, "vram_parts") {
                    for part in ["experts", "kv", "other"] {
                        if let Some(v) = int_field(vp, part) {
                            b.add(
                                "basalt_gpu_memory_part_bytes",
                                "gauge",
                                "GPU memory breakdown in bytes by part.",
                                &with_label(&mgl, "part", part),
                                v,
                            );
                        }
                    }
                }
            }
        }

    (Value::Object(hw.clone()), hw_static_gpus, gpus)
}
