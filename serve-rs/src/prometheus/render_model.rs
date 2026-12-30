#[allow(unused_imports)]
use super::*;

pub(super) fn render_model_core(
    b: &mut Builder,
    m: &Value,
    p: &PromSnapshot,
    engine: &Map<String, Value>,
    live: &Map<String, Value>,
    slots: &Map<String, Value>,
    totals: &Map<String, Value>,
    ml: &[(String, String)],
    empty: &Map<String, Value>,
) {
        // ---- requests and tokens: gauges and counters ----
        let running = int_or(slots, "active", 0);
        let waiting = int_or(live, "queued", 0);
        b.add(
            "basalt_requests_running",
            "gauge",
            "Number of requests currently running.",
            &ml,
            PromValue::Int(running),
        );
        b.add(
            "basalt_requests_waiting",
            "gauge",
            "Number of requests waiting to be processed.",
            &ml,
            PromValue::Int(waiting),
        );
        b.add(
            "basalt_request_slots",
            "gauge",
            "Number of requests the model can run at once (its batch slots).",
            &ml,
            PromValue::Int(int_or(slots, "total", 1)),
        );
        if let Some(v) = live.get("preempted").filter(|v| !v.is_null()) {
            if let Some(n) = int_val(v) {
                b.add(
                    "basalt_requests_preempted",
                    "gauge",
                    "Number of running requests preempted now: their KV cells wait in RAM for room \
                     in the KV pool (counted in basalt_requests_running).",
                    &ml,
                    PromValue::Int(n),
                );
            }
        }
        if let Some(pre) = &p.preemptions {
            b.add(
                "basalt_preemptions_total",
                "counter",
                "Times a running request was preempted (its KV cells moved to RAM to make room) \
                 since the engine started.",
                &ml,
                PromValue::Int(pre.count),
            );
            b.add(
                "basalt_preemption_seconds_total",
                "counter",
                "Time requests spent preempted since the engine started, in seconds, summed over \
                 requests.",
                &ml,
                PromValue::Float(pre.seconds),
            );
        }
        for reason in KV_REFUSALS {
            let n = *p.kv_refused.get(reason).unwrap_or(&0);
            b.add(
                "basalt_kv_refused_total",
                "counter",
                "Requests answered with an error because the KV pool had no room: admit (the prompt \
                 could not be backed, a 400) or grow (a running request could not grow).",
                &with_label(&ml, "reason", reason),
                PromValue::Int(n),
            );
        }
        let kv = obj_map(live, "kv").unwrap_or(&empty);
        if let Some(v) = kv.get("used_tokens").filter(|v| !v.is_null()) {
            if let Some(n) = int_val(v) {
                b.add(
                    "basalt_kv_cache_used_tokens",
                    "gauge",
                    "Tokens of context the running requests hold in the KV cache on the GPUs.",
                    &ml,
                    PromValue::Int(n),
                );
            }
        }
        if let Some(v) = kv.get("capacity_tokens").filter(|v| !v.is_null()) {
            if let Some(n) = int_val(v) {
                b.add(
                    "basalt_kv_cache_capacity_tokens",
                    "gauge",
                    "Tokens of context all requests together can hold in the KV cache before one \
                     is refused (the elastic KV's ceiling, which moves with the expert cache).",
                    &ml,
                    PromValue::Int(n),
                );
            }
        }
        if let Some(peaks) = obj(m, "peaks") {
            for (key, name, what) in [
                (
                    "running",
                    "basalt_requests_running_peak",
                    "basalt_requests_running",
                ),
                (
                    "waiting",
                    "basalt_requests_waiting_peak",
                    "basalt_requests_waiting",
                ),
                (
                    "kv_used_tokens",
                    "basalt_kv_cache_used_tokens_peak",
                    "basalt_kv_cache_used_tokens",
                ),
            ] {
                if let Some(v) = peaks.get(key).filter(|v| !v.is_null()) {
                    if let Some(n) = int_val(v) {
                        b.add(
                            name,
                            "gauge",
                            &format!(
                                "The most {} has been since the server started (sampled each \
                                 second and at each scrape).",
                                what
                            ),
                            &ml,
                            PromValue::Int(n),
                        );
                    }
                }
            }
        }

        let prompt_tok = int_or(totals, "prompt", 0);
        let reused_tok = int_or(totals, "reused", 0);
        let gen_tok = int_or(totals, "written", 0);
        b.add(
            "basalt_prompt_tokens_total",
            "counter",
            "Number of prefill tokens processed.",
            &ml,
            PromValue::Int(prompt_tok),
        );
        b.add(
            "basalt_generation_tokens_total",
            "counter",
            "Number of generation tokens processed.",
            &ml,
            PromValue::Int(gen_tok),
        );
        b.add(
            "basalt_prefix_cache_hit_tokens_total",
            "counter",
            "Number of prefix cache hit tokens.",
            &ml,
            PromValue::Int(reused_tok),
        );
        b.add(
            "basalt_prefix_cache_query_tokens_total",
            "counter",
            "Number of prefix cache queried tokens.",
            &ml,
            PromValue::Int(prompt_tok),
        );

        // Python sorts the finish reasons; the order is the reason's, not the arrival's.
        let mut finished: Vec<(&String, &i64)> = p.finished.iter().collect();
        finished.sort_by_key(|(k, _)| k.as_str());
        for (reason, count) in finished {
            b.add(
                "basalt_requests_finished_total",
                "counter",
                "Count of finished requests by finish reason.",
                &with_label(&ml, "finished_reason", reason),
                PromValue::Int(*count),
            );
        }

        b.add(
            "basalt_draft_tokens_total",
            "counter",
            "Total number of speculative draft tokens proposed.",
            &ml,
            PromValue::Int(p.drafts_offered),
        );
        b.add(
            "basalt_draft_tokens_accepted_total",
            "counter",
            "Total number of speculative draft tokens accepted.",
            &ml,
            PromValue::Int(p.drafts_accepted),
        );

        // ---- latency histograms ----
        b.add_histogram(
            "basalt_time_to_first_token_seconds",
            "Histogram of time to first token in seconds.",
            &ml,
            &p.ttft,
        );
        b.add_histogram(
            "basalt_request_duration_seconds",
            "Histogram of end to end request latency in seconds.",
            &ml,
            &p.e2e,
        );
        b.add_histogram(
            "basalt_time_per_output_token_seconds",
            "Histogram of time per output token in seconds.",
            &ml,
            &p.tpot,
        );
        b.add_histogram(
            "basalt_request_queue_time_seconds",
            "Histogram of time from a request's arrival to the start of its prompt read in seconds.",
            &ml,
            &p.queue,
        );

        // ---- Basalt-specific engine metrics ----
        let cur_state = live
            .get("state")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("idle")
            .to_string();
        for st in STATES {
            let one = i64::from(cur_state == st);
            b.add(
                "basalt_model_state",
                "gauge",
                "Current model state (1 for active state).",
                &with_label(&ml, "state", st),
                PromValue::Int(one),
            );
        }
        b.add(
            "basalt_decode_tokens_per_second",
            "gauge",
            "Current live decode throughput in tokens per second.",
            &ml,
            PromValue::Float(float_or(live, "tok_s", 0.0)),
        );
        b.add(
            "basalt_prefill_tokens_per_second",
            "gauge",
            "Current live prefill throughput in tokens per second.",
            &ml,
            PromValue::Float(float_or(live, "prefill_tok_s_mean", 0.0)),
        );
        b.add(
            "basalt_max_context_tokens",
            "gauge",
            "Configured maximum context length in tokens.",
            &ml,
            PromValue::Int(int_or(engine, "max_context", 0)),
        );
        b.add(
            "basalt_prompt_seconds_total",
            "counter",
            "Total time spent in prompt processing in seconds.",
            &ml,
            PromValue::Float(float_or(totals, "prompt_ms", 0.0) / 1000.0),
        );
        b.add(
            "basalt_decode_seconds_total",
            "counter",
            "Total time spent in token generation in seconds.",
            &ml,
            PromValue::Float(float_or(totals, "decode_ms", 0.0) / 1000.0),
        );
        // The expert spill: a dict of {bytes, experts}, or a bare expert count.
        let mut spill_experts: Option<i64> = None;
        let mut spill_bytes: Option<i64> = None;
        match engine.get("spill") {
            Some(Value::Object(sp)) => {
                spill_bytes = sp.get("bytes").and_then(int_val);
                spill_experts = sp.get("experts").and_then(int_val);
            }
            Some(v) if !v.is_null() => spill_experts = int_val(v),
            _ => {}
        }
        if let Some(n) = spill_experts {
            b.add(
                "basalt_experts_spilled",
                "gauge",
                "Number of routed experts spilled to disk.",
                &ml,
                PromValue::Int(n),
            );
        }
        if let Some(n) = spill_bytes {
            b.add(
                "basalt_experts_spilled_bytes",
                "gauge",
                "Bytes of routed experts spilled to disk.",
                &ml,
                PromValue::Int(n),
            );
        }
        if let Some(v) = engine.get("expert_total").filter(|v| !v.is_null()) {
            if let Some(n) = int_val(v) {
                b.add(
                    "basalt_experts",
                    "gauge",
                    "Total number of routed experts.",
                    &ml,
                    PromValue::Int(n),
                );
            }
        }
        // Python's `type(resident_mib) is int and resident_mib >= 0`.
        if let Some(v) = engine.get("ram_experts_mib") {
            if let Some(n) = strict_int(v).filter(|n| *n >= 0) {
                b.add(
                    "basalt_ram_experts_bytes",
                    "gauge",
                    "Bytes of expert data the model holds in RAM, rounded down to MiB.",
                    &ml,
                    PromValue::Int(n.saturating_mul(MIB_BYTES)),
                );
            }
        }
        if let Some(v) = engine.get("resident_budget_requested_bytes") {
            if let Some(n) = strict_int(v).filter(|n| *n >= 0) {
                b.add(
                    "basalt_resident_budget_requested_bytes",
                    "gauge",
                    "Explicit expert RAM budget requested at engine startup, in bytes.",
                    &ml,
                    PromValue::Int(n),
                );
            }
        }

        if let Some(lookups) = &p.expert_lookups {
            for tier in ["vram", "peer", "ram", "ssd"] {
                if let Some(v) = lookups.get(tier) {
                    b.add(
                        "basalt_expert_lookups_total",
                        "counter",
                        "Total routed expert lookups served by tier since the engine started.",
                        &with_label(&ml, "tier", tier),
                        PromValue::Int(*v),
                    );
                }
            }
        }

        // Python's `if accept_pos:` — an empty list is skipped.
        if let Some(pos_list) = p.accept_pos.as_ref().filter(|l| !l.is_empty()) {
            for (idx, pair) in pos_list.iter().enumerate() {
                let pos = idx + 1;
                let (acc, off) = (pair[0], pair[1]);
                let pl = with_label(&ml, "position", &pos.to_string());
                b.add(
                    "basalt_draft_position_offered_total",
                    "counter",
                    "Total speculative draft tokens proposed at each 1-based draft position since \
                     the engine started.",
                    &pl,
                    PromValue::Int(off),
                );
                b.add(
                    "basalt_draft_position_accepted_total",
                    "counter",
                    "Total speculative draft tokens accepted at each 1-based draft position since \
                     the engine started.",
                    &pl,
                    PromValue::Int(acc),
                );
            }
        }

}
