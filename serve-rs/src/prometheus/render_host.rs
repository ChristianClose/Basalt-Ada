#[allow(unused_imports)]
use super::*;

/// Renders one or more `(metrics_dict, prom_stats_snapshot)` pairs in Prometheus 0.0.4 text format.
/// Mirrors `render_prometheus` in `prometheus.py`.
pub fn render_prometheus(entries: &[(Value, PromSnapshot)]) -> String {
    let mut b = Builder::default();
    let mut hw_emitted = false;

    for (m, p) in entries {
        let empty = Map::new();
        let engine = obj(m, "engine").unwrap_or(&empty);
        let live = obj(m, "live").unwrap_or(&empty);
        let slots = obj_map(live, "slots").unwrap_or(&empty);
        let totals = obj(m, "totals").unwrap_or(&empty);
        let model = engine
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("default")
            .to_string();
        let ml = model_labels(&model);

        render_model_core(&mut b, m, p, engine, live, slots, totals, &ml, &empty);
        let (hw_val, hw_static_gpus, gpus) = render_model_engine(&mut b, m, p, &ml, &empty);
        let hw = hw_val.as_object().unwrap_or(&empty);
        // ---- Host / GPU hardware metrics (emitted once per scrape) ----
        if !hw_emitted {
            for (i, g) in gpus.iter().enumerate() {
                let gname = gpu_name(g, &hw_static_gpus, i);
                let gl: Vec<(String, String)> = vec![
                    ("gpu".to_string(), i.to_string()),
                    ("name".to_string(), gname.clone()),
                ];
                if let Some(gobj) = g.as_object() {
                    if let Some(v) = int_field(gobj, "mem_used") {
                        b.add(
                            "basalt_gpu_memory_used_bytes",
                            "gauge",
                            "GPU memory used in bytes.",
                            &gl,
                            v,
                        );
                    }
                    if let Some(v) = int_field(gobj, "mem_used_peak") {
                        b.add(
                            "basalt_gpu_memory_used_bytes_peak",
                            "gauge",
                            "The most GPU memory used since the server started in bytes (sampled \
                             each second).",
                            &gl,
                            v,
                        );
                    }
                    if let Some(v) = int_field(gobj, "mem_total") {
                        b.add(
                            "basalt_gpu_memory_total_bytes",
                            "gauge",
                            "GPU memory total in bytes.",
                            &gl,
                            v,
                        );
                    }
                }
                if let Some(v) = g.get("util").filter(|v| !v.is_null()).and_then(|v| v.as_f64()) {
                    b.add(
                        "basalt_gpu_utilization_ratio",
                        "gauge",
                        "GPU utilization ratio (0 to 1).",
                        &gl,
                        PromValue::Float(v / 100.0),
                    );
                }
                if let Some(v) = g.get("temp").filter(|v| !v.is_null()).and_then(|v| v.as_f64()) {
                    b.add(
                        "basalt_gpu_temperature_celsius",
                        "gauge",
                        "GPU temperature in Celsius.",
                        &gl,
                        PromValue::Float(v),
                    );
                }
                if let Some(v) = g.get("power").filter(|v| !v.is_null()).and_then(|v| v.as_f64()) {
                    b.add(
                        "basalt_gpu_power_watts",
                        "gauge",
                        "GPU power draw in Watts.",
                        &gl,
                        PromValue::Float(v),
                    );
                }
            }
            if let Some(v) = int_field(hw, "ram_used") {
                b.add(
                    "basalt_ram_used_bytes",
                    "gauge",
                    "Host RAM used in bytes.",
                    &[],
                    v,
                );
            }
            if let Some(v) = int_field(hw, "ram_total") {
                b.add(
                    "basalt_ram_total_bytes",
                    "gauge",
                    "Host RAM total in bytes.",
                    &[],
                    v,
                );
            }
            hw_emitted = true;
        }
    }

    // Host RAM breakdown (emitted once per scrape, preferring a loaded model's ram_parts)
    let mut ram_parts: Option<&Map<String, Value>> = None;
    for (m, _) in entries {
        if let Some(rp) = obj(m, "hardware").and_then(|hw| obj_map(hw, "ram_parts")) {
            let better = match ram_parts {
                None => true,
                Some(prev) => int_or(rp, "experts", 0) > int_or(prev, "experts", 0),
            };
            if better {
                ram_parts = Some(rp);
            }
        }
    }
    if let Some(rp) = ram_parts {
        for part in ["experts", "page_cache", "other"] {
            if let Some(v) = int_field(rp, part) {
                b.add(
                    "basalt_ram_part_bytes",
                    "gauge",
                    "Host RAM breakdown in bytes by part.",
                    &[("part".to_string(), part.to_string())],
                    v,
                );
            }
        }
    }

    // the router's queue limits (max-queue, queue-timeout), server-wide: in every entry alike,
    // emitted once
    let limits = entries
        .iter()
        .find_map(|(m, _)| obj(m, "queue_limits"));
    if let Some(limits) = limits {
        // Python indexes `limits["refused"][reason]` directly; a 0 stands in for a missing gate.
        let refused = obj_map(limits, "refused");
        for reason in ["full", "timeout"] {
            let n = refused
                .and_then(|r| r.get(reason))
                .and_then(int_val)
                .unwrap_or(0);
            b.add(
                "basalt_queue_refused_total",
                "counter",
                "Requests the queue limits answered: full (429) or timeout (503).",
                &[("reason".to_string(), reason.to_string())],
                PromValue::Int(n),
            );
        }
    }
    b.render()
}

/// A GPU's name for its label: its own, else the statically known one at the same index, else
/// `gpu<i>`. Mirrors the fallback chain in `render_prometheus`.
pub(super) fn gpu_name(g: &Value, hw_static: &[Value], i: usize) -> String {
    g.get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            hw_static
                .get(i)?
                .get("name")?
                .as_str()
                .filter(|s| !s.is_empty())
        })
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("gpu{}", i))
}
