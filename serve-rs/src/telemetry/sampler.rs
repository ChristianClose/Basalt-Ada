#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// The sampler
// ---------------------------------------------------------------------------

pub(super) type ExtraFn = Arc<dyn Fn() -> Map<String, Value> + Send + Sync>;
pub(super) type TickFn = Arc<dyn Fn() + Send + Sync>;

/// The per-server-speed history (`SERIES`), one bounded deque each.
#[derive(Default)]
pub(super) struct Hist {
    pub(super) tok_s: VecDeque<Value>,
    pub(super) prefill_tok_s_mean: VecDeque<Value>,
    pub(super) disk_read_mb: VecDeque<Value>,
}

/// One card's per-figure history (`GPU_SERIES`), in that order so the snapshot keeps Python's key
/// order.
#[derive(Default)]
pub(super) struct GpuHist {
    pub(super) util: VecDeque<Value>,
    pub(super) power: VecDeque<Value>,
    pub(super) temp: VecDeque<Value>,
    pub(super) mem_used: VecDeque<Value>,
    pub(super) pcie_rx_mb: VecDeque<Value>,
    pub(super) pcie_tx_mb: VecDeque<Value>,
}

impl GpuHist {
    pub(super) fn pairs(&self) -> [(&str, &VecDeque<Value>); 6] {
        [
            ("util", &self.util),
            ("power", &self.power),
            ("temp", &self.temp),
            ("mem_used", &self.mem_used),
            ("pcie_rx_mb", &self.pcie_rx_mb),
            ("pcie_tx_mb", &self.pcie_tx_mb),
        ]
    }
    pub(super) fn pairs_mut(&mut self) -> [(&str, &mut VecDeque<Value>); 6] {
        [
            ("util", &mut self.util),
            ("power", &mut self.power),
            ("temp", &mut self.temp),
            ("mem_used", &mut self.mem_used),
            ("pcie_rx_mb", &mut self.pcie_rx_mb),
            ("pcie_tx_mb", &mut self.pcie_tx_mb),
        ]
    }
}

/// The sampler's mutable state, guarded by one mutex (Python's `self.lock` + the attributes).
pub(super) struct Inner {
    pub(super) gpus: Vec<(u32, Box<dyn GpuReader>)>,
    pub(super) fallback: CpuRamFallback,
    pub(super) now: Value,
    pub(super) hist: Hist,
    pub(super) slot_hist: VecDeque<Vec<Value>>,
    pub(super) gpu_hist: BTreeMap<u32, GpuHist>,
    pub(super) mem_peak: BTreeMap<u32, u64>,
    pub(super) disk_prev: Option<(f64, u64)>,
}

/// The `now` dict before the first sample: the sample's keys, all empty. Python's `__init__`.
pub(super) fn initial_now() -> Value {
    let mut m = Map::new();
    m.insert("gpus".into(), Value::Array(vec![]));
    m.insert("cpu".into(), Value::Null);
    m.insert("cpu_cores".into(), Value::Null);
    m.insert("ram_used".into(), Value::Null);
    m.insert("ram_total".into(), Value::Null);
    m.insert("ram_cached".into(), Value::Null);
    m.insert("disk_read_mb".into(), Value::Null);
    Value::Object(m)
}

/// One card's readings as the `{index, *GPU_KEYS}` object a sample carries.
pub(super) fn gpu_reading_value(index: u32, r: &GpuReadings) -> Value {
    let mut m = Map::new();
    m.insert("index".into(), Value::from(index as u64));
    m.insert("util".into(), opt_u32(r.util));
    m.insert("mem_used".into(), opt_u64(r.mem_used));
    m.insert("mem_total".into(), opt_u64(r.mem_total));
    m.insert("temp".into(), opt_u32(r.temp));
    m.insert("power".into(), opt_f64(r.power));
    m.insert("power_limit".into(), opt_f64(r.power_limit));
    m.insert("pcie_gen".into(), opt_u32(r.pcie_gen));
    m.insert("pcie_gen_max".into(), opt_u32(r.pcie_gen_max));
    m.insert("pcie_width".into(), opt_u32(r.pcie_width));
    m.insert("pcie_rx_mb".into(), opt_f64(r.pcie_rx_mb));
    m.insert("pcie_tx_mb".into(), opt_f64(r.pcie_tx_mb));
    m.insert("sm_clock".into(), opt_u32(r.sm_clock));
    m.insert("mem_clock".into(), opt_u32(r.mem_clock));
    m.insert(
        "throttle".into(),
        r.throttle.clone().map(Value::from).unwrap_or(Value::Null),
    );
    Value::Object(m)
}

/// The GPU + CPU/RAM/disk half of a sample (no `extra`). Python's `sample` body.
pub(super) fn sample_base(st: &mut Inner) -> Value {
    let mut s = Map::new();
    let gpus: Vec<Value> = st
        .gpus
        .iter()
        .map(|(i, g)| {
            // Python: `try: r = g.read() except Exception: r = {}` — a card that panics reads as
            // nothing, and telemetry never takes the server down over it.
            let readings =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| g.read())).unwrap_or_default();
            gpu_reading_value(*i, &readings)
        })
        .collect();
    s.insert("gpus".into(), Value::Array(gpus));
    let cpu = st.fallback.cpu();
    let (ram_used, ram_total) = st.fallback.ram();
    let ram_cached = std::fs::read_to_string("/proc/meminfo").ok().and_then(|t| ram_cached_in(&t));
    s.insert("cpu".into(), opt_f64(cpu));
    s.insert("cpu_cores".into(), Value::Null);
    s.insert("ram_used".into(), opt_u64(ram_used));
    s.insert("ram_total".into(), opt_u64(ram_total));
    s.insert("ram_cached".into(), opt_u64(ram_cached));
    let disk_read_mb = match proc_disk_read_bytes() {
        Some(bytes) => {
            let (next, rate) = disk_rate(st.disk_prev.take(), monotonic_now(), bytes);
            st.disk_prev = next;
            rate
        }
        None => None,
    };
    s.insert("disk_read_mb".into(), opt_f64(disk_read_mb));
    Value::Object(s)
}

/// Fold `extra`'s keys into the sample (Python's `s.update(self.extra())`).
pub(super) fn apply_extra(s: &mut Value, extra: &Option<ExtraFn>) {
    if let Some(extra) = extra {
        // Python: `try: s.update(self.extra()) except Exception: pass`.
        let map = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| extra())).ok();
        if let (Some(map), Some(obj)) = (map, s.as_object_mut()) {
            obj.extend(map);
        }
    }
}

/// Make sample `s` the current reading and add it to the history. Python's `record`.
pub(super) fn record_once(st: &mut Inner, mut s: Value) {
    // each reading carries its card's high-water mark
    if let Some(gpus) = s.get_mut("gpus").and_then(Value::as_array_mut) {
        for g in gpus.iter_mut() {
            let index = g.get("index").and_then(Value::as_u64).unwrap_or(0) as u32;
            if let Some(mem_used) = g.get("mem_used").and_then(Value::as_u64) {
                let peak = st.mem_peak.entry(index).or_insert(0);
                *peak = (*peak).max(mem_used);
            }
            if let Some(peak) = st.mem_peak.get(&index).copied() {
                if let Some(gobj) = g.as_object_mut() {
                    gobj.insert("mem_used_peak".into(), Value::from(peak));
                }
            }
        }
    }
    // the server's speeds + the disk rate become history
    let null = Value::Null;
    push_hist(&mut st.hist.tok_s, r2_value(s.get("tok_s").unwrap_or(&null)));
    push_hist(
        &mut st.hist.prefill_tok_s_mean,
        r2_value(s.get("prefill_tok_s_mean").unwrap_or(&null)),
    );
    push_hist(
        &mut st.hist.disk_read_mb,
        r2_value(s.get("disk_read_mb").unwrap_or(&null)),
    );
    // one series per slot; a sample from before a slot existed is None
    if s.get("slot_tok_s").is_some() {
        let rates: Vec<Value> = s
            .get("slot_tok_s")
            .and_then(Value::as_array)
            .map(|a| a.iter().map(r2_value).collect())
            .unwrap_or_default();
        push_hist(&mut st.slot_hist, rates);
    }
    // each card's figures become history
    if let Some(gpus) = s.get("gpus").and_then(Value::as_array) {
        for g in gpus {
            let index = g.get("index").and_then(Value::as_u64).unwrap_or(0) as u32;
            if let Some(h) = st.gpu_hist.get_mut(&index) {
                for (key, dq) in h.pairs_mut() {
                    push_hist(dq, r2_value(g.get(key).unwrap_or(&null)));
                }
            }
        }
    }
    st.now = s;
}

/// Hardware readings for GET /metrics, sampled once a second on a background thread. Python's
/// `Telemetry`. `extra()` returns the server's own speeds; `gpu_indices` are the engine's cards
/// (NVML numbering); `tick()` runs after each sample.
pub struct Telemetry {
    pub(super) st: Arc<Mutex<Inner>>,
    pub(super) extra: Option<ExtraFn>,
    pub(super) tick: Option<TickFn>,
    pub(super) static_: Value,
    pub(super) stopped: Arc<AtomicBool>,
    pub(super) wake: Arc<(Mutex<bool>, Condvar)>,
    pub(super) thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Telemetry {
    /// The production sampler: card `index`'s NVML readings. Python's `Telemetry(...)` with the
    /// default `gpu_factory=gpu_reader`.
    pub fn start(
        gpu_indices: Option<Vec<u32>>,
        extra: Option<ExtraFn>,
        tick: Option<TickFn>,
    ) -> Telemetry {
        Telemetry::build(gpu_indices, extra, tick, |i| gpu_reader(i))
    }

    /// Build a sampler with an explicit card factory (the test seam Python's `gpu_factory` is).
    pub fn build(
        gpu_indices: Option<Vec<u32>>,
        extra: Option<ExtraFn>,
        tick: Option<TickFn>,
        gpu_factory: impl Fn(u32) -> Box<dyn GpuReader>,
    ) -> Telemetry {
        // dict.fromkeys(gpu_indices or [0]): dedupe, first-occurrence order
        let indices: Vec<u32> = {
            let src: Vec<u32> = gpu_indices.unwrap_or_else(|| vec![0]);
            let mut out: Vec<u32> = Vec::new();
            for i in src {
                if !out.contains(&i) {
                    out.push(i);
                }
            }
            out
        };
        let gpus: Vec<(u32, Box<dyn GpuReader>)> = indices
            .into_iter()
            .map(|i| (i, gpu_factory(i)))
            .filter(|(_, g)| g.ok())
            .collect();

        // the machine's details, read once
        let first = gpus.first().map(|(_, g)| g.as_ref());
        let static_gpus: Vec<Value> = gpus
            .iter()
            .map(|(i, g)| {
                let mut m = Map::new();
                m.insert("index".into(), Value::from(*i as u64));
                m.insert("name".into(), g.name().map(Value::from).unwrap_or(Value::Null));
                m.insert("bus".into(), g.bus_id().map(Value::from).unwrap_or(Value::Null));
                Value::Object(m)
            })
            .collect();
        let physical_cores =
            std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|t| physical_cores_in(&t));
        let mut static_ = Map::new();
        static_.insert("gpus".into(), Value::Array(static_gpus));
        static_.insert("cpu_name".into(), cpu_name().map(Value::from).unwrap_or(Value::Null));
        static_.insert("cores".into(), opt_u32(physical_cores));
        static_.insert(
            "threads".into(),
            Value::from(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0) as u64),
        );
        static_.insert(
            "driver".into(),
            first.and_then(|g| g.driver_version()).map(Value::from).unwrap_or(Value::Null),
        );
        static_.insert(
            "cuda".into(),
            first.and_then(|g| g.cuda_version()).map(Value::from).unwrap_or(Value::Null),
        );
        let static_ = Value::Object(static_);

        let gpu_hist: BTreeMap<u32, GpuHist> = gpus.iter().map(|(i, _)| (*i, GpuHist::default())).collect();
        let inner = Inner {
            gpus,
            fallback: CpuRamFallback::new(),
            now: initial_now(),
            hist: Hist::default(),
            slot_hist: VecDeque::new(),
            gpu_hist,
            mem_peak: BTreeMap::new(),
            disk_prev: None,
        };

        let st = Arc::new(Mutex::new(inner));
        let stopped = Arc::new(AtomicBool::new(false));
        let wake = Arc::new((Mutex::new(false), Condvar::new()));

        // the background sampling thread, holding Arc clones of the shared pieces
        let (thread_st, thread_extra, thread_tick, thread_stopped, thread_wake) = (
            Arc::clone(&st),
            extra.clone(),
            tick.clone(),
            Arc::clone(&stopped),
            Arc::clone(&wake),
        );
        let thread = std::thread::spawn(move || {
            while !thread_stopped.load(Ordering::SeqCst) {
                let mut s = {
                    let mut st = thread_st.lock().unwrap_or_else(|e| e.into_inner());
                    sample_base(&mut st)
                };
                // Run `extra` outside `Telemetry::st` so it can safely lock `ServiceUnit::core`
                // without inverting the lock order against `metrics_report`/`v1_status`.
                apply_extra(&mut s, &thread_extra);
                {
                    let mut st = thread_st.lock().unwrap_or_else(|e| e.into_inner());
                    record_once(&mut st, s);
                }
                if let Some(t) = &thread_tick {
                    // Python: `try: self.tick() except Exception: pass`.
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| t()));
                }
                let guard = thread_wake.0.lock().unwrap_or_else(|e| e.into_inner());
                if !thread_stopped.load(Ordering::SeqCst) {
                    let _ = thread_wake.1.wait_timeout(guard, Duration::from_secs(1));
                }
            }
        });

        Telemetry {
            st,
            extra,
            tick,
            static_,
            stopped,
            wake,
            thread: Mutex::new(Some(thread)),
        }
    }

    /// End the sampling thread; the readings taken so far stay readable. Python's `stop`.
    pub fn stop(&self) {
        self.stopped.store(true, Ordering::SeqCst);
        let _guard = self.wake.0.lock().unwrap_or_else(|e| e.into_inner());
        self.wake.1.notify_all();
    }

    /// Whether [`stop`](Telemetry::stop) has been called. Python's `stopped`.
    pub fn stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }

    /// Wait for the sampling thread to end (tests + graceful shutdown).
    pub fn join(&self) {
        if let Some(h) = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = h.join();
        }
    }

    /// One sample: the GPU + CPU/RAM/disk readings plus `extra`'s speeds. Python's `sample`.
    pub fn sample(&self) -> Value {
        let mut s = {
            let mut st = self.st.lock().unwrap_or_else(|e| e.into_inner());
            sample_base(&mut st)
        };
        apply_extra(&mut s, &self.extra);
        s
    }

    /// Make a sample the current reading and add it to the history. Python's `record`.
    pub fn record(&self, s: Value) {
        let mut st = self.st.lock().unwrap_or_else(|e| e.into_inner());
        record_once(&mut st, s);
    }

    /// The latest readings and machine details, without the chart history. Python's `current`.
    pub fn current(&self) -> (Value, Value) {
        let st = self.st.lock().unwrap_or_else(|e| e.into_inner());
        (st.now.clone(), self.static_.clone())
    }

    /// The full snapshot: the current reading, the chart history, and the machine's details.
    /// Python's `snapshot`.
    pub fn snapshot(&self) -> Value {
        let st = self.st.lock().unwrap_or_else(|e| e.into_inner());
        let mut now = Map::new();
        if let Some(now_obj) = st.now.as_object() {
            for (k, v) in now_obj {
                if SERIES.iter().any(|&s| s == k.as_str()) || k == "slot_tok_s" {
                    continue;
                }
                now.insert(k.clone(), v.clone());
            }
        }
        now.insert(
            "disk_read_mb".into(),
            st.now.get("disk_read_mb").cloned().unwrap_or(Value::Null),
        );
        let mut hist = Map::new();
        hist.insert(
            "tok_s".into(),
            Value::Array(st.hist.tok_s.iter().cloned().collect()),
        );
        hist.insert(
            "prefill_tok_s_mean".into(),
            Value::Array(st.hist.prefill_tok_s_mean.iter().cloned().collect()),
        );
        // the read rate's last 60 s, beside its reading
        now.insert(
            "disk_hist".into(),
            Value::Array(st.hist.disk_read_mb.iter().cloned().collect()),
        );
        // one series per slot, oldest first; a sample from before a slot existed is None
        let n = st.slot_hist.iter().map(|x| x.len()).max().unwrap_or(0);
        let mut slot_series: Vec<Value> = Vec::new();
        for j in 0..n {
            let series: Vec<Value> = st
                .slot_hist
                .iter()
                .map(|x| if j < x.len() { x[j].clone() } else { Value::Null })
                .collect();
            slot_series.push(Value::Array(series));
        }
        hist.insert("slot_tok_s".into(), Value::Array(slot_series));
        let mut gpus_hist: Vec<Value> = Vec::new();
        for (index, h) in &st.gpu_hist {
            let mut gm = Map::new();
            gm.insert("index".into(), Value::from(*index as u64));
            for (key, dq) in h.pairs() {
                gm.insert(key.to_string(), Value::Array(dq.iter().cloned().collect()));
            }
            gpus_hist.push(Value::Object(gm));
        }
        hist.insert("gpus".into(), Value::Array(gpus_hist));

        let mut out = Map::new();
        out.insert("now".into(), Value::Object(now));
        out.insert("history".into(), Value::Object(hist));
        out.insert("static".into(), self.static_.clone());
        Value::Object(out)
    }
}
