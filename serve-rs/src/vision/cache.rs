#[allow(unused_imports)]
use super::*;

/// How long the sidecar may take to answer `READY` on start.
pub const VISION_READY_S: f64 = 300.0;
/// How long the sidecar may take to answer one `ENC`/`ENCV` line.
pub const VISION_ENCODE_S: f64 = 300.0;
/// Room for about 64 images: the byte budget the encoded-image cache evicts against.
pub const VISION_CACHE_BYTES: usize = 1 << 30;
/// Matches the decoder's `kMaxImagePixels`: an image past this is refused before its pixels are loaded.
pub const IMAGE_MAX_PIXELS: usize = 64 << 20;
/// One request's images, as the encoder will get them.
pub const IMAGE_REQUEST_BYTES: usize = 1 << 30;
/// All requests' read images waiting for their turn to encode.
pub const IMAGE_WAITING_BYTES: usize = 2 << 30;
/// One request's videos, as read.
pub const VIDEO_REQUEST_BYTES: usize = 1 << 30;
/// One video's merged tokens over all its groups (`--video-max-tokens`).
pub const VIDEO_MAX_TOKENS: usize = 8192;
/// What the decoder reads for a client: formats whose header gives the size that decoding will produce, and whose
/// cost is in proportion. Out: EPS (runs Ghostscript), ICO, JPEG 2000.
pub const PILLOW_FORMATS: [&str; 11] = [
    "JPEG", "PNG", "BMP", "GIF", "WEBP", "TIFF", "AVIF", "HEIF", "TGA", "PPM", "QOI",
];

/// Python `hashlib.sha256(data).hexdigest()`.
pub(super) fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    let mut out = String::with_capacity(64);
    for b in hasher.finalize() {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Python `hashlib.sha256(data).hexdigest()[:32]`: the cache key a request's bytes are known by.
pub(super) fn cache_key(data: &[u8]) -> String {
    sha256_hex(data)[..32].to_string()
}

/// One request media to encode: its kind (`"image"` or `"video"`), its bytes, and a video's sampling options.
pub type Job = (String, Vec<u8>, Option<BTreeMap<String, Value>>);

/// What `_combine` hands back for a request's media: the engine-side embeddings file, the memory cache's concatenated
/// publish bytes on disk, or the in-engine manifest that names the engine's own media handles.
pub enum Combined {
    /// The engine-side manifest: the embeddings file plus what `supply` would re-supply.
    File(MediaFile),
    /// The concatenated publish bytes on disk (the memory cache's request file).
    Path(PathBuf),
    /// The in-engine manifest: opaque handles with a verified-byte fallback.
    Manifest(MediaManifest),
}

impl Combined {
    /// The path the engine reads the request's embeddings from.
    pub fn path(&self) -> &Path {
        match self {
            Combined::File(mf) => &mf.path,
            Combined::Path(p) => p,
            Combined::Manifest(mm) => &mm.path,
        }
    }
}

/// `Vision.normalize` with Pillow absent: the formats the decoder reads itself pass through, and anything else is
/// refused with the message `_converted` raises when its import fails. The EXIF turn and the conversion to PNG land
/// with the image-decode crate (phase 2d); until then a JPEG passes as it came, exactly as it does without Pillow.
pub(super) fn default_normalize(data: &[u8]) -> Result<Vec<u8>, String> {
    let jpeg = data.starts_with(&[0xff, 0xd8, 0xff]);
    let png = data.starts_with(&[0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n']);
    let bmp = data.starts_with(b"BM");
    let gif = data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a");
    if jpeg || png || bmp || gif {
        return Ok(data.to_vec());
    }
    Err("this image format needs Pillow (`uv sync` in the Basalt folder); JPEG, PNG, BMP and GIF work without it"
        .to_string())
}

/// The token count and `fit` canvas Python's `debug.hit(media)` reads off a media: an image's token count, or a
/// video's total rows — the same product `_remember` charges a video's bytes.
pub(super) fn media_tokens(media: &Media) -> (i64, Option<(i64, i64)>) {
    match &media.rows {
        Rows::Image(tokens) => (*tokens, media.fit),
        Rows::Video(video) => (video.groups * video.rows, media.fit),
    }
}

/// A media as the debug batch record sees it: its token count and fit canvas.
pub(super) fn media_hit(media: &Media) -> crate::vision_debug::MediaHit {
    let (tokens, fit) = media_tokens(media);
    crate::vision_debug::MediaHit { tokens, fit }
}

/// The batch's named media as debug hits, by image place.
pub(super) fn media_hits(named: &HashMap<usize, Media>) -> HashMap<usize, crate::vision_debug::MediaHit> {
    named.iter().map(|(i, m)| (*i, media_hit(m))).collect()
}

/// The batch's carried media as debug hits, by cache key.
pub(super) fn media_hits_of(results: &HashMap<String, Media>) -> HashMap<String, crate::vision_debug::MediaHit> {
    results.iter().map(|(k, m)| (k.clone(), media_hit(m))).collect()
}

/// The engine batch's answer: each image place's media — the one sent by name, else the one the cache carries. The
/// engine path's `answer()` in `EngineVision._encode_pinned`.
pub(super) fn batch_answer(
    keys: &[Option<String>],
    named: &HashMap<usize, Media>,
    results: &HashMap<String, Media>,
) -> Result<Vec<Media>, String> {
    keys.iter()
        .enumerate()
        .map(|(i, k)| {
            if let Some(m) = named.get(&i) {
                return Ok(m.clone());
            }
            match k {
                Some(k) => results
                    .get(k)
                    .cloned()
                    .ok_or_else(|| format!("an encoded image vanished from the batch: {k}")),
                None => Err("an image place has no cache key".to_string()),
            }
        })
        .collect()
}

/// Python `str()` of a config value, for the video encoder's words: a string bare, a number as it reads, and a float
/// keeping the trailing `.0` Python's repr gives a whole number.
pub(super) fn py_str_value(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(n) => {
            if n.is_f64() {
                let text = format!("{}", n.as_f64().unwrap_or(0.0));
                if text.contains('.') || text.contains('e') || text.contains('E') {
                    text
                } else {
                    format!("{text}.0")
                }
            } else {
                n.to_string()
            }
        }
        Value::Null => "None".to_string(),
        other => other.to_string(),
    }
}

/// A video's sampling options as the encoder's words: `k=v` sorted by key, a float by its repr and the rest by `str`
/// — the same text for every value Python's `repr` and `str` agree on, and the bare text for a string.
pub(super) fn video_words(opts: &BTreeMap<String, Value>) -> String {
    opts.iter()
        .map(|(k, v)| format!("{k}={}", py_str_value(v)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// One published answer in the cache: where its bytes live, how many tokens they are, how many bytes that is, and the
/// digest taken when it was published so a later read can prove the file has not been swapped.
#[derive(Clone)]
pub(super) struct CacheEntry {
    pub(super) path: PathBuf,
    pub(super) tokens: i64,
    pub(super) bytes: usize,
    pub(super) digest: String,
}

/// The engine's own encoder, for `--vision dynamic` (`EngineVision` in `vision.py`): the batch image encode and the
/// video encode run over the engine's pipe, `registers_media` is the engine's `info["media_cache"] == 1`, and
/// `video_state` is its video capability read from the start lines. The sidecar's encoder is the `enc`/`encv` seams
/// instead; a `Vision` is one or the other, never both.
pub trait VisionEngine {
    /// One batch ENC over the engine's pipe: encode each (image, part) job and hand back the engine's `OK ...` line
    /// per job, in order. `register` is whether the engine should retain the images as media handles.
    fn encode_images(&mut self, jobs: &[(PathBuf, PathBuf)], register: bool) -> Result<Vec<String>, String>;
    /// One ENCV over the engine's pipe: the engine borrows its slots once for the video's groups.
    fn encode_video(&mut self, video: &Path, out: &Path, words: &str) -> Result<String, String>;
    /// Whether the engine registers media handles, its `info["media_cache"] == 1`.
    fn registers_media(&self) -> bool {
        false
    }
    /// Whether the engine's encoder reads video, from its start lines; None before the engine has run.
    fn video_state(&self) -> Option<String> {
        None
    }
}

/// The resident encoder's cache and its work folder — the stateful heart of `Vision` in `vision.py`. The encoded-image
/// cache is keyed by content hash and bounded by bytes; a pin holds an entry against eviction for as long as a request
/// is using it. The engine-coupled half — the sidecar subprocess, the Pillow normalization and the encode
/// orchestration that fills this cache — lands in a later phase; this is the cache, the pins, the eviction and the
/// verified reads, ported faithfully and tested without a sidecar.
///
/// The Python class guards this state with a `threading.Lock` whose scope is fine-grained (some methods lock
/// themselves, others expect the caller to hold the lock). The exclusive-access equivalent here is `&mut self`; the
/// lock's exact scope and the concurrent-request tests come with the encode orchestration.
pub struct Vision {
    /// The encoder's scratch directory: images in, embeddings out, shared with the encoder process by path.
    pub dir: PathBuf,
    pub(super) workdir_closed: bool,
    /// The encoded-image cache, in insertion order; eviction drops the least-recently-used that is not pinned.
    pub(super) cache: Vec<(String, CacheEntry)>,
    /// Each image's key to the number of requests using it; an entry with a pin survives eviction.
    pub(super) pinned: HashMap<String, usize>,
    /// The bytes the cache holds, against `cache_limit`.
    pub cache_bytes: usize,
    /// The byte budget; the Python tests patch `VISION_CACHE_BYTES`, so it is a field here.
    pub cache_limit: usize,
    /// A cached video's groups, beside its cache entry.
    pub(super) videos: HashMap<String, VideoRows>,
    /// Raw image digests mapped to their normalized cache keys, bounded.
    pub raw_keys: RawKeys,
    /// The immutable publish bytes a memory cache retains under the same eviction budget.
    pub(super) verified_blobs: HashMap<String, Vec<u8>>,
    /// Engine-owned media handles for the in-engine manifest path; shared with the manifest's invalidate closure.
    pub(super) media_handles: Arc<Mutex<HashMap<String, String>>>,
    /// The `fit` canvas an encoder used, keyed, so a cache hit still reports the size.
    pub(super) fits: HashMap<String, (i64, i64)>,
    /// The media the engine has read, by key: their rows are neither encoded nor read from the cache nor written again.
    pub seen: ReadMedia,
    /// Whether the verified publish bytes are retained in memory (the `media_cache` setting).
    pub media_cache: bool,
    /// `--vision dynamic`: the encoder runs inside the engine process (`EngineVision`); its manifest names the
    /// engine's own media handles. False for the sidecar.
    pub in_engine: bool,
    /// The engine's encoder, set by `attach` for `--vision dynamic`; None for the sidecar, whose encoder is the
    /// `enc`/`encv` seams. `EngineVision.engine` in `vision.py`.
    pub engine: Option<Box<dyn VisionEngine>>,
    /// One ENC round trip: write the answer to `out`, hand back the encoder's line. Python monkey-patches `v._enc`;
    /// this is that seam, and the default is the "no sidecar running" shape — an empty line, i.e. "the vision encoder
    /// stopped". The real sidecar round trip replaces it (p3-vision-engine phase 2d).
    pub enc: Box<dyn FnMut(&Path, &Path) -> Result<String, String>>,
    /// One ENCV round trip, the same seam for a video.
    pub encv: Box<dyn FnMut(&Path, &Path, &str) -> Result<String, String>>,
    /// The image normalizer. Python patches `v.normalize`; the default is Python's `normalize` with Pillow absent.
    pub normalize: Box<dyn FnMut(&[u8]) -> Result<Vec<u8>, String>>,
    /// `vision.load_image`: one source's bytes under the request's policy. Python patches it at module level; the
    /// default reads under the policy with the image kind.
    pub load_image: Arc<dyn Fn(&str, Option<&ImageSources>) -> Result<Vec<u8>, String> + Send + Sync>,
    /// `vision.read_video`: one video source's bytes under the request's policy. Python patches it at module level;
    /// the default reads under the policy with the video kind (decoding is the encoder's).
    pub load_video: Arc<dyn Fn(&str, Option<&ImageSources>) -> Result<Vec<u8>, String> + Send + Sync>,
    /// The `basalt-vision` encoder subprocess for `--vision cpu` or a GPU number, installed by
    /// `install_sidecar`; None for `--vision dynamic` (the engine encodes over its own pipe) and for the
    /// tests' fakes. The encoder's `READY`/`VIDEO`/`ENC`/`ENCV` life lives in the `Sidecar` behind it.
    pub sidecar: Option<Arc<Mutex<Sidecar>>>,
}

/// `Vision` is `Send + Sync` by force. Its encoder seams (`enc`/`encv`/`normalize`/`load_image`) and its engine
/// are `Box<dyn FnMut>` / `Box<dyn VisionEngine>`, which are not `Send` on their own, so an auto derivation
/// would leave `Vision` `!Send` and a `ServiceCore` carrying it could not cross the router's threads. A service
/// only ever touches its vision under one lock, one request at a time: the whole vision migrates between
/// threads as one, and the non-atomic state inside (the seams' captured data, the cache) is never raced. The
/// seams a running server installs own `Send` data.
unsafe impl Send for Vision {}
unsafe impl Sync for Vision {}

impl Vision {
    /// A cache and its own fresh work folder, as `Vision.__init__` sets them up (minus the sidecar and the log).
    pub fn new(media_cache: bool) -> Self {
        Vision {
            dir: vision_dir(),
            workdir_closed: false,
            cache: Vec::new(),
            pinned: HashMap::new(),
            cache_bytes: 0,
            cache_limit: VISION_CACHE_BYTES,
            videos: HashMap::new(),
            raw_keys: RawKeys::new(),
            verified_blobs: HashMap::new(),
            media_handles: Arc::new(Mutex::new(HashMap::new())),
            fits: HashMap::new(),
            seen: ReadMedia::new(),
            media_cache,
            in_engine: false,
            engine: None,
            enc: Box::new(|_img, _out| Ok(String::new())),
            encv: Box::new(|_vid, _out, _words| Ok(String::new())),
            normalize: Box::new(default_normalize),
            load_image: Arc::new(|source, allowed| {
                crate::image_source::load_image(source, allowed, &crate::image_source::IMAGE)
                    .map_err(|e| e.message().to_string())
            }),
            load_video: Arc::new(|source, allowed| {
                crate::image_source::load_image(source, allowed, &crate::image_source::VIDEO)
                    .map_err(|e| e.message().to_string())
            }),
            sidecar: None,
        }
    }

    /// The in-engine encoder (`EngineVision.__init__` in `vision.py`): `--vision dynamic`, so the encoder runs inside
    /// the engine process and the work folder is gated on the engine's image label. The engine itself is attached
    /// later (`attach`); until then the engine paths refuse with "the engine is not attached".
    pub fn engine(media_cache: bool) -> Self {
        let mut v = Vision::new(media_cache);
        v.in_engine = true;
        v
    }

    /// Attach the engine (`--vision dynamic`): its media handles and read-media notes belonged to the engine that is
    /// gone, so they are discarded; the verified bytes stay, a cache hit still serves them. `EngineVision.attach`.
    pub fn attach(&mut self, engine: Box<dyn VisionEngine>) {
        self.media_handles.lock().unwrap().clear();
        self.seen.clear();
        self.engine = Some(engine);
    }

    /// Whether the encoder reads video, from its start lines; None before it has said. The engine's own
    /// capability for `--vision dynamic` (`EngineVision.video_state`); the sidecar's `VIDEO` line otherwise.
    pub fn video_state(&self) -> Option<String> {
        if let Some(engine) = self.engine.as_ref() {
            return engine.video_state();
        }
        self.sidecar
            .as_ref()
            .and_then(|s| s.lock().ok().and_then(|guard| guard.video_state()))
    }

    /// Whether the encoder is running. The engine's life is the engine's business (`EngineVision.alive`); the
    /// sidecar's is its process, which is down once it has stopped or exited.
    pub fn alive(&self) -> bool {
        match self.sidecar.as_ref() {
            Some(sidecar) => sidecar.lock().map(|mut s| s.alive()).unwrap_or(false),
            None => true,
        }
    }

    /// Stop the encoder; encoded images stay cached on disk. `EngineVision.unload` for the engine, `Vision.unload`
    /// for the sidecar.
    pub fn unload(&mut self) {
        if let Some(sidecar) = self.sidecar.as_ref() {
            if let Ok(mut s) = sidecar.lock() {
                s.unload();
            }
        }
    }

    /// Start the encoder again, keeping the cache. `EngineVision.restart` for the engine, `Vision.restart` for the
    /// sidecar.
    pub fn restart(&mut self) {
        if let Some(sidecar) = self.sidecar.as_ref() {
            if let Ok(mut s) = sidecar.lock() {
                let _ = s.restart();
            }
        }
    }

    /// Install the `basalt-vision` sidecar (`--vision cpu` or a GPU number): start it and point the `enc`/`encv`
    /// seams at it, so the encode path's round trips go over its pipe. The engine (`--vision dynamic`) encodes over
    /// its own pipe instead and never carries a sidecar.
    pub fn install_sidecar(&mut self, spawn: SpawnSpec) -> Result<(), String> {
        let mut sidecar = Sidecar::new(spawn);
        sidecar.start()?;
        self.attach_sidecar(sidecar);
        Ok(())
    }

    /// Point the `enc`/`encv` seams at an already-started `sidecar`, and keep a handle for the life methods.
    pub(super) fn attach_sidecar(&mut self, sidecar: Sidecar) {
        let sidecar = Arc::new(Mutex::new(sidecar));
        let enc_sidecar = Arc::clone(&sidecar);
        self.enc = Box::new(move |img, out| {
            enc_sidecar
                .lock()
                .map(|mut s| s.enc(img, out))
                .unwrap_or_else(|_| Ok(String::new()))
        });
        let encv_sidecar = Arc::clone(&sidecar);
        self.encv = Box::new(move |vid, out, words| {
            encv_sidecar
                .lock()
                .map(|mut s| s.encv(vid, out, words))
                .unwrap_or_else(|_| Ok(String::new()))
        });
        self.sidecar = Some(sidecar);
    }
}
