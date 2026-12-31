#[allow(unused_imports)]
use super::*;

impl Vision {
    /// Shutdown: the encoder quits, and the work folder goes with the embeddings cached in it. `Vision.close`.
    pub fn close(&mut self) {
        if let Some(sidecar) = self.sidecar.as_ref() {
            if let Ok(mut s) = sidecar.lock() {
                s.quit();
            }
        }
        self.close_workdir();
    }

    /// The work folder, recreated if it has gone (the encoder's Windows integrity label only matters on Windows, so
    /// the ordinary private folder is all this needs here). `_ensure_workdir` in `vision.py`.
    pub fn ensure_workdir(&mut self) -> Result<PathBuf, String> {
        if self.workdir_closed {
            return Err("the vision encoder has shut down".to_string());
        }
        if !self.dir.is_dir() {
            self.dir = vision_dir();
        }
        Ok(self.dir.clone())
    }

    /// Shutdown: the work folder goes with the embeddings cached in it. `_close_workdir` in `vision.py`.
    pub fn close_workdir(&mut self) {
        self.workdir_closed = true;
        self.verified_blobs.clear();
        let _ = std::fs::remove_dir_all(&self.dir);
    }

    /// Note `key` as in use by one more request, and mark its cache entry most-recent. `_pin` in `vision.py`.
    pub fn pin(&mut self, key: &str, pins: &mut Vec<String>) {
        *self.pinned.entry(key.to_string()).or_insert(0) += 1;
        pins.push(key.to_string());
        if let Some(pos) = self.cache.iter().position(|(k, _)| k == key) {
            let entry = self.cache.remove(pos);
            self.cache.push(entry);
        }
    }

    /// Release each pinned key and evict whatever the budget allows. `_unpin` in `vision.py`.
    pub fn unpin(&mut self, pins: &[String]) {
        for key in pins {
            if let Some(count) = self.pinned.get_mut(key.as_str()) {
                *count -= 1;
                if *count == 0 {
                    self.pinned.remove(key);
                }
            }
        }
        self.evict();
    }

    /// Drop the least-recently-used entries that no request pins, until the cache is within its byte budget. `_evict`.
    pub fn evict(&mut self) {
        let unpinned: Vec<String> = self
            .cache
            .iter()
            .map(|(k, _)| k.clone())
            .filter(|k| !self.pinned.contains_key(k))
            .collect();
        for key in unpinned {
            if self.cache_bytes <= self.cache_limit {
                break;
            }
            self.forget(&key);
        }
    }

    /// Drop a cache entry and its file on eviction or failed verification. The caller's pin is left in place, so the
    /// image is re-encoded rather than left missing under a request that is already using it. `_forget` in `vision.py`.
    pub fn forget(&mut self, key: &str) {
        self.media_handles.lock().unwrap().remove(key);
        self.verified_blobs.remove(key);
        self.fits.remove(key);
        if let Some(pos) = self.cache.iter().position(|(k, _)| k == key) {
            let entry = self.cache.remove(pos).1;
            let _ = std::fs::remove_file(&entry.path); // quietly: the encoder may still hold it (Windows)
            self.cache_bytes = self.cache_bytes.saturating_sub(entry.bytes);
            self.videos.remove(key);
        }
    }

    /// Publish an encoder's answer: read and digest its bytes ONCE, and hand them back, so the request that published
    /// them sends the very bytes it verified rather than trusting a later read of a Low-writable file. `_remember`.
    pub fn remember(
        &mut self,
        key: &str,
        out: &Path,
        tokens: i64,
        fit: Option<(i64, i64)>,
    ) -> std::io::Result<(Vec<u8>, i64)> {
        let blob = std::fs::read(out)?;
        let digest = sha256_hex(&blob);
        let entry = CacheEntry {
            path: out.to_path_buf(),
            tokens,
            bytes: blob.len(),
            digest,
        };
        // An update keeps its place in the order; a new entry is appended (most-recent).
        match self.cache.iter().position(|(k, _)| k == key) {
            Some(pos) => {
                self.cache_bytes = self.cache_bytes.saturating_sub(self.cache[pos].1.bytes);
                self.cache[pos].1 = entry;
            }
            None => self.cache.push((key.to_string(), entry)),
        }
        if let Some(fit) = fit {
            self.fits.insert(key.to_string(), fit);
        }
        self.cache_bytes += blob.len();
        if self.media_cache {
            self.verified_blobs.insert(key.to_string(), blob.clone());
        }
        self.evict();
        Ok((blob, tokens))
    }

    /// A cache hit as the verified bytes the request will send, or `None` to fall through to a re-encode. With a
    /// memory cache the immutable publish bytes stand in; otherwise the file is read ONCE and its digest checked
    /// against the one taken at publish, so a same-user process that swaps the cached file cannot change what the
    /// model receives. `_read_verified` in `vision.py`.
    pub fn read_verified(&mut self, key: &str) -> Option<Vec<u8>> {
        let (path, digest) = match self.cache.iter().find(|(k, _)| k == key) {
            Some((_, entry)) => (entry.path.clone(), entry.digest.clone()),
            None => return None,
        };
        if self.media_cache {
            if let Some(blob) = self.verified_blobs.get(key) {
                return Some(blob.clone());
            }
        }
        let blob = match std::fs::read(&path) {
            Ok(blob) => blob,
            Err(_) => {
                self.forget(key);
                return None;
            }
        };
        if sha256_hex(&blob) != digest {
            self.forget(key);
            return None;
        }
        Some(blob)
    }

    /// A cached picture or video with its bytes. Encoded again it keeps the name the engine has read it under.
    /// `_carried` in `vision.py`.
    pub fn carried(&self, key: &str, blob: Vec<u8>) -> Option<Media> {
        let found = self.cache.iter().find(|(k, _)| k == key)?;
        let (digest, tokens) = (found.1.digest.clone(), found.1.tokens);
        let name = self.seen.get(key).map(|m| m.name).unwrap_or(digest);
        let rows = match self.videos.get(key) {
            Some(video) => Rows::Video(video.clone()),
            None => Rows::Image(tokens),
        };
        Some(Media {
            key: key.to_string(),
            name,
            rows,
            blob: Some(blob),
            fit: self.fits.get(key).copied(),
        })
    }

    /// A picture or video whose name can stand for it in the request; `None` when its bytes have to go with it.
    /// `_named` in `vision.py`.
    pub fn named(&self, key: &str, needed: bool) -> Option<Media> {
        if needed || self.media_cache {
            return None;
        }
        self.seen.get(key)
    }

    /// The keys still cached, least-recently-first. (Test/inspection helper mirroring the Python dict's order.)
    pub fn cached_keys(&self) -> Vec<String> {
        self.cache.iter().map(|(k, _)| k.clone()).collect()
    }

    /// Whether `key` still has a cache entry. Python's `nkey in cache`.
    pub(super) fn cache_has(&self, key: &str) -> bool {
        self.cache.iter().any(|(k, _)| k == key)
    }

    /// Normalize pre-fetched raw image bytes (each source once) against `raw_keys` and the cache,
    /// returning one byte buffer per entry in `sources` and enforcing `IMAGE_REQUEST_BYTES`.
    pub fn ingest_read_images(
        &mut self,
        sources: &[String],
        raw_by_source: &HashMap<String, Vec<u8>>,
    ) -> Result<Vec<Vec<u8>>, String> {
        let mut seen: HashMap<String, Vec<u8>> = HashMap::new();
        let mut out: Vec<Vec<u8>> = Vec::with_capacity(sources.len());
        let mut total = 0usize;
        for source in sources {
            if !seen.contains_key(source.as_str()) {
                let raw = raw_by_source
                    .get(source.as_str())
                    .ok_or_else(|| "an image place was not read".to_string())?;
                let rkey = cache_key(raw);
                let nkey = self.raw_keys.get(&rkey).map(str::to_string);
                let hit = match &nkey {
                    Some(nk) => self.cache_has(nk) || self.named(nk, false).is_some(),
                    None => false,
                };
                let data = if hit {
                    raw.clone()
                } else {
                    let data = (self.normalize)(raw)?;
                    if data != *raw {
                        let nk = cache_key(&data);
                        self.raw_keys.set(rkey.clone(), nk);
                        self.raw_keys.trim();
                    }
                    data
                };
                total += data.len();
                if total > IMAGE_REQUEST_BYTES {
                    return Err(format!(
                        "the request's images are larger than {} MiB",
                        IMAGE_REQUEST_BYTES >> 20
                    ));
                }
                seen.insert(source.clone(), data);
            }
            let data = seen.get(source.as_str()).expect("the source was just read").clone();
            if crate::vision_debug::is_reporting() {
                crate::vision_debug::push_data(data.clone());
            }
            out.push(data);
        }
        Ok(out)
    }

    /// The request's images, read under its policy and normalized, each source once. Called outside the request
    /// turn, so a slow source holds up only its own request. `read` in `vision.py`.
    pub fn read(
        &mut self,
        sources: &[String],
        allowed: Option<&ImageSources>,
    ) -> Result<Vec<Vec<u8>>, String> {
        let mut raw_by_source: HashMap<String, Vec<u8>> = HashMap::new();
        let mut raw_total = 0usize;
        for source in sources {
            if !raw_by_source.contains_key(source.as_str()) {
                let raw = (self.load_image)(source.as_str(), allowed)?;
                raw_total = raw_total.saturating_add(raw.len());
                if raw_total > IMAGE_REQUEST_BYTES {
                    return Err(format!(
                        "the request's images are larger than {} MiB",
                        IMAGE_REQUEST_BYTES >> 20
                    ));
                }
                raw_by_source.insert(source.clone(), raw);
            }
        }
        self.ingest_read_images(sources, &raw_by_source)
    }

    /// A video's bytes, read under the request's policy (VIDEO_MAX_BYTES at most). Decoding is the encoder's.
    /// `read_video` in `vision.py`.
    pub fn read_video(&mut self, source: &str, allowed: Option<&ImageSources>) -> Result<Vec<u8>, String> {
        (self.load_video)(source, allowed)
    }

    /// Encode a request's images (from read) into one embeddings file; return it and each image's token count.
    pub fn encode(&mut self, images: &[Vec<u8>]) -> Result<(Combined, Vec<Rows>), String> {
        let jobs: Vec<Job> = images
            .iter()
            .map(|data| ("image".to_string(), data.clone(), None))
            .collect();
        self.encode_media(&jobs)
    }

    /// Encode a request's images and videos — (kind, bytes, video options) in prompt order — into one embeddings
    /// file; return it and, per item, an image's token count or a video's VideoRows. `encode_media` in `vision.py`.
    pub fn encode_media(&mut self, jobs: &[Job]) -> Result<(Combined, Vec<Rows>), String> {
        let mut pins: Vec<String> = Vec::new();
        let gathered = self.gather(jobs, &mut pins, None);
        let result = match gathered {
            Ok(media) => match self.combine(jobs, &media) {
                Ok(combined) => {
                    let rows: Vec<Rows> = media.iter().map(|m| m.rows.clone()).collect();
                    Ok((combined, rows))
                }
                Err(e) => Err(e),
            },
            Err(e) => Err(e),
        };
        self.unpin(&pins); // the finally: the request is done with them whatever happened
        result
    }

    /// Put the rows `error` (the engine's refusal) asks for in the file; False when it asks for none this file lacks.
    /// `MediaFile.supply` in `media_file.py`: the engine dropped a request's conversation, so the media it still needs
    /// is gathered again — re-encoded or carried — and the file rewritten whole.
    pub fn supply(
        &mut self,
        mf: &mut MediaFile,
        jobs: &[Job],
        error: &str,
    ) -> Result<bool, String> {
        let need = match mf.places_to_supply(error) {
            None => return Ok(false),
            Some(need) => need,
        };
        let fresh = need.iter().filter(|i| !mf.with_rows.contains(i)).count();
        println!(
            "[server] media={} read again: {} (their conversation is gone)",
            jobs.len(),
            fresh
        );
        // An image whose bytes are still as they came has to be normalized: its key says so, and the bounded map may
        // have dropped it since.
        for ((kind, data, _), m) in jobs.iter().zip(mf.media.iter()) {
            if kind == "image" {
                let raw = cache_key(data);
                if raw != m.key {
                    self.raw_keys.set(raw, m.key.clone());
                }
            }
        }
        let mut pins: Vec<String> = Vec::new();
        let outcome: Result<bool, String> = match self.gather(jobs, &mut pins, Some(&need)) {
            Ok(media) => match self.ensure_workdir() {
                Ok(workdir) => match MediaFile::write(&media, &workdir) {
                    Ok(new_mf) => {
                        let _ = std::fs::remove_file(&mf.path); // the old file goes with the rewrite
                        mf.path = new_mf.path;
                        mf.media = new_mf.media;
                        mf.with_rows = new_mf.with_rows;
                        Ok(true)
                    }
                    Err(e) => Err(e.to_string()),
                },
                Err(e) => Err(e),
            },
            Err(e) => Err(e),
        };
        // the finally: the pins are released and the raw-key map trimmed, whatever happened — even for a large retry,
        // every key this request gathered is kept through it.
        self.unpin(&pins);
        self.raw_keys.trim();
        outcome
    }

    /// The request's pictures and videos; without bytes those the engine has read before, unless `need` has their
    /// place. `_gather` in `vision.py`.
    pub(super) fn gather(
        &mut self,
        jobs: &[Job],
        pins: &mut Vec<String>,
        need: Option<&HashSet<usize>>,
    ) -> Result<Vec<Media>, String> {
        let places: Vec<usize> = jobs
            .iter()
            .enumerate()
            .filter(|(_, (kind, _, _))| kind == "image")
            .map(|(i, _)| i)
            .collect();
        let image_data: Vec<Vec<u8>> = places.iter().map(|&i| jobs[i].1.clone()).collect();
        // `need` names jobs; the images get the positions of the places it names.
        let need_images: HashSet<usize> = places
            .iter()
            .enumerate()
            .filter(|&(_, &i)| need.map_or(false, |n| n.contains(&i)))
            .map(|(k, _)| k)
            .collect();
        let encoded = self.encode_pinned(&image_data, pins, &need_images)?;
        let mut images: HashMap<usize, Media> = places.iter().copied().zip(encoded).collect();
        let mut out: Vec<Media> = Vec::with_capacity(jobs.len());
        for (i, (kind, data, opts)) in jobs.iter().enumerate() {
            if kind == "image" {
                out.push(
                    images
                        .remove(&i)
                        .ok_or_else(|| "an image place was not encoded".to_string())?,
                );
            } else {
                out.push(self.encode_video(
                    data,
                    opts.as_ref(),
                    pins,
                    need.map_or(false, |n| n.contains(&i)),
                )?);
            }
        }
        Ok(out)
    }
}
