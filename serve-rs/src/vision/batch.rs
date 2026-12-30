#[allow(unused_imports)]
use super::*;

impl Vision {
    /// Write a request's media into the file the engine reads: the engine-side manifest, or — the memory cache's
    /// request — the concatenated publish bytes, or the in-engine manifest naming the engine's handles. `_combine`.
    pub(super) fn combine(&mut self, _jobs: &[Job], media: &[Media]) -> Result<Combined, String> {
        if !self.media_cache {
            // `jobs` rides along for `supply`, whose half lands with the engine-management port; the file itself
            // needs only the media.
            let workdir = self.ensure_workdir()?;
            let mf = MediaFile::write(media, &workdir).map_err(|e| e.to_string())?;
            return Ok(Combined::File(mf));
        }
        let blobs: Vec<Vec<u8>> = media
            .iter()
            .map(|m| m.blob.clone().unwrap_or_default())
            .collect();
        let mut handles: Vec<Option<String>> = Vec::new();
        if self.in_engine {
            // Each media's engine handle, for the ones whose verified bytes are retained. Python matches by the
            // blob's identity, which holds because a carried blob IS the retained verified blob; the key names the
            // same pairing.
            let media_handles = self.media_handles.lock().unwrap();
            for m in media {
                handles.push(match self.verified_blobs.contains_key(&m.key) {
                    true => media_handles.get(&m.key).cloned(),
                    false => None,
                });
            }
        }
        let all_handles = !handles.is_empty() && handles.iter().all(|h| h.is_some());
        let workdir = self.ensure_workdir()?;
        let combined =
            workdir.join(format!("req-{}.sve", &uuid::Uuid::new_v4().simple().to_string()[..12]));
        let written = (|| -> std::io::Result<()> {
            let mut f = std::fs::File::create(&combined)?;
            if all_handles {
                let joined = handles
                    .iter()
                    .map(|h| h.as_deref().unwrap_or(""))
                    .collect::<Vec<_>>()
                    .join("\n");
                f.write_all(format!("SVM1\n{joined}\n").as_bytes())?;
            } else {
                for blob in &blobs {
                    f.write_all(blob)?;
                }
            }
            Ok(())
        })();
        if let Err(e) = written {
            let _ = std::fs::remove_file(&combined);
            return Err(e.to_string());
        }
        if all_handles {
            // Other in-flight requests may still own manifests; each can retry independently.
            let stale: Vec<String> = handles.iter().filter_map(|h| h.clone()).collect();
            let media_handles = Arc::clone(&self.media_handles);
            let invalidate: Box<dyn Fn() + Send + Sync> = Box::new(move || {
                media_handles
                    .lock()
                    .unwrap()
                    .retain(|_, handle| !stale.contains(handle));
            });
            return Ok(Combined::Manifest(MediaManifest {
                path: combined,
                blobs,
                invalidate,
            }));
        }
        Ok(Combined::Path(combined))
    }

    /// The images encoded with their pins taken, one failure noting the image that produced none. `_encode_pinned`.
    /// The engine path (`--vision dynamic`) batches every cache-missed image into one ENC instead — see
    /// `encode_pinned_batch`.
    pub(super) fn encode_pinned(
        &mut self,
        images: &[Vec<u8>],
        pins: &mut Vec<String>,
        need: &HashSet<usize>,
    ) -> Result<Vec<Media>, String> {
        if self.in_engine {
            return self.encode_pinned_batch(images, pins, need);
        }
        let mut out: Vec<Media> = Vec::with_capacity(images.len());
        for (i, data) in images.iter().enumerate() {
            match self.encode_one(data, pins, need.contains(&i)) {
                Ok(media) => out.push(media),
                Err(e) => {
                    crate::vision_debug::note(None);
                    return Err(e);
                }
            }
        }
        Ok(out)
    }

    /// Every image whose rows the request has to carry and that is not cached goes to the engine in one ENC, so it
    /// borrows its slots once: the images the engine has read go by name, the cached ones are carried, and the rest
    /// are normalized, written under names of this attempt and encoded in a single batch. The engine path's
    /// `_encode_pinned` in `vision.py`.
    pub(super) fn encode_pinned_batch(
        &mut self,
        images: &[Vec<u8>],
        pins: &mut Vec<String>,
        need: &HashSet<usize>,
    ) -> Result<Vec<Media>, String> {
        let mut keys: Vec<Option<String>> = Vec::with_capacity(images.len());
        let mut datas: HashMap<String, Vec<u8>> = HashMap::new();
        let mut parsed: HashMap<String, crate::vision_debug::ImageInfo> = HashMap::new();
        let mut named: HashMap<usize, Media> = HashMap::new();
        let mut results: HashMap<String, Media> = HashMap::new();
        let rkeys: Vec<String> = images.iter().map(|d| cache_key(d)).collect();
        let mut need_norm: Vec<(usize, Vec<u8>, String)> = Vec::new();
        for (i, (data, rkey)) in images.iter().zip(&rkeys).enumerate() {
            let nkey = self.raw_keys.get(rkey).map(str::to_string);
            let target = nkey.clone().unwrap_or_else(|| rkey.clone());
            if let Some(known) = self.named(&target, need.contains(&i)) {
                keys.push(Some(known.key.clone()));
                named.insert(i, known);
                continue;
            }
            let nkey = match nkey {
                None => {
                    keys.push(Some(rkey.clone()));
                    datas.insert(rkey.clone(), data.clone());
                    self.pin(rkey, pins);
                    continue;
                }
                Some(nk) => nk,
            };
            // read() left these bytes as they came, so only the cached answer can stand for them: it is read here,
            // as on the sidecar path. Without it the image is normalized again, never encoded as it came.
            if !results.contains_key(&nkey) {
                if let Some(blob) = self.read_verified(&nkey) {
                    results.insert(
                        nkey.clone(),
                        self.carried(&nkey, blob)
                            .ok_or_else(|| "the cached answer vanished".to_string())?,
                    );
                }
            }
            if results.contains_key(&nkey) {
                keys.push(Some(nkey.clone()));
                self.pin(&nkey, pins);
            } else {
                keys.push(None);
                need_norm.push((i, data.clone(), rkey.clone()));
            }
        }
        // normalize outside the cache lock, then key and pin the normalized bytes
        let mut normalized: Vec<(usize, String, Vec<u8>)> = Vec::with_capacity(need_norm.len());
        for (i, data, rkey) in &need_norm {
            let normed = (self.normalize)(data)?;
            normalized.push((*i, rkey.clone(), normed));
        }
        for (i, rkey, data) in &normalized {
            let key = cache_key(data);
            self.raw_keys.set(rkey.clone(), key.clone());
            keys[*i] = Some(key.clone());
            datas.insert(key.clone(), data.clone());
            self.pin(&key, pins);
        }
        // the deduplicated keys of everything not sent by name, in first-use order, as `dict.fromkeys`
        let mut dedup: Vec<String> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for (i, k) in keys.iter().enumerate() {
            if named.contains_key(&i) {
                continue;
            }
            if let Some(k) = k {
                if seen.insert(k.clone()) {
                    dedup.push(k.clone());
                }
            }
        }
        let mut encode_todo: Vec<String> = Vec::new();
        for k in &dedup {
            if results.contains_key(k) {
                continue;
            }
            match self.read_verified(k) {
                None => encode_todo.push(k.clone()),
                Some(blob) => {
                    results.insert(
                        k.clone(),
                        self.carried(k, blob)
                            .ok_or_else(|| "the cached answer vanished".to_string())?,
                    );
                }
            }
        }
        if encode_todo.is_empty() {
            crate::vision_debug::record_batch(&keys, &media_hits(&named), &media_hits_of(&results), &parsed);
            return Ok(batch_answer(&keys, &named, &results)?);
        }
        // per attempt, as on the sidecar path: the engine holds an image while it reads it
        let tag = uuid::Uuid::new_v4().simple().to_string()[..8].to_string();
        let directory = self.ensure_workdir()?;
        let jobs: Vec<(PathBuf, PathBuf)> = encode_todo
            .iter()
            .map(|k| {
                (
                    directory.join(format!("{k}-{tag}.img")),
                    directory.join(format!("{k}-{tag}.part")),
                )
            })
            .collect();
        let outcome: Result<(), String> = (|| {
            for ((img, _), k) in jobs.iter().zip(&encode_todo) {
                std::fs::write(img, datas.get(k).unwrap_or_else(|| panic!("job key {k} has bytes")))
                    .map_err(|e| e.to_string())?;
            }
            let register = self.media_cache && self.engine.as_ref().map_or(false, |e| e.registers_media());
            let lines = match self.engine.as_mut() {
                Some(engine) => engine.encode_images(&jobs, register),
                None => Err("the engine is not attached".to_string()),
            };
            let lines = lines?;
            for ((k, (_, part)), line) in encode_todo.iter().zip(&jobs).zip(&lines) {
                let info = crate::vision_debug::encoded(line);
                let out = directory.join(format!("{k}.sve"));
                std::fs::rename(part, &out).map_err(|e| e.to_string())?; // published whole
                let (blob, _) = self
                    .remember(k, &out, info.tokens, info.fit)
                    .map_err(|e| e.to_string())?;
                results.insert(
                    k.clone(),
                    self.carried(k, blob)
                        .ok_or_else(|| "the encoded image vanished from the cache".to_string())?,
                );
                parsed.insert(k.clone(), info);
                let handle = line
                    .split_whitespace()
                    .find(|w| w.starts_with("media="))
                    .map(|w| w[6..].to_string());
                if register {
                    if let Some(handle) = handle {
                        self.media_handles.lock().unwrap().insert(k.clone(), handle);
                    }
                }
            }
            Ok(())
        })();
        // the finally: the scratch files go and the batch is recorded whatever happened
        for (img, part) in &jobs {
            let _ = std::fs::remove_file(img);
            let _ = std::fs::remove_file(part);
        }
        crate::vision_debug::record_batch(&keys, &media_hits(&named), &media_hits_of(&results), &parsed);
        outcome?;
        Ok(batch_answer(&keys, &named, &results)?)
    }

    /// One picture: named by the rows the engine read, carried from the cache when its bytes verify, or encoded and
    /// published. `_encode_one` in `vision.py`.
    pub(super) fn encode_one(
        &mut self,
        data: &[u8],
        pins: &mut Vec<String>,
        needed: bool,
    ) -> Result<Media, String> {
        let rkey = cache_key(data);
        let nkey = self.raw_keys.get(&rkey).map(str::to_string);
        let target = nkey.clone().unwrap_or_else(|| rkey.clone());
        if let Some(named) = self.named(&target, needed) {
            let (tokens, fit) = media_tokens(&named);
            crate::vision_debug::hit(tokens, fit);
            return Ok(named);
        }
        if let Some(nk) = &nkey {
            if let Some(blob) = self.read_verified(nk) {
                self.pin(nk, pins);
                let carried = self
                    .carried(nk, blob)
                    .ok_or_else(|| "the cached answer vanished".to_string())?;
                let (tokens, fit) = media_tokens(&carried);
                crate::vision_debug::hit(tokens, fit);
                return Ok(carried);
            }
        }
        let (data, key) = if nkey.is_some() {
            let data = (self.normalize)(data)?;
            let key = cache_key(&data);
            (data, key)
        } else {
            (data.to_vec(), rkey.clone())
        };
        self.pin(&key, pins);
        if let Some(blob) = self.read_verified(&key) {
            let carried = self
                .carried(&key, blob)
                .ok_or_else(|| "the cached answer vanished".to_string())?;
            let (tokens, fit) = media_tokens(&carried);
            crate::vision_debug::hit(tokens, fit);
            return Ok(carried);
        }
        // the image and the encoder's answer are written under names of this attempt: the encoder holds the image
        // while it reads it, so a second attempt at the same image must not write under that open handle
        let tag = uuid::Uuid::new_v4().simple().to_string()[..8].to_string();
        let directory = self.ensure_workdir()?;
        let img = directory.join(format!("{key}-{tag}.img"));
        let part = directory.join(format!("{key}-{tag}.part"));
        let out = directory.join(format!("{key}.sve"));
        std::fs::write(&img, &data).map_err(|e| e.to_string())?;
        let line = (self.enc)(&img, &part);
        let _ = std::fs::remove_file(&img); // also when the pipe is gone
        let line = line?;
        if !line.starts_with("OK") {
            let _ = std::fs::remove_file(&part);
            let detail = if line.starts_with("ERR") {
                line.get(4..).unwrap_or("")
            } else {
                "the vision encoder stopped"
            };
            return Err(format!("the image could not be read: {detail}"));
        }
        std::fs::rename(&part, &out).map_err(|e| e.to_string())?; // published whole: a reader never sees half of it
        let info = crate::vision_debug::encoded(&line);
        let (blob, _) = self
            .remember(&key, &out, info.tokens, info.fit)
            .map_err(|e| e.to_string())?;
        crate::vision_debug::note(Some(info));
        self.carried(&key, blob)
            .ok_or_else(|| "the encoded image vanished from the cache".to_string())
    }

    /// One video through ENCV, cached by its bytes and the sampling asked for. `_encode_video` in `vision.py`.
    pub(super) fn encode_video(
        &mut self,
        data: &[u8],
        opts: Option<&BTreeMap<String, Value>>,
        pins: &mut Vec<String>,
        needed: bool,
    ) -> Result<Media, String> {
        let empty = BTreeMap::new();
        let words = video_words(opts.unwrap_or(&empty));
        // Hashed in place, without copying the entire clip on each follow-up turn.
        let mut hasher = Sha256::new();
        hasher.update(data);
        hasher.update([0u8]); // the separator that keeps a video's key apart from an image's
        hasher.update(words.as_bytes());
        let mut digest_hex = String::with_capacity(64);
        for b in hasher.finalize() {
            digest_hex.push_str(&format!("{b:02x}"));
        }
        let key = format!("v-{}", &digest_hex[..32]);
        if let Some(named) = self.named(&key, needed) {
            return Ok(named);
        }
        self.pin(&key, pins);
        if let Some(blob) = self.read_verified(&key) {
            if self.videos.contains_key(&key) {
                return self
                    .carried(&key, blob)
                    .ok_or_else(|| "the cached video vanished".to_string());
            }
        }
        let tag = uuid::Uuid::new_v4().simple().to_string()[..8].to_string();
        let directory = self.ensure_workdir()?;
        let vid = directory.join(format!("{key}-{tag}.vid"));
        let part = directory.join(format!("{key}-{tag}.part"));
        let out = directory.join(format!("{key}.sve"));
        std::fs::write(&vid, data).map_err(|e| e.to_string())?;
        let line = if self.in_engine {
            // ENCV over the engine's own pipe: the engine borrows its slots once for the video's groups.
            match self.engine.as_mut() {
                Some(engine) => engine.encode_video(&vid, &part, &words),
                None => Err("the engine is not attached".to_string()),
            }
        } else {
            (self.encv)(&vid, &part, &words)
        };
        let _ = std::fs::remove_file(&vid);
        let line = line?;
        if !line.starts_with("OK") {
            let _ = std::fs::remove_file(&part);
            let detail = if line.starts_with("ERR") {
                line.get(4..).unwrap_or("")
            } else {
                "the vision encoder stopped"
            };
            return Err(format!("the video could not be read: {detail}"));
        }
        std::fs::rename(&part, &out).map_err(|e| e.to_string())?; // published whole
        let rows = crate::media_file::video_rows(&line);
        self.videos.insert(key.clone(), rows.clone());
        let (blob, _) = self
            .remember(&key, &out, rows.groups * rows.rows, None)
            .map_err(|e| e.to_string())?;
        self.carried(&key, blob)
            .ok_or_else(|| "the encoded video vanished from the cache".to_string())
    }
}
