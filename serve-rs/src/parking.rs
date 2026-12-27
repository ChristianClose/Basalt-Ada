//! The books of the model cache: which models are parked in RAM, what each holds, and who goes
//! first.
//!
//! Mirrors `serve/parking.py`. A parked model is an engine process asleep (see `suspend.py`): its
//! VRAM is free, its RAM stays. The cache holds no memory itself; it decides what the budget
//! allows. Pure bookkeeping, so it is tested without an engine.
#![allow(dead_code)] // TODO(p4-router-service): the Router's park/evict flow is the consumer; it lands with p4-router-service.

/// Parked models with the MiB each holds, least recently used first, against one budget.
///
/// Python's `parking.ModelCache`. The Python key is any hashable object; the router parks by model
/// name, so `String` is the key here.
#[derive(Debug)]
pub struct ModelCache {
    /// The RAM budget the parked models share, in MiB. Python's `budget_mib` (a public attribute,
    /// assigned to directly — e.g. the tests shrink it to force an eviction).
    pub budget_mib: i64,
    /// The parked models and the MiB each holds, least recently used first (the back is the most
    /// recently used). Python's `_held` (`collections.OrderedDict`, insertion-ordered).
    held: Vec<(String, i64)>,
}

impl ModelCache {
    /// A cache against a `budget_mib` budget; Python's `ValueError` when it is under 1 MiB.
    pub fn new(budget_mib: i64) -> Result<Self, String> {
        if budget_mib < 1 {
            return Err("the model cache budget must be at least 1 MiB".to_string());
        }
        Ok(Self {
            budget_mib,
            held: Vec::new(),
        })
    }

    /// Whether `key` is parked. Python's `__contains__`.
    pub fn contains(&self, key: &str) -> bool {
        self.held.iter().any(|(held, _)| held == key)
    }

    /// How many models are parked. Python's `__len__`.
    pub fn len(&self) -> usize {
        self.held.len()
    }

    /// Whether nothing is parked — the usual companion to [`Self::len`].
    pub fn is_empty(&self) -> bool {
        self.held.is_empty()
    }

    /// The MiB the parked models hold between them. Python's `total_mib`.
    pub fn total_mib(&self) -> i64 {
        self.held.iter().map(|(_, mib)| *mib).sum()
    }

    /// The MiB `key` holds; None when it is not parked. Python's `held_mib` (a KeyError there).
    pub fn held_mib(&self, key: &str) -> Option<i64> {
        self.held
            .iter()
            .find(|(held, _)| held == key)
            .map(|(_, mib)| *mib)
    }

    /// The parked models, least recently used first. Python's `keys`.
    pub fn keys(&self) -> Vec<String> {
        self.held.iter().map(|(key, _)| key.clone()).collect()
    }

    /// The models to evict, least recently used first, so that `need_mib` more fits the budget; an
    /// empty list when it fits as it is; None when it cannot fit even with the cache empty. The
    /// cache is left untouched — the caller does the evicting. Python's `eviction_for`.
    pub fn eviction_for(&self, need_mib: i64) -> Option<Vec<String>> {
        if need_mib > self.budget_mib {
            return None;
        }
        let mut out = Vec::new();
        let mut total = self.total_mib();
        for (key, mib) in &self.held {
            if total + need_mib <= self.budget_mib {
                break;
            }
            out.push(key.clone());
            total -= *mib;
        }
        Some(out)
    }

    /// `key` is parked now, holding `mib`; it is the most recently used. Parking a key that is
    /// already there moves it to the most-recent end. Python's `add`.
    pub fn add(&mut self, key: &str, mib: i64) {
        self.held.retain(|(held, _)| held != key);
        self.held.push((key.to_string(), mib.max(0)));
    }

    /// `key` leaves the cache (woken or evicted); the MiB it held. None when it was not parked.
    /// Python's `take` (a KeyError there).
    pub fn take(&mut self, key: &str) -> Option<i64> {
        let position = self.held.iter().position(|(held, _)| held == key)?;
        Some(self.held.remove(position).1)
    }

    /// The models to evict, least recently used first, when the parked total exceeds the budget (a
    /// model held more than was estimated). Python's `over_budget`.
    pub fn over_budget(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut total = self.total_mib();
        for (key, mib) in &self.held {
            if total <= self.budget_mib {
                break;
            }
            out.push(key.clone());
            total -= *mib;
        }
        out
    }

    /// The model to evict when the machine's available RAM is under `floor_mib`: the least recently
    /// used one. None when RAM is fine, unreadable, or nothing is parked. Python's `short_of_ram`.
    pub fn short_of_ram(&self, available_mib: Option<i64>, floor_mib: i64) -> Option<String> {
        let available = available_mib?;
        if available >= floor_mib || self.held.is_empty() {
            return None;
        }
        self.held.first().map(|(key, _)| key.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_budget_below_one_mib_is_refused() {
        assert!(ModelCache::new(0).is_err());
        assert!(ModelCache::new(-5).is_err());
        assert!(ModelCache::new(1).is_ok());
    }

    #[test]
    fn what_fits_evicts_nothing() {
        let mut cache = ModelCache::new(1000).unwrap();
        cache.add("a", 400);
        assert_eq!(cache.eviction_for(600), Some(Vec::<String>::new()));
        assert_eq!(cache.total_mib(), 400);
    }

    #[test]
    fn the_least_recently_used_goes_first_and_only_as_many_as_needed() {
        let mut cache = ModelCache::new(1000).unwrap();
        for (key, mib) in [("a", 300), ("b", 300), ("c", 300)] {
            cache.add(key, mib);
        }
        assert_eq!(cache.eviction_for(200), Some(vec!["a".to_string()]));
        assert_eq!(
            cache.eviction_for(500),
            Some(vec!["a".to_string(), "b".to_string()])
        );
        assert_eq!(
            cache.eviction_for(1000),
            Some(vec!["a".to_string(), "b".to_string(), "c".to_string()])
        );
    }

    #[test]
    fn parking_again_makes_it_the_most_recent() {
        let mut cache = ModelCache::new(1000).unwrap();
        cache.add("a", 300);
        cache.add("b", 300);
        cache.add("a", 350);
        assert_eq!(cache.keys(), vec!["b".to_string(), "a".to_string()]);
        assert_eq!(cache.total_mib(), 650);
    }

    #[test]
    fn more_than_the_budget_never_fits() {
        let mut cache = ModelCache::new(1000).unwrap();
        cache.add("a", 100);
        assert_eq!(cache.eviction_for(1001), None);
        assert_eq!(cache.eviction_for(1000), Some(vec!["a".to_string()]));
    }

    #[test]
    fn taking_a_model_returns_what_it_held() {
        let mut cache = ModelCache::new(1000).unwrap();
        cache.add("a", 300);
        assert_eq!(cache.take("a"), Some(300));
        assert!(!cache.contains("a"));
        assert_eq!(cache.total_mib(), 0);
    }

    #[test]
    fn over_budget_names_the_oldest_until_it_fits() {
        let mut cache = ModelCache::new(1000).unwrap();
        for (key, mib) in [("a", 500), ("b", 500), ("c", 500)] {
            cache.add(key, mib);
        }
        assert_eq!(cache.over_budget(), vec!["a".to_string()]);
        cache.add("d", 900);
        assert_eq!(
            cache.over_budget(),
            vec!["a".to_string(), "b".to_string(), "c".to_string()]
        );
    }

    #[test]
    fn low_ram_names_the_oldest_only_when_it_is_low_and_known() {
        let mut cache = ModelCache::new(1000).unwrap();
        assert_eq!(cache.short_of_ram(Some(10), 100), None); // nothing parked
        cache.add("a", 300);
        cache.add("b", 300);
        assert_eq!(cache.short_of_ram(Some(99), 100), Some("a".to_string()));
        assert_eq!(cache.short_of_ram(Some(100), 100), None);
        assert_eq!(cache.short_of_ram(None, 100), None); // unreadable: nothing is guessed
    }
}