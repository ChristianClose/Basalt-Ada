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
