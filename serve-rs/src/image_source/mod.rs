//! SSRF-safe image and video byte loading from data URLs, local allowlisted files, and HTTP(S) URLs.
#![allow(dead_code)]

#[allow(unused_imports)]
use std::io::Read as _;
#[allow(unused_imports)]
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs};
#[allow(unused_imports)]
use std::path::Path;
#[allow(unused_imports)]
use std::sync::LazyLock;
#[allow(unused_imports)]
use std::time::Duration;
#[allow(unused_imports)]
use base64::{engine::general_purpose::STANDARD, Engine as _};
#[allow(unused_imports)]
use regex::Regex;

mod policy;
mod local;
mod http;

#[allow(unused_imports)]
pub use policy::*;
#[allow(unused_imports)]
pub use local::*;
#[allow(unused_imports)]
pub use http::*;


#[cfg(test)]
#[path = "../../test/test_image_source.rs"]
mod tests;
