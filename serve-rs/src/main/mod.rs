#[allow(unused_imports)]
use super::*;

mod types;
mod boot_plan;
mod boot_start;
mod serve;
mod boot;
mod routes;
mod banner;
mod loader;
mod handlers;
mod pages;

#[allow(unused_imports)]
pub(crate) use types::*;
#[allow(unused_imports)]
pub(crate) use boot_plan::*;
#[allow(unused_imports)]
pub(crate) use boot_start::*;
#[allow(unused_imports)]
pub(crate) use serve::*;
#[allow(unused_imports)]
pub(crate) use boot::*;
#[allow(unused_imports)]
pub(crate) use routes::*;
#[allow(unused_imports)]
pub(crate) use banner::*;
#[allow(unused_imports)]
pub(crate) use loader::*;
#[allow(unused_imports)]
pub(crate) use handlers::*;
#[allow(unused_imports)]
pub(crate) use pages::*;

pub(crate) fn exit_with(code: i32) -> ! {
    logbuf::flush_srv_tee();
    std::process::exit(code);
}
