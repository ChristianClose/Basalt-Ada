#![recursion_limit = "1024"] // the openapi document is one large `json!` literal
mod anthropic;
mod config;
mod config_edit;
mod config_json;
mod config_text;
mod chat_template;
mod console;
mod deepseek41;
mod deepseek41_encoding;
mod difflib;
mod dialect;
mod docs_api;
mod doctor;
mod documents;
mod flag_table;
mod engine;
mod engine_batch;
mod engine_console;
mod engine_control;
mod engine_lines;
mod engine_run;
mod engine_slots;
mod engine_solo;
mod engine_stats;
mod ernie55;
mod errors;
mod flags;
mod frontend;
mod gemma4;
mod glm5next;
mod gpu_pool;
mod grammar;
mod handler_body;
mod handler_console;
mod handler_control;
mod handler_pages;
mod handler_raw;
mod handler_routes;
mod hy4flash;
mod image_source;
mod inkling2;
mod lazy;
mod lifeline;
mod live;
mod logbuf;
mod logit_bias;
mod loglevel;
mod logprobs;
mod markup;
mod media_file;
mod mistral5;
mod model_file;
mod monitor;
mod museglimmer;
mod nvml;
mod openai;
mod openapi;
mod output_parser;
mod parallel;
mod parking;
mod pool_load;
mod progress;
mod prometheus;
mod prompt;
mod qwen;
mod qwen4;
mod responses;
mod router;
mod security;
mod service_core;
mod service_finish;
mod service_load;
mod service_prompt;
mod service_raw;
mod service_run;
mod service_sleep;
mod service_status;
mod service_think;
mod service_turn;
mod service_unit;
mod start_checks;
mod startup;
mod structured;
mod suspend;
mod telemetry;
mod text;
mod tokenizer;
mod tool_calls;
mod totals;
mod ui_state;
mod vision;
mod vision_debug;
mod vram;

#[allow(unused_imports)]
use std::path::{Path, PathBuf};
#[allow(unused_imports)]
use std::sync::Arc;
#[allow(unused_imports)]
use axum::body::Body;
#[allow(unused_imports)]
use axum::extract::{DefaultBodyLimit, Request, State};
#[allow(unused_imports)]
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Uri};
#[allow(unused_imports)]
use axum::middleware::{self, Next};
#[allow(unused_imports)]
use axum::response::{IntoResponse, Response};
#[allow(unused_imports)]
use axum::routing::{get, post};
#[allow(unused_imports)]
use axum::{Json, Router};
#[allow(unused_imports)]
use clap::{CommandFactory, Parser};
#[allow(unused_imports)]
use serde_json::{json, Map, Value};

#[path = "main/mod.rs"]
mod app;
#[allow(unused_imports)]
pub(crate) use app::*;

#[tokio::main]
async fn main() {
    app::run_server().await;
}

#[cfg(test)]
#[path = "../test/test_main.rs"]
mod tests;
