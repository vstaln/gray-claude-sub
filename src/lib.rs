//! Library target for `gray-claude-sub`: the protocol-1.2 sidecar plugin
//! (`claude-sub` binary) for Gray's plugin system.

pub mod accounts;
pub mod catalog;
pub mod chat;
pub mod gate;
pub mod job;
pub mod keepalive;
pub mod live;
pub mod manifest;
pub mod mcp;
pub mod models;
pub mod relay;
pub mod session;
pub mod settings;
pub mod setup;
pub mod usage;
