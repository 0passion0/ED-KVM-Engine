//! External Dynamical KV Manifold Engine (ED-KVM) library crate.
//!
//! Organizes the architecture cleanly via Hexagonal Ports & Adapters:
//! - `domain`: Pure value objects, DTOs, invariants, and typed errors.
//! - `core`: Zero-I/O numerical primitives (FHRR, TTT fast weights, Cellular Sheaf, CRC/OCRC).
//! - `ports`: Dependency-inversion traits for Oracle LLMs, Local SLMs, and persistence.
//! - `adapters`: Concrete HTTP Oracle/SLM clients and atomic checkpoint filesystem store.
//! - `pipeline`: 5-stage query orchestration, Dual-Track decoder, parser, and intelligence judge.
//! - `benchmarks`: 64-case adversarial red line, custom QA generalization, and 100+10 precision suites.
//! - `api`: Axum OpenAI-compatible proxy and observability control plane.

pub mod adapters;
pub mod api;
pub mod benchmarks;
pub mod core;
pub mod domain;
pub mod pipeline;
pub mod ports;
