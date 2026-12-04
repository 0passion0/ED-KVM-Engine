//! HTTP gateway presentation layer (DTOs, shared AppState, and Axum routes).

pub mod dto;
pub mod routes;
pub mod state;

pub use routes::build_router;
pub use state::AppState;
