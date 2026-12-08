## 变更说明 / Summary

<!-- 请简述本次修改的背景、核心设计决策与影响范围 / Describe the context, design decisions, and scope. -->

## 变更类型 / Type of Change

- [ ] Rust 引擎核心原语 / Rust Core (`backend/src/core/`, `pipeline/`, `adapters/`)
- [ ] API 网关与协议 / Axum Gateway (`backend/src/api/`, `backend/src/main.rs`)
- [ ] 基准测试与本地模型服务 / Benchmarks & Local ONNX (`benchmarks/`, `README*.md`)

## 工程质量自检 / Engineering Checklist

- [ ] 已运行 `python3 scripts/audit_zero_lexicon.py`（0 违规）
- [ ] 已运行 `cargo fmt --check --manifest-path backend/Cargo.toml`
- [ ] 已运行 `cargo clippy --manifest-path backend/Cargo.toml --all-targets -- -D warnings`（零警告）
- [ ] 已运行 `cargo test --manifest-path backend/Cargo.toml`（含 94% 智力红线与 Precision=100% 集成测试）
- [ ] 确认未提交任何 `.env`、真实 API Key 或本地检查点快照（`data/`）
