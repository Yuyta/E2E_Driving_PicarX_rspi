//! PC から離れた部屋を Pi だけで測る機能（`crate::survey`）の HTTP の窓口。
//!
//! - `GET /api/survey` 測っている様子と、PC がまだ受け取っていない記録の一覧
//! - `POST /api/survey/start` `{"places": [{"id": "p001", "name": "台所"}], "spots": 6}`
//! - `POST /api/survey/stop` 途中でやめる（写した分は残す）
//! - `GET /api/survey/{id}` 記録の `survey.json`
//! - `GET /api/survey/{id}/{file}` 記録の画像
//! - `DELETE /api/survey/{id}?sha256=<PC が確かめた survey.json のハッシュ>`

use crate::api::handlers::AppState;
use crate::api::models::ApiResponse;
use crate::survey::{Plan, RemoveError};
use axum::{
    Json,
    body::Bytes,
    extract::{Path, Query, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use serde::Deserialize;
use std::sync::Arc;

fn error(status: StatusCode, message: impl Into<String>) -> Response {
    (status, Json(ApiResponse::err(message.into()))).into_response()
}

fn failed(message: String) -> Response {
    error(StatusCode::INTERNAL_SERVER_ERROR, message)
}

fn not_found() -> Response {
    error(StatusCode::NOT_FOUND, "その記録はありません")
}

/// SD カードの読み書きで、ほかの要求の処理を止めない
async fn on_worker<T: Send + 'static>(
    state: &Arc<AppState>,
    work: impl FnOnce(&Arc<AppState>) -> T + Send + 'static,
) -> Result<T, String> {
    let state = Arc::clone(state);
    tokio::task::spawn_blocking(move || work(&state))
        .await
        .map_err(|e| e.to_string())
}

async fn current_status(state: &Arc<AppState>) -> Response {
    match on_worker(state, |s| s.survey.status()).await {
        Ok(status) => Json(status).into_response(),
        Err(message) => failed(message),
    }
}

pub async fn status_handler(State(state): State<Arc<AppState>>) -> Response {
    current_status(&state).await
}

pub async fn start_handler(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let plan: Plan = match serde_json::from_slice(&body) {
        Ok(plan) => plan,
        Err(e) => {
            let message = format!("本文の形式が違います: {e}");
            return error(StatusCode::BAD_REQUEST, message);
        }
    };
    if let Err(message) = plan.check() {
        return error(StatusCode::BAD_REQUEST, message);
    }
    match on_worker(&state, move |s| s.survey.start(s, plan)).await {
        Ok(Ok(())) => current_status(&state).await,
        Ok(Err(message)) => error(StatusCode::CONFLICT, message),
        Err(message) => failed(message),
    }
}

pub async fn stop_handler(State(state): State<Arc<AppState>>) -> Response {
    match on_worker(&state, |s| s.survey.stop()).await {
        Ok(()) => current_status(&state).await,
        Err(message) => failed(message),
    }
}

pub async fn manifest_handler(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Response {
    match on_worker(&state, move |s| s.survey.read_manifest(&id)).await {
        Ok(Some(bytes)) => ([(header::CONTENT_TYPE, "application/json")], bytes).into_response(),
        Ok(None) => not_found(),
        Err(message) => failed(message),
    }
}

pub async fn image_handler(
    State(state): State<Arc<AppState>>,
    Path((id, file)): Path<(String, String)>,
) -> Response {
    match on_worker(&state, move |s| s.survey.read_image(&id, &file)).await {
        Ok(Some(bytes)) => ([(header::CONTENT_TYPE, "image/jpeg")], bytes).into_response(),
        Ok(None) => not_found(),
        Err(message) => failed(message),
    }
}

#[derive(Debug, Deserialize)]
pub struct RemoveQuery {
    pub sha256: String,
}

pub async fn remove_handler(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Query(query): Query<RemoveQuery>,
) -> Response {
    match on_worker(&state, move |s| s.survey.remove(&id, &query.sha256)).await {
        Ok(Ok(())) => (StatusCode::OK, Json(ApiResponse::ok())).into_response(),
        Ok(Err(RemoveError::NotFound)) => not_found(),
        Ok(Err(RemoveError::Refused(message))) => error(StatusCode::CONFLICT, message),
        Ok(Err(RemoveError::Io(message))) => failed(message),
        Err(message) => failed(message),
    }
}
