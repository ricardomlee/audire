use crate::{AsrBackend, ModelDescriptor};
use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};
use tokio::sync::{Mutex, OwnedMutexGuard};

use super::ServerConfig;

#[derive(Clone)]
pub(super) struct AppState(Arc<SharedState>);

struct SharedState {
    backend: Arc<Mutex<Box<dyn AsrBackend>>>,
    descriptor: ModelDescriptor,
    queue_timeout: Duration,
    max_upload_bytes: usize,
    queued_requests: AtomicUsize,
    busy: AtomicBool,
    completed_requests: AtomicU64,
    failed_requests: AtomicU64,
}

pub(super) struct StatusSnapshot {
    pub(super) queued_requests: usize,
    pub(super) busy: bool,
    pub(super) completed_requests: u64,
    pub(super) failed_requests: u64,
}

impl AppState {
    pub(super) fn new(backend: Box<dyn AsrBackend>, config: &ServerConfig) -> Self {
        let descriptor = backend.descriptor().clone();
        Self(Arc::new(SharedState {
            backend: Arc::new(Mutex::new(backend)),
            descriptor,
            queue_timeout: config.queue_timeout,
            max_upload_bytes: config.max_upload_bytes,
            queued_requests: AtomicUsize::new(0),
            busy: AtomicBool::new(false),
            completed_requests: AtomicU64::new(0),
            failed_requests: AtomicU64::new(0),
        }))
    }

    pub(super) fn descriptor(&self) -> &ModelDescriptor {
        &self.0.descriptor
    }

    pub(super) fn queue_timeout(&self) -> Duration {
        self.0.queue_timeout
    }

    pub(super) fn max_upload_bytes(&self) -> usize {
        self.0.max_upload_bytes
    }

    pub(super) async fn acquire_backend(&self) -> Result<OwnedMutexGuard<Box<dyn AsrBackend>>, ()> {
        self.0.queued_requests.fetch_add(1, Ordering::Relaxed);
        let waiting = WaitingRequest(self.0.clone());
        let result =
            tokio::time::timeout(self.0.queue_timeout, self.0.backend.clone().lock_owned()).await;
        drop(waiting);
        result.map_err(|_| ())
    }

    pub(super) fn begin_inference(&self) -> InferenceGuard {
        self.0.busy.store(true, Ordering::Release);
        InferenceGuard(self.0.clone())
    }

    pub(super) fn record_completed(&self) {
        self.0.completed_requests.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn record_failed(&self) {
        self.0.failed_requests.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn status(&self) -> StatusSnapshot {
        StatusSnapshot {
            queued_requests: self.0.queued_requests.load(Ordering::Relaxed),
            busy: self.0.busy.load(Ordering::Acquire),
            completed_requests: self.0.completed_requests.load(Ordering::Relaxed),
            failed_requests: self.0.failed_requests.load(Ordering::Relaxed),
        }
    }
}

struct WaitingRequest(Arc<SharedState>);

impl Drop for WaitingRequest {
    fn drop(&mut self) {
        self.0.queued_requests.fetch_sub(1, Ordering::Relaxed);
    }
}

pub(super) struct InferenceGuard(Arc<SharedState>);

impl Drop for InferenceGuard {
    fn drop(&mut self) {
        self.0.busy.store(false, Ordering::Release);
    }
}
