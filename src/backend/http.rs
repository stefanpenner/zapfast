//! Async HTTP/2 [`HttpClient`] implementation backed by `reqwest`.
//!
//! Replaces the blocking HTTP/1.1 `ureq` client for WhatsApp media transfers
//! and API requests so concurrent attachment downloads multiplex over pooled
//! HTTP/2 connections without tying up blocking threads during network I/O.

use std::future::Future;
use std::io::Read as _;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use reqwest::header::{CONTENT_LENGTH, HeaderMap, HeaderName, HeaderValue};
use whatsapp_rust::wacore::net::{
    AsyncHttpBody, AsyncStreamingHttpResponse, HttpClient, HttpError, HttpRequest, HttpResponse,
    StreamingHttpResponse, UploadBody,
};
use whatsapp_rust::wacore::runtime::BoxFuture;

/// Default per-response transport cap (2 GiB), matching `UreqHttpClient`.
pub(crate) const DEFAULT_MAX_BODY_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Ceiling on a non-2xx diagnostic body, matching `UreqHttpClient`.
const ERROR_BODY_CAP: u64 = 64 * 1024;

/// Connect timeout budget (including TLS/proxy negotiation) without imposing
/// a whole-transfer deadline on large media downloads.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum idle connections retained per CDN/API host.
const POOL_MAX_IDLE_PER_HOST: usize = 8;

/// Idle connection keep-alive window in the pool.
const POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(90);

/// Chunk size used when streaming synchronous upload bodies into `reqwest`.
const UPLOAD_CHUNK_BYTES: usize = 64 * 1024;

#[derive(Debug)]
enum ReqwestHttpError {
    UnsupportedMethod(String),
    StreamingUnsupportedMethod(String),
    UploadStreamingUnsupportedMethod(String),
    InvalidHeader(String),
    BodyTooLarge(u64),
    NoRuntime,
    Reqwest(reqwest::Error),
    Join(tokio::task::JoinError),
}

impl std::fmt::Display for ReqwestHttpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedMethod(method) => write!(f, "Unsupported HTTP method: {method}"),
            Self::StreamingUnsupportedMethod(method) => {
                write!(f, "Streaming only supports GET, got: {method}")
            }
            Self::UploadStreamingUnsupportedMethod(method) => {
                write!(f, "Upload streaming only supports POST, got: {method}")
            }
            Self::InvalidHeader(message) => write!(f, "Invalid HTTP header: {message}"),
            Self::BodyTooLarge(limit) => write!(f, "HTTP response exceeded {limit} bytes"),
            Self::NoRuntime => write!(f, "No Tokio runtime available for HTTP transfer"),
            Self::Reqwest(err) => write!(f, "{err}"),
            Self::Join(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for ReqwestHttpError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Reqwest(err) => Some(err),
            Self::Join(err) => Some(err),
            _ => None,
        }
    }
}

impl From<ReqwestHttpError> for HttpError {
    fn from(error: ReqwestHttpError) -> Self {
        match &error {
            ReqwestHttpError::Reqwest(err) if err.is_timeout() => Self::timeout(error),
            _ => Self::adapter(error),
        }
    }
}

/// Async HTTP/2 [`HttpClient`] for `whatsapp-rust`.
#[derive(Clone, Debug)]
pub(crate) struct ReqwestHttpClient {
    client: reqwest::Client,
    max_body_bytes: u64,
    runtime: Option<tokio::runtime::Handle>,
}

impl ReqwestHttpClient {
    /// Builds a pooled HTTP/2 client using the configured Settings proxy (or
    /// environment proxy variables when no Settings proxy is configured).
    pub(crate) fn new() -> Result<Self, reqwest::Error> {
        Self::with_proxy(crate::proxy::reqwest_proxy())
    }

    /// Builds a pooled HTTP/2 client with an explicit optional proxy.
    ///
    /// When `proxy` is `Some`, environment proxy lookup is disabled so the
    /// explicit proxy takes precedence (matching `proxy::ureq_proxy`).
    pub(crate) fn with_proxy(proxy: Option<reqwest::Proxy>) -> Result<Self, reqwest::Error> {
        crate::proxy::https_ready();
        let mut builder = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(CONNECT_TIMEOUT)
            .pool_max_idle_per_host(POOL_MAX_IDLE_PER_HOST)
            .pool_idle_timeout(POOL_IDLE_TIMEOUT)
            .tcp_nodelay(true)
            .http2_adaptive_window(true);
        if let Some(proxy) = proxy {
            builder = builder.no_proxy().proxy(proxy);
        }
        let client = builder.build()?;
        Ok(Self {
            client,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            runtime: tokio::runtime::Handle::try_current().ok(),
        })
    }

    #[cfg(test)]
    fn with_max_body_bytes(mut self, max_body_bytes: u64) -> Self {
        self.max_body_bytes = max_body_bytes;
        self
    }

    fn runtime_handle(&self) -> Result<tokio::runtime::Handle, HttpError> {
        self.runtime
            .clone()
            .or_else(|| tokio::runtime::Handle::try_current().ok())
            .ok_or_else(|| ReqwestHttpError::NoRuntime.into())
    }
}

fn build_headers(request: &HttpRequest) -> Result<HeaderMap, ReqwestHttpError> {
    let mut headers = HeaderMap::with_capacity(request.headers.len());
    for (key, value) in &request.headers {
        let name = HeaderName::from_bytes(key.as_bytes())
            .map_err(|err| ReqwestHttpError::InvalidHeader(err.to_string()))?;
        let val = HeaderValue::from_str(value)
            .map_err(|err| ReqwestHttpError::InvalidHeader(err.to_string()))?;
        headers.append(name, val);
    }
    Ok(headers)
}

async fn read_buffered_body(
    mut response: reqwest::Response,
    max_body_bytes: u64,
) -> Result<Vec<u8>, ReqwestHttpError> {
    if response.status().is_success() {
        let mut body = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(ReqwestHttpError::Reqwest)? {
            let next_len = (body.len() as u64).saturating_add(chunk.len() as u64);
            if next_len > max_body_bytes {
                return Err(ReqwestHttpError::BodyTooLarge(max_body_bytes));
            }
            body.extend_from_slice(&chunk);
        }
        return Ok(body);
    }

    // Non-2xx bodies are diagnostic: cap them and preserve partial bytes so
    // the caller always gets the HTTP status code for retry/auth decisions.
    let cap = max_body_bytes.min(ERROR_BODY_CAP) as usize;
    let mut body = Vec::new();
    while body.len() < cap {
        match response.chunk().await {
            Ok(Some(chunk)) => {
                let take = chunk.len().min(cap - body.len());
                body.extend_from_slice(&chunk[..take]);
            }
            Ok(None) | Err(_) => break,
        }
    }
    Ok(body)
}

type ChunkFuture = Pin<
    Box<dyn Future<Output = (reqwest::Response, Result<Option<Vec<u8>>, reqwest::Error>)> + Send>,
>;

enum AsyncBodyState {
    Idle(Option<reqwest::Response>),
    Reading(ChunkFuture),
    Done,
}

/// Pull-based [`futures_io::AsyncRead`] adapter over a streaming [`reqwest::Response`].
struct ReqwestAsyncBody {
    state: AsyncBodyState,
    buf: Vec<u8>,
    pos: usize,
    remaining: u64,
}

impl ReqwestAsyncBody {
    fn new(response: reqwest::Response, max_body_bytes: u64) -> Self {
        Self {
            state: AsyncBodyState::Idle(Some(response)),
            buf: Vec::new(),
            pos: 0,
            remaining: max_body_bytes,
        }
    }
}

impl futures_io::AsyncRead for ReqwestAsyncBody {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        dst: &mut [u8],
    ) -> Poll<std::io::Result<usize>> {
        if self.pos < self.buf.len() {
            let avail = self.buf.len() - self.pos;
            let n = avail.min(dst.len());
            dst[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
            self.pos += n;
            if self.pos == self.buf.len() {
                self.buf.clear();
                self.pos = 0;
            }
            return Poll::Ready(Ok(n));
        }

        if self.remaining == 0 {
            self.state = AsyncBodyState::Done;
            return Poll::Ready(Ok(0));
        }

        if dst.is_empty() {
            return Poll::Ready(Ok(0));
        }

        loop {
            match &mut self.state {
                AsyncBodyState::Done => return Poll::Ready(Ok(0)),
                AsyncBodyState::Idle(response) => {
                    let Some(mut response) = response.take() else {
                        self.state = AsyncBodyState::Done;
                        return Poll::Ready(Ok(0));
                    };
                    let fut = Box::pin(async move {
                        let res = response
                            .chunk()
                            .await
                            .map(|opt| opt.map(|bytes| bytes.to_vec()));
                        (response, res)
                    });
                    self.state = AsyncBodyState::Reading(fut);
                }
                AsyncBodyState::Reading(fut) => match fut.as_mut().poll(cx) {
                    Poll::Pending => return Poll::Pending,
                    Poll::Ready((response, Ok(Some(mut chunk)))) => {
                        if chunk.is_empty() {
                            self.state = AsyncBodyState::Idle(Some(response));
                            continue;
                        }
                        self.state = AsyncBodyState::Idle(Some(response));
                        let allowed = (chunk.len() as u64).min(self.remaining) as usize;
                        self.remaining -= allowed as u64;
                        let n = allowed.min(dst.len());
                        dst[..n].copy_from_slice(&chunk[..n]);
                        if n < allowed {
                            chunk.truncate(allowed);
                            self.buf = chunk;
                            self.pos = n;
                        }
                        return Poll::Ready(Ok(n));
                    }
                    Poll::Ready((_response, Ok(None))) => {
                        self.state = AsyncBodyState::Done;
                        return Poll::Ready(Ok(0));
                    }
                    Poll::Ready((_response, Err(err))) => {
                        self.state = AsyncBodyState::Done;
                        let kind = if err.is_timeout() {
                            std::io::ErrorKind::TimedOut
                        } else {
                            std::io::ErrorKind::Other
                        };
                        return Poll::Ready(Err(std::io::Error::new(kind, err)));
                    }
                },
            }
        }
    }
}

/// Synchronous [`std::io::Read`] adapter over a streaming [`reqwest::Response`],
/// driven from inside a blocking worker thread.
struct ReqwestSyncBody {
    handle: tokio::runtime::Handle,
    response: Option<reqwest::Response>,
    buf: Vec<u8>,
    pos: usize,
    remaining: u64,
}

impl std::io::Read for ReqwestSyncBody {
    fn read(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
        if self.pos < self.buf.len() {
            let avail = self.buf.len() - self.pos;
            let n = avail.min(dst.len());
            dst[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
            self.pos += n;
            if self.pos == self.buf.len() {
                self.buf.clear();
                self.pos = 0;
            }
            return Ok(n);
        }

        if self.remaining == 0 || dst.is_empty() {
            if self.remaining == 0 {
                self.response = None;
            }
            return Ok(0);
        }

        loop {
            let Some(response) = self.response.as_mut() else {
                return Ok(0);
            };
            match self.handle.block_on(response.chunk()) {
                Ok(Some(chunk)) if chunk.is_empty() => continue,
                Ok(Some(chunk)) => {
                    let allowed = (chunk.len() as u64).min(self.remaining) as usize;
                    self.remaining -= allowed as u64;
                    let n = allowed.min(dst.len());
                    dst[..n].copy_from_slice(&chunk[..n]);
                    if n < allowed {
                        self.buf = chunk[n..allowed].to_vec();
                        self.pos = 0;
                    }
                    return Ok(n);
                }
                Ok(None) => {
                    self.response = None;
                    return Ok(0);
                }
                Err(err) => {
                    self.response = None;
                    let kind = if err.is_timeout() {
                        std::io::ErrorKind::TimedOut
                    } else {
                        std::io::ErrorKind::Other
                    };
                    return Err(std::io::Error::new(kind, err));
                }
            }
        }
    }
}

struct UploadChunkStream {
    rx: tokio::sync::mpsc::Receiver<std::io::Result<Vec<u8>>>,
}

impl futures_core::Stream for UploadChunkStream {
    type Item = std::io::Result<Vec<u8>>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

#[whatsapp_rust::async_trait]
impl HttpClient for ReqwestHttpClient {
    async fn execute(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
        let headers = build_headers(&request)?;
        let builder = match request.method.as_str() {
            "GET" => self.client.get(&request.url).headers(headers),
            "POST" => {
                let mut builder = self.client.post(&request.url).headers(headers);
                if let Some(body) = request.body {
                    builder = builder.body(body);
                }
                builder
            }
            method => {
                return Err(ReqwestHttpError::UnsupportedMethod(method.to_owned()).into());
            }
        };

        let response = builder.send().await.map_err(ReqwestHttpError::Reqwest)?;
        let status_code = response.status().as_u16();
        let body = read_buffered_body(response, self.max_body_bytes).await?;
        Ok(HttpResponse::new(status_code, body))
    }

    fn supports_streaming(&self) -> bool {
        true
    }

    fn execute_streaming(&self, request: HttpRequest) -> Result<StreamingHttpResponse, HttpError> {
        if request.method != "GET" {
            return Err(ReqwestHttpError::StreamingUnsupportedMethod(request.method).into());
        }
        let handle = self.runtime_handle()?;
        let headers = build_headers(&request)?;
        let client = self.client.clone();
        let url = request.url;
        let response = handle
            .block_on(async move { client.get(&url).headers(headers).send().await })
            .map_err(ReqwestHttpError::Reqwest)?;
        let status_code = response.status().as_u16();
        let reader = ReqwestSyncBody {
            handle,
            response: Some(response),
            buf: Vec::new(),
            pos: 0,
            remaining: self.max_body_bytes,
        };
        Ok(StreamingHttpResponse::new(status_code, Box::new(reader)))
    }

    fn supports_async_streaming(&self) -> bool {
        true
    }

    fn execute_async_streaming(
        &self,
        request: HttpRequest,
    ) -> Option<BoxFuture<'_, Result<AsyncStreamingHttpResponse, HttpError>>> {
        let max_body_bytes = self.max_body_bytes;
        Some(Box::pin(async move {
            if request.method != "GET" {
                return Err(ReqwestHttpError::StreamingUnsupportedMethod(request.method).into());
            }
            let headers = build_headers(&request)?;
            let response = self
                .client
                .get(&request.url)
                .headers(headers)
                .send()
                .await
                .map_err(ReqwestHttpError::Reqwest)?;
            let status_code = response.status().as_u16();
            let body: AsyncHttpBody = Box::pin(ReqwestAsyncBody::new(response, max_body_bytes));
            Ok(AsyncStreamingHttpResponse::new(status_code, body))
        }))
    }

    fn supports_upload_streaming(&self) -> bool {
        true
    }

    fn execute_upload(
        &self,
        request: HttpRequest,
        mut body: UploadBody,
        content_length: u64,
    ) -> Result<HttpResponse, HttpError> {
        if request.method != "POST" {
            return Err(ReqwestHttpError::UploadStreamingUnsupportedMethod(request.method).into());
        }
        let handle = self.runtime_handle()?;
        let mut headers = build_headers(&request)?;
        // Explicit Content-Length keeps hyper length-delimited instead of
        // chunked transfer-encoding, which WhatsApp's CDN rejects on upload.
        headers.insert(CONTENT_LENGTH, HeaderValue::from(content_length));
        let client = self.client.clone();
        let url = request.url;
        let max_body_bytes = self.max_body_bytes;

        if content_length == 0 {
            return handle.block_on(async move {
                let response = client
                    .post(&url)
                    .headers(headers)
                    .body(Vec::new())
                    .send()
                    .await
                    .map_err(ReqwestHttpError::Reqwest)?;
                let status_code = response.status().as_u16();
                let body = read_buffered_body(response, max_body_bytes).await?;
                Ok(HttpResponse::new(status_code, body))
            });
        }

        let (tx, rx) = tokio::sync::mpsc::channel::<std::io::Result<Vec<u8>>>(4);
        let request_task = handle.spawn(async move {
            let response = client
                .post(&url)
                .headers(headers)
                .body(reqwest::Body::wrap_stream(UploadChunkStream { rx }))
                .send()
                .await
                .map_err(ReqwestHttpError::Reqwest)?;
            let status_code = response.status().as_u16();
            let body = read_buffered_body(response, max_body_bytes).await?;
            Ok::<_, HttpError>(HttpResponse::new(status_code, body))
        });

        // Stream from the synchronous reader on the current blocking thread
        // with bounded backpressure into the async HTTP/2 request task.
        let mut remaining = content_length;
        while remaining > 0 {
            let chunk_cap = (remaining as usize).min(UPLOAD_CHUNK_BYTES);
            let mut buf = vec![0u8; chunk_cap];
            match body.read(&mut buf) {
                Ok(0) => {
                    let _ = tx.blocking_send(Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "upload reader ended before content_length bytes",
                    )));
                    break;
                }
                Ok(n) => {
                    buf.truncate(n);
                    remaining -= n as u64;
                    if tx.blocking_send(Ok(buf)).is_err() {
                        break;
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(err) => {
                    let _ = tx.blocking_send(Err(err));
                    break;
                }
            }
        }
        drop(tx);

        handle
            .block_on(request_task)
            .map_err(ReqwestHttpError::Join)?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    fn spawn_once_server(response: &'static [u8]) -> (String, std::thread::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut req = Vec::new();
            let mut buf = [0u8; 4096];
            let mut expected_total: Option<usize> = None;
            loop {
                match stream.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => req.extend_from_slice(&buf[..n]),
                }
                if expected_total.is_none()
                    && let Some(pos) = req.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    let headers_end = pos + 4;
                    let headers = String::from_utf8_lossy(&req[..headers_end]);
                    let content_len = headers
                        .lines()
                        .find_map(|line| {
                            let (k, v) = line.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse::<usize>().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    expected_total = Some(headers_end + content_len);
                }
                if let Some(total) = expected_total
                    && req.len() >= total
                {
                    break;
                }
            }
            let _ = stream.write_all(response);
            String::from_utf8_lossy(&req).into_owned()
        });
        (format!("http://{addr}"), handle)
    }

    #[tokio::test]
    async fn execute_returns_non_2xx_and_does_not_follow_redirects() {
        let client = ReqwestHttpClient::with_proxy(None).unwrap();

        let (url, server) = spawn_once_server(
            b"HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:1/other\r\nContent-Length: 4\r\n\r\nmoved",
        );
        let response = client
            .execute(HttpRequest::get(url).with_header("X-Test", "ok"))
            .await
            .unwrap();
        assert_eq!(response.status_code, 302);
        let raw_req = server.join().unwrap();
        assert!(raw_req.to_ascii_lowercase().contains("x-test: ok"));

        let (url, server) =
            spawn_once_server(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 7\r\n\r\nexpired");
        let response = client.execute(HttpRequest::get(url)).await.unwrap();
        assert_eq!(response.status_code, 403);
        assert_eq!(response.body, b"expired");
        let _ = server.join();
    }

    #[tokio::test]
    async fn execute_async_streaming_streams_body_and_enforces_cap() {
        use std::future::poll_fn;

        let client = ReqwestHttpClient::with_proxy(None)
            .unwrap()
            .with_max_body_bytes(5);
        let (url, server) =
            spawn_once_server(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\n0123456789");

        let mut response = client
            .execute_async_streaming(HttpRequest::get(url))
            .expect("async streaming supported")
            .await
            .unwrap();
        assert_eq!(response.status_code, 200);

        let mut out = Vec::new();
        let mut buf = [0u8; 3];
        loop {
            let n = poll_fn(|cx| response.body.as_mut().poll_read(cx, &mut buf))
                .await
                .unwrap();
            if n == 0 {
                break;
            }
            out.extend_from_slice(&buf[..n]);
        }
        assert_eq!(out, b"01234");
        let _ = server.join();
    }

    #[tokio::test]
    async fn execute_streaming_reads_body_from_blocking_worker() {
        let client = ReqwestHttpClient::with_proxy(None).unwrap();
        let (url, server) =
            spawn_once_server(b"HTTP/1.1 200 OK\r\nContent-Length: 11\r\n\r\nhello world");

        let body = tokio::task::spawn_blocking(move || {
            let mut resp = client.execute_streaming(HttpRequest::get(url)).unwrap();
            assert_eq!(resp.status_code, 200);
            let mut data = Vec::new();
            resp.body.read_to_end(&mut data).unwrap();
            data
        })
        .await
        .unwrap();
        assert_eq!(body, b"hello world");
        let _ = server.join();
    }

    #[tokio::test]
    async fn execute_upload_sends_explicit_content_length_without_chunked() {
        let client = ReqwestHttpClient::with_proxy(None).unwrap();
        let (url, server) = spawn_once_server(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
        let payload = vec![b'z'; 96 * 1024];
        let payload_len = payload.len() as u64;

        let response = tokio::task::spawn_blocking(move || {
            client
                .execute_upload(
                    HttpRequest::post(url),
                    Box::new(std::io::Cursor::new(payload)),
                    payload_len,
                )
                .unwrap()
        })
        .await
        .unwrap();
        assert_eq!(response.status_code, 200);
        assert_eq!(response.body, b"ok");

        let raw_req = server.join().unwrap();
        let lower = raw_req.to_ascii_lowercase();
        assert!(
            lower.contains(&format!("content-length: {payload_len}")),
            "expected explicit Content-Length header"
        );
        assert!(
            !lower.contains("transfer-encoding: chunked"),
            "upload must not use chunked transfer-encoding"
        );
    }

    #[test]
    fn upload_streaming_rejects_non_post() {
        let client = ReqwestHttpClient::with_proxy(None).unwrap();
        let err = client.execute_upload(
            HttpRequest::get("http://127.0.0.1:0/never"),
            Box::new(std::io::Cursor::new(vec![1u8, 2, 3])),
            3,
        );
        assert!(err.is_err(), "only POST is allowed for upload streaming");
    }
}
