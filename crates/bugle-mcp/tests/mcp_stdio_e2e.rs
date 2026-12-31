use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use agent_bus::{start_local_server, BusServerState};
use context_engine::ContextStore;
use parking_lot::RwLock;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use tokio::sync::broadcast;

async fn read_json_line(
    reader: &mut BufReader<tokio::process::ChildStdout>,
) -> Value {
    let mut line = String::new();
    let n = tokio::time::timeout(Duration::from_secs(5), reader.read_line(&mut line))
        .await
        .expect("timed out waiting for bugle-mcp stdout line")
        .expect("read stdout line");
    assert!(n > 0, "bugle-mcp exited unexpectedly before replying");
    serde_json::from_str(line.trim())
        .unwrap_or_else(|e| panic!("invalid JSON from bugle-mcp: {e}; raw={line:?}"))
}

#[tokio::test]
async fn mcp_stdio_binary_roundtrip_initialize_tools_push_card_and_parse_recovery() {
    let store = Arc::new(ContextStore::default());
    let cards = Arc::new(RwLock::new(Vec::new()));
    let (tx, _rx) = broadcast::channel(32);
    let token = "stdio-e2e-secret-token";
    let state = BusServerState::new(token.to_string(), store, cards.clone(), tx, None);

    let (addr, server_handle) = start_local_server(0, state).await.expect("start server");

    let mut child = Command::new(env!("CARGO_BIN_EXE_bugle-mcp"))
        .env("BUGLE_PORT", addr.port().to_string())
        .env("BUGLE_MCP_TOKEN", token)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn bugle-mcp");

    let mut stdin = child.stdin.take().expect("child stdin");
    let stdout = child.stdout.take().expect("child stdout");
    let mut reader = BufReader::new(stdout);

    // 1. Initialize
    stdin
        .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}\n")
        .await
        .unwrap();
    stdin.flush().await.unwrap();
    let init = read_json_line(&mut reader).await;
    assert_eq!(init["id"], json!(1));
    assert_eq!(
        init.pointer("/result/serverInfo/name").and_then(Value::as_str),
        Some(shared_types::brand::MCP_SERVER_NAME)
    );

    // 2. Notification (no `id`) must produce NO stdout response; follow immediately
    //    with `tools/list` (id=2) so any stray output would desync the next line.
    stdin
        .write_all(b"{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n")
        .await
        .unwrap();
    stdin
        .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}\n")
        .await
        .unwrap();
    stdin.flush().await.unwrap();
    let list = read_json_line(&mut reader).await;
    assert_eq!(list["id"], json!(2));
    let tool_names: Vec<&str> = list
        .pointer("/result/tools")
        .and_then(Value::as_array)
        .expect("tools array")
        .iter()
        .filter_map(|t| t.get("name").and_then(Value::as_str))
        .collect();
    assert!(tool_names.contains(&"get_current_context"));
    assert!(tool_names.contains(&"push_hud_card"));

    // 3. Call `push_hud_card` over stdio and verify it lands in the live server state
    let push_req = json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "push_hud_card",
            "arguments": {
                "id": "stdio-card-1",
                "title": "Stdio Bridge OK",
                "markdown": "Delivered via bugle-mcp"
            }
        }
    });
    stdin
        .write_all(format!("{push_req}\n").as_bytes())
        .await
        .unwrap();
    stdin.flush().await.unwrap();
    let push_resp = read_json_line(&mut reader).await;
    assert_eq!(push_resp["id"], json!(3));
    assert!(push_resp.get("error").is_none(), "unexpected error: {push_resp}");
    assert!(
        cards.read().iter().any(|c| c.id == "stdio-card-1"),
        "pushed card should exist in BusServerState"
    );

    // 4. Malformed JSON yields JSON-RPC -32700 parse error and keeps the stdio loop alive
    stdin.write_all(b"{not-valid-json\n").await.unwrap();
    stdin
        .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"ping\"}\n")
        .await
        .unwrap();
    stdin.flush().await.unwrap();
    let parse_err = read_json_line(&mut reader).await;
    assert_eq!(parse_err.pointer("/error/code"), Some(&json!(-32700)));
    let ping = read_json_line(&mut reader).await;
    assert_eq!(ping["id"], json!(4));
    assert!(ping.get("error").is_none());

    // Closing stdin cleanly terminates the proxy with exit code 0.
    drop(stdin);
    let status = tokio::time::timeout(Duration::from_secs(5), child.wait())
        .await
        .expect("proxy exit timeout")
        .expect("wait child");
    assert!(status.success(), "bugle-mcp exited with {status}");
    server_handle.abort();
}

#[tokio::test]
async fn mcp_stdio_binary_surfaces_auth_and_offline_errors_as_jsonrpc() {
    // 1. Live server rejects wrong bearer token -> proxy emits JSON-RPC -32000 with HTTP 401
    let store = Arc::new(ContextStore::default());
    let cards = Arc::new(RwLock::new(Vec::new()));
    let (tx, _rx) = broadcast::channel(8);
    let state = BusServerState::new("real-server-token".to_string(), store, cards, tx, None);
    let (addr, server_handle) = start_local_server(0, state).await.expect("start server");

    let mut child = Command::new(env!("CARGO_BIN_EXE_bugle-mcp"))
        .env("BUGLE_PORT", addr.port().to_string())
        .env("BUGLE_MCP_TOKEN", "wrong-token")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn bugle-mcp");

    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    stdin
        .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"ping\"}\n")
        .await
        .unwrap();
    stdin.flush().await.unwrap();
    let auth_err = read_json_line(&mut reader).await;
    assert_eq!(auth_err["id"], json!(10));
    assert_eq!(auth_err.pointer("/error/code"), Some(&json!(-32000)));
    let msg = auth_err
        .pointer("/error/message")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(msg.contains("401"), "expected HTTP 401 in error message, got: {msg}");

    drop(stdin);
    let _ = child.wait().await;
    server_handle.abort();

    // 2. Closed port -> proxy emits JSON-RPC -32000 connection error without crashing
    let ephemeral = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let closed_port = ephemeral.local_addr().unwrap().port();
    drop(ephemeral);

    let mut offline_child = Command::new(env!("CARGO_BIN_EXE_bugle-mcp"))
        .env("BUGLE_PORT", closed_port.to_string())
        .env("BUGLE_MCP_TOKEN", "any-token")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn offline proxy");
    let mut stdin2 = offline_child.stdin.take().unwrap();
    let mut reader2 = BufReader::new(offline_child.stdout.take().unwrap());
    stdin2
        .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"ping\"}\n")
        .await
        .unwrap();
    stdin2.flush().await.unwrap();
    let offline_err = read_json_line(&mut reader2).await;
    assert_eq!(offline_err["id"], json!(11));
    assert_eq!(offline_err.pointer("/error/code"), Some(&json!(-32000)));
    let offline_msg = offline_err
        .pointer("/error/message")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        offline_msg.contains("not running"),
        "expected offline message, got: {offline_msg}"
    );
    drop(stdin2);
    let _ = offline_child.wait().await;
}

#[tokio::test]
async fn mcp_stdio_binary_supports_toolsets_flag_env_help_and_rejects_invalid() {
    let store = Arc::new(ContextStore::default());
    let cards = Arc::new(RwLock::new(Vec::new()));
    let (tx, _rx) = broadcast::channel(16);
    let token = "stdio-toolsets-secret-token";
    let state = BusServerState::new(token.to_string(), store, cards, tx, None);
    let (addr, server_handle) = start_local_server(0, state).await.expect("start server");

    // 1. `--toolsets=screen,hud` overrides env and narrows initialize.toolCount + tools/list to 10 tools.
    let mut child = Command::new(env!("CARGO_BIN_EXE_bugle-mcp"))
        .arg("--toolsets=screen,hud")
        .env("BUGLE_MCP_TOOLSETS", "memory")
        .env("BUGLE_PORT", addr.port().to_string())
        .env("BUGLE_MCP_TOKEN", token)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn bugle-mcp with --toolsets");

    let mut stdin = child.stdin.take().expect("stdin");
    let mut reader = BufReader::new(child.stdout.take().expect("stdout"));

    stdin
        .write_all(
            b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}\n\
              {\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}\n",
        )
        .await
        .unwrap();
    stdin.flush().await.unwrap();

    let init = read_json_line(&mut reader).await;
    assert_eq!(init.pointer("/result/serverInfo/toolCount"), Some(&json!(10)));

    let list = read_json_line(&mut reader).await;
    let names: Vec<&str> = list
        .pointer("/result/tools")
        .and_then(Value::as_array)
        .expect("tools array")
        .iter()
        .filter_map(|t| t.get("name").and_then(Value::as_str))
        .collect();
    assert_eq!(names.len(), 10);
    assert!(names.contains(&"capture_screen"));
    assert!(names.contains(&"push_hud_card"));
    assert!(!names.contains(&"search_memory"));
    assert!(!names.contains(&"push_attention_item"));
    assert!(!names.contains(&"get_runtime_status"));

    drop(stdin);
    let status = tokio::time::timeout(Duration::from_secs(5), child.wait())
        .await
        .expect("exit timeout")
        .expect("wait");
    assert!(status.success());

    // 2. `BUGLE_MCP_TOOLSETS=screen` works via env var (6 screen tools).
    let mut env_child = Command::new(env!("CARGO_BIN_EXE_bugle-mcp"))
        .env("BUGLE_MCP_TOOLSETS", "screen")
        .env("BUGLE_PORT", addr.port().to_string())
        .env("BUGLE_MCP_TOKEN", token)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn bugle-mcp with env toolsets");
    let mut env_stdin = env_child.stdin.take().unwrap();
    let mut env_reader = BufReader::new(env_child.stdout.take().unwrap());
    env_stdin
        .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\"}\n")
        .await
        .unwrap();
    env_stdin.flush().await.unwrap();
    let env_list = read_json_line(&mut env_reader).await;
    assert_eq!(
        env_list
            .pointer("/result/tools")
            .and_then(Value::as_array)
            .map(Vec::len),
        Some(6)
    );
    drop(env_stdin);
    let _ = env_child.wait().await;

    // 3. `--help` prints usage and exits 0.
    let help = Command::new(env!("CARGO_BIN_EXE_bugle-mcp"))
        .arg("--help")
        .output()
        .await
        .expect("run bugle-mcp --help");
    assert!(help.status.success());
    let help_stdout = String::from_utf8_lossy(&help.stdout);
    assert!(help_stdout.contains("--toolsets"));
    assert!(help_stdout.contains("BUGLE_MCP_TOOLSETS"));

    // 4. Invalid `--toolsets` fails fast with non-zero exit code and helpful stderr.
    let bad = Command::new(env!("CARGO_BIN_EXE_bugle-mcp"))
        .arg("--toolsets=bogus_group")
        .output()
        .await
        .expect("run bugle-mcp with bad toolsets");
    assert!(!bad.status.success());
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(stderr.contains("bogus_group"), "unexpected stderr: {stderr}");
    assert!(stderr.contains("screen"), "stderr should list valid toolsets: {stderr}");

    server_handle.abort();
}
