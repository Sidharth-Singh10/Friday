use std::io::{BufRead, BufReader, Write};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use tauri::{Emitter, Manager};

#[derive(Default)]
struct Engine(Mutex<Option<Child>>);

#[tauri::command]
fn start_voice(
    app: tauri::AppHandle,
    state: tauri::State<Engine>,
    model: Option<String>,
    topic: Option<String>,
    threshold: Option<f64>,
    microphone: Option<String>,
    speakers: Option<String>,
) -> Result<(), String> {
    let mut slot = state.0.lock().map_err(|e| e.to_string())?;
    if let Some(child) = slot.as_mut() {
        if child.try_wait().map_err(|e| e.to_string())?.is_none() {
            return Err("Voice already running".into());
        }
    }
    let mut cmd = Command::new("bash");
    cmd.arg(concat!(env!("CARGO_MANIFEST_DIR"), "/../voice/run.sh"))
        .args(["--live", "--controlled"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped());
    if let Some(id) = model {
        cmd.arg("--model").arg(id);
    }
    if let Some(name) = topic {
        cmd.arg(format!("--topic={name}"));
    }
    if let Some(value) = threshold {
        cmd.arg("--threshold")
            .arg(value.clamp(0.002, 0.04).to_string());
    }
    if let Some(name) = microphone {
        cmd.arg(format!("--microphone={name}"));
    }
    if let Some(name) = speakers {
        cmd.arg(format!("--speakers={name}"));
    }
    let mut child = cmd.spawn().map_err(|e| e.to_string())?;
    let output = child.stdout.take().unwrap();
    *slot = Some(child);
    std::thread::spawn(move || {
        for line in BufReader::new(output).lines().map_while(Result::ok) {
            if let Ok(event) = serde_json::from_str::<serde_json::Value>(&line) {
                let _ = app.emit("voice", event);
            }
        }
        let _ = app.emit("voice", serde_json::json!({"type":"stopped"}));
    });
    Ok(())
}

fn send(state: &Engine, message: &[u8]) -> Result<(), String> {
    let mut slot = state.0.lock().map_err(|e| e.to_string())?;
    if let Some(input) = slot.as_mut().and_then(|c| c.stdin.as_mut()) {
        input.write_all(message).map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[tauri::command]
fn stop_voice(state: tauri::State<Engine>) -> Result<(), String> {
    send(&state, b"stop\n")
}

#[tauri::command]
fn interrupt_voice(state: tauri::State<Engine>) -> Result<(), String> {
    send(&state, b"interrupt\n")
}

#[tauri::command]
async fn desktop_request(data: serde_json::Value) -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let mut child = Command::new("bash")
            .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/../voice/run.sh"))
            .arg("--desktop")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| e.to_string())?;
        child
            .stdin
            .take()
            .unwrap()
            .write_all(data.to_string().as_bytes())
            .map_err(|e| e.to_string())?;
        let output = child.wait_with_output().map_err(|e| e.to_string())?;
        serde_json::from_slice(&output.stdout).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

fn main() {
    tauri::Builder::default()
        .manage(Engine::default())
        .invoke_handler(tauri::generate_handler![
            start_voice,
            desktop_request,
            stop_voice,
            interrupt_voice
        ])
        .on_window_event(|window, event| {
            if matches!(event, tauri::WindowEvent::Destroyed) {
                let _ = send(&window.state::<Engine>(), b"stop\n");
            }
        })
        .run(tauri::generate_context!())
        .expect("Friday failed to start");
}
