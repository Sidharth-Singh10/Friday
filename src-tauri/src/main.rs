mod companion;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use tauri::menu::{Menu, MenuItem};
use tauri::tray::TrayIconBuilder;
use tauri::{Emitter, Manager};
use tauri_plugin_autostart::ManagerExt;

fn forward_diagnostics(app: tauri::AppHandle, child: &mut Child, source: &'static str) {
    if let Some(stderr) = child.stderr.take() {
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                eprintln!("{line}");
                let _ = app.emit("voice", serde_json::json!({"type":source,"message":line}));
            }
        });
    }
}

#[derive(Default)]
struct Engine(Mutex<Option<Child>>, AtomicBool);

#[tauri::command]
fn login_start(app: tauri::AppHandle, enabled: Option<bool>) -> Result<bool, String> {
    let manager = app.autolaunch();
    match enabled {
        Some(true) => manager.enable(),
        Some(false) => manager.disable(),
        None => Ok(()),
    }
    .map_err(|e| e.to_string())?;
    manager.is_enabled().map_err(|e| e.to_string())
}

#[tauri::command]
fn prepare_voice(app: tauri::AppHandle, state: tauri::State<Engine>) -> Result<(), String> {
    ensure_worker(app, &state)
}

fn detection_range(value: f64) -> f64 {
    value.clamp(10_f64.powf(-70.0 / 20.0), 0.1)
}

#[tauri::command]
fn configure_detection(
    state: tauri::State<Engine>,
    threshold: Option<f64>,
    adaptive: Option<bool>,
    calibrate: Option<bool>,
) -> Result<(), String> {
    let command = serde_json::json!({"detection":{
        "threshold":threshold.map(detection_range),
        "adaptive":adaptive.unwrap_or(true),
        "calibrate":calibrate.unwrap_or(false),
    }});
    send(&state, format!("{command}\n").as_bytes())
}

#[tauri::command]
fn start_voice(
    app: tauri::AppHandle,
    state: tauri::State<Engine>,
    model: Option<String>,
    topic: Option<String>,
    threshold: Option<f64>,
    adaptive: Option<bool>,
    microphone: Option<String>,
    speakers: Option<String>,
    test: Option<serde_json::Value>,
) -> Result<(), String> {
    ensure_worker(app, &state)?;
    let test = test.unwrap_or_default();
    let settings = serde_json::json!({
        "mode": test["mode"].as_str().unwrap_or("voice"),
        "wake": test["wake"],
        "text": test["text"].as_str().unwrap_or_default(),
        "adaptive": adaptive.unwrap_or(true),
        "echo": test["echo"].as_bool().unwrap_or(true),
        "suppression": test["suppression"].as_bool().unwrap_or(true),
        "model": model, "topic": topic,
        "threshold": threshold.map(detection_range),
        "microphone": microphone, "speakers": speakers,
    });
    send(&state, format!("{settings}\n").as_bytes())?;
    state.1.store(settings["mode"] == "wake", Ordering::Relaxed);
    Ok(())
}

fn ensure_worker(app: tauri::AppHandle, state: &Engine) -> Result<(), String> {
    let mut slot = state.0.lock().map_err(|e| e.to_string())?;
    if let Some(child) = slot.as_mut() {
        if child.try_wait().map_err(|e| e.to_string())?.is_none() {
            return Ok(());
        }
    }
    let mut cmd = Command::new("bash");
    cmd.arg(concat!(env!("CARGO_MANIFEST_DIR"), "/../voice/run.sh"))
        .args(["--live", "--resident"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| e.to_string())?;
    forward_diagnostics(app.clone(), &mut child, "voice_stderr");
    let output = child.stdout.take().unwrap();
    let pid = child.id();
    *slot = Some(child);
    std::thread::spawn(move || {
        for line in BufReader::new(output).lines().map_while(Result::ok) {
            let event = serde_json::from_str::<serde_json::Value>(&line)
                .ok()
                .filter(|value| value["type"].is_string())
                .unwrap_or_else(|| serde_json::json!({"type":"voice_stdout","message":line}));
            if event["type"] == "stopped" {
                app.state::<Engine>().1.store(false, Ordering::Relaxed);
            }
            let _ = app.emit("voice", event);
        }
        let state = app.state::<Engine>();
        if let Ok(mut slot) = state.0.lock() {
            if slot.as_ref().map(Child::id) == Some(pid) {
                state.1.store(false, Ordering::Relaxed);
                if let Some(mut child) = slot.take() {
                    let _ = child.wait();
                }
                let _ = app.emit("voice", serde_json::json!({"type":"worker_exit"}));
            }
        };
    });
    Ok(())
}

fn send(state: &Engine, message: &[u8]) -> Result<(), String> {
    let mut slot = state.0.lock().map_err(|e| e.to_string())?;
    let input = slot
        .as_mut()
        .and_then(|c| c.stdin.as_mut())
        .ok_or("Voice worker unavailable")?;
    input.write_all(message).map_err(|e| e.to_string())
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
async fn desktop_request(
    app: tauri::AppHandle,
    data: serde_json::Value,
) -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let mut child = Command::new("bash")
            .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/../voice/run.sh"))
            .arg("--desktop")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| e.to_string())?;
        forward_diagnostics(app, &mut child, "desktop_stderr");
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
        .plugin(tauri_plugin_autostart::Builder::new().build())
        .manage(Engine::default())
        .setup(|app| {
            let show = MenuItem::with_id(app, "show", "Show Friday", true, None::<&str>)?;
            let stop = MenuItem::with_id(app, "stop", "Stop microphone", true, None::<&str>)?;
            let quit = MenuItem::with_id(app, "quit", "Quit Friday", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&show, &stop, &quit])?;
            TrayIconBuilder::new()
                .icon(tauri::include_image!("icons/icon.png"))
                .menu(&menu)
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "show" => {
                        if let Some(window) = app.get_webview_window("main") {
                            let _ = window.show();
                            let _ = window.set_focus();
                        }
                    }
                    "stop" => {
                        let _ = send(&app.state::<Engine>(), b"stop\n");
                        let _ = app.emit("voice", serde_json::json!({"type":"tray_stop"}));
                    }
                    "quit" => {
                        companion::remember(app);
                        let _ = send(&app.state::<Engine>(), b"shutdown\n");
                        app.exit(0);
                    }
                    _ => {}
                })
                .build(app)?;
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            companion::companion,
            login_start,
            prepare_voice,
            start_voice,
            configure_detection,
            desktop_request,
            stop_voice,
            interrupt_voice
        ])
        .on_window_event(|window, event| {
            if window.label() == "companion" {
                if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                    api.prevent_close();
                    let _ = window.emit("voice", serde_json::json!({"type":"hide_companion"}));
                }
                return;
            }
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                let companion_visible = window
                    .get_webview_window("companion")
                    .is_some_and(|w| w.is_visible().unwrap_or(false));
                if (companion_visible || window.state::<Engine>().1.load(Ordering::Relaxed))
                    && window.hide().is_ok()
                {
                    api.prevent_close();
                }
            }
            if matches!(event, tauri::WindowEvent::Destroyed) {
                let _ = send(&window.state::<Engine>(), b"shutdown\n");
                window.app_handle().exit(0);
            }
        })
        .run(tauri::generate_context!())
        .expect("Friday failed to start");
}
