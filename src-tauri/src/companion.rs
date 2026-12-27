use serde_json::Value;
use std::{fs, process::Command};
use tauri::{AppHandle, Manager};

fn position_file(app: &AppHandle) -> Option<std::path::PathBuf> {
    Some(
        app.path()
            .app_config_dir()
            .ok()?
            .join("companion-position.json"),
    )
}

fn query(name: &str) -> Option<Value> {
    let output = Command::new("hyprctl").args(["-j", name]).output().ok()?;
    serde_json::from_slice(&output.stdout).ok()
}

fn mapped() -> Option<(Value, Value)> {
    if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_none() {
        return None;
    }
    let clients = query("clients")?;
    let window = clients.as_array()?.iter().find(|w| {
        w["pid"] == std::process::id() && w["title"] == "Friday Companion" && w["mapped"] == true
    })?;
    let monitors = query("monitors")?;
    let monitor = monitors
        .as_array()?
        .iter()
        .find(|m| m["id"] == window["monitor"])?;
    Some((window.clone(), monitor.clone()))
}

// Wayland positions are compositor-owned. Store monitor-local coordinates so
// moving a monitor in the layout doesn't put Friday outside the work area.
pub fn remember(app: &AppHandle) -> Option<()> {
    let (window, monitor) = mapped()?;
    let x = window["at"][0].as_i64()? - monitor["x"].as_i64()?;
    let y = window["at"][1].as_i64()? - monitor["y"].as_i64()?;
    let path = position_file(app)?;
    fs::create_dir_all(path.parent()?).ok()?;
    fs::write(path, format!("[{x},{y}]")).ok()
}

// GTK can center a fixed-size window after Hyprland applies its initial rules.
fn place(app: &AppHandle) -> Option<()> {
    let (window, monitor) = mapped()?;
    let address = window["address"].as_str()?.strip_prefix("0x")?;
    let address = u64::from_str_radix(address, 16).ok()?;
    let scale = monitor["scale"].as_f64()?;
    let right = (monitor["width"].as_f64()? / scale) as i64 - window["size"][0].as_i64()?;
    let bottom = (monitor["height"].as_f64()? / scale) as i64 - window["size"][1].as_i64()?;
    let saved = position_file(app)
        .and_then(|p| fs::read(p).ok())
        .and_then(|bytes| serde_json::from_slice::<[i64; 2]>(&bytes).ok());
    let [x, y] = saved.unwrap_or([right - 16, bottom - 16]);
    let x = monitor["x"].as_i64()? + x.clamp(0, right.max(0));
    let y = monitor["y"].as_i64()? + y.clamp(0, bottom.max(0));
    eval(&format!(r#"hl.dispatch(hl.dsp.window.move({{window="address:0x{address:x}",x={x},y={y},relative=false}}))"#)).ok()
}

fn eval(code: &str) -> Result<(), String> {
    let result = Command::new("hyprctl")
        .args(["eval", code])
        .output()
        .map_err(|e| e.to_string())?;
    if !result.status.success() || String::from_utf8_lossy(&result.stdout).trim() != "ok" {
        return Err("Could not pin Friday with Hyprland's Lua window rules.".into());
    }
    Ok(())
}

#[tauri::command]
pub fn companion(app: AppHandle, action: &str) -> Result<(), String> {
    let widget = app
        .get_webview_window("companion")
        .ok_or("Companion unavailable")?;
    match action {
        "show" => {
            let hypr = std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some();
            if hypr {
                eval(r#"hl.window_rule({name="friday-companion",match={title="^Friday Companion$"},float=true,pin=true,no_initial_focus=true,no_blur=true,no_shadow=true,border_size=0})"#)?;
            }
            widget.show().map_err(|e|e.to_string())?;
            if hypr {
                std::thread::spawn(move || {
                    for _ in 0..8 {
                        std::thread::sleep(std::time::Duration::from_millis(80));
                        if place(&app).is_some() { break; }
                    }
                });
            }
            Ok(())
        }
        "hide" => {
            if widget.is_visible().unwrap_or(false) {
                remember(&app);
            }
            widget.hide()
        }
        "drag" => widget.start_dragging(),
        "wake" => return super::send(&app.state::<super::Engine>(), b"wake\n"),
        "open" => {
            let main = app.get_webview_window("main").ok_or("Friday unavailable")?;
            main.show().and_then(|_| main.set_focus())
        }
        _ => return Err("Unknown companion action".into()),
    }
    .map_err(|e| e.to_string())
}
