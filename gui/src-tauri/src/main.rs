#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use serde::Deserialize;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use tauri::Emitter;

#[derive(Debug, Deserialize, Default)]
struct WizardOptions {
    install_system: Option<bool>,
    skip_system: Option<bool>,
    skip_models: Option<bool>,
    skip_venv: Option<bool>,
    recreate_venv: Option<bool>,
    skip_integrations: Option<bool>,
    with_hyprland: Option<bool>,
    llm_url: Option<String>,
    llm_api_key: Option<String>,
    llm_model: Option<String>,
    lang_mode: Option<String>,
    weather_city: Option<String>,
    weather_unit: Option<String>,
    discord_client_id: Option<String>,
    discord_client_secret: Option<String>,
}

fn flag(options: &Option<bool>) -> bool {
    options.unwrap_or(false)
}

fn find_project_root() -> PathBuf {
    if let Ok(dir) = std::env::var("JARVIS_DIR") {
        let path = PathBuf::from(dir);
        if path.join("setup_wizard.py").is_file() {
            return path;
        }
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur = Some(cwd);
        while let Some(dir) = cur {
            candidates.push(dir.clone());
            cur = dir.parent().map(|p| p.to_path_buf());
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent().map(|p| p.to_path_buf());
        while let Some(dir) = cur {
            candidates.push(dir.clone());
            cur = dir.parent().map(|p| p.to_path_buf());
        }
    }
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_default();
    if !home.is_empty() {
        candidates.push(PathBuf::from(&home).join("jarvis"));
    }

    for candidate in candidates {
        if candidate.join("setup_wizard.py").is_file() {
            return candidate;
        }
    }
    PathBuf::from(home).join("jarvis")
}

fn python_candidates(root: &Path) -> Vec<(String, Vec<String>)> {
    let mut list: Vec<(String, Vec<String>)> = Vec::new();
    let venv_python = if cfg!(windows) {
        root.join(".venv").join("Scripts").join("python.exe")
    } else {
        root.join(".venv").join("bin").join("python")
    };
    if venv_python.is_file() {
        list.push((venv_python.to_string_lossy().to_string(), vec![]));
    }
    if cfg!(windows) {
        list.push(("py".to_string(), vec!["-3".to_string()]));
    }
    list.push(("python3".to_string(), vec![]));
    list.push(("python".to_string(), vec![]));
    list
}

#[cfg(windows)]
fn hidden(command: &mut Command) -> &mut Command {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    command.creation_flags(CREATE_NO_WINDOW)
}

#[cfg(not(windows))]
fn hidden(command: &mut Command) -> &mut Command {
    command
}

fn python_command(root: &Path) -> Option<(String, Vec<String>)> {
    for (program, prefix) in python_candidates(root) {
        let mut cmd = Command::new(&program);
        cmd.args(&prefix).arg("--version");
        cmd.stdout(Stdio::null()).stderr(Stdio::null());
        hidden(&mut cmd);
        if let Ok(status) = cmd.status() {
            if status.success() {
                return Some((program, prefix));
            }
        }
    }
    None
}

fn wizard_command(root: &Path, extra_args: &[String]) -> Result<Command, String> {
    let (program, prefix) = python_command(root)
        .ok_or_else(|| "Python 3.9+ was not found. Install Python and restart the app.".to_string())?;
    let mut cmd = Command::new(program);
    cmd.args(prefix)
        .arg("setup_wizard.py")
        .args(extra_args)
        .current_dir(root)
        .env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    hidden(&mut cmd);
    Ok(cmd)
}

fn read_lines<R: std::io::Read + Send + 'static>(reader: R, app: tauri::AppHandle, event: &'static str) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        let buf = BufReader::new(reader);
        for line in buf.lines().map_while(Result::ok) {
            let _ = app.emit(event, line);
        }
    })
}

#[tauri::command]
fn wizard_check() -> Result<serde_json::Value, String> {
    let root = find_project_root();
    let args = vec!["--check".to_string(), "--json".to_string()];
    let output = wizard_command(&root, &args)?
        .output()
        .map_err(|e| format!("Could not run setup_wizard.py: {e}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        let err = String::from_utf8_lossy(&output.stderr);
        return Err(format!("Setup wizard returned no data: {}", err.trim()));
    }
    serde_json::from_str(trimmed).map_err(|e| format!("Invalid wizard output: {e}"))
}

#[tauri::command]
fn run_wizard(app: tauri::AppHandle, options: WizardOptions) -> Result<String, String> {
    let root = find_project_root();
    let mut args: Vec<String> = vec!["--yes".into(), "--no-color".into()];

    if flag(&options.skip_system) {
        args.push("--skip-system".into());
    } else if flag(&options.install_system) {
        args.push("--install-system".into());
    }
    if flag(&options.skip_venv) {
        args.push("--skip-venv".into());
    }
    if flag(&options.recreate_venv) {
        args.push("--recreate-venv".into());
    }
    if flag(&options.skip_models) {
        args.push("--skip-models".into());
    }
    if flag(&options.skip_integrations) {
        args.push("--skip-integrations".into());
    } else if flag(&options.with_hyprland) {
        args.push("--with-hyprland".into());
    } else {
        args.push("--without-hyprland".into());
    }

    let value_flags: [(&str, &Option<String>); 8] = [
        ("--llm-url", &options.llm_url),
        ("--llm-api-key", &options.llm_api_key),
        ("--llm-model", &options.llm_model),
        ("--lang-mode", &options.lang_mode),
        ("--weather-city", &options.weather_city),
        ("--weather-unit", &options.weather_unit),
        ("--discord-client-id", &options.discord_client_id),
        ("--discord-client-secret", &options.discord_client_secret),
    ];
    for (flag_name, value) in value_flags {
        if let Some(text) = value {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                args.push(flag_name.to_string());
                args.push(trimmed.to_string());
            }
        }
    }

    let mut child = wizard_command(&root, &args)?
        .spawn()
        .map_err(|e| format!("Could not start setup wizard: {e}"))?;
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let out_handle = stdout.map(|out| read_lines(out, app.clone(), "setup-log"));
    let err_handle = stderr.map(|err| read_lines(err, app.clone(), "setup-log"));
    let status = child.wait().map_err(|e| format!("Setup wizard failed: {e}"))?;
    if let Some(handle) = out_handle {
        let _ = handle.join();
    }
    if let Some(handle) = err_handle {
        let _ = handle.join();
    }
    let ok = status.success();
    let _ = app.emit("setup-done", ok);
    if ok {
        Ok("Setup finished — Jarvis is ready.".to_string())
    } else {
        Ok("Setup finished with warnings or errors. Review the log above.".to_string())
    }
}

#[tauri::command]
fn start_jarvis(app: tauri::AppHandle) -> Result<String, String> {
    let root = find_project_root();
    let run_py = root.join("run.py");
    if !run_py.is_file() {
        return Err(format!("run.py not found in {}", root.display()));
    }
    let (program, prefix) = python_command(&root)
        .ok_or_else(|| "Python was not found. Install Python 3.11+ and run the setup wizard.".to_string())?;
    let mut cmd = Command::new(program);
    cmd.args(prefix)
        .arg(&run_py)
        .current_dir(&root)
        .env("PYTHONUTF8", "1")
        .env("PYTHONUNBUFFERED", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    hidden(&mut cmd);
    let mut child = cmd.spawn().map_err(|e| format!("Could not start Jarvis: {e}"))?;
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    if let Some(out) = stdout {
        read_lines(out, app.clone(), "jarvis-log");
    }
    if let Some(err) = stderr {
        read_lines(err, app, "jarvis-log");
    }
    Ok("Jarvis daemon started.".to_string())
}

#[tauri::command]
fn interrupt_jarvis() -> Result<String, String> {
    if cfg!(windows) {
        return Err("Voice interruption (SIGUSR1) is only available on Linux/macOS.".to_string());
    }
    let output = Command::new("pkill")
        .args(["-USR1", "-f", "[j]arvis_voice.py"])
        .output()
        .map_err(|e| format!("Could not run pkill: {e}"))?;
    if output.status.success() {
        Ok("Interrupted Jarvis speech (SIGUSR1 sent).".to_string())
    } else {
        Err("Jarvis voice process was not found.".to_string())
    }
}

fn main() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            wizard_check,
            run_wizard,
            start_jarvis,
            interrupt_jarvis
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
