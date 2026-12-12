#[cfg(feature = "gui")]
mod commands;
// Serialize desktop mutations and queries across awaits, including watcher jobs,
// so a settings change cannot redirect the next batch of a running operation.
#[cfg(feature = "gui")]
static OPERATION: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
pub mod config;
pub mod indexing;
pub mod jobs;
pub mod lemonade;
pub mod rag;
#[cfg(feature = "gui")]
pub mod watcher;

#[cfg(feature = "gui")]
use config::ConfigState;
#[cfg(feature = "gui")]
use indexing::store::VectorStore;
#[cfg(feature = "gui")]
use jobs::IndexJobs;
#[cfg(feature = "gui")]
use lemonade::LemonadeClient;
#[cfg(feature = "gui")]
use std::sync::Mutex;
#[cfg(feature = "gui")]
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
#[cfg(feature = "gui")]
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
#[cfg(feature = "gui")]
use tauri::{Emitter, Manager, WindowEvent};

/// Passed by the autostart registration so a login launch can go straight to the tray.
#[cfg(feature = "gui")]
const AUTOSTART_FLAG: &str = "--autostart";

#[cfg(feature = "gui")]
#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let config = config::load();
    let client = LemonadeClient::from_config(&config);

    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        // The registered autostart entry passes `--autostart`, which is how we tell an
        // OS-triggered launch from a user double-click. Without it the app would pop a
        // window at every login that nobody asked for.
        .plugin(tauri_plugin_autostart::init(
            tauri_plugin_autostart::MacosLauncher::LaunchAgent,
            Some(vec![AUTOSTART_FLAG]),
        ))
        .manage(ConfigState(Mutex::new(config)))
        .manage(VectorStore::open(config::index_path()))
        .manage(client)
        .manage(IndexJobs::default())
        .invoke_handler(tauri::generate_handler![
            commands::get_config,
            commands::get_index_status,
            commands::take_index_load_error,
            commands::remove_folder,
            commands::add_folder_dialog,
            commands::index_folder_command,
            commands::ask_question,
            commands::check_setup,
            commands::rebuild_all,
            commands::check_lemonade,
            commands::list_chat_models,
            commands::set_chat_model,
            commands::set_backend_config,
        ])
        .setup(|app| {
            let show_i = MenuItem::with_id(app, "show", "Open", true, None::<&str>)?;
            let add_folder_i =
                MenuItem::with_id(app, "add_folder", "Add Folder…", true, None::<&str>)?;
            let quit_i = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;
            let separator = PredefinedMenuItem::separator(app)?;
            let menu = Menu::with_items(app, &[&show_i, &add_folder_i, &separator, &quit_i])?;

            TrayIconBuilder::new()
                .icon(app.default_window_icon().unwrap().clone())
                .menu(&menu)
                .show_menu_on_left_click(false)
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "show" => {
                        if let Some(window) = app.get_webview_window("main") {
                            let _ = window.show();
                            let _ = window.set_focus();
                        }
                    }
                    "add_folder" => {
                        commands::add_folder_dialog(app.clone());
                    }
                    "quit" => {
                        app.exit(0);
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        let app = tray.app_handle();
                        if let Some(window) = app.get_webview_window("main") {
                            let _ = window.show();
                            let _ = window.set_focus();
                        }
                    }
                })
                .build(app)?;

            // Launched by the OS at login: stay in the tray rather than stealing focus
            // with a window. A user-initiated launch still opens normally.
            if std::env::args().any(|arg| arg == AUTOSTART_FLAG) {
                if let Some(window) = app.get_webview_window("main") {
                    let _ = window.hide();
                }
            }

            seed_and_backfill_index(app.handle());
            watcher::start(app.handle().clone());

            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                // Closing the window hides it to tray instead of quitting the app.
                let _ = window.hide();
                api.prevent_close();
                let _ = window.emit("window-hidden", ());
            }
        })
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

#[cfg(feature = "gui")]
fn tidy_path(path: std::path::PathBuf) -> std::path::PathBuf {
    let Ok(canonical) = path.canonicalize() else {
        return path;
    };
    let text = canonical.to_string_lossy().to_string();
    match text.strip_prefix(r"\\?\") {
        Some(rest) if !rest.starts_with("UNC\\") => std::path::PathBuf::from(rest),
        _ => canonical,
    }
}

#[cfg(feature = "gui")]
fn locate_sample_folder(app: &tauri::AppHandle) -> Option<std::path::PathBuf> {
    if let Ok(resource_dir) = app.path().resource_dir() {
        for candidate in [resource_dir.join("_up_").join("sample"), resource_dir.join("sample")] {
            if candidate.exists() {
                return Some(tidy_path(candidate));
            }
        }
    }
    let dev_candidate = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../sample");
    if dev_candidate.exists() {
        return Some(tidy_path(dev_candidate));
    }
    None
}

#[cfg(feature = "gui")]
pub(crate) async fn run_index_job(app: &tauri::AppHandle, folder: &str) {
    let _operation = OPERATION.lock().await;
    let store = app.state::<VectorStore>();
    let client = app.state::<LemonadeClient>();
    let config_state = app.state::<ConfigState>();
    let jobs = app.state::<IndexJobs>();

    let embedding_model = {
        config_state
            .0
            .lock()
            .unwrap()
            .effective_embedding_model()
            .to_string()
    };

    if !config_state
        .0
        .lock()
        .unwrap()
        .folders
        .iter()
        .any(|f| f == folder)
    {
        return;
    }
    let token = jobs.start(folder);
    let _ = app.emit("index-progress", folder);
    let progress_app = app.clone();
    let on_progress = |p: rag::IndexProgress| {
        let _ = progress_app.emit("index-progress-detail", p);
    };
    let result = rag::index_folder_with_embedding(
        &store,
        &client,
        folder,
        &embedding_model,
        &token,
        &on_progress,
    )
    .await;
    jobs.finish(folder, &token);

    match result {
        Ok(stats) => {
            let _ = app.emit("index-updated", store.stats());
            let _ = app.emit("index-done", stats);
        }
        Err(err) => {
            let _ = app.emit("index-error", err);
        }
    }
}

#[cfg(feature = "gui")]
fn seed_and_backfill_index(app: &tauri::AppHandle) {
    let config_state = app.state::<ConfigState>();

    let is_empty = config_state.0.lock().unwrap().folders.is_empty();
    if is_empty {
        if let Some(sample_dir) = locate_sample_folder(app) {
            let sample_str = sample_dir.to_string_lossy().to_string();
            let mut cfg = config_state.0.lock().unwrap();
            cfg.folders.push(sample_str);
            let _ = config::save(&cfg);
        }
    }

    let folders = config_state.0.lock().unwrap().folders.clone();
    if folders.is_empty() {
        return;
    }

    let app_handle = app.clone();
    tauri::async_runtime::spawn(async move {
        for folder in folders {
            run_index_job(&app_handle, &folder).await;
        }
    });
}
