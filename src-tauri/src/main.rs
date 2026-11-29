#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[cfg(feature = "gui")]
fn main() {
    lemonade_context_engine_lib::run()
}

#[cfg(not(feature = "gui"))]
fn main() {
    eprintln!("Built without the `gui` feature. Run `context-lemon-tui` instead.");
}
