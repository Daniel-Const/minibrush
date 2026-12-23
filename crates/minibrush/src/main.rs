//! Starts the app. A model to open can follow on the command line.

// Release builds on Windows shouldn't open a console next to the window.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let first = std::env::args_os().nth(1).map(PathBuf::from);
    let Err(why) = minibrush::app::run(first) else {
        return ExitCode::SUCCESS;
    };
    eprintln!("{why}");
    // Most people don't start it from a terminal.
    rfd::MessageDialog::new()
        .set_level(rfd::MessageLevel::Error)
        .set_title("minibrush")
        .set_description(why)
        .show();
    ExitCode::FAILURE
}
