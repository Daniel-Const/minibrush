//! Project chores, run as `cargo xtask <name>`.

use std::io::ErrorKind;
use std::path::Path;
use std::process::{Command, ExitCode};

const HELP: &str = "\
Usage: cargo xtask <name>

  snelly    build assets/snelly.glb with Blender";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let done = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["snelly"] => snelly(),
        _ => Err(HELP.to_owned()),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("{why}");
            ExitCode::FAILURE
        }
    }
}

/// Builds the sample model from its script.
fn snelly() -> Result<(), String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask sits in the workspace");
    // Without an exit code of its own, Blender calls a failed script a success.
    let status = Command::new("blender")
        .args(["-b", "--factory-startup", "--python-exit-code", "1"])
        .args(["-P", "tools/make_snelly.py", "--", "assets/snelly.glb"])
        .current_dir(root)
        .status()
        .map_err(|e| match e.kind() {
            ErrorKind::NotFound => {
                "Blender isn't installed, or isn't on your PATH. Snelly is built with it.".into()
            }
            _ => format!("Blender couldn't be started: {e}"),
        })?;
    if status.success() {
        Ok(())
    } else {
        Err("Blender couldn't build Snelly. Its messages are above.".into())
    }
}
