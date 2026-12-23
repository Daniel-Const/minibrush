//! Reading model files.
//!
//! Files come from strangers, so every offset, index and count in them is
//! checked before use.

mod accessor;
mod container;
mod image;
mod read;
mod scene;

use std::fmt;
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use minibrush_core::{Model, StartPaint};

pub use read::GltfSource;

pub struct Opened {
    pub model: Model,
    pub start: StartPaint,
    /// What saving needs to write the file back.
    pub source: GltfSource,
    /// Base colour pictures that were missing, unreadable or outside the
    /// model's folder, in file order: each one's `uri`, or its name, or
    /// `image N`.
    pub missing_images: Vec<String>,
    /// Whether any picture in it was painted with minibrush.
    pub made_by_us: bool,
}

/// Why a file could not be opened. `Display` gives the text to show.
#[derive(Debug)]
pub enum OpenError {
    NotFound,
    NotAModel,
    /// The kind of compression.
    Compressed(String),
    /// The name of a glTF extension we don't have.
    NeedsExtension(String),
    /// A sentence saying what is wrong.
    Broken(String),
    Empty,
}

impl fmt::Display for OpenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OpenError::NotFound => write!(f, "That file isn't there."),
            OpenError::NotAModel => write!(f, "That doesn't look like a .glb or .gltf model."),
            OpenError::Compressed(kind) => write!(
                f,
                "This file uses {kind} compression, which minibrush can't read yet. \
                 Try exporting again with compression turned off."
            ),
            OpenError::NeedsExtension(name) => write!(
                f,
                "This file needs the glTF extension {name}, which minibrush can't read yet."
            ),
            OpenError::Broken(why) => write!(f, "{why}"),
            OpenError::Empty => write!(f, "There are no triangles to paint in this file."),
        }
    }
}

impl std::error::Error for OpenError {}

fn broken(why: &str) -> OpenError {
    OpenError::Broken(why.to_owned())
}

/// The error for anything in the file that contradicts itself.
fn damaged() -> OpenError {
    broken("This file is damaged.")
}

/// Opens a `.glb` or `.gltf`, along with the files beside it that it names.
pub fn open(path: &Path) -> Result<Opened, OpenError> {
    let mut budget = container::MAX_BYTES;
    let bytes = read_file(path, &mut budget).map_err(|e| match e.kind() {
        io::ErrorKind::NotFound => OpenError::NotFound,
        io::ErrorKind::FileTooLarge => broken("This file is too big for minibrush."),
        _ => broken("This file couldn't be read."),
    })?;
    let folder = path.parent().unwrap_or(Path::new(""));
    read::read(container::parse(&bytes, Some(folder))?)
}

/// Opens a `.glb` held in memory. It can't reach other files, so pictures
/// kept outside are missing, and a buffer kept outside is an error.
pub fn open_bytes(bytes: &[u8]) -> Result<Opened, OpenError> {
    if !bytes.starts_with(container::GLB_MAGIC) {
        return Err(OpenError::NotAModel);
    }
    read::read(container::parse(bytes, None)?)
}

/// Reads an ordinary file no longer than `budget`, and takes its length off.
fn read_file(path: &Path, budget: &mut u64) -> io::Result<Vec<u8>> {
    // Reading a pipe or a device could wait for ever.
    if !std::fs::metadata(path)?.is_file() {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let mut bytes = Vec::new();
    File::open(path)?
        .take(*budget + 1)
        .read_to_end(&mut bytes)?;
    *budget = budget
        .checked_sub(bytes.len() as u64)
        .ok_or(io::ErrorKind::FileTooLarge)?;
    Ok(bytes)
}
