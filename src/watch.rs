use std::{
    ffi::CString,
    os::{fd::FromRawFd, unix::ffi::OsStrExt},
    path::PathBuf,
    sync::{
        Arc,
        mpsc::{self, Receiver},
    },
    thread,
};

use anyhow::{Context, Result, ensure};
use gds_fly::{geometry::PhysicalScene, scene::Scene, technology::Technology};

pub fn start(path: PathBuf, layout: Arc<Scene>) -> Result<Receiver<Result<PhysicalScene>>> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(std::path::Path::new("."));
    let parent = parent
        .canonicalize()
        .with_context(|| format!("Watching {}", path.display()))?;
    let name = path
        .file_name()
        .context("Technology path needs a filename")?
        .to_os_string();
    let c_parent = CString::new(parent.as_os_str().as_encoded_bytes())?;
    let fd = unsafe { libc::inotify_init1(libc::IN_CLOEXEC) };
    ensure!(
        fd >= 0,
        "Starting technology watcher: {}",
        std::io::Error::last_os_error()
    );
    let fd = unsafe { std::fs::File::from_raw_fd(fd) };
    let mask = libc::IN_CLOSE_WRITE | libc::IN_MOVED_TO | libc::IN_CREATE;
    let watch = unsafe {
        libc::inotify_add_watch(
            std::os::fd::AsRawFd::as_raw_fd(&fd),
            c_parent.as_ptr(),
            mask,
        )
    };
    ensure!(
        watch >= 0,
        "Watching technology directory: {}",
        std::io::Error::last_os_error()
    );
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        let mut fd = fd;
        let mut bytes = [0_u8; 8192];
        loop {
            let count = match std::io::Read::read(&mut fd, &mut bytes) {
                Ok(n) if n > 0 => n,
                Ok(_) => break,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => {
                    let _ = sender.send(Err(error.into()));
                    break;
                }
            };
            let mut offset = 0;
            let mut changed = false;
            while offset + std::mem::size_of::<libc::inotify_event>() <= count {
                let event: libc::inotify_event =
                    unsafe { std::ptr::read_unaligned(bytes.as_ptr().add(offset).cast()) };
                let start = offset + std::mem::size_of::<libc::inotify_event>();
                let end = start + event.len as usize;
                if end > count {
                    break;
                }
                let length = bytes[start..end]
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(event.len as usize);
                if std::ffi::OsStr::from_bytes(&bytes[start..start + length]) == name {
                    changed = true;
                }
                offset = end;
            }
            if changed {
                let result = Technology::load(&path)
                    .and_then(|tech| PhysicalScene::build(&layout, &tech, false));
                if sender.send(result).is_err() {
                    break;
                }
            }
        }
    });
    Ok(receiver)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gds_fly::gds::Library;

    #[test]
    fn atomic_replacement_rebuilds_without_reloading_layout() {
        let library = Library::open(std::path::Path::new("tests/fixtures/layout.gds")).unwrap();
        let raw = Arc::new(Scene::build(&library, *library.roots().last().unwrap()).unwrap());
        let directory = std::env::temp_dir().join(format!(
            "gds-fly-watch-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("tech.toml");
        let temporary = directory.join("tech.toml.tmp");
        let receiver = start(path.clone(), raw.clone()).unwrap();
        Technology::synthetic(&raw.layers, raw.bounds_microns.max_element())
            .unwrap()
            .definition
            .save(&temporary)
            .unwrap();
        std::fs::rename(&temporary, &path).unwrap();
        let scene = receiver
            .recv_timeout(std::time::Duration::from_secs(3))
            .unwrap()
            .unwrap();
        assert!(!scene.illustrative);
        assert_eq!(scene.structures.len(), raw.layers.len());
        std::fs::write(&temporary, "not valid TOML =").unwrap();
        std::fs::rename(&temporary, &path).unwrap();
        assert!(
            receiver
                .recv_timeout(std::time::Duration::from_secs(3))
                .unwrap()
                .is_err()
        );
        Technology::synthetic(&raw.layers, raw.bounds_microns.max_element())
            .unwrap()
            .definition
            .save(&temporary)
            .unwrap();
        std::fs::rename(&temporary, &path).unwrap();
        assert!(
            receiver
                .recv_timeout(std::time::Duration::from_secs(3))
                .unwrap()
                .is_ok()
        );
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(directory).unwrap();
    }
}
