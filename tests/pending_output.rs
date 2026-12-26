//! Exercise the real DX11 readback queue in a child process. No captured
//! meshes, external shaders, test-only failpoints or worker timing are needed.
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn scratch(name: &str) -> PathBuf {
    let base = Path::new(env!("CARGO_TARGET_TMPDIR"));
    fs::create_dir_all(base).unwrap();
    for n in 0.. {
        let dir = base.join(format!("output-{name}-{}-{n}", std::process::id()));
        match fs::create_dir(&dir) {
            Ok(()) => return dir,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => panic!("{}: {e}", dir.display()),
        }
    }
    unreachable!()
}

fn run_failure(dir: &Path, scenes: &[&str], error: &str) -> String {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/덤프");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_apmi-offline-verifier"));
    cmd.current_dir(dir).arg("--profile");
    if scenes.len() > 1 {
        cmd.arg("--batch");
    }
    let result = cmd
        .args(scenes.iter().map(|s| fixtures.join(s)))
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&result.stderr);
    let stdout = String::from_utf8(result.stdout).unwrap().replace('\\', "/");
    assert_eq!(result.status.code(), Some(1), "{stderr}");
    assert!(
        stderr.lines().any(|l| l == format!("Error: {error}")),
        "{stderr}"
    );
    assert_eq!(
        stderr.matches("resolve=gpu").count(),
        scenes.len(),
        "{stderr}"
    );
    assert!(!stdout.contains("SEQUENCE DONE"), "{stdout}");
    stdout
}

fn saved(dir: &Path, stdout: &str, names: &[&str]) {
    let files: Vec<_> = stdout
        .lines()
        .filter_map(|line| line.strip_prefix("RENDERED ")?.split_whitespace().next())
        .collect();
    let present: Vec<_> = names
        .iter()
        .copied()
        .filter(|n| dir.join(n).is_file())
        .collect();
    assert_eq!(
        present,
        names,
        "saved PNGs in {}. stdout={stdout:?}",
        dir.display()
    );
    assert_eq!(files, names, "completion order");
    for name in names {
        let bytes = fs::read(dir.join(name)).unwrap();
        let mut reader = png::Decoder::new(std::io::Cursor::new(bytes))
            .read_info()
            .unwrap();
        let mut pixels = vec![0; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut pixels).unwrap();
        assert_eq!(
            (info.width, info.height, info.color_type),
            (96, 64, png::ColorType::Rgba)
        );
    }
}

fn batch_failure(last: &str, message: &str) {
    let dir = scratch("batch");
    let stdout = run_failure(
        &dir,
        &["000100-still.json", "000100-pose.json", last],
        message,
    );
    saved(&dir, &stdout, &["out/first.png", "out/second.png"]);
    assert_eq!(stdout.matches("POSE DONE:").count(), 1, "{stdout}");
    assert!(stdout.find("RENDERED out/second.png").unwrap() < stdout.find("POSE DONE:").unwrap());
}

#[test]
fn batch_keeps_earlier_frames_on_missing_static_output() {
    batch_failure(
        "0001001-missing.json",
        "Static scene requires non-empty 'output_png' (or provide 'sequence')",
    );
}

#[test]
fn batch_keeps_earlier_frames_on_blank_pose_output() {
    batch_failure(
        "test-blank.json",
        "Pose scene requires non-empty 'output_png'",
    );
}

#[test]
fn sequence_keeps_earlier_frames_on_solver_error() {
    let dir = scratch("sequence");
    // Exact key times keep the first two identity palettes intact. The real
    // solver rejects a non-finite value only when it steps the third frame.
    let mut palette = [0u8; 64];
    for i in [0, 20, 40, 60] {
        palette[i..i + 4].copy_from_slice(&1f32.to_le_bytes());
    }
    palette[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    fs::write(dir.join("third.buf"), palette).unwrap();
    let stdout = run_failure(
        &dir,
        &["100-sequence.json"],
        "Core palette bone 0 is not finite",
    );
    let csv = fs::read_to_string(dir.join("out/metrics.csv")).unwrap();
    assert_eq!(csv.lines().count(), 3, "header + two solved frames");
    assert!(!dir.join("out/f_0002.png").exists());
    saved(&dir, &stdout, &["out/f_0000.png", "out/f_0001.png"]);
}
