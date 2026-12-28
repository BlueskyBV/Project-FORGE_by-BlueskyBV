// The source's own digest, compiled in: the loader refuses a library built from other source.
// FNV-1a, 64 bits, over src/*.rs's bytes, in the order of their names, less carriage returns, so a
// checkout with Windows line endings digests the same (forge_numeric/_core.py computes the same).
fn main() {
    let mut files: Vec<_> = std::fs::read_dir("src")
        .expect("src")
        .map(|e| e.expect("src").path())
        .filter(|p| p.extension().is_some_and(|x| x == "rs"))
        .collect();
    files.sort();
    let mut h: u64 = 0xcbf29ce484222325;
    for file in files {
        let source = std::fs::read(&file).expect("a source file");
        for b in source.into_iter().filter(|&b| b != b'\r') {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    println!("cargo:rustc-env=FNUM_SOURCE={:016x}", h);
    println!("cargo:rerun-if-changed=src");
}
