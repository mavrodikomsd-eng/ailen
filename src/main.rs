use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use ailen::position::{extra_planes_from_oriented, EXTRA_PLANES};

const REC_IN_BYTES: usize = 208;

fn featurize_file(src: &Path, dst: &Path) -> Result<usize, String> {
    let f_in = File::open(src).map_err(|e| format!("open {}: {e}", src.display()))?;
    let mut reader = BufReader::with_capacity(1 << 20, f_in);
    let mut data = Vec::new();
    reader
        .read_to_end(&mut data)
        .map_err(|e| format!("read {}: {e}", src.display()))?;

    if data.len() % REC_IN_BYTES != 0 {
        return Err(format!(
            "{} size {} is not a multiple of {}",
            src.display(),
            data.len(),
            REC_IN_BYTES
        ));
    }

    let n = data.len() / REC_IN_BYTES;
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let f_out = File::create(dst).map_err(|e| format!("create {}: {e}", dst.display()))?;
    let mut writer = BufWriter::with_capacity(1 << 20, f_out);

    for i in 0..n {
        let rec = &data[i * REC_IN_BYTES..(i + 1) * REC_IN_BYTES];
        let mut p_bb = [0u64; 12];
        for (k, slot) in p_bb.iter_mut().enumerate() {
            let b: [u8; 8] = rec[k * 8..(k + 1) * 8].try_into().unwrap();
            *slot = u64::from_le_bytes(b);
        }
        let extra: [u64; EXTRA_PLANES] = extra_planes_from_oriented(&p_bb);
        writer.write_all(rec).map_err(|e| e.to_string())?;
        for &bb in &extra {
            writer
                .write_all(&bb.to_le_bytes())
                .map_err(|e| e.to_string())?;
        }
    }
    writer.flush().map_err(|e| e.to_string())?;
    Ok(n)
}

fn run_featurize(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err("Usage: ailen featurize <out_dir> <in_path1> [in_path2 ...]".to_string());
    }
    let out_dir = PathBuf::from(&args[0]);
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;

    let mut inputs = Vec::new();
    for arg in &args[1..] {
        let p = PathBuf::from(arg);
        if p.is_dir() {
            let mut files: Vec<PathBuf> = fs::read_dir(&p)
                .map_err(|e| e.to_string())?
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|x| x.extension().and_then(|s| s.to_str()) == Some("bin"))
                .collect();
            files.sort();
            inputs.extend(files);
        } else if p.is_file() {
            inputs.push(p);
        }
    }

    let mut total = 0usize;
    for (idx, src) in inputs.iter().enumerate() {
        let stem = src.parent().and_then(|p| p.file_name()).and_then(|s| s.to_str()).unwrap_or("shard");
        let fname = src.file_name().and_then(|s| s.to_str()).unwrap_or("data.bin");
        let dst = out_dir.join(format!("{idx:03}_{stem}_{fname}"));
        let count = featurize_file(src, &dst)?;
        total += count;
    }
    println!("Featurized {} shard(s), {} total records -> {}", inputs.len(), total, out_dir.display());
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("featurize") {
        if let Err(err) = run_featurize(&args[2..]) {
            eprintln!("featurize error: {err}");
            std::process::exit(1);
        }
        return;
    }
    ailen::uci::run_uci_loop();
}
