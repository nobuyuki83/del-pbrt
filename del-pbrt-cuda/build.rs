//! Compile each ".cu" file in the "cuda" directory into a fatbin,
//! which is embedded in the crate through the generated "fatbins.rs"

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

fn nvcc_command() -> Command {
    let cuda_path = env::var("CUDA_PATH").unwrap_or_else(|_| {
        if cfg!(target_os = "linux") {
            "/usr/local/cuda".to_string()
        } else {
            panic!("CUDA_PATH is not set. The CUDA Toolkit is necessary to build del-pbrt-cuda");
        }
    });
    let mut cmd = Command::new(Path::new(&cuda_path).join("bin").join("nvcc"));
    if let Ok(value) = env::var("NVCC_CCBIN") {
        cmd.arg("-ccbin").arg(value);
    }
    cmd
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=cuda");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=NVCC_CCBIN");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let geo_dir = out_dir.join("del_geo");
    fs::create_dir_all(&geo_dir).unwrap();
    del_geo_cpp_headers::HEADERS.write_files(&geo_dir);

    let mut paths: Vec<PathBuf> = fs::read_dir("cuda")
        .expect("failed to read the cuda directory")
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "cu"))
        .collect();
    paths.sort();

    // the nvcc processes run in parallel
    let mut children = vec![];
    let mut rs = String::from("static FATBINS: &[(&str, &[u8])] = &[\n");
    for path in &paths {
        let name = path.file_stem().unwrap().to_str().unwrap();
        let mut cmd = nvcc_command();
        // "--threads=0" compiles for the architectures below in parallel
        cmd.args(["-std=c++17", "-fatbin", "--threads=0"]).arg(path);
        cmd.arg("-I").arg(&out_dir);
        cmd.arg("-o").arg(out_dir.join(format!("{name}.fatbin")));
        cmd.args([
            "-gencode=arch=compute_75,code=sm_75",
            "-gencode=arch=compute_80,code=sm_80",
            "-gencode=arch=compute_86,code=sm_86",
            "-gencode=arch=compute_89,code=sm_89",
            "-gencode=arch=compute_89,code=compute_89", // PTX for newer GPUs
        ]);
        children.push(cmd.spawn().expect("failed to run nvcc"));
        rs += &format!(
            "    (\"{name}\", include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{name}.fatbin\"))),\n"
        );
    }
    rs += "];\n";
    fs::write(out_dir.join("fatbins.rs"), rs).unwrap();
    for mut child in children {
        assert!(child.wait().unwrap().success(), "nvcc failed");
    }
}
