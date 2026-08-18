//! Builds the vendored, commit-pinned llama.cpp and generates FFI bindings.
//!
//! Vendoring rather than depending on a published binding crate is a section 7
//! requirement: the sequence-management surface we rely on most heavily is the
//! one upstream churns most (`llama_kv_cache_seq_rm` -> `llama_memory_seq_rm`
//! has already landed), and taking a third party's pin schedule on exactly that
//! surface defeats the purpose of pinning.

use std::{env, path::PathBuf};

fn target_is_windows() -> bool {
    env::var("TARGET")
        .map(|t| t.contains("windows"))
        .unwrap_or(false)
}

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let vendor = manifest.join("../../vendor/llama.cpp");

    if !vendor.join("include/llama.h").exists() {
        panic!(
            "vendored llama.cpp missing at {}\n\
             run: git submodule update --init --recursive",
            vendor.display()
        );
    }

    let cuda = cfg!(feature = "cuda") || env::var("SGRAPH_CUDA").as_deref() == Ok("1");

    let mut cfg = cmake::Config::new(&vendor);

    if cuda {
        // CUDA 12.8 ships its MSBuild integration only into VS 2022 (v170), and
        // its host_config.h rejects _MSC_VER >= 1950 outright -- so VS 2026's
        // MSVC 14.51 fails twice over: "No CUDA toolset found" at configure
        // time, and an unsupported-host-compiler error from nvcc if that were
        // worked around. Pin the generator to the toolset nvcc accepts.
        // Override with CMAKE_GENERATOR (e.g. "Ninja") in a dev shell.
        if env::var("CMAKE_GENERATOR").is_err() && target_is_windows() {
            cfg.generator("Visual Studio 17 2022");
        }

        // Building every CUDA architecture is the single largest cost in this
        // build. "native" targets the GPU actually present. Set
        // SGRAPH_CUDA_ARCH (e.g. "80;86;89;120") for a distributable build.
        let arch = env::var("SGRAPH_CUDA_ARCH").unwrap_or_else(|_| "native".to_string());
        cfg.define("CMAKE_CUDA_ARCHITECTURES", arch);
    }

    cfg.define("BUILD_SHARED_LIBS", "OFF")
        // Every one of these defaults to ${LLAMA_STANDALONE}, which is ON
        // because we point CMake at the vendored root. Left alone, the build
        // pulls in the unified app, cpp-httplib, and a web UI that is
        // DOWNLOADED FROM A HUGGINGFACE BUCKET AT BUILD TIME. None of that is
        // acceptable in a build script for a local-first tool.
        .define("LLAMA_BUILD_COMMON", "OFF")
        .define("LLAMA_BUILD_TESTS", "OFF")
        .define("LLAMA_BUILD_TOOLS", "OFF")
        .define("LLAMA_BUILD_EXAMPLES", "OFF")
        .define("LLAMA_BUILD_SERVER", "OFF")
        .define("LLAMA_BUILD_APP", "OFF")
        .define("LLAMA_BUILD_UI", "OFF")
        .define("LLAMA_USE_PREBUILT_UI", "OFF")
        .define("LLAMA_OPENSSL", "OFF")
        .define("GGML_CCACHE", "OFF")
        .define("GGML_CUDA", if cuda { "ON" } else { "OFF" })
        // GGML_NATIVE bakes in -march=native. Off, so a build artifact stays
        // valid across machines and CI does not silently produce a binary that
        // SIGILLs elsewhere.
        .define("GGML_NATIVE", "OFF")
        // Always optimize the vendored C++, even under a plain `cargo build`.
        // We never step into ggml, and a debug ggml makes the Mirostat
        // equivalence run (step 10.7) unusably slow.
        .profile("Release");

    let dst = cfg.build();

    // Discover the produced libraries rather than hardcoding names. ggml's
    // backend libraries vary with configuration (ggml-cpu, ggml-cuda, arch
    // variants) and upstream renames them; a hardcoded list is one more thing
    // that breaks on a version bump.
    let mut lib_dirs = Vec::new();
    let mut libs: Vec<String> = Vec::new();
    for sub in ["lib", "lib64", "bin"] {
        let dir = dst.join(sub);
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut found_here = false;
        for entry in entries.flatten() {
            let path = entry.path();
            if !matches!(path.extension().and_then(|e| e.to_str()), Some("lib" | "a")) {
                continue;
            }
            let stem = path.file_stem().unwrap().to_string_lossy().to_string();
            libs.push(stem.strip_prefix("lib").unwrap_or(&stem).to_string());
            found_here = true;
        }
        if found_here {
            lib_dirs.push(dir);
        }
    }

    if libs.is_empty() {
        panic!(
            "no static libraries found under {}; the CMake install layout changed",
            dst.display()
        );
    }

    // Dependents before dependencies, for linkers that care about order.
    fn rank(name: &str) -> u8 {
        match name {
            "llama" => 0,
            "ggml" => 1,
            "ggml-base" => 4,
            n if n.starts_with("ggml-cpu") => 2,
            n if n.starts_with("ggml-") => 3,
            _ => 5,
        }
    }
    libs.sort_by_key(|l| (rank(l), l.clone()));
    libs.dedup();

    for dir in &lib_dirs {
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
    for lib in &libs {
        println!("cargo:rustc-link-lib=static={lib}");
    }
    eprintln!("sgraph-llama: linking {libs:?}");

    if cuda {
        if let Ok(cuda_path) = env::var("CUDA_PATH") {
            let root = PathBuf::from(cuda_path);
            for sub in ["lib/x64", "lib64", "lib"] {
                println!(
                    "cargo:rustc-link-search=native={}",
                    root.join(sub).display()
                );
            }
        }
        // "cuda" is the driver-API stub (cuMemCreate, cuDeviceGet, ...), which
        // ggml-cuda's VMM pool needs and which cudart does NOT provide.
        for lib in ["cudart", "cuda", "cublas", "cublasLt"] {
            println!("cargo:rustc-link-lib=dylib={lib}");
        }
    }

    // C++ runtime. MSVC links its own; everything else needs it named.
    let target = env::var("TARGET").unwrap();
    if !target.contains("msvc") {
        let cxx = if target.contains("apple") {
            "c++"
        } else {
            "stdc++"
        };
        println!("cargo:rustc-link-lib=dylib={cxx}");
    }

    if target.contains("windows") {
        // ggml-cpu probes the registry for CPU topology.
        println!("cargo:rustc-link-lib=dylib=advapi32");
    }

    let bindings = bindgen::Builder::default()
        .header(vendor.join("include/llama.h").to_string_lossy())
        .clang_arg(format!("-I{}", vendor.join("include").display()))
        .clang_arg(format!("-I{}", vendor.join("ggml/include").display()))
        .allowlist_item("llama_.*")
        .allowlist_item("LLAMA_.*")
        .allowlist_item("ggml_.*")
        .allowlist_item("GGML_.*")
        .prepend_enum_name(false)
        .derive_default(true)
        .derive_debug(true)
        .generate()
        .expect("bindgen failed against vendored llama.h");

    bindings
        .write_to_file(PathBuf::from(env::var("OUT_DIR").unwrap()).join("bindings.rs"))
        .expect("could not write bindings");

    println!(
        "cargo:rerun-if-changed={}",
        vendor.join("include/llama.h").display()
    );
    println!("cargo:rerun-if-env-changed=SGRAPH_CUDA");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=SGRAPH_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CMAKE_GENERATOR");
}
