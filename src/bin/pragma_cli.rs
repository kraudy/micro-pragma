use micro_pragma::{EntityTimeline, InferWorkspace, PragmaEngine, PreTokenizedInput, ScoreOutput};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::time::Instant;

#[derive(Deserialize)]
struct BatchFile {
    cases: Vec<BatchCase>,
}

#[derive(Deserialize)]
struct BatchCase {
    name: String,
    tokenized: Option<PreTokenizedInput>,
    raw: Option<EntityTimeline>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum CliInput {
    Batch(BatchFile),
    PreTokenized(PreTokenizedInput),
    Timeline(EntityTimeline),
}

#[derive(Serialize)]
struct CaseOutput {
    name: String,
    dtype: &'static str,
    n_events: usize,
    latency_us: u128,
    embedding: Vec<f32>,
    scores: BTreeMap<String, f64>,
}

#[derive(Serialize)]
struct BatchOutput {
    cases: Vec<CaseOutput>,
}

#[derive(Serialize)]
struct BenchOutput {
    dtype: &'static str,
    iters: usize,
    n_events: usize,
    mean_us: f64,
    p50_us: u128,
    p95_us: u128,
    min_us: u128,
    max_us: u128,
}

fn usage() -> ! {
    eprintln!(
        "Usage:\n  pragma-cli [parity] --metadata <metadata.json> --weights <model.bin> --input <input.json> [--mode tokenized|raw]\n  pragma-cli bench    --metadata <metadata.json> --weights <model.bin> --input <input.json> [--iters 200] [--mode tokenized|raw]"
    );
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        usage();
    }

    let (cmd, mut i) = match args[1].as_str() {
        "parity" | "bench" => (args[1].as_str(), 2usize),
        _ => ("parity", 1usize),
    };

    let mut meta_path = String::new();
    let mut weights_path = String::new();
    let mut input_path = String::new();
    let mut mode = "tokenized".to_string();
    let mut iters: usize = 200;

    while i < args.len() {
        match args[i].as_str() {
            "--meta" | "--metadata" if i + 1 < args.len() => {
                meta_path = args[i + 1].clone();
                i += 2;
            }
            "--weights" if i + 1 < args.len() => {
                weights_path = args[i + 1].clone();
                i += 2;
            }
            "--input" if i + 1 < args.len() => {
                input_path = args[i + 1].clone();
                i += 2;
            }
            "--mode" if i + 1 < args.len() => {
                mode = args[i + 1].clone();
                i += 2;
            }
            "--iters" if i + 1 < args.len() => {
                iters = args[i + 1].parse().unwrap_or_else(|_| usage());
                i += 2;
            }
            _ => usage(),
        }
    }
    if meta_path.is_empty() || weights_path.is_empty() || input_path.is_empty() {
        usage();
    }

    let engine = PragmaEngine::load(&meta_path, &weights_path).unwrap_or_else(|e| {
        eprintln!("ERROR loading model: {e}");
        std::process::exit(1);
    });

    let raw_input = fs::read_to_string(&input_path).unwrap_or_else(|e| {
        eprintln!("ERROR reading input '{input_path}': {e}");
        std::process::exit(1);
    });
    let parsed: CliInput = serde_json::from_str(&raw_input).unwrap_or_else(|e| {
        eprintln!("ERROR parsing input JSON: {e}");
        std::process::exit(1);
    });

    let mut ws = engine.new_workspace();

    let score_case = |c: &BatchCase, ws: &mut InferWorkspace| -> Result<ScoreOutput, String> {
        if mode == "raw" {
            let raw = c.raw.as_ref().ok_or("case missing 'raw' field")?;
            engine.score_timeline_with(raw, ws)
        } else {
            let tok = c.tokenized.as_ref().ok_or("case missing 'tokenized' field")?;
            engine.score_pretokenized_with(tok, ws)
        }
    };

    if cmd == "parity" {
        match parsed {
            CliInput::Batch(batch) => {
                let mut out_cases = Vec::with_capacity(batch.cases.len());
                for c in &batch.cases {
                    let t0 = Instant::now();
                    let res = score_case(c, &mut ws).unwrap_or_else(|e| {
                        eprintln!("ERROR scoring case '{}': {e}", c.name);
                        std::process::exit(1);
                    });
                    let latency_us = t0.elapsed().as_micros();
                    out_cases.push(CaseOutput {
                        name: c.name.clone(),
                        dtype: engine.weight_dtype(),
                        n_events: res.n_events,
                        latency_us,
                        embedding: res.embedding,
                        scores: res.scores,
                    });
                }
                println!("{}", serde_json::to_string(&BatchOutput { cases: out_cases }).unwrap());
            }
            CliInput::PreTokenized(p) => {
                let t0 = Instant::now();
                let res = engine.score_pretokenized_with(&p, &mut ws).unwrap_or_else(|e| {
                    eprintln!("ERROR scoring: {e}");
                    std::process::exit(1);
                });
                let out = CaseOutput {
                    name: "single".into(),
                    dtype: engine.weight_dtype(),
                    n_events: res.n_events,
                    latency_us: t0.elapsed().as_micros(),
                    embedding: res.embedding,
                    scores: res.scores,
                };
                println!("{}", serde_json::to_string(&out).unwrap());
            }
            CliInput::Timeline(t) => {
                let t0 = Instant::now();
                let res = engine.score_timeline_with(&t, &mut ws).unwrap_or_else(|e| {
                    eprintln!("ERROR scoring: {e}");
                    std::process::exit(1);
                });
                let out = CaseOutput {
                    name: "single".into(),
                    dtype: engine.weight_dtype(),
                    n_events: res.n_events,
                    latency_us: t0.elapsed().as_micros(),
                    embedding: res.embedding,
                    scores: res.scores,
                };
                println!("{}", serde_json::to_string(&out).unwrap());
            }
        }
    } else {
        // Bench mode: benchmark the first batch case or single input
        let run_bench = |ws: &mut InferWorkspace| -> Result<ScoreOutput, String> {
            match &parsed {
                CliInput::Batch(b) => {
                    let first = b.cases.first().ok_or("empty batch")?;
                    score_case(first, ws)
                }
                CliInput::PreTokenized(p) => engine.score_pretokenized_with(p, ws),
                CliInput::Timeline(t) => engine.score_timeline_with(t, ws),
            }
        };

        let mut n_events = 0;
        for _ in 0..5 {
            let res = run_bench(&mut ws).unwrap_or_else(|e| {
                eprintln!("ERROR warmup: {e}");
                std::process::exit(1);
            });
            n_events = res.n_events;
        }
        let mut times = Vec::with_capacity(iters.max(1));
        for _ in 0..iters.max(1) {
            let t0 = Instant::now();
            let _ = std::hint::black_box(run_bench(&mut ws).unwrap());
            times.push(t0.elapsed().as_micros());
        }
        times.sort_unstable();
        let sum: u128 = times.iter().sum();
        let mean_us = (sum as f64) / (times.len() as f64);
        let p50_us = times[times.len() / 2];
        let p95_idx = ((times.len() * 95) / 100).min(times.len() - 1);
        let p95_us = times[p95_idx];
        let out = BenchOutput {
            dtype: engine.weight_dtype(),
            iters: times.len(),
            n_events,
            mean_us,
            p50_us,
            p95_us,
            min_us: times[0],
            max_us: *times.last().unwrap(),
        };
        println!("{}", serde_json::to_string_pretty(&out).unwrap());
    }
}
