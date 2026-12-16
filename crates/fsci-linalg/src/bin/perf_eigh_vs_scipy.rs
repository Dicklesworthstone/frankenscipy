//! Dense symmetric `eigh` versus a LIVE SciPy 1.17.1 incumbent, in ONE invocation.
//!
//! WHY THIS BINARY EXISTS. `frankenscipy-ll0kk` recorded eigh at 1.32x (n=256) and
//! 2.73x (n=512) SLOWER than scipy, and `frankenscipy-2o0vp` then rejected the
//! WY-blocked reduction. Every one of those numbers came from a remembered SciPy
//! figure captured in a separate run. This harness re-decides the gap under the
//! campaign's evidence rule: the incumbent runs live, on this host, inside the same
//! process tree, on the SAME matrix bytes, interleaved round-by-round with our arm.
//!
//! Contract (mirrors `perf_bdf_diag_newton`, plus the incumbent):
//!   1. line 1 is the SHA-256 of this binary's own ELF, read from `/proc/self/exe`
//!      inside the process — a shell-side hash cannot prove which build ran;
//!   2. provenance is OBSERVED, not requested: peak thread count is sampled from
//!      `/proc/self/task` by a poller thread on both sides, never assumed from a
//!      `*_NUM_THREADS` variable;
//!   3. both SciPy arms are screened: `scipy1` has every BLAS thread-count variable
//!      pinned to 1, `scipyN` is left at the deployment default. Reporting only the
//!      pinned arm would flatter a multi-threaded Rust arm;
//!   4. AGREEMENT BEFORE TIMING: our eigenvalues are compared against SciPy's on the
//!      same bytes and the run aborts if they disagree beyond the tolerance contract
//!      (`eigh` is tolerance-based, not bit-exact) — a fast arm that solved a
//!      different problem is not a result;
//!   5. every ratio is paired with its A/A null (`fsci`/`fsci` and `scipy1`/`scipy1`)
//!      measured in the SAME invocation; a null that misses 1.0 invalidates the row.
//!
//! Run: `cargo run --release --bin perf_eigh_vs_scipy --features eigh-incumbent-bench -- [sizes] [rounds] [min_of]`
//!   e.g. `... -- 256,512,768,1024 9 2`

#[cfg(feature = "eigh-incumbent-bench")]
mod bench {
    use fsci_linalg::{
        DecompOptions, EIGH_DSYMV_FORCE_SCALAR, PUBLIC_NATIVE_EIGH_MIN_DIM_OVERRIDE, eigh,
    };
    use fsci_runtime::scipy_incumbent::ScipyIncumbent;
    use sha2::{Digest, Sha256};
    use std::hint::black_box;
    use std::io::{BufRead, BufReader, Write};
    use std::process::{Child, ChildStdin, ChildStdout, Stdio};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Instant;

    /// Relative eigenvalue agreement our native path contracts for (it is a
    /// tolerance-based solver, so bit-equality with LAPACK is not on offer).
    const MAX_EIGENVALUE_REL_DIFF: f64 = 1.0e-8;

    const PYTHON_ORACLE: &str = r#"
import hashlib
import os
import sys
import collections
import threading
import time

import numpy as np
import scipy
from scipy import linalg
import scipy.linalg._decomp as _decomp

N = int(os.environ["FSCI_EIGH_N"])
EXPECTED_BYTES = N * N * 8
raw = sys.stdin.buffer.read(EXPECTED_BYTES)
if len(raw) != EXPECTED_BYTES:
    raise RuntimeError(f"fixture byte count mismatch: expected {EXPECTED_BYTES}, got {len(raw)}")
FIXTURE_SHA256 = hashlib.sha256(raw).hexdigest()
A = np.frombuffer(raw, dtype="<f8").reshape(N, N).copy()
if not np.array_equal(A, A.T):
    raise RuntimeError("fixture is not exactly symmetric")

PEAK_TASKS = len(os.listdir("/proc/self/task"))
STOP = threading.Event()
# Thread NAMES, not just the count (frankenscipy-ll0kk). Capping
# OPENBLAS_NUM_THREADS and its five siblings at the cpuset left the count at 20
# on a 10-core box, unchanged, so those variables were never what spawned them.
# /proc/<tid>/comm says WHAT the threads are -- OpenBLAS workers are named
# openblas-*, a Python pool is Thread-N, and anything else points somewhere new.
THREAD_NAMES = {}

def poll_tasks():
    global PEAK_TASKS
    while not STOP.is_set():
        tids = os.listdir("/proc/self/task")
        count = len(tids)
        if count > PEAK_TASKS:
            PEAK_TASKS = count
        for tid in tids:
            if tid not in THREAD_NAMES:
                try:
                    with open(f"/proc/self/task/{tid}/comm") as fh:
                        THREAD_NAMES[tid] = fh.read().strip()
                except OSError:
                    pass
        STOP.wait(0.002)

POLLER = threading.Thread(target=poll_tasks, daemon=True)
POLLER.start()

def run():
    return linalg.eigh(A)

# Warmup is outside every timer: first call pays BLAS buffer allocation.
W, V = run()
if W.shape != (N,) or V.shape != (N, N):
    raise RuntimeError("unexpected eigh output shape")

try:
    engine_path = np.__config__.CONFIG["Build Dependencies"]["blas"]["name"]
except Exception:
    engine_path = "unknown"
decomp_path = _decomp.__file__
with open(decomp_path, "rb") as handle:
    DECOMP_SHA256 = hashlib.sha256(handle.read()).hexdigest()
fsci_loaded = any(name.startswith("fsci") or name.startswith("frankenscipy") for name in sys.modules)

print(
    "READY"
    f" scipy={scipy.__version__}"
    f" numpy={np.__version__}"
    f" blas={engine_path}"
    f" decomp_module={_decomp.__name__}"
    f" decomp_sha256={DECOMP_SHA256}"
    f" fixture_sha256={FIXTURE_SHA256}"
    f" n={N}"
    f" affinity={len(os.sched_getaffinity(0))}"
    f" cpus_allowed={sorted(os.sched_getaffinity(0))}"
    f" peak_tasks={PEAK_TASKS}"
    f" thread_names={sorted(collections.Counter(THREAD_NAMES.values()).items())}"
    f" fsci_loaded={fsci_loaded}"
    f" genuine={scipy.__version__ == '1.17.1' and np.__version__ == '2.4.3' and not fsci_loaded}",
    flush=True,
)

for raw_line in sys.stdin.buffer:
    fields = str(raw_line, "ascii").strip().split()
    if not fields:
        continue
    command = fields[0]
    if command == "EVALS":
        bits = np.asarray(run()[0], dtype="<f8").view("<u8")
        print("EVALS " + ",".join(f"{int(v):016x}" for v in bits), flush=True)
    elif command == "TIME" and len(fields) == 3:
        reps = int(fields[1])
        min_of = int(fields[2])
        if reps <= 0 or min_of <= 0:
            raise RuntimeError("reps and min_of must be positive")
        best = float("inf")
        checksum = 0.0
        for _ in range(min_of):
            started = time.perf_counter_ns()
            for _ in range(reps):
                w, v = run()
                checksum += float(w[0]) + float(v[0, 0])
            elapsed = (time.perf_counter_ns() - started) * 1.0e-9
            if elapsed < best:
                best = elapsed
        print(f"TIME {best:.17e} {checksum:.17e} {PEAK_TASKS}", flush=True)
    elif command == "QUIT":
        STOP.set()
        print(f"BYE {PEAK_TASKS}", flush=True)
        break
    else:
        raise RuntimeError(f"invalid command: {fields!r}")
"#;

    /// A live SciPy child holding one fixture matrix.
    struct Scipy {
        child: Child,
        stdin: ChildStdin,
        stdout: BufReader<ChildStdout>,
        stopped: bool,
        label: &'static str,
    }

    /// Submodules the oracle actually uses. A bare `import scipy` can succeed on an
    /// installation whose compiled submodules do not load, and that difference would
    /// otherwise only surface mid-run.
    const SCIPY_REQUIRED_MODULES: &[&str] = &["scipy.linalg"];

    /// The one live-SciPy incumbent this process compares against, resolved once and PROVEN
    /// by running the import rather than by a path existing (frankenscipy-m5s54).
    ///
    /// The probe pins every BLAS thread variable to 1 while the timed spawn may not. That is
    /// the one difference, it is stated rather than hidden, and it cannot change the answer:
    /// a thread count does not decide whether `import scipy` succeeds. Everything that DOES
    /// decide it -- interpreter, `PYTHONPATH`, user-site policy -- is replayed by
    /// `ScipyIncumbent::command`, and the timed spawn overrides only the thread variables.
    fn incumbent() -> &'static ScipyIncumbent {
        static INCUMBENT: std::sync::OnceLock<ScipyIncumbent> = std::sync::OnceLock::new();
        INCUMBENT.get_or_init(|| {
            let resolved = ScipyIncumbent::resolve_with(&[], SCIPY_REQUIRED_MODULES)
                .unwrap_or_else(|error| panic!("{error}"));
            println!("{}", resolved.provenance_line());
            resolved
        })
    }

    impl Scipy {
        fn start(label: &'static str, n: usize, bytes: &[u8], pin_threads: bool) -> (Self, String) {
            let incumbent = incumbent();
            let python = incumbent.python.clone();
            let mut command = incumbent.command();
            command
                .arg("-u")
                .arg("-c")
                .arg(PYTHON_ORACLE)
                .env("FSCI_EIGH_N", n.to_string())
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit());
            // scipy1 pins every BLAS thread variable to 1. scipyN keeps default
            // parallelism but is now CAPPED AT THE CPUSET rather than left
            // unbounded (frankenscipy-ll0kk).
            //
            // WHY THIS CHANGED, and it is a deliberate change of meaning:
            // unbounded, OpenBLAS spawned 16 threads on a cpuset of 8 and 20 on
            // a cpuset of 10 -- 2x oversubscribed in both cases. The arm then
            // returned 0.0092x-0.0192x, i.e. claiming we were 50-100x faster
            // than LAPACK dsyevd, which is not a measurement, and it drove the
            // worker's loadavg from 2.07 to 9.85 DURING a single cell, widening
            // every null in the run and depressing our own arm. The harness was
            // paying the full measurement-integrity cost of an arm whose
            // numbers were then discarded as implausible.
            //
            // "Default BLAS parallelism, not exceeding the cores we were given"
            // is what any sane deployment does, and unlike the unbounded form it
            // is measurable. This arm no longer answers "what does an
            // unconfigured SciPy do on an oversubscribed box"; it answers "what
            // does a default-threaded SciPy do with this cpuset".
            let thread_keys = [
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            ];
            if pin_threads {
                for key in thread_keys {
                    command.env(key, "1");
                }
            } else {
                let cap = blas_thread_cap(
                    std::thread::available_parallelism().map_or(0, std::num::NonZeroUsize::get),
                )
                .to_string();
                for key in thread_keys {
                    command.env(key, &cap);
                }
            }
            let mut child = command
                .spawn()
                .unwrap_or_else(|error| panic!("spawn live SciPy oracle {python}: {error}"));
            let mut stdin = child.stdin.take().expect("SciPy oracle stdin");
            stdin
                .write_all(bytes)
                .and_then(|()| stdin.flush())
                .expect("send fixture to SciPy");
            let mut stdout = BufReader::new(child.stdout.take().expect("SciPy oracle stdout"));
            let mut ready = String::new();
            stdout.read_line(&mut ready).expect("read SciPy identity");
            assert!(
                ready.starts_with("READY"),
                "live SciPy oracle did not announce itself: {ready:?}"
            );
            (
                Self {
                    child,
                    stdin,
                    stdout,
                    stopped: false,
                    label,
                },
                ready.trim().to_string(),
            )
        }

        fn request(&mut self, command: &str) -> String {
            writeln!(self.stdin, "{command}")
                .and_then(|()| self.stdin.flush())
                .unwrap_or_else(|error| panic!("send {command} to {}: {error}", self.label));
            let mut response = String::new();
            self.stdout
                .read_line(&mut response)
                .unwrap_or_else(|error| panic!("read {command} from {}: {error}", self.label));
            assert!(
                !response.is_empty(),
                "SciPy oracle {} exited during {command}",
                self.label
            );
            response.trim().to_string()
        }

        fn eigenvalues(&mut self) -> Vec<f64> {
            let response = self.request("EVALS");
            let payload = response
                .strip_prefix("EVALS ")
                .unwrap_or_else(|| panic!("malformed EVALS response from {}", self.label));
            payload
                .split(',')
                .map(|value| {
                    u64::from_str_radix(value, 16)
                        .map(f64::from_bits)
                        .unwrap_or_else(|error| panic!("parse SciPy eigenvalue bits: {error}"))
                })
                .collect()
        }

        /// Seconds for the best of `min_of` replicates of `reps` decompositions,
        /// timed by SciPy's own `perf_counter` so IPC never enters the incumbent's
        /// number (the conservative direction — it can only make SciPy look faster).
        fn time(&mut self, reps: usize, min_of: usize) -> (f64, usize) {
            let response = self.request(&format!("TIME {reps} {min_of}"));
            let fields: Vec<&str> = response.split_whitespace().collect();
            assert!(
                fields.len() == 4 && fields[0] == "TIME",
                "malformed TIME response from {}: {response}",
                self.label
            );
            let elapsed: f64 = fields[1].parse().expect("SciPy elapsed");
            let peak: usize = fields[3].parse().expect("SciPy peak tasks");
            assert!(
                elapsed.is_finite() && elapsed > 0.0,
                "invalid SciPy elapsed: {response}"
            );
            (elapsed, peak)
        }

        fn stop(&mut self) -> usize {
            if self.stopped {
                return 0;
            }
            let response = self.request("QUIT");
            let peak = response
                .strip_prefix("BYE ")
                .and_then(|value| value.parse().ok())
                .unwrap_or_else(|| panic!("malformed shutdown from {}: {response}", self.label));
            let status = self.child.wait().expect("wait for SciPy oracle");
            assert!(status.success(), "SciPy oracle exited with {status}");
            self.stopped = true;
            peak
        }
    }

    impl Drop for Scipy {
        fn drop(&mut self) {
            if !self.stopped {
                let _ = self.child.kill();
                let _ = self.child.wait();
            }
        }
    }

    /// Samples `/proc/self/task` until stopped; the maximum it sees is the OBSERVED
    /// thread count for our arm. A requested worker count proves nothing.
    struct ThreadPoller {
        stop: Arc<AtomicBool>,
        peak: Arc<AtomicUsize>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl ThreadPoller {
        fn start() -> Self {
            let stop = Arc::new(AtomicBool::new(false));
            let peak = Arc::new(AtomicUsize::new(1));
            let (stop_worker, peak_worker) = (Arc::clone(&stop), Arc::clone(&peak));
            let handle = std::thread::spawn(move || {
                while !stop_worker.load(Ordering::Relaxed) {
                    if let Ok(entries) = std::fs::read_dir("/proc/self/task") {
                        let count = entries.count();
                        peak_worker.fetch_max(count, Ordering::Relaxed);
                    }
                    std::thread::sleep(std::time::Duration::from_micros(500));
                }
            });
            Self {
                stop,
                peak,
                handle: Some(handle),
            }
        }

        fn finish(mut self) -> usize {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
            self.peak.load(Ordering::Relaxed)
        }
    }

    fn median(mut values: Vec<f64>) -> f64 {
        values.sort_by(f64::total_cmp);
        let len = values.len();
        if len % 2 == 1 {
            values[len / 2]
        } else {
            0.5 * (values[len / 2 - 1] + values[len / 2])
        }
    }

    fn quantile(values: &[f64], q: f64) -> f64 {
        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        let index = ((sorted.len() - 1) as f64 * q).round() as usize;
        sorted[index]
    }

    pub struct Paired {
        pub p50_a: f64,
        pub p50_b: f64,
        pub ratio_p50: f64,
        pub ratio_lo: f64,
        pub ratio_hi: f64,
        pub cv: f64,
        pub rounds: usize,
    }

    fn summarize(ta: Vec<f64>, tb: Vec<f64>, ratios: Vec<f64>) -> Paired {
        let mean = ratios.iter().sum::<f64>() / ratios.len() as f64;
        let var = ratios.iter().map(|r| (r - mean) * (r - mean)).sum::<f64>() / ratios.len() as f64;
        Paired {
            p50_a: median(ta),
            p50_b: median(tb),
            ratio_p50: median(ratios.clone()),
            ratio_lo: quantile(&ratios, 0.025),
            ratio_hi: quantile(&ratios, 0.975),
            cv: var.sqrt() / mean,
            rounds: ratios.len(),
        }
    }

    /// Sampled again after the sweep: a row whose loadavg climbed under it is
    /// not comparable with one measured on a quiet worker, and the fleet has
    /// seen whole boards fail to certify for exactly this reason.
    fn print_loadavg_post() {
        println!("loadavg_post={}", read_trimmed("/proc/loadavg"));
    }

    /// How far the effect sits from parity, in units of the widest A/A null that
    /// certifies it. The ledger requires at least 2.0.
    ///
    /// TAKES THE NULLS EXPLICITLY, and that is the entire point. The first
    /// version of this check computed one margin per CELL from the scipy
    /// comparison and printed `margin_ok=true` while the implementation
    /// comparison sitting beside it was failing the same test at ~0.6x
    /// (frankenscipy-ll0kk). A margin is a property of a COMPARISON paired with
    /// the nulls that bound it, never of the cell it happens to live in.
    ///
    /// Bracketing 1.0 is necessary and NOT sufficient: a null that is
    /// enormously wide also brackets 1.0 -- it passes precisely BECAUSE it is
    /// wide -- so a contended host yields cells that certify while resolving
    /// nothing.
    pub fn null_margin(effect: &Paired, nulls: &[&Paired]) -> f64 {
        let deviation = |p: &Paired| (p.ratio_lo - 1.0).abs().max((p.ratio_hi - 1.0).abs());
        let null_dev = nulls.iter().map(|p| deviation(p)).fold(0.0_f64, f64::max);
        let effect_dev = (effect.ratio_p50 - 1.0).abs();
        if null_dev > 0.0 {
            effect_dev / null_dev
        } else {
            f64::INFINITY
        }
    }

    pub const MIN_NULL_MARGIN: f64 = 2.0;

    /// An incumbent arm this much slower than ours on a dense symmetric
    /// eigendecomposition is not a measurement, it is a broken arm.
    ///
    /// LAPACK `dsyevd` does not lose to a pure-Rust eigensolver by an order of
    /// magnitude. When `fsci/scipyN` came back at 0.0105x-0.0192x -- claiming we
    /// were 50-100x faster -- the arm was thrashing, not losing.
    const MIN_PLAUSIBLE_INCUMBENT_RATIO: f64 = 0.1;

    /// Whether the default-BLAS SciPy arm produced a number worth reporting.
    ///
    /// A ratio far below 1 means the INCUMBENT was pathologically slow, which
    /// says nothing about our code. Kept separate from oversubscription on
    /// purpose: those two are not the same thing, and conflating them was my
    /// error (frankenscipy-ll0kk). hz2 ran scipyN at 32 threads on a cpuset of
    /// 16 -- 2x oversubscribed -- and returned perfectly sane values (2.479x).
    /// vmi1227854 ran 20 threads on a cpuset of 10 -- the SAME 2x ratio -- and
    /// returned 0.0124x. The difference was not the subscription ratio but the
    /// host: vmi1227854 was carrying external load (loadavg 9.19 rising to
    /// 22.68 on 10 cores) while hz2 was quiet. Oversubscription is a risk
    /// factor; CONTENTION is what actually breaks the arm.
    pub fn scipyn_plausible(ratio_p50: f64) -> bool {
        ratio_p50 >= MIN_PLAUSIBLE_INCUMBENT_RATIO
    }

    /// Thread cap for the default-parallelism SciPy arm: the cpuset size, never
    /// zero.
    ///
    /// Leaving this unbounded is what made the arm unreportable -- see the call
    /// site. An unknown cpuset (0) falls back to 1 rather than to "unlimited",
    /// because the failure mode of guessing high is a thrashing incumbent and a
    /// fabricated speedup, while the failure mode of guessing low is a slower
    /// but honest arm.
    pub fn blas_thread_cap(cpuset: usize) -> usize {
        (cpuset / OBSERVED_THREADS_PER_REQUESTED).max(1)
    }

    /// Threads the SciPy arm actually materialises per thread it is asked for.
    ///
    /// MEASURED, not assumed (frankenscipy-ll0kk,
    /// tests/artifacts/perf/2026-08-16-eigh-subset-and-contention/eigh_threadnames_certified.log):
    ///
    ///   scipy1 requests 1 thread  -> 2 observed
    ///   scipyN requests 10        -> 20 observed
    ///
    /// Exactly twice the request in both arms, so the environment variables ARE
    /// honoured and there are two pools of the requested size. An earlier row
    /// concluded the opposite -- that the variables did nothing -- from a single
    /// run in which the arm was misbehaving for an unrelated reason; the counts
    /// above are what settled it.
    ///
    /// Thread NAMES do not help here: all twenty come back as `python3.13`,
    /// with no `openblas-*` among them, so the pools cannot be told apart by
    /// name. The count is the only signal, which is why the ratio is encoded as
    /// a constant with its evidence rather than inferred at runtime.
    const OBSERVED_THREADS_PER_REQUESTED: usize = 2;

    /// What the arm will actually spawn if asked for `requested` threads.
    /// Used by the tests to state the invariant the cap exists to preserve.
    #[cfg(test)]
    pub fn expected_threads(requested: usize) -> usize {
        requested * OBSERVED_THREADS_PER_REQUESTED
    }

    /// Reported alongside, never instead: a warning, not a verdict.
    pub fn scipyn_oversubscribed(peak_tasks: usize, cpuset: usize) -> bool {
        cpuset > 0 && peak_tasks > cpuset
    }

    /// How much slower our arm runs while the incumbent's processes are
    /// RESIDENT, versus with the machine to itself.
    ///
    /// WHY THIS IS NOT COVERED BY THE A/A NULL, which is the whole point.
    /// franken_numpy confirmed that its own arm slows the incumbent it is
    /// measured against. The exposure here is the mirror image: our arm is timed
    /// while the SciPy subprocesses are alive, and OpenBLAS worker threads
    /// spin-wait after a parallel region rather than sleeping immediately, so
    /// scipyN's 20-32 threads can be burning cores during our timing even
    /// though the two arms never execute simultaneously. An A/A null cannot
    /// see this: both A arms are measured under the same resident load, so they
    /// agree with each other perfectly while both are depressed.
    ///
    /// A ratio above 1 means our arm is SLOWER with the incumbent resident,
    /// i.e. we are understating ourselves and overstating the deficit.
    pub fn contention_ratio(median_alone: f64, median_resident: f64) -> f64 {
        if median_alone > 0.0 {
            median_resident / median_alone
        } else {
            f64::NAN
        }
    }

    /// Which CPU each of our threads was last observed on.
    ///
    /// Field 39 of `/proc/<pid>/stat` is `processor`. `comm` may contain spaces
    /// and parentheses, so the fields are counted from the LAST `)`.
    pub fn observed_cpus_now() -> std::collections::BTreeSet<usize> {
        let mut cpus = std::collections::BTreeSet::new();
        if let Ok(entries) = std::fs::read_dir("/proc/self/task") {
            for e in entries.flatten() {
                let stat = e.path().join("stat");
                if let Ok(text) = std::fs::read_to_string(&stat)
                    && let Some(tail) = text.rsplit_once(')').map(|(_, t)| t)
                {
                    // After "(comm)" the next field is `state`, so `processor`
                    // (field 39 overall) is index 36 of what remains.
                    if let Some(cpu) = tail.split_whitespace().nth(36)
                        && let Ok(cpu) = cpu.parse::<usize>()
                    {
                        cpus.insert(cpu);
                    }
                }
            }
        }
        cpus
    }

    /// `cpu MHz` for one processor, read from /proc/cpuinfo.
    fn cpuinfo_mhz(cpu: usize) -> Option<f64> {
        let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
        let mut current: Option<usize> = None;
        for line in text.lines() {
            if let Some(v) = line.strip_prefix("processor") {
                current = v
                    .trim_start_matches(|c: char| c == ':' || c.is_whitespace())
                    .trim()
                    .parse()
                    .ok();
            } else if let Some(v) = line.strip_prefix("cpu MHz")
                && current == Some(cpu)
            {
                return v
                    .trim_start_matches(|c: char| c == ':' || c.is_whitespace())
                    .trim()
                    .parse()
                    .ok();
            }
        }
        None
    }

    fn sysfs_usize(path: String) -> Option<usize> {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|t| t.trim().parse().ok())
    }

    /// `(cpu, core_id, siblings, MHz)` for each CPU, so a row can show whether
    /// two arms landed on one physical core or on its SMT sibling.
    pub fn cpu_topology(
        cpus: &std::collections::BTreeSet<usize>,
    ) -> Vec<(usize, usize, String, f64)> {
        cpus.iter()
            .map(|&c| {
                let core = sysfs_usize(format!("/sys/devices/system/cpu/cpu{c}/topology/core_id"))
                    .unwrap_or(usize::MAX);
                let sibs = std::fs::read_to_string(format!(
                    "/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list"
                ))
                .map(|t| t.trim().to_string())
                .unwrap_or_else(|_| "?".into());
                // cpufreq sysfs is absent on some workers (governor=unavailable),
                // so fall back to /proc/cpuinfo, which reports "cpu MHz" per
                // processor regardless. Measured: vmi1293453 has no cpufreq.
                let mhz = sysfs_usize(format!(
                    "/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq"
                ))
                .map(|k| k as f64 / 1000.0)
                .or_else(|| cpuinfo_mhz(c))
                .unwrap_or(f64::NAN);
                (c, core, sibs, mhz)
            })
            .collect()
    }

    /// Do two arms occupy the same PHYSICAL core -- either the identical CPU or
    /// its SMT sibling?
    ///
    /// frankenfs found BOTH its arms pinned to one physical core, and
    /// frankenscipy voided rows over it. Two arms on SMT siblings share
    /// execution units, so each depresses the other while every A/A null stays
    /// perfectly happy -- the same blind spot as resident-process contention,
    /// one level down in the hardware. Inputs are `(cpu, core_id)` pairs. The run records the
    /// placement facts rather than gating on them (54f01ea9b); this states the rule in tests.
    #[cfg(test)]
    pub fn arms_share_physical_core(a: &[(usize, usize)], b: &[(usize, usize)]) -> bool {
        a.iter().any(|(_, core_a)| {
            *core_a != usize::MAX && b.iter().any(|(_, core_b)| core_b == core_a)
        })
    }

    /// Contention is material once it is comparable to the effects being
    /// reported. Deficits here are quoted to two decimal places, so a 5%
    /// cross-arm effect is already large enough to move a verdict.
    pub const MAX_TOLERABLE_CONTENTION: f64 = 1.05;

    fn report(label: &str, p: &Paired) {
        println!(
            "{label:<16} a={:9.3}ms b={:9.3}ms ratio_p50={:.4}x ci95=[{:.4},{:.4}] cv={:.2}% rounds={}",
            p.p50_a * 1e3,
            p.p50_b * 1e3,
            p.ratio_p50,
            p.ratio_lo,
            p.ratio_hi,
            p.cv * 100.0,
            p.rounds
        );
    }

    /// Best of `min_of` replicates of `reps` `eigh` calls, in seconds.
    /// Time `eigh` with the implementation pinned for THIS measurement.
    ///
    /// `usize::MAX` pins nalgebra's `symmetric_eigen` (no n reaches it), `1`
    /// pins `symmetric_eigh_native`. Setting the override per measurement rather
    /// than per cell is the whole point (frankenscipy-ll0kk): the previous
    /// design compared the two implementations ACROSS cells run minutes apart,
    /// with no pairing and no A/A null spanning the comparison, and the observed
    /// ordering at n=512 reversed between two runs of the same ELF on the same
    /// worker. Drift over those minutes exceeded the effect.
    fn time_fsci_impl(a: &[Vec<f64>], min_of: usize, min_dim: usize) -> f64 {
        PUBLIC_NATIVE_EIGH_MIN_DIM_OVERRIDE.store(min_dim, std::sync::atomic::Ordering::Relaxed);
        let t = time_fsci(a, 1, min_of);
        PUBLIC_NATIVE_EIGH_MIN_DIM_OVERRIDE.store(0, std::sync::atomic::Ordering::Relaxed);
        t
    }

    /// Time the SIMD candidate or its same-ELF scalar dsymv control. The public
    /// native-routing override is set by the surrounding cell and intentionally
    /// remains in place for both arms.
    fn time_fsci_dsymv(a: &[Vec<f64>], min_of: usize, min_dim: usize, force_scalar: bool) -> f64 {
        PUBLIC_NATIVE_EIGH_MIN_DIM_OVERRIDE.store(min_dim, std::sync::atomic::Ordering::Relaxed);
        EIGH_DSYMV_FORCE_SCALAR.store(force_scalar, std::sync::atomic::Ordering::Relaxed);
        let t = time_fsci(a, 1, min_of);
        EIGH_DSYMV_FORCE_SCALAR.store(false, std::sync::atomic::Ordering::Relaxed);
        PUBLIC_NATIVE_EIGH_MIN_DIM_OVERRIDE.store(0, std::sync::atomic::Ordering::Relaxed);
        t
    }

    fn time_fsci(a: &[Vec<f64>], reps: usize, min_of: usize) -> f64 {
        let mut best = f64::INFINITY;
        for _ in 0..min_of {
            let started = Instant::now();
            for _ in 0..reps {
                black_box(eigh(black_box(a), DecompOptions::default()).expect("fsci eigh"));
            }
            let secs = started.elapsed().as_secs_f64();
            if secs < best {
                best = secs;
            }
        }
        best
    }

    fn read_trimmed(path: &str) -> String {
        std::fs::read_to_string(path).map_or_else(
            |_| "unavailable".to_string(),
            |text| text.trim().to_string(),
        )
    }

    fn symmetric_fixture(n: usize, seed: u64) -> (Vec<Vec<f64>>, Vec<u8>) {
        let mut state = seed;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        };
        // Upper triangle drawn once, then mirrored, so the fixture is EXACTLY
        // symmetric bit-for-bit — the Python side rejects it otherwise.
        let mut upper = vec![vec![0.0_f64; n]; n];
        for (row, cells) in upper.iter_mut().enumerate() {
            for cell in cells.iter_mut().skip(row) {
                *cell = next();
            }
        }
        let mut a = vec![vec![0.0_f64; n]; n];
        for row in 0..n {
            for col in 0..n {
                a[row][col] = if col >= row {
                    upper[row][col]
                } else {
                    upper[col][row]
                };
            }
        }
        let mut bytes = Vec::with_capacity(n * n * 8);
        for row in &a {
            for value in row {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        (a, bytes)
    }

    pub fn run() {
        let exe = std::env::current_exe().expect("current_exe");
        let sha = fsci_runtime::format_sha256_hex(Sha256::digest(
            std::fs::read(&exe).expect("read own ELF"),
        ));
        println!("elf_sha256={sha}");
        println!("elf_path={}", exe.display());

        let args: Vec<String> = std::env::args().collect();
        let sizes: Vec<usize> = args
            .get(1)
            .map_or_else(
                || "256,512,768,1024".to_string(),
                std::string::ToString::to_string,
            )
            .split(',')
            .filter_map(|value| value.trim().parse().ok())
            .collect();
        let rounds: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(9);
        let min_of: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(2);
        let seed: u64 = args
            .get(4)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0x2468_ace0_1357_9bdf);
        assert!(!sizes.is_empty(), "no sizes parsed");

        // `FSCI_EIGH_PANEL_WIDTH=<n>` sweeps the compact-WY back-transform panel width, so
        // both arms live in ONE binary and can be alternated inside a single window rather
        // than compared across two builds. Set BEFORE any timing: read here, once, at
        // startup. Unset keeps the shipping width, and the value is echoed on the banner so
        // a row cannot silently report a width it did not run.
        let panel_width: usize = std::env::var("FSCI_EIGH_PANEL_WIDTH")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(0);
        fsci_linalg::EIGH_BACKTRANSFORM_PANEL_WIDTH_OVERRIDE
            .store(panel_width, std::sync::atomic::Ordering::Relaxed);
        // `FSCI_EIGH_BLOCKED_BACKTRANSFORM=0` applies the reflectors one at a time, which
        // is what the serial path did before the panels were decoupled from the worker
        // count. Both arms in ONE binary so they can be alternated in one window.
        let blocked = !matches!(
            std::env::var("FSCI_EIGH_BLOCKED_BACKTRANSFORM")
                .ok()
                .as_deref(),
            Some("0") | Some("false")
        );
        fsci_linalg::EIGH_BACKTRANSFORM_BLOCKED_ENABLE
            .store(blocked, std::sync::atomic::Ordering::Relaxed);
        // `FSCI_EIGH_CHUNK_COLBLOCK=0` restores the one-accumulator per-column dot in the
        // PARALLEL back-transform kernel. That kernel — not the serial one that carries
        // `EIGH_BACKTRANSFORM_COLBLOCK` — is what runs on any multi-core host, so this is
        // the arm the shipping configuration actually takes. Both arms in ONE binary.
        let chunk_colblock = !matches!(
            std::env::var("FSCI_EIGH_CHUNK_COLBLOCK").ok().as_deref(),
            Some("0") | Some("false")
        );
        fsci_linalg::EIGH_BACKTRANSFORM_CHUNK_COLBLOCK
            .store(chunk_colblock, std::sync::atomic::Ordering::Relaxed);
        println!("chunk_colblock={chunk_colblock}");
        // `FSCI_EIGH_PANEL_KBLOCK=0` restores the one-accumulator per-reflector dot in the
        // COMPACT-WY chunk kernel — the one `eigh` reaches at n >= 512, i.e. every size
        // this harness measures. Both arms in ONE binary.
        let panel_kblock = !matches!(
            std::env::var("FSCI_EIGH_PANEL_KBLOCK").ok().as_deref(),
            Some("0") | Some("false")
        );
        fsci_linalg::EIGH_BACKTRANSFORM_PANEL_KBLOCK
            .store(panel_kblock, std::sync::atomic::Ordering::Relaxed);
        println!("panel_kblock={panel_kblock}");
        // `FSCI_EIGH_INTERLEAVE=1` drives four inverse-iteration columns in lockstep.
        {
            use fsci_linalg::EIGH_INVERSE_COLUMN_INTERLEAVE;
            match std::env::var("FSCI_EIGH_INTERLEAVE").ok().as_deref() {
                Some("1") | Some("true") => {
                    EIGH_INVERSE_COLUMN_INTERLEAVE
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                }
                Some("0") | Some("false") => {
                    EIGH_INVERSE_COLUMN_INTERLEAVE
                        .store(false, std::sync::atomic::Ordering::Relaxed);
                }
                _ => {}
            }
            println!(
                "inverse_column_interleave={}",
                EIGH_INVERSE_COLUMN_INTERLEAVE.load(std::sync::atomic::Ordering::Relaxed)
            );
        }

        // `FSCI_EIGH_CONVERGENCE_STOP=1` stops inverse iteration once successive iterates agree.
        {
            // ONLY OVERRIDE WHEN ASKED. An unconditional store pins the arm to this
            // harness's own default and silently measures something other than the shipping
            // configuration — which is exactly what happened here: with the library default
            // flipped ON, an unset variable still forced it OFF and the row reported
            // `converged_early=0`. The counter is what caught it.
            use fsci_linalg::EIGH_INVERSE_CONVERGENCE_STOP;
            match std::env::var("FSCI_EIGH_CONVERGENCE_STOP").ok().as_deref() {
                Some("1") | Some("true") => {
                    EIGH_INVERSE_CONVERGENCE_STOP.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                Some("0") | Some("false") => {
                    EIGH_INVERSE_CONVERGENCE_STOP
                        .store(false, std::sync::atomic::Ordering::Relaxed);
                }
                _ => {}
            }
            println!(
                "inverse_convergence_stop={}",
                EIGH_INVERSE_CONVERGENCE_STOP.load(std::sync::atomic::Ordering::Relaxed)
            );
        }

        // `FSCI_EIGH_INV_ITERS=<n>` overrides the inverse-iteration count (0 = shipping 4).
        {
            use fsci_linalg::EIGH_INVERSE_ITERATIONS_OVERRIDE;
            let iters: usize = std::env::var("FSCI_EIGH_INV_ITERS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            EIGH_INVERSE_ITERATIONS_OVERRIDE.store(iters, std::sync::atomic::Ordering::Relaxed);
            println!("inverse_iterations_override={iters} (0 = shipping 4)");
        }

        // `FSCI_EIGH_SCRATCH_HOIST=0` restores the per-column allocation in inverse iteration.
        {
            use fsci_linalg::EIGH_INVERSE_SCRATCH_HOIST;
            let hoist = !matches!(
                std::env::var("FSCI_EIGH_SCRATCH_HOIST").ok().as_deref(),
                Some("0") | Some("false")
            );
            EIGH_INVERSE_SCRATCH_HOIST.store(hoist, std::sync::atomic::Ordering::Relaxed);
            println!("inverse_scratch_hoist={hoist}");
        }

        // `FSCI_EIGH_DSYMV=double_read|scalar|simd` selects the symmetric-matvec arm. The
        // gather is 74.6% of the reduction, and `double_read` reads the matrix TWICE but has
        // no `p_col` reduction chain — so it separates "bound by traffic" from "bound by the
        // serial lane reduction" using arms that already exist.
        {
            use fsci_linalg::{EIGH_DSYMV_FORCE_DOUBLE_READ, EIGH_DSYMV_FORCE_SCALAR};
            let arm = std::env::var("FSCI_EIGH_DSYMV").unwrap_or_default();
            EIGH_DSYMV_FORCE_DOUBLE_READ
                .store(arm == "double_read", std::sync::atomic::Ordering::Relaxed);
            EIGH_DSYMV_FORCE_SCALAR.store(arm == "scalar", std::sync::atomic::Ordering::Relaxed);
            println!(
                "dsymv_arm={}",
                if arm.is_empty() {
                    "simd(default)"
                } else {
                    &arm
                }
            );
        }

        // `FSCI_EIGH_SLICED_BACKTRANSFORM=0` restores the per-element indexed form of the
        // unblocked back-transform. Both arms in ONE binary, alternated in one window.
        let sliced = !matches!(
            std::env::var("FSCI_EIGH_SLICED_BACKTRANSFORM")
                .ok()
                .as_deref(),
            Some("0") | Some("false")
        );
        fsci_linalg::EIGH_BACKTRANSFORM_SLICED_ENABLE
            .store(sliced, std::sync::atomic::Ordering::Relaxed);
        // `FSCI_EIGH_SPLIT_ACCUM=1` sizes what the serial dot-product dependency chain
        // costs. NOT bit-identical (it reassociates), so it ships off and is a bound.
        let split_accum = matches!(
            std::env::var("FSCI_EIGH_SPLIT_ACCUM").ok().as_deref(),
            Some("1") | Some("true")
        );
        fsci_linalg::EIGH_BACKTRANSFORM_SPLIT_ACCUM_ENABLE
            .store(split_accum, std::sync::atomic::Ordering::Relaxed);
        // `FSCI_EIGH_COLBLOCK=0` returns to one column at a time.
        let colblock = !matches!(
            std::env::var("FSCI_EIGH_COLBLOCK").ok().as_deref(),
            Some("0") | Some("false")
        );
        fsci_linalg::EIGH_BACKTRANSFORM_COLBLOCK_ENABLE
            .store(colblock, std::sync::atomic::Ordering::Relaxed);
        println!(
            "backtransform_panel_width_override={panel_width} (0 = shipping default 8) blocked={blocked} sliced={sliced} split_accum={split_accum} colblock={colblock}"
        );

        println!(
            "host={} governor={} avx2={} avx512f={} fma={} affinity={} nproc={} loadavg_pre={} rounds={rounds} min_of={min_of} seed={seed:#x}",
            read_trimmed("/proc/sys/kernel/hostname"),
            read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
            std::arch::is_x86_feature_detected!("avx2"),
            std::arch::is_x86_feature_detected!("avx512f"),
            std::arch::is_x86_feature_detected!("fma"),
            std::thread::available_parallelism().map_or(0, std::num::NonZeroUsize::get),
            std::fs::read_to_string("/proc/cpuinfo")
                .map(|c| c.matches("processor\t:").count())
                .unwrap_or(0),
            read_trimmed("/proc/loadavg"),
        );

        // frankenscipy-ll0kk. The banked 1.32x (n=256) / 2.73x (n=512) pair was
        // read as a growing ratio and therefore a scaling gap needing Cuppen
        // divide-and-conquer. But `eigh` switches implementation at
        // PUBLIC_NATIVE_EIGH_MIN_DIM = 512: n=256 was nalgebra's symmetric_eigen
        // and n=512 was symmetric_eigh_native. Those two points came from two
        // different algorithms, and a scaling law cannot be inferred across an
        // implementation switch.
        //
        // So sweep the implementation as a FIRST-CLASS dimension: force each one
        // at every size and label every row with which one ran. usize::MAX pins
        // nalgebra (no n reaches it); 1 pins native (every n reaches it).
        //
        // Read the result this way: if native-at-256 is already ~2x scipy, the
        // jump is an implementation cliff and Cuppen is the wrong target. Only
        // if native's own ratio worsens from 256 to 512 does the
        // kernel-quality-wall verdict stand.
        let cells: Vec<(&str, usize, usize)> = sizes
            .iter()
            .flat_map(|&n| [("nalgebra", usize::MAX, n), ("native", 1usize, n)])
            .collect();
        for &(impl_label, min_dim_override, n) in &cells {
            PUBLIC_NATIVE_EIGH_MIN_DIM_OVERRIDE
                .store(min_dim_override, std::sync::atomic::Ordering::Relaxed);
            let (a, bytes) = symmetric_fixture(n, seed);
            // CROSS-ARM CONTENTION PROBE (frankenscipy-ll0kk): our arm timed with
            // the machine to itself, BEFORE any SciPy process exists.
            let mut alone: Vec<f64> = (0..rounds).map(|_| time_fsci(&a, 1, min_of)).collect();
            // Placement is sampled right after a timed run, while the worker
            // threads are still on the CPUs they used.
            let fsci_cpus = {
                use std::sync::atomic::{AtomicBool, Ordering as O};
                use std::sync::{Arc, Mutex};
                let seen = Arc::new(Mutex::new(std::collections::BTreeSet::new()));
                let stop = Arc::new(AtomicBool::new(false));
                let (s2, st2) = (Arc::clone(&seen), Arc::clone(&stop));
                let sampler = std::thread::spawn(move || {
                    while !st2.load(O::Relaxed) {
                        if let Ok(mut g) = s2.lock() {
                            g.extend(observed_cpus_now());
                        }
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                });
                // One extra timed call purely so the worker threads are ALIVE
                // while the sampler runs; its duration is discarded.
                let _ = time_fsci(&a, 1, min_of);
                stop.store(true, O::Relaxed);
                let _ = sampler.join();
                seen.lock().map(|g| g.clone()).unwrap_or_default()
            };

            let (mut scipy1, ready1) = Scipy::start("scipy1", n, &bytes, true);
            let (mut scipyn, readyn) = Scipy::start("scipyN", n, &bytes, false);
            println!("n={n} impl={impl_label} {ready1}");
            println!("n={n} impl={impl_label} {readyn}");

            // ── AGREEMENT BEFORE TIMING ──────────────────────────────────────────
            let ours = eigh(&a, DecompOptions::default()).expect("fsci eigh");
            let theirs = scipy1.eigenvalues();
            let theirs_n = scipyn.eigenvalues();
            assert_eq!(ours.eigenvalues.len(), theirs.len(), "eigenvalue count");
            let scale = theirs
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max)
                .max(1.0);
            let (mut worst, mut worst_index) = (0.0_f64, 0usize);
            for (index, (&mine, &lapack)) in ours.eigenvalues.iter().zip(&theirs).enumerate() {
                let diff = (mine - lapack).abs() / scale;
                if diff > worst {
                    worst = diff;
                    worst_index = index;
                }
            }
            let cross_arm = theirs
                .iter()
                .zip(&theirs_n)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            println!(
                "n={n} agreement: worst_rel_diff={worst:.3e} at index {worst_index} \
                 scale={scale:.6e} scipy1_vs_scipyN_differing_bits={cross_arm}"
            );
            assert!(
                worst <= MAX_EIGENVALUE_REL_DIFF,
                "n={n}: fsci and live SciPy disagree ({worst:.3e} > {MAX_EIGENVALUE_REL_DIFF:.1e}) \
                 — no timing is admissible"
            );

            // ── A/A NULLS, then the incumbent ratios, all in this invocation ─────
            let poller = ThreadPoller::start();
            let (mut fa, mut fb, mut fr) = (vec![], vec![], vec![]);
            let (mut na, mut nb, mut nr) = (vec![], vec![], vec![]);
            let (mut c1a, mut c1b, mut c1r) = (vec![], vec![], vec![]);
            let (mut cna, mut cnb, mut cnr) = (vec![], vec![], vec![]);
            // Paired nalgebra-vs-native, and its OWN A/A null (nalgebra twice).
            let (mut ia, mut ib, mut ir) = (vec![], vec![], vec![]);
            let (mut ina, mut inb, mut inr) = (vec![], vec![], vec![]);
            // The portable-SIMD dsymv exists only inside the native reduction.
            // Its same-ELF scalar control is measured only in native cells, with
            // an A/A null that brackets that exact comparison.
            let (mut da, mut db, mut dr) = (vec![], vec![], vec![]);
            let (mut dna, mut dnb, mut dnr) = (vec![], vec![], vec![]);
            let mut scipy1_peak = 0usize;
            let mut scipyn_peak = 0usize;
            for round in 0..rounds {
                // fsci A/A null
                let a1 = time_fsci(&a, 1, min_of);
                let a2 = time_fsci(&a, 1, min_of);
                fa.push(a1);
                fb.push(a2);
                fr.push(a1 / a2);

                // scipy1 A/A null
                let (s1, p1) = scipy1.time(1, min_of);
                let (s2, p2) = scipy1.time(1, min_of);
                scipy1_peak = scipy1_peak.max(p1).max(p2);
                na.push(s1);
                nb.push(s2);
                nr.push(s1 / s2);

                // Candidate rows, order alternating so drift hits both arms equally.
                let (ours_t, pinned_t, default_t) = if round % 2 == 0 {
                    let ours_t = time_fsci(&a, 1, min_of);
                    let (pinned_t, p) = scipy1.time(1, min_of);
                    let (default_t, pn) = scipyn.time(1, min_of);
                    scipy1_peak = scipy1_peak.max(p);
                    scipyn_peak = scipyn_peak.max(pn);
                    (ours_t, pinned_t, default_t)
                } else {
                    let (default_t, pn) = scipyn.time(1, min_of);
                    let (pinned_t, p) = scipy1.time(1, min_of);
                    let ours_t = time_fsci(&a, 1, min_of);
                    scipy1_peak = scipy1_peak.max(p);
                    scipyn_peak = scipyn_peak.max(pn);
                    (ours_t, pinned_t, default_t)
                };
                c1a.push(ours_t);
                c1b.push(pinned_t);
                c1r.push(ours_t / pinned_t);
                cna.push(ours_t);
                cnb.push(default_t);
                cnr.push(ours_t / default_t);

                // Implementation A/A null FIRST, so it is measured under the
                // same conditions as the A/B it certifies: nalgebra against
                // itself, back to back, inside this round.
                let z1 = time_fsci_impl(&a, min_of, usize::MAX);
                let z2 = time_fsci_impl(&a, min_of, usize::MAX);
                ina.push(z1);
                inb.push(z2);
                inr.push(z1 / z2);

                // Paired nalgebra vs native, A/B/B/A across rounds so drift
                // hits both implementations equally.
                let (nalg_t, nat_t) = if round % 2 == 0 {
                    let x = time_fsci_impl(&a, min_of, usize::MAX);
                    let y = time_fsci_impl(&a, min_of, 1);
                    (x, y)
                } else {
                    let y = time_fsci_impl(&a, min_of, 1);
                    let x = time_fsci_impl(&a, min_of, usize::MAX);
                    (x, y)
                };
                ia.push(nalg_t);
                ib.push(nat_t);
                ir.push(nalg_t / nat_t);

                if impl_label == "native" {
                    let z1 = time_fsci_dsymv(&a, min_of, min_dim_override, false);
                    let z2 = time_fsci_dsymv(&a, min_of, min_dim_override, false);
                    dna.push(z1);
                    dnb.push(z2);
                    dnr.push(z1 / z2);

                    let (scalar_t, simd_t) = if round % 2 == 0 {
                        (
                            time_fsci_dsymv(&a, min_of, min_dim_override, true),
                            time_fsci_dsymv(&a, min_of, min_dim_override, false),
                        )
                    } else {
                        let simd_t = time_fsci_dsymv(&a, min_of, min_dim_override, false);
                        let scalar_t = time_fsci_dsymv(&a, min_of, min_dim_override, true);
                        (scalar_t, simd_t)
                    };
                    da.push(scalar_t);
                    db.push(simd_t);
                    dr.push(scalar_t / simd_t);
                }
            }
            let fsci_peak_tasks = poller.finish();
            scipy1_peak = scipy1_peak.max(scipy1.stop());
            scipyn_peak = scipyn_peak.max(scipyn.stop());

            // Second alone-sample AFTER the incumbent is gone. Taking it on both
            // sides is what separates residency from drift over the cell: if the
            // machine simply got slower, pre and post disagree with each other
            // too, and the probe says nothing.
            alone.extend((0..rounds).map(|_| time_fsci(&a, 1, min_of)));

            let fsci_null = summarize(fa, fb, fr);
            let scipy_null = summarize(na, nb, nr);
            let vs_pinned = summarize(c1a, c1b, c1r);
            let vs_default = summarize(cna, cnb, cnr);
            let impl_null = summarize(ina, inb, inr);
            let impl_ab = summarize(ia, ib, ir);
            let dsymv_null = (impl_label == "native").then(|| summarize(dna, dnb, dnr));
            let dsymv_ab = (impl_label == "native").then(|| summarize(da, db, dr));
            println!("--- n={n} impl={impl_label} ---");
            report("NULL fsci/fsci", &fsci_null);
            report("NULL sp1/sp1", &scipy_null);
            report("NULL nalg/nalg", &impl_null);
            report("IMPL nalg/native", &impl_ab);
            if let (Some(dsymv_null), Some(dsymv_ab)) = (&dsymv_null, &dsymv_ab) {
                report("NULL simd/simd", dsymv_null);
                report("DSYMV scalar/simd", dsymv_ab);
            }
            report("fsci/scipy1", &vs_pinned);
            report("fsci/scipyN", &vs_default);
            println!(
                "n={n} impl={impl_label} observed_threads: fsci_peak_tasks={fsci_peak_tasks} \
                 scipy1_peak_tasks={scipy1_peak} scipyN_peak_tasks={scipyn_peak}"
            );

            // A null whose CI excludes 1.0 means the machine moved under the
            // measurement; the row it accompanies is not reportable.
            let null_ok = |p: &Paired| p.ratio_lo <= 1.0 && p.ratio_hi >= 1.0;

            // ...but bracketing 1.0 is NECESSARY, NOT SUFFICIENT, and this gate
            // used to stop there. A null that is enormously WIDE also brackets
            // 1.0 -- it passes precisely BECAUSE it is wide -- so a contended
            // host produced cells that certified while resolving nothing. Seen
            // on vmi1227854: nulls PASS with cv 28-30% and the effect interval
            // spanning [1.2508, 2.8213]. The fleet hit the same thing as whole
            // boards reading zero-certified under host contention.
            //
            // So require the ledger's 2x margin explicitly: the effect must
            // deviate from parity by at least twice the null's own deviation.
            // One margin PER COMPARISON, each against the nulls that bound it.
            let m_scipy1 = null_margin(&vs_pinned, &[&fsci_null, &scipy_null]);
            let m_scipyn = null_margin(&vs_default, &[&fsci_null]);
            let m_impl = null_margin(&impl_ab, &[&impl_null]);
            let m_dsymv = dsymv_null
                .as_ref()
                .zip(dsymv_ab.as_ref())
                .map_or(f64::NAN, |(null, effect)| null_margin(effect, &[null]));
            println!(
                "n={n} impl={impl_label} margins (need >={MIN_NULL_MARGIN:.2}x): \
                 fsci/scipy1={m_scipy1:.2}x fsci/scipyN={m_scipyn:.2}x IMPL={m_impl:.2}x \
                 DSYMV={m_dsymv:.2}x"
            );
            println!(
                "n={n} impl={impl_label} IMPL_CERTIFIED={} (margin {m_impl:.2}x, ci95=[{:.4},{:.4}])",
                m_impl >= MIN_NULL_MARGIN && !(impl_ab.ratio_lo <= 1.0 && impl_ab.ratio_hi >= 1.0),
                impl_ab.ratio_lo,
                impl_ab.ratio_hi
            );
            if let Some(dsymv_ab) = &dsymv_ab {
                println!(
                    "n={n} impl={impl_label} DSYMV_CERTIFIED={} (margin {m_dsymv:.2}x, ci95=[{:.4},{:.4}])",
                    m_dsymv >= MIN_NULL_MARGIN
                        && !(dsymv_ab.ratio_lo <= 1.0 && dsymv_ab.ratio_hi >= 1.0),
                    dsymv_ab.ratio_lo,
                    dsymv_ab.ratio_hi
                );
            }
            let median_of = |mut v: Vec<f64>| -> f64 {
                v.sort_by(f64::total_cmp);
                if v.is_empty() {
                    f64::NAN
                } else {
                    v[v.len() / 2]
                }
            };
            let half = alone.len() / 2;
            let alone_pre = median_of(alone[..half].to_vec());
            let alone_post = median_of(alone[half..].to_vec());
            let alone_med = median_of(alone.clone());
            let resident_med = fsci_null.p50_a;
            let contention = contention_ratio(alone_med, resident_med);
            let drift = contention_ratio(alone_pre, alone_post);
            println!(
                "n={n} impl={impl_label} CONTENTION fsci_alone={:.3}ms fsci_resident={:.3}ms \
                 ratio={contention:.4}x (tolerable <={MAX_TOLERABLE_CONTENTION:.2}x) \
                 alone_pre={:.3}ms alone_post={:.3}ms drift={drift:.4}x",
                alone_med * 1e3,
                resident_med * 1e3,
                alone_pre * 1e3,
                alone_post * 1e3
            );

            let topo = cpu_topology(&fsci_cpus);
            let placement: Vec<String> = topo
                .iter()
                .map(|(c, core, sibs, mhz)| format!("cpu{c}(core{core},sibs{sibs},{mhz:.0}MHz)"))
                .collect();
            let mhz_vals: Vec<f64> = topo
                .iter()
                .map(|(_, _, _, m)| *m)
                .filter(|m| m.is_finite())
                .collect();
            // An empty set must print "unavailable", not the fold's sentinel.
            // The first version printed f64::MAX here, which is how this bug was
            // found (frankenscipy-ll0kk).
            let mhz_summary = if mhz_vals.is_empty() {
                "unavailable".to_string()
            } else {
                let lo = mhz_vals.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = mhz_vals.iter().copied().fold(0.0_f64, f64::max);
                format!("[{lo:.0}..{hi:.0}] spread={:.2}x", hi / lo)
            };
            let smt = topo
                .iter()
                .any(|(_, _, sibs, _)| sibs.contains(',') || sibs.contains('-'));
            println!(
                "n={n} impl={impl_label} PLACEMENT fsci_cpus=[{}] mhz={mhz_summary} smt_present={smt} \
                 note=arms_unpinned_both_allowed_full_cpuset",
                placement.join(" ")
            );

            let cpuset =
                std::thread::available_parallelism().map_or(0, std::num::NonZeroUsize::get);
            let sn_over = scipyn_oversubscribed(scipyn_peak, cpuset);
            let sn_ok = scipyn_plausible(vs_default.ratio_p50);
            println!(
                "n={n} impl={impl_label} scipyN_REPORTABLE={sn_ok} \
                 (ratio={:.4}x floor={MIN_PLAUSIBLE_INCUMBENT_RATIO:.2}x) \
                 oversubscribed={sn_over} (peak_tasks={scipyn_peak} cpuset={cpuset})",
                vs_default.ratio_p50
            );
            if !sn_ok {
                println!(
                    "n={n} impl={impl_label} scipyN VOID: the incumbent arm was pathologically \
                     slow; this says nothing about our code and must not be quoted as a win"
                );
            }
            print_loadavg_post();

            // WHERE THE CONSTANT FACTOR SITS (frankenscipy-ll0kk). `EIGH_NATIVE_STAGE_NANOS`
            // has existed for exactly this question and no harness has ever read it, so the
            // bead's two eliminated candidates -- blocked dsytrd measured SLOWER (0.5-0.81x)
            // and the refuted clustering gate -- were reached by elimination rather than by
            // looking. Three stages: 0 reduce (Householder tridiagonalization), 1 solve
            // (tridiagonal eigenproblem), 2 back-transform.
            //
            // Timed OUTSIDE the A/B loop and reported as a SHARE, never as a ratio against
            // SciPy: `Instant::now()` around each stage is instrumentation, and this crate
            // has already had one effect inflated 34-fold by counters in a hot path. Shares
            // are structural enough to survive that; the absolute nanoseconds here are not a
            // timing claim and must not be quoted as one.
            {
                use fsci_linalg::{
                    EIGH_NATIVE_STAGE_NANOS, EIGH_NATIVE_STAGE_TIMING, EIGH_REDUCE_SUBSTAGE_NANOS,
                    EIGH_REDUCE_SUBSTAGE_TIMING, EIGH_SOLVE_SUBSTAGE_NANOS,
                    EIGH_SOLVE_SUBSTAGE_TIMING,
                };
                for slot in &EIGH_REDUCE_SUBSTAGE_NANOS {
                    slot.store(0, std::sync::atomic::Ordering::Relaxed);
                }
                for slot in &EIGH_SOLVE_SUBSTAGE_NANOS {
                    slot.store(0, std::sync::atomic::Ordering::Relaxed);
                }
                EIGH_REDUCE_SUBSTAGE_TIMING.store(true, std::sync::atomic::Ordering::Relaxed);
                EIGH_SOLVE_SUBSTAGE_TIMING.store(true, std::sync::atomic::Ordering::Relaxed);
                PUBLIC_NATIVE_EIGH_MIN_DIM_OVERRIDE
                    .store(min_dim_override, std::sync::atomic::Ordering::Relaxed);
                for slot in &EIGH_NATIVE_STAGE_NANOS {
                    slot.store(0, std::sync::atomic::Ordering::Relaxed);
                }
                EIGH_NATIVE_STAGE_TIMING.store(true, std::sync::atomic::Ordering::Relaxed);
                black_box(eigh(black_box(&a), DecompOptions::default()).expect("staged fsci eigh"));
                EIGH_NATIVE_STAGE_TIMING.store(false, std::sync::atomic::Ordering::Relaxed);
                EIGH_REDUCE_SUBSTAGE_TIMING.store(false, std::sync::atomic::Ordering::Relaxed);
                EIGH_SOLVE_SUBSTAGE_TIMING.store(false, std::sync::atomic::Ordering::Relaxed);
                let sol: Vec<u64> = EIGH_SOLVE_SUBSTAGE_NANOS
                    .iter()
                    .map(|slot| slot.load(std::sync::atomic::Ordering::Relaxed))
                    .collect();
                let sol_total = sol.iter().sum::<u64>();
                println!(
                    "n={n} impl={impl_label} SOLVE_SUBSTAGES values_ms={:.3} vectors_ms={:.3} \
                     total_ms={:.3} values_share={:.4} converged_early={} interleave_hits={} \
                     instrumented={}",
                    sol[0] as f64 / 1.0e6,
                    sol[1] as f64 / 1.0e6,
                    sol_total as f64 / 1.0e6,
                    sol[0] as f64 / sol_total.max(1) as f64,
                    fsci_linalg::EIGH_INVERSE_ITERATIONS_SKIPPED
                        .load(std::sync::atomic::Ordering::Relaxed),
                    fsci_linalg::EIGH_INVERSE_INTERLEAVE_HITS
                        .load(std::sync::atomic::Ordering::Relaxed),
                    sol_total > 0,
                );
                let sub: Vec<u64> = EIGH_REDUCE_SUBSTAGE_NANOS
                    .iter()
                    .map(|slot| slot.load(std::sync::atomic::Ordering::Relaxed))
                    .collect();
                let sub_total = sub.iter().sum::<u64>();
                println!(
                    "n={n} impl={impl_label} REDUCE_SUBSTAGES gather_ms={:.3} rank2_ms={:.3} \
                     total_ms={:.3} gather_share={:.4} instrumented={}",
                    sub[0] as f64 / 1.0e6,
                    sub[1] as f64 / 1.0e6,
                    sub_total as f64 / 1.0e6,
                    sub[0] as f64 / sub_total.max(1) as f64,
                    sub_total > 0,
                );
                PUBLIC_NATIVE_EIGH_MIN_DIM_OVERRIDE.store(0, std::sync::atomic::Ordering::Relaxed);
                let stage: Vec<u64> = EIGH_NATIVE_STAGE_NANOS
                    .iter()
                    .map(|slot| slot.load(std::sync::atomic::Ordering::Relaxed))
                    .collect();
                let total = stage.iter().sum::<u64>().max(1);
                println!(
                    "n={n} impl={impl_label} STAGES reduce={:.3}ms solve={:.3}ms back={:.3}ms \
                     total={:.3}ms shares={:.4}/{:.4}/{:.4} panel_width={} panels={} \
                     sliced_hits={} colblock_hits={} chunk_colblock_hits={} \
                     panel_kblock_hits={} instrumented=true",
                    stage[0] as f64 / 1.0e6,
                    stage[1] as f64 / 1.0e6,
                    stage[2] as f64 / 1.0e6,
                    total as f64 / 1.0e6,
                    stage[0] as f64 / total as f64,
                    stage[1] as f64 / total as f64,
                    stage[2] as f64 / total as f64,
                    fsci_linalg::EIGH_BACKTRANSFORM_LAST_WIDTH
                        .load(std::sync::atomic::Ordering::Relaxed),
                    fsci_linalg::EIGH_BACKTRANSFORM_LAST_PANELS
                        .load(std::sync::atomic::Ordering::Relaxed),
                    fsci_linalg::EIGH_BACKTRANSFORM_SLICED_HITS
                        .load(std::sync::atomic::Ordering::Relaxed),
                    fsci_linalg::EIGH_BACKTRANSFORM_COLBLOCK_HITS
                        .load(std::sync::atomic::Ordering::Relaxed),
                    fsci_linalg::EIGH_BACKTRANSFORM_CHUNK_COLBLOCK_HITS
                        .load(std::sync::atomic::Ordering::Relaxed),
                    fsci_linalg::EIGH_BACKTRANSFORM_PANEL_KBLOCK_HITS
                        .load(std::sync::atomic::Ordering::Relaxed),
                );
                // MUST-HIT. All-zero counters mean the native path never ran -- at n below
                // `PUBLIC_NATIVE_EIGH_MIN_DIM` the public entry routes to nalgebra, which
                // carries no stage instrumentation -- and three zeros divided by a clamped
                // total print as a tidy 0/0/0 rather than as the nothing they are.
                if stage.iter().all(|&value| value == 0) {
                    println!(
                        "n={n} impl={impl_label} STAGES VOID: no native stage was recorded, so \
                         this split describes nothing (the public entry did not take the \
                         native path at this size)"
                    );
                }
            }

            let nulls_ok =
                null_ok(&fsci_null) && null_ok(&scipy_null) && m_scipy1 >= MIN_NULL_MARGIN;
            println!(
                "n={n} impl={impl_label} VERDICT vs scipy1 (1 BLAS thread) = {:.3}x {} | vs scipyN (default BLAS) = {:.3}x | nulls={}",
                vs_pinned.ratio_p50,
                if vs_pinned.ratio_p50 > 1.0 {
                    "SLOWER"
                } else {
                    "FASTER"
                },
                vs_default.ratio_p50,
                if nulls_ok { "PASS" } else { "FAIL (row void)" }
            );
        }
    }
}

#[cfg(all(test, feature = "eigh-incumbent-bench"))]
mod tests {
    use super::bench::{MIN_NULL_MARGIN, Paired, null_margin};

    fn paired(ratio_p50: f64, lo: f64, hi: f64) -> Paired {
        Paired {
            p50_a: 0.0,
            p50_b: 0.0,
            ratio_p50,
            ratio_lo: lo,
            ratio_hi: hi,
            cv: 0.0,
            rounds: 9,
        }
    }

    #[test]
    fn margin_is_per_comparison_not_per_cell() {
        // The exact cell that exposed the bug (frankenscipy-ll0kk, vmi1227854 at
        // 181% load). Both comparisons come from ONE cell, and the old
        // per-cell check reported the first one's margin for both.
        let fsci_null = paired(0.9899, 0.7187, 1.1769);
        let scipy_null = paired(1.0000, 0.9800, 1.0200);
        let impl_null = paired(1.0495, 0.6878, 1.4094);

        let vs_scipy1 = paired(3.0405, 1.4765, 4.3473);
        let impl_ab = paired(0.7656, 0.5011, 0.8621);

        let m_scipy1 = null_margin(&vs_scipy1, &[&fsci_null, &scipy_null]);
        let m_impl = null_margin(&impl_ab, &[&impl_null]);

        // The scipy comparison clears the bar...
        assert!(
            m_scipy1 >= MIN_NULL_MARGIN,
            "scipy margin {m_scipy1} should clear {MIN_NULL_MARGIN}"
        );
        // ...while the implementation comparison in the SAME cell does not.
        assert!(
            m_impl < MIN_NULL_MARGIN,
            "impl margin {m_impl} must NOT clear {MIN_NULL_MARGIN}; its null is wider than its effect"
        );
        // And that is the regression: one number cannot stand for both.
        assert!(
            m_scipy1 > m_impl * 2.0,
            "the two margins must be far apart ({m_scipy1} vs {m_impl}); if they converge this test no longer pins anything"
        );
    }

    #[test]
    fn smt_siblings_count_as_the_same_physical_core() {
        use super::bench::arms_share_physical_core;

        // The frankenfs scenario: our arm on cpu 3, the incumbent on cpu 67 --
        // different CPU numbers, SAME physical core 3. They share execution
        // units, so each depresses the other while every A/A null stays happy.
        let ours = [(3usize, 3usize)];
        let theirs = [(67usize, 3usize)];
        assert!(
            arms_share_physical_core(&ours, &theirs),
            "distinct cpu ids on one physical core must be flagged"
        );

        // Genuinely disjoint physical cores: not flagged.
        let elsewhere = [(9usize, 9usize)];
        assert!(!arms_share_physical_core(&ours, &elsewhere));

        // Identical CPU is the degenerate case of the same thing.
        assert!(arms_share_physical_core(&ours, &ours));

        // Unknown topology (core_id unreadable) must NOT produce a false alarm:
        // silence is not evidence of separation, but it is not evidence of
        // collision either, and a false positive would void good rows.
        let unknown = [(3usize, usize::MAX)];
        assert!(!arms_share_physical_core(&unknown, &unknown));

        // Overlap anywhere in the sets is enough -- an arm that touched a
        // shared core for part of its run was contended for part of its run.
        let ours_many = [(3usize, 3usize), (5usize, 5usize)];
        let theirs_one = [(69usize, 5usize)];
        assert!(arms_share_physical_core(&ours_many, &theirs_one));
    }

    #[test]
    fn contention_ratio_flags_a_depressed_arm_and_an_aa_null_would_not() {
        use super::bench::{MAX_TOLERABLE_CONTENTION, contention_ratio};

        // Our arm at 100ms alone, 118ms with the incumbent resident: an 18%
        // depression, far past the threshold.
        let c = contention_ratio(0.100, 0.118);
        assert!(c > MAX_TOLERABLE_CONTENTION, "ratio {c} should be flagged");

        // The point the A/A null misses: BOTH A arms are measured under the
        // same resident load, so they agree with each other exactly while both
        // are depressed. A null computed from them is 1.0 and certifies
        // happily.
        let a1 = 0.118_f64;
        let a2 = 0.118_f64;
        let aa_null = a1 / a2;
        assert!(
            (aa_null - 1.0).abs() < 1e-12,
            "the A/A null is perfect ({aa_null}) even though both arms are 18% slow"
        );

        // No residency effect: ratio at parity, not flagged.
        assert!(contention_ratio(0.100, 0.100) <= MAX_TOLERABLE_CONTENTION);
        // Degenerate input must not produce a verdict.
        assert!(contention_ratio(0.0, 0.118).is_nan());
    }

    #[test]
    fn blas_thread_cap_accounts_for_the_measured_thread_doubling() {
        use super::bench::{blas_thread_cap, expected_threads, scipyn_oversubscribed};

        // THE INVARIANT THE CAP EXISTS FOR: what the arm SPAWNS must fit the
        // cpuset, not what it is ASKED for. The first version capped the
        // request at the cpuset and still oversubscribed 2x, because the arm
        // materialises two threads per thread requested -- measured, scipy1
        // asks 1 and shows 2, scipyN asked 10 and showed 20.
        for cpuset in [2usize, 4, 8, 10, 16, 64] {
            let req = blas_thread_cap(cpuset);
            assert!(
                expected_threads(req) <= cpuset,
                "cpuset {cpuset}: requesting {req} spawns {} which exceeds it",
                expected_threads(req)
            );
            assert!(
                !scipyn_oversubscribed(expected_threads(req), cpuset),
                "cpuset {cpuset} must not be oversubscribed after capping"
            );
        }

        // The concrete workers this was measured on.
        assert_eq!(blas_thread_cap(10), 5, "10-core worker must request 5");
        assert_eq!(blas_thread_cap(8), 4, "8-core worker must request 4");

        // MUST-MISS: the values ACTUALLY OBSERVED before the correction were
        // oversubscribed, and must still be flagged as such -- otherwise this
        // test would pass against a detector that flags nothing.
        assert!(scipyn_oversubscribed(16, 8));
        assert!(scipyn_oversubscribed(20, 10));

        // Degenerate cpusets floor at one thread rather than becoming
        // "unlimited": guessing high gives a thrashing incumbent and a
        // fabricated speedup, guessing low gives a slower but honest arm. A
        // 1-core cpuset therefore still asks for 1 and knowingly spawns 2 --
        // there is no smaller request available.
        assert_eq!(blas_thread_cap(0), 1, "unknown cpuset must floor at 1");
        assert_eq!(blas_thread_cap(1), 1, "single-core cpuset floors at 1");
    }

    #[test]
    fn scipyn_plausibility_and_oversubscription_are_independent() {
        use super::bench::{scipyn_oversubscribed, scipyn_plausible};

        // Both observed cells were 2x oversubscribed. Only one was broken.
        // hz2: 32 threads on a cpuset of 16, ratio 2.479x -- oversubscribed but
        // perfectly reportable, because the box was quiet.
        assert!(scipyn_oversubscribed(32, 16));
        assert!(scipyn_plausible(2.479));

        // vmi1227854: 20 threads on a cpuset of 10 -- the SAME 2x ratio -- but
        // ratio 0.0124x under external load. Oversubscription did not
        // distinguish these two; plausibility does.
        assert!(scipyn_oversubscribed(20, 10));
        assert!(!scipyn_plausible(0.0124));

        // So a gate keyed on oversubscription alone would have voided the hz2
        // data too. That is the mistake this pair of predicates exists to avoid.
        assert_eq!(
            scipyn_oversubscribed(32, 16),
            scipyn_oversubscribed(20, 10),
            "both cells are equally oversubscribed, so that signal cannot separate them"
        );
        assert_ne!(
            scipyn_plausible(2.479),
            scipyn_plausible(0.0124),
            "plausibility is what separates the usable cell from the broken one"
        );

        // Not oversubscribed at all, and a sane ratio: nothing flagged.
        assert!(!scipyn_oversubscribed(2, 16));
        assert!(scipyn_plausible(1.991));
        // Unknown cpuset must not raise a false alarm.
        assert!(!scipyn_oversubscribed(32, 0));
    }

    #[test]
    fn a_wide_null_cannot_certify_a_small_effect() {
        // Bracketing 1.0 is not sufficient: this null passes the old check
        // precisely because it is wide.
        let wide_null = paired(1.0, 0.60, 1.40);
        let small_effect = paired(1.10, 1.02, 1.18);
        assert!(null_margin(&small_effect, &[&wide_null]) < MIN_NULL_MARGIN);

        // The same effect against a tight null does certify.
        let tight_null = paired(1.0, 0.99, 1.01);
        assert!(null_margin(&small_effect, &[&tight_null]) >= MIN_NULL_MARGIN);
    }

    #[test]
    fn widest_null_governs_and_a_perfect_null_is_infinite() {
        let tight = paired(1.0, 0.99, 1.01);
        let wide = paired(1.0, 0.70, 1.30);
        let effect = paired(1.50, 1.40, 1.60);
        // The WIDEST null bounds the comparison, not the friendliest one.
        let both = null_margin(&effect, &[&tight, &wide]);
        let only_wide = null_margin(&effect, &[&wide]);
        assert!((both - only_wide).abs() < 1e-12, "{both} vs {only_wide}");

        let perfect = paired(1.0, 1.0, 1.0);
        assert!(null_margin(&effect, &[&perfect]).is_infinite());
    }
}

#[cfg(feature = "eigh-incumbent-bench")]
fn main() {
    bench::run();
}

#[cfg(not(feature = "eigh-incumbent-bench"))]
fn main() {
    eprintln!("perf_eigh_vs_scipy requires --features eigh-incumbent-bench");
    std::process::exit(2);
}
