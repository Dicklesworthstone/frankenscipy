#![forbid(unsafe_code)]
//! Applied sparse LU column ordering and solve reconstruction against SciPy.
//! Require the pinned oracle with FSCI_REQUIRE_SCIPY_ORACLE=1 and SCIPY_PYTHON.

use std::io::Write;
use std::process::{Command, Stdio};
use std::time::Instant;

use fsci_sparse::{
    CooMatrix, CscMatrix, FormatConvertible, IluDropRule, IluOptions, LuOptions,
    PermutationOrdering, Shape2D, SparseBackend, SparseError, SparseIluFactorization, spilu, splu,
    splu_native, splu_solve, splu_solve_many, splu_solve_transpose, splu_solve_transpose_many,
};
use serde_json::{Value, json};

#[derive(Clone)]
struct Case {
    id: &'static str,
    n: usize,
    entries: Vec<(usize, usize, f64)>,
    singular: bool,
    expect_colamd_differs_from_rcm: bool,
}

impl Case {
    fn matrix(&self) -> CscMatrix {
        CooMatrix::from_triplets(
            Shape2D::new(self.n, self.n),
            self.entries.iter().map(|entry| entry.2).collect(),
            self.entries.iter().map(|entry| entry.0).collect(),
            self.entries.iter().map(|entry| entry.1).collect(),
            false,
        )
        .unwrap()
        .to_csc()
        .unwrap()
    }

    fn right_hand_sides(&self) -> Vec<Vec<f64>> {
        (0..3)
            .map(|lane| {
                (0..self.n)
                    .map(|row| ((row * (lane + 3) + lane) % 17) as f64 - 8.0)
                    .collect()
            })
            .collect()
    }

    fn query(&self) -> Value {
        // Send the actual canonical CSC structure, including stored zeros,
        // so both algorithms see precisely the same structural graph.
        let matrix = self.matrix();
        json!({
            "id": self.id, "n": self.n, "data": matrix.data(),
            "indices": matrix.indices(), "indptr": matrix.indptr(),
            "rhs": self.right_hand_sides(), "singular": self.singular,
        })
    }
}

fn cases() -> Vec<Case> {
    let asymmetric = Case {
        id: "asymmetric_pivoting",
        n: 7,
        entries: vec![
            (0, 1, 2.0),
            (0, 4, 1.0),
            (1, 0, 3.0),
            (1, 1, 4.0),
            (1, 2, 1.0),
            (2, 2, 6.0),
            (2, 4, 2.0),
            (3, 0, 1.0),
            (3, 3, 8.0),
            (3, 5, 3.0),
            (4, 1, 2.0),
            (4, 4, 7.0),
            (4, 6, 1.0),
            (5, 2, 1.0),
            (5, 5, 5.0),
            (5, 6, 2.0),
            (6, 0, 2.0),
            (6, 3, 1.0),
            (6, 6, 9.0),
        ],
        singular: false,
        expect_colamd_differs_from_rcm: true,
    };
    let zero_diag = Case {
        id: "zero_diagonal_asymmetric",
        n: 6,
        entries: vec![
            (0, 1, 4.0),
            (0, 4, 1.0),
            (1, 2, 5.0),
            (1, 5, -0.5),
            (2, 0, 0.25),
            (2, 3, 6.0),
            (3, 1, -1.0),
            (3, 4, 7.0),
            (4, 2, 0.5),
            (4, 5, 8.0),
            (5, 0, 9.0),
            (5, 3, -0.25),
        ],
        singular: false,
        expect_colamd_differs_from_rcm: true,
    };
    let supercol = Case {
        id: "supercolumn_absorption",
        n: 6,
        entries: vec![
            (0, 0, 5.0),
            (1, 0, 1.0),
            (2, 0, 2.0),
            (5, 0, 0.5),
            (0, 1, 1.0),
            (1, 1, 6.0),
            (2, 1, 1.5),
            (5, 1, 0.25),
            (0, 2, 0.5),
            (1, 2, 1.0),
            (2, 2, 7.0),
            (5, 2, 1.0),
            (1, 3, 0.5),
            (2, 3, 1.0),
            (3, 3, 8.0),
            (4, 3, 2.0),
            (1, 4, 1.0),
            (2, 4, 0.25),
            (3, 4, 1.5),
            (4, 4, 9.0),
            (0, 5, 0.25),
            (3, 5, 1.0),
            (4, 5, 0.5),
            (5, 5, 10.0),
        ],
        singular: false,
        expect_colamd_differs_from_rcm: true,
    };
    let mut structural = asymmetric.clone();
    structural.id = "stored_zeros_and_duplicates";
    structural
        .entries
        .extend([(0, 6, 0.0), (2, 0, 1.0), (2, 0, -1.0), (1, 1, 2.0)]);
    let mut disconnected = asymmetric.clone();
    disconnected.id = "disconnected_components";
    disconnected.n = 11;
    disconnected.entries.extend([
        (7, 8, 2.0),
        (8, 7, -3.0),
        (8, 8, 4.0),
        (9, 9, 5.0),
        (9, 10, 1.0),
        (10, 10, 6.0),
    ]);
    let identity = Case {
        id: "identity",
        n: 9,
        entries: (0..9).map(|i| (i, i, 1.0)).collect(),
        singular: false,
        expect_colamd_differs_from_rcm: false,
    };
    let mut large = Case {
        id: "automatic_native_route",
        n: 257,
        entries: Vec::new(),
        singular: false,
        expect_colamd_differs_from_rcm: true,
    };
    for row in 0..large.n {
        large.entries.push((row, row, 7.0));
        large.entries.push((row, (row + 1) % large.n, -0.75));
        large.entries.push((row, (row + 13) % large.n, 0.25));
        if row % 3 == 0 {
            large.entries.push((row, (row + 51) % large.n, -0.125));
        }
    }
    let empty_column = Case {
        id: "empty_column",
        n: 4,
        entries: vec![(0, 0, 2.0), (1, 1, 3.0), (2, 2, 4.0), (3, 0, 1.0)],
        singular: true,
        expect_colamd_differs_from_rcm: false,
    };
    let empty_row = Case {
        id: "empty_row",
        n: 4,
        entries: vec![(0, 0, 2.0), (1, 1, 3.0), (3, 2, 4.0), (3, 3, 1.0)],
        singular: true,
        expect_colamd_differs_from_rcm: false,
    };
    let all_zeros = Case {
        id: "all_structural_zeros",
        n: 4,
        entries: vec![
            (0, 0, 0.0),
            (1, 0, 0.0),
            (1, 1, 0.0),
            (2, 1, 0.0),
            (2, 2, 0.0),
            (3, 3, 0.0),
        ],
        singular: true,
        expect_colamd_differs_from_rcm: false,
    };
    let numerical_cancellation = Case {
        id: "numerical_cancellation_singular",
        n: 4,
        entries: vec![
            (0, 0, 2.0),
            (0, 2, 1.0),
            (1, 0, 1.0),
            (1, 1, 3.0),
            (2, 0, 4.0),
            (2, 1, 6.0),
            (2, 2, 1.0),
            (3, 1, 2.0),
            (3, 3, 5.0),
        ],
        singular: true,
        expect_colamd_differs_from_rcm: false,
    };
    vec![
        asymmetric,
        zero_diag,
        supercol,
        structural,
        disconnected,
        identity,
        large,
        empty_column,
        empty_row,
        all_zeros,
        numerical_cancellation,
    ]
}

fn dirichlet_laplacian_3d(side: usize) -> CscMatrix {
    let n = side * side * side;
    let plane = side * side;
    let mut rows = Vec::with_capacity(7 * n);
    let mut cols = Vec::with_capacity(7 * n);
    let mut data = Vec::with_capacity(7 * n);
    for z in 0..side {
        for y in 0..side {
            for x in 0..side {
                let i = z * plane + y * side + x;
                rows.push(i);
                cols.push(i);
                data.push(6.001);
                if x > 0 {
                    rows.push(i);
                    cols.push(i - 1);
                    data.push(-1.0);
                }
                if x + 1 < side {
                    rows.push(i);
                    cols.push(i + 1);
                    data.push(-1.0);
                }
                if y > 0 {
                    rows.push(i);
                    cols.push(i - side);
                    data.push(-1.0);
                }
                if y + 1 < side {
                    rows.push(i);
                    cols.push(i + side);
                    data.push(-1.0);
                }
                if z > 0 {
                    rows.push(i);
                    cols.push(i - plane);
                    data.push(-1.0);
                }
                if z + 1 < side {
                    rows.push(i);
                    cols.push(i + plane);
                    data.push(-1.0);
                }
            }
        }
    }
    CooMatrix::from_triplets(Shape2D::new(n, n), data, rows, cols, false)
        .unwrap()
        .to_csc()
        .unwrap()
}

fn ilu_retained_payload_bytes(ilu: &SparseIluFactorization) -> usize {
    let csc_bytes = |m: &CscMatrix| {
        std::mem::size_of_val(m.data())
            + std::mem::size_of_val(m.indices())
            + std::mem::size_of_val(m.indptr())
    };
    csc_bytes(ilu.l())
        + csc_bytes(ilu.u())
        + std::mem::size_of_val(ilu.perm_r())
        + std::mem::size_of_val(ilu.perm_c())
}

/// Read the process high-water mark RSS (KiB) from `/proc/self/status` on Linux.
/// Returns `None` on non-Linux hosts so callers never fabricate a peak-memory figure.
fn proc_vm_hwm_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest.split_whitespace().next()?.parse().ok();
        }
    }
    None
}

fn inverse_permutation(permutation: &[usize]) -> Vec<usize> {
    let mut inverse = vec![usize::MAX; permutation.len()];
    for (index, &value) in permutation.iter().enumerate() {
        assert!(value < permutation.len(), "permutation index out of range");
        assert_eq!(inverse[value], usize::MAX, "duplicate permutation index");
        inverse[value] = index;
    }
    inverse
}

fn oracle(cases: &[Case]) -> Option<Value> {
    let python = std::env::var("SCIPY_PYTHON").unwrap_or_else(|_| "python3".into());
    let required = std::env::var_os("FSCI_REQUIRE_SCIPY_ORACLE").is_some();
    // Only availability may skip. A pinned oracle failing a case fails this test.
    let availability = Command::new(&python)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .args([
            "-c",
            "import scipy,numpy; assert scipy.__version__=='1.17.1'; assert numpy.__version__=='2.4.3'",
        ])
        .output();
    if !availability.is_ok_and(|output| output.status.success()) {
        assert!(
            !required,
            "SciPy 1.17.1 / NumPy 2.4.3 oracle unavailable at {python}"
        );
        eprintln!("optional pinned SciPy sparse LU oracle unavailable");
        return None;
    }
    let script = r#"
import json, sys
import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy.sparse.linalg import splu, spilu
results = []
for case in json.load(sys.stdin):
    n = case['n']
    a = csc_matrix((case['data'], case['indices'], case['indptr']), shape=(n,n))
    rhs = np.asarray(case['rhs'], dtype=float).T
    rows = []
    for threshold in [0.0, 0.1, 1.0]:
        try:
            lu = splu(a, permc_spec='COLAMD', diag_pivot_thresh=threshold)
        except RuntimeError as error:
            assert case['singular'], (case['id'], str(error))
            rows.append({'threshold': threshold, 'singular': True})
            continue
        assert not case['singular'], case['id']
        x, xt = lu.solve(rhs), lu.solve(rhs, trans='T')
        assert np.isfinite(x).all() and np.isfinite(xt).all()
        rows.append({'threshold': threshold, 'singular': False,
                     'perm_c': lu.perm_c.tolist(), 'perm_r': lu.perm_r.tolist(),
                     'x': x.T.tolist(), 'xt': xt.T.tolist(),
                     'fill': [lu.L.nnz, lu.U.nnz]})
    natural_result = None
    scipy_rcm = None
    ilu_result = None
    ilu_drop_result = None
    if not case['singular']:
        lu_nat = splu(a, permc_spec='NATURAL', diag_pivot_thresh=1.0)
        natural_result = {'perm_c': lu_nat.perm_c.tolist(), 'fill': [lu_nat.L.nnz, lu_nat.U.nnz]}
        scipy_rcm = reverse_cuthill_mckee(a.tocsr(), symmetric_mode=False).tolist()
        ilu = spilu(a, permc_spec='COLAMD', diag_pivot_thresh=1.0,
                    drop_tol=0.0, fill_factor=50.0, drop_rule=0)
        ilu_result = {'perm_c': ilu.perm_c.tolist(), 'x': ilu.solve(rhs).T.tolist(),
                      'fill': [ilu.L.nnz, ilu.U.nnz]}
        ilu_drop = spilu(a, permc_spec='COLAMD', diag_pivot_thresh=0.1,
                         drop_tol=1e-4, fill_factor=10.0)
        ilu_drop_result = {'perm_c': ilu_drop.perm_c.tolist(),
                           'fill': [ilu_drop.L.nnz, ilu_drop.U.nnz]}
    results.append({'id': case['id'], 'lu': rows, 'natural': natural_result,
                    'scipy_rcm': scipy_rcm, 'ilu': ilu_result, 'ilu_drop': ilu_drop_result})
print(json.dumps(results, allow_nan=False))
"#;
    let mut child = Command::new(python)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .args(["-c", script])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start pinned sparse LU oracle");
    let query: Vec<Value> = cases.iter().map(Case::query).collect();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&serde_json::to_vec(&query).unwrap())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "sparse LU oracle failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Some(serde_json::from_slice(&output.stdout).expect("valid sparse LU oracle JSON"))
}

fn check_solution(case: &Case, solution: &[f64], rhs: &[f64], expected: &Value, transpose: bool) {
    assert_eq!(solution.len(), case.n);
    assert_eq!(expected.as_array().unwrap().len(), case.n);
    for (&actual, reference) in solution.iter().zip(expected.as_array().unwrap()) {
        let reference = reference.as_f64().unwrap();
        assert!(
            actual.is_finite() && (actual - reference).abs() <= 2e-11 * reference.abs().max(1.0),
            "{} transpose={transpose}: {actual:e} vs {reference:e}",
            case.id
        );
    }
    let mut product = vec![0.0; case.n];
    for &(row, column, value) in &case.entries {
        let (output, input) = if transpose {
            (column, row)
        } else {
            (row, column)
        };
        product[output] += value * solution[input];
    }
    let residual = product
        .iter()
        .zip(rhs)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    let scale = rhs.iter().map(|value| value.abs()).fold(1.0, f64::max);
    assert!(
        residual <= 2e-11 * scale,
        "{} transpose={transpose}: residual {residual:e}",
        case.id
    );
}

#[test]
fn colamd_applied_permutations_and_all_solve_paths_match_scipy() {
    let cases = cases();
    let Some(reference) = oracle(&cases) else {
        return;
    };
    let references = reference.as_array().unwrap();
    assert_eq!(references.len(), cases.len());
    let mut compared = 0;
    let mut singular_comparisons = 0;
    let mut distinct_rcm_checks = 0;
    for (case, reference) in cases.iter().zip(references) {
        assert_eq!(reference["id"].as_str(), Some(case.id));
        let matrix = case.matrix();
        let rhs = case.right_hand_sides();
        assert_eq!(reference["lu"].as_array().unwrap().len(), 3);
        let mut colamd_columns = None;
        for (threshold, expected) in [0.0, 0.1, 1.0]
            .into_iter()
            .zip(reference["lu"].as_array().unwrap())
        {
            assert_eq!(expected["threshold"].as_f64(), Some(threshold));
            let options = LuOptions {
                ordering: PermutationOrdering::Colamd,
                diag_pivot_thresh: threshold,
                ..Default::default()
            };
            let started = Instant::now();
            let result = splu_native(&matrix, options);
            let factor_ns = started.elapsed().as_nanos();
            if case.singular {
                assert_eq!(expected["singular"].as_bool(), Some(true));
                assert!(
                    matches!(result, Err(SparseError::SingularMatrix { .. })),
                    "{}: {result:?}",
                    case.id
                );
                singular_comparisons += 1;
                continue;
            }
            let factor = result.unwrap_or_else(|error| panic!("{}: {error}", case.id));
            assert_eq!(factor.backend_used, SparseBackend::NativeSparseLu);
            assert_eq!(factor.ordering_used, PermutationOrdering::Colamd);
            let (rows, columns) = factor.native_permutations().unwrap();
            let perm_c: Vec<usize> = serde_json::from_value(expected["perm_c"].clone()).unwrap();
            let expected_columns = inverse_permutation(&perm_c);
            assert_eq!(
                columns, expected_columns,
                "{} threshold={threshold}: applied column ordering",
                case.id
            );
            inverse_permutation(&rows);
            colamd_columns = Some(columns.clone());

            let solve_started = Instant::now();
            let normal = splu_solve_many(&factor, &rhs).unwrap();
            let transposed = splu_solve_transpose_many(&factor, &rhs).unwrap();
            let solve_ns = solve_started.elapsed().as_nanos();
            assert_eq!(normal.len(), rhs.len());
            assert_eq!(transposed.len(), rhs.len());
            for lane in 0..rhs.len() {
                check_solution(
                    case,
                    &splu_solve(&factor, &rhs[lane]).unwrap(),
                    &rhs[lane],
                    &expected["x"][lane],
                    false,
                );
                check_solution(case, &normal[lane], &rhs[lane], &expected["x"][lane], false);
                check_solution(
                    case,
                    &splu_solve_transpose(&factor, &rhs[lane]).unwrap(),
                    &rhs[lane],
                    &expected["xt"][lane],
                    true,
                );
                check_solution(
                    case,
                    &transposed[lane],
                    &rhs[lane],
                    &expected["xt"][lane],
                    true,
                );
            }
            let native_fill = factor.native_factor_nonzeros().unwrap();
            eprintln!(
                "ROUTE LU_NATIVE {} req=Colamd used={:?} backend={:?} threshold={threshold} fill={native_fill:?} scipy_fill={} factor_ns={factor_ns} solve_panel_ns={solve_ns} retained_payload_bytes={} proc_vm_hwm_kib={:?}",
                case.id,
                factor.ordering_used,
                factor.backend_used,
                expected["fill"],
                fsci_sparse::linalg::splu_factor_payload_bytes(&factor),
                proc_vm_hwm_kib()
            );

            let auto_started = Instant::now();
            let automatic = splu(&matrix, options).unwrap();
            let auto_factor_ns = auto_started.elapsed().as_nanos();
            if case.n >= 256 {
                assert_eq!(automatic.backend_used, SparseBackend::NativeSparseLu);
                assert_eq!(automatic.ordering_used, PermutationOrdering::Colamd);
                assert_eq!(automatic.native_permutations().unwrap().1, columns);
            } else {
                assert_eq!(automatic.backend_used, SparseBackend::DenseLu);
                assert_eq!(automatic.ordering_used, PermutationOrdering::Natural);
                assert!(automatic.native_permutations().is_none());
                assert!(automatic.native_factor_nonzeros().is_none());
            }
            let auto_solve_started = Instant::now();
            let auto_x = splu_solve(&automatic, &rhs[0]).unwrap();
            let auto_xt = splu_solve_transpose(&automatic, &rhs[0]).unwrap();
            let auto_solve_ns = auto_solve_started.elapsed().as_nanos();
            check_solution(case, &auto_x, &rhs[0], &expected["x"][0], false);
            check_solution(case, &auto_xt, &rhs[0], &expected["xt"][0], true);
            if threshold.to_bits() == 1.0_f64.to_bits() {
                eprintln!(
                    "ROUTE LU_AUTO {} req=Colamd used={:?} backend={:?} fill={:?} factor_ns={auto_factor_ns} solve_ns={auto_solve_ns} retained_payload_bytes={} proc_vm_hwm_kib={:?}",
                    case.id,
                    automatic.ordering_used,
                    automatic.backend_used,
                    automatic.native_factor_nonzeros(),
                    fsci_sparse::linalg::splu_factor_payload_bytes(&automatic),
                    proc_vm_hwm_kib()
                );
            }
            compared += 1;
        }
        if !case.singular {
            let expected_lu_1 = &reference["lu"][2];
            let colamd_cols = colamd_columns.expect("non-singular COLAMD column map");
            let scipy_rcm: Vec<usize> =
                serde_json::from_value(reference["scipy_rcm"].clone()).unwrap();

            // Exercise RCM, Natural, MmdAta (fallback -> MmdAtPlusA), and Amd separately
            // on the same matrix and report fill, retained memory, and elapsed time per route.
            for (requested, expected_used, scipy_fill) in [
                (
                    PermutationOrdering::ReverseCuthillMcKee,
                    PermutationOrdering::ReverseCuthillMcKee,
                    None,
                ),
                (
                    PermutationOrdering::Natural,
                    PermutationOrdering::Natural,
                    Some(&reference["natural"]["fill"]),
                ),
                (
                    PermutationOrdering::MmdAta,
                    PermutationOrdering::MmdAtPlusA,
                    None,
                ),
                (PermutationOrdering::Amd, PermutationOrdering::Amd, None),
            ] {
                let started = Instant::now();
                let alt = splu_native(
                    &matrix,
                    LuOptions {
                        ordering: requested,
                        diag_pivot_thresh: 1.0,
                        ..Default::default()
                    },
                )
                .unwrap();
                let factor_ns = started.elapsed().as_nanos();
                assert_eq!(alt.backend_used, SparseBackend::NativeSparseLu);
                assert_eq!(
                    alt.ordering_used, expected_used,
                    "{} requested {requested:?}",
                    case.id
                );
                let (alt_rows, alt_cols) = alt.native_permutations().unwrap();
                inverse_permutation(&alt_rows);
                inverse_permutation(&alt_cols);
                if requested == PermutationOrdering::Natural {
                    let expected_nat: Vec<usize> = (0..case.n).collect();
                    assert_eq!(alt_cols, expected_nat);
                }
                if requested == PermutationOrdering::ReverseCuthillMcKee
                    && case.expect_colamd_differs_from_rcm
                {
                    assert_ne!(
                        colamd_cols, alt_cols,
                        "{}: COLAMD and RCM permutations must genuinely differ",
                        case.id
                    );
                    assert_ne!(
                        colamd_cols, scipy_rcm,
                        "{}: COLAMD and SciPy RCM permutations must genuinely differ",
                        case.id
                    );
                    distinct_rcm_checks += 1;
                }
                let solve_started = Instant::now();
                let x = splu_solve(&alt, &rhs[0]).unwrap();
                let xt = splu_solve_transpose(&alt, &rhs[0]).unwrap();
                let solve_ns = solve_started.elapsed().as_nanos();
                check_solution(case, &x, &rhs[0], &expected_lu_1["x"][0], false);
                check_solution(case, &xt, &rhs[0], &expected_lu_1["xt"][0], true);
                eprintln!(
                    "ROUTE LU_NATIVE {} req={requested:?} used={:?} backend={:?} fill={:?} scipy_fill={:?} factor_ns={factor_ns} solve_ns={solve_ns} retained_payload_bytes={} proc_vm_hwm_kib={:?}",
                    case.id,
                    alt.ordering_used,
                    alt.backend_used,
                    alt.native_factor_nonzeros().unwrap(),
                    scipy_fill,
                    fsci_sparse::linalg::splu_factor_payload_bytes(&alt),
                    proc_vm_hwm_kib()
                );
            }

            // Preserve ILU's established postorder, no-drop solve, dropping ILUTP, and distinct MmdAta route.
            let ilu_started = Instant::now();
            let ilu = spilu(
                &matrix,
                IluOptions {
                    ordering: PermutationOrdering::Colamd,
                    diag_pivot_thresh: 1.0,
                    drop_tol: 0.0,
                    fill_factor: 50.0,
                    drop_rule: IluDropRule::NONE,
                    ..Default::default()
                },
            )
            .unwrap();
            let ilu_factor_ns = ilu_started.elapsed().as_nanos();
            let perm_c: Vec<usize> =
                serde_json::from_value(reference["ilu"]["perm_c"].clone()).unwrap();
            assert_eq!(ilu.perm_c(), perm_c);
            assert_eq!(ilu.ordering_used, PermutationOrdering::Colamd);
            let ilu_solve_started = Instant::now();
            for (lane, b) in rhs.iter().enumerate() {
                check_solution(
                    case,
                    &ilu.solve(b).unwrap(),
                    b,
                    &reference["ilu"]["x"][lane],
                    false,
                );
            }
            let ilu_solve_ns = ilu_solve_started.elapsed().as_nanos();
            eprintln!(
                "ROUTE ILU_NODROP {} req=Colamd used={:?} backend={:?} fill=({}, {}) scipy_fill={} factor_ns={ilu_factor_ns} solve_all_ns={ilu_solve_ns} retained_payload_bytes={} proc_vm_hwm_kib={:?}",
                case.id,
                ilu.ordering_used,
                ilu.backend_used,
                ilu.l().nnz(),
                ilu.u().nnz(),
                reference["ilu"]["fill"],
                ilu_retained_payload_bytes(&ilu),
                proc_vm_hwm_kib()
            );

            let ilu_drop_started = Instant::now();
            let ilu_drop = spilu(&matrix, IluOptions::default()).unwrap();
            let ilu_drop_factor_ns = ilu_drop_started.elapsed().as_nanos();
            let drop_perm_c: Vec<usize> =
                serde_json::from_value(reference["ilu_drop"]["perm_c"].clone()).unwrap();
            assert_eq!(ilu_drop.perm_c(), drop_perm_c);
            assert_eq!(ilu_drop.ordering_used, PermutationOrdering::Colamd);
            eprintln!(
                "ROUTE ILU_DEFAULT {} req=Colamd used={:?} backend={:?} fill=({}, {}) scipy_fill={} dropped=(l:{}, u:{}) factor_ns={ilu_drop_factor_ns} retained_payload_bytes={} proc_vm_hwm_kib={:?}",
                case.id,
                ilu_drop.ordering_used,
                ilu_drop.backend_used,
                ilu_drop.l().nnz(),
                ilu_drop.u().nnz(),
                reference["ilu_drop"]["fill"],
                ilu_drop.statistics.dropped_l_entries,
                ilu_drop.statistics.dropped_u_entries,
                ilu_retained_payload_bytes(&ilu_drop),
                proc_vm_hwm_kib()
            );

            let ilu_mmd_started = Instant::now();
            let ilu_mmd = spilu(
                &matrix,
                IluOptions {
                    ordering: PermutationOrdering::MmdAta,
                    diag_pivot_thresh: 1.0,
                    drop_tol: 0.0,
                    fill_factor: 50.0,
                    drop_rule: IluDropRule::NONE,
                    ..Default::default()
                },
            )
            .unwrap();
            let ilu_mmd_factor_ns = ilu_mmd_started.elapsed().as_nanos();
            assert_eq!(ilu_mmd.ordering_used, PermutationOrdering::MmdAta);
            check_solution(
                case,
                &ilu_mmd.solve(&rhs[0]).unwrap(),
                &rhs[0],
                &expected_lu_1["x"][0],
                false,
            );
            eprintln!(
                "ROUTE ILU_MMDATA {} req=MmdAta used={:?} backend={:?} fill=({}, {}) factor_ns={ilu_mmd_factor_ns} retained_payload_bytes={} proc_vm_hwm_kib={:?}",
                case.id,
                ilu_mmd.ordering_used,
                ilu_mmd.backend_used,
                ilu_mmd.l().nnz(),
                ilu_mmd.u().nnz(),
                ilu_retained_payload_bytes(&ilu_mmd),
                proc_vm_hwm_kib()
            );
        }
    }

    // Also measure and report the cubic spectral substitution fallback vs native COLAMD
    // on an 8x8x8 3D Dirichlet Laplacian (n = 512).
    let cubic = dirichlet_laplacian_3d(8);
    let cubic_rhs: Vec<f64> = (0..512)
        .map(|i| 1.0 + 0.125 * ((17 * i + 23) % 29) as f64)
        .collect();
    let spec_started = Instant::now();
    let cubic_auto = splu(&cubic, LuOptions::default()).unwrap();
    let spec_factor_ns = spec_started.elapsed().as_nanos();
    assert_eq!(cubic_auto.backend_used, SparseBackend::CubicSpectralLu);
    assert_eq!(cubic_auto.ordering_used, PermutationOrdering::Natural);
    let spec_solve_started = Instant::now();
    let spec_x = splu_solve(&cubic_auto, &cubic_rhs).unwrap();
    let spec_solve_ns = spec_solve_started.elapsed().as_nanos();
    eprintln!(
        "ROUTE LU_AUTO cubic_3d_side8 req=Colamd used={:?} backend={:?} fill={:?} factor_ns={spec_factor_ns} solve_ns={spec_solve_ns} retained_payload_bytes={} proc_vm_hwm_kib={:?}",
        cubic_auto.ordering_used,
        cubic_auto.backend_used,
        cubic_auto.native_factor_nonzeros(),
        fsci_sparse::linalg::splu_factor_payload_bytes(&cubic_auto),
        proc_vm_hwm_kib()
    );

    let nat_cubic_started = Instant::now();
    let cubic_native = splu_native(&cubic, LuOptions::default()).unwrap();
    let nat_cubic_factor_ns = nat_cubic_started.elapsed().as_nanos();
    assert_eq!(cubic_native.backend_used, SparseBackend::NativeSparseLu);
    assert_eq!(cubic_native.ordering_used, PermutationOrdering::Colamd);
    let nat_cubic_solve_started = Instant::now();
    let nat_x = splu_solve(&cubic_native, &cubic_rhs).unwrap();
    let nat_cubic_solve_ns = nat_cubic_solve_started.elapsed().as_nanos();
    for (a, b) in spec_x.iter().zip(&nat_x) {
        assert!((a - b).abs() <= 1e-10 * b.abs().max(1.0));
    }
    eprintln!(
        "ROUTE LU_NATIVE cubic_3d_side8 req=Colamd used={:?} backend={:?} fill={:?} factor_ns={nat_cubic_factor_ns} solve_ns={nat_cubic_solve_ns} retained_payload_bytes={} proc_vm_hwm_kib={:?}",
        cubic_native.ordering_used,
        cubic_native.backend_used,
        cubic_native.native_factor_nonzeros(),
        fsci_sparse::linalg::splu_factor_payload_bytes(&cubic_native),
        proc_vm_hwm_kib()
    );

    assert_eq!(compared, 21);
    assert_eq!(singular_comparisons, 12);
    assert_eq!(distinct_rcm_checks, 6);
    eprintln!(
        "Compared 21 LU COLAMD orderings, 6 distinct COLAMD-vs-RCM checks, 12 singular comparisons, Natural/MmdAta-fallback/AMD/DenseLu/CubicSpectral routes, all scalar/panel transpose routes, and 7 ILU cases (no-drop, default-drop, MmdAta) against SciPy 1.17.1 / NumPy 2.4.3"
    );
}
