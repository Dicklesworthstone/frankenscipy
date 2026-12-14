#![forbid(unsafe_code)]
//! Applied sparse LU column ordering and solve reconstruction against SciPy.
//! Require the pinned oracle with FSCI_REQUIRE_SCIPY_ORACLE=1 and SCIPY_PYTHON.

use std::io::Write;
use std::process::{Command, Stdio};
use std::time::Instant;

use fsci_sparse::{
    CooMatrix, CscMatrix, FormatConvertible, IluDropRule, IluOptions, LuOptions,
    PermutationOrdering, Shape2D, SparseBackend, SparseError, spilu, splu, splu_native, splu_solve,
    splu_solve_many, splu_solve_transpose, splu_solve_transpose_many,
};
use serde_json::{Value, json};

#[derive(Clone)]
struct Case {
    id: &'static str,
    n: usize,
    entries: Vec<(usize, usize, f64)>,
    singular: bool,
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
    };
    let mut large = Case {
        id: "automatic_native_route",
        n: 257,
        entries: Vec::new(),
        singular: false,
    };
    for row in 0..large.n {
        large.entries.push((row, row, 7.0));
        large.entries.push((row, (row + 1) % large.n, -0.75));
        large.entries.push((row, (row + 13) % large.n, 0.25));
        if row % 3 == 0 {
            large.entries.push((row, (row + 51) % large.n, -0.125));
        }
    }
    let singular = Case {
        id: "empty_column",
        n: 4,
        entries: vec![(0, 0, 2.0), (1, 1, 3.0), (2, 2, 4.0), (3, 0, 1.0)],
        singular: true,
    };
    vec![
        asymmetric,
        structural,
        disconnected,
        identity,
        large,
        singular,
    ]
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
    let availability = Command::new(&python).args([
        "-c",
        "import scipy,numpy; assert scipy.__version__=='1.17.1'; assert numpy.__version__=='2.4.3'",
    ]).output();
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
    ilu_result = None
    if not case['singular']:
        ilu = spilu(a, permc_spec='COLAMD', diag_pivot_thresh=1.0,
                    drop_tol=0.0, fill_factor=50.0, drop_rule=0)
        ilu_result = {'perm_c': ilu.perm_c.tolist(), 'x': ilu.solve(rhs).T.tolist(),
                      'fill': [ilu.L.nnz, ilu.U.nnz]}
    results.append({'id': case['id'], 'lu': rows, 'ilu': ilu_result})
print(json.dumps(results, allow_nan=False))
"#;
    let mut child = Command::new(python)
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
    for (case, reference) in cases.iter().zip(references) {
        assert_eq!(reference["id"].as_str(), Some(case.id));
        let matrix = case.matrix();
        let rhs = case.right_hand_sides();
        assert_eq!(reference["lu"].as_array().unwrap().len(), 3);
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
            let elapsed_ns = started.elapsed().as_nanos();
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
            assert_eq!(
                columns,
                inverse_permutation(&perm_c),
                "{} threshold={threshold}: applied column ordering",
                case.id
            );
            inverse_permutation(&rows);
            let normal = splu_solve_many(&factor, &rhs).unwrap();
            let transposed = splu_solve_transpose_many(&factor, &rhs).unwrap();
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
                "LU {} threshold={threshold} backend={:?} ordering={:?} fill={native_fill:?} scipy_fill={} factor_ns={elapsed_ns} retained_payload_bytes={}",
                case.id,
                factor.backend_used,
                factor.ordering_used,
                expected["fill"],
                fsci_sparse::linalg::splu_factor_payload_bytes(&factor)
            );
            let automatic = splu(&matrix, options).unwrap();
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
            check_solution(
                case,
                &splu_solve(&automatic, &rhs[0]).unwrap(),
                &rhs[0],
                &expected["x"][0],
                false,
            );
            check_solution(
                case,
                &splu_solve_transpose(&automatic, &rhs[0]).unwrap(),
                &rhs[0],
                &expected["xt"][0],
                true,
            );
            compared += 1;
        }
        if !case.singular {
            // Preserve ILU's established postorder and no-drop solve behavior.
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
            let perm_c: Vec<usize> =
                serde_json::from_value(reference["ilu"]["perm_c"].clone()).unwrap();
            assert_eq!(ilu.perm_c(), perm_c);
            assert_eq!(ilu.ordering_used, PermutationOrdering::Colamd);
            for (lane, b) in rhs.iter().enumerate() {
                check_solution(
                    case,
                    &ilu.solve(b).unwrap(),
                    b,
                    &reference["ilu"]["x"][lane],
                    false,
                );
            }
            eprintln!(
                "ILU {} fill=({}, {}) scipy_fill={}",
                case.id,
                ilu.l().nnz(),
                ilu.u().nnz(),
                reference["ilu"]["fill"]
            );
        }
    }
    assert_eq!(compared, 15);
    assert_eq!(singular_comparisons, 3);
    eprintln!(
        "Compared 15 LU orderings, 3 singular cases, all scalar/panel transpose routes, and 5 unchanged ILU cases against SciPy 1.17.1 / NumPy 2.4.3"
    );
}
