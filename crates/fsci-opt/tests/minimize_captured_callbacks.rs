#![forbid(unsafe_code)]

//! Captured model data must reach every analytic-derivative and callback path.

use fsci_opt::{
    ConvergenceStatus, MinimizeCallbacks, MinimizeOptions, OptimizeMethod, minimize, minimize_many,
};
use std::ops::ControlFlow;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

fn legacy_gradient(x: &[f64]) -> Vec<f64> {
    vec![2.0 * (x[0] - 2.0), 16.0 * (x[1] + 1.0)]
}

fn legacy_hessian(_: &[f64]) -> Vec<Vec<f64>> {
    vec![vec![2.0, 0.0], vec![0.0, 16.0]]
}

fn legacy_product(_: &[f64], p: &[f64]) -> Vec<f64> {
    vec![2.0 * p[0], 16.0 * p[1]]
}

fn legacy_stop(_: &[f64]) -> bool {
    false
}

fn legacy_stop_on_true(_: &[f64]) -> bool {
    true
}

fn overridden_hessian(_: &[f64]) -> Vec<Vec<f64>> {
    panic!("legacy Hessian must be overridden")
}

fn overridden_product(_: &[f64], _: &[f64]) -> Vec<f64> {
    panic!("legacy product must be overridden")
}

fn gradient_cases() -> [(OptimizeMethod, bool); 15] {
    use OptimizeMethod::*;
    [
        (Bfgs, false),
        (ConjugateGradient, false),
        (LBfgsB, false),
        (Tnc, false),
        (Slsqp, false),
        (NewtonCg, false),
        (NewtonCg, true),
        (TrustExact, false),
        (TrustNcg, false),
        (TrustNcg, true),
        (TrustKrylov, false),
        (TrustKrylov, true),
        (Dogleg, false),
        (TrustConstr, false),
        (TrustConstr, true),
    ]
}

fn uses_curvature(method: OptimizeMethod) -> bool {
    use OptimizeMethod::*;
    matches!(
        method,
        NewtonCg | TrustExact | TrustNcg | TrustKrylov | Dogleg | TrustConstr
    )
}

fn legacy_options(method: OptimizeMethod, products: bool) -> MinimizeOptions<'static> {
    MinimizeOptions {
        method: Some(method),
        gradient: Some(legacy_gradient),
        hess: (uses_curvature(method) && !products).then_some(legacy_hessian),
        hessp: products.then_some(legacy_product),
        tol: Some(1e-9),
        maxiter: Some(500),
        ..MinimizeOptions::default()
    }
}

#[test]
fn captured_derivatives_match_legacy_paths_and_analytic_minima() {
    let target = [2.0, -1.0];
    let weights = [1.0, 8.0];
    let gradient_calls = AtomicUsize::new(0);
    let hessian_calls = AtomicUsize::new(0);
    let product_calls = AtomicUsize::new(0);
    let objective = |x: &[f64]| {
        weights
            .iter()
            .zip(x)
            .zip(target)
            .map(|((&w, &x), target)| w * (x - target).powi(2))
            .sum()
    };
    let gradient = |x: &[f64]| {
        gradient_calls.fetch_add(1, Ordering::Relaxed);
        weights
            .iter()
            .zip(x)
            .zip(target)
            .map(|((&w, &x), target)| 2.0 * w * (x - target))
            .collect()
    };
    let hessian = |_: &[f64]| {
        hessian_calls.fetch_add(1, Ordering::Relaxed);
        vec![vec![2.0 * weights[0], 0.0], vec![0.0, 2.0 * weights[1]]]
    };
    let product = |_: &[f64], p: &[f64]| {
        product_calls.fetch_add(1, Ordering::Relaxed);
        weights.iter().zip(p).map(|(&w, &p)| 2.0 * w * p).collect()
    };
    for (method, products) in gradient_cases() {
        gradient_calls.store(0, Ordering::Relaxed);
        hessian_calls.store(0, Ordering::Relaxed);
        product_calls.store(0, Ordering::Relaxed);
        let old_options = legacy_options(method, products);
        let reference = minimize(objective, &[6.0, 3.0], old_options).unwrap();
        // Panic sentinels prove the captured functions override legacy fields;
        // silently falling back to finite differences also fails the counters.
        let options = MinimizeOptions {
            gradient: Some(|_| panic!("legacy gradient must be overridden")),
            hess: old_options.hess.map(|_| overridden_hessian as _),
            hessp: old_options.hessp.map(|_| overridden_product as _),
            callbacks: MinimizeCallbacks {
                gradient: Some(&gradient),
                hess: (uses_curvature(method) && !products).then_some(&hessian),
                hessp: products.then_some(&product),
                ..MinimizeCallbacks::default()
            },
            ..old_options
        };
        let actual = minimize(objective, &[6.0, 3.0], options).unwrap();
        assert!(actual.success, "{method:?} products={products}: {actual:?}");
        assert_eq!(actual, reference, "{method:?} products={products}");
        for (&x, expected) in actual.x.iter().zip(target) {
            assert!((x - expected).abs() < 5e-6, "{method:?}: {actual:?}");
        }
        assert!(gradient_calls.load(Ordering::Relaxed) > 0, "{method:?}");
        if uses_curvature(method) {
            let calls = if products {
                &product_calls
            } else {
                &hessian_calls
            };
            assert!(calls.load(Ordering::Relaxed) > 0, "{method:?}");
        }
    }
}

#[test]
fn captured_callbacks_stop_every_minimize_method() {
    let target = [2.0, -1.0];
    let weights = [1.0, 8.0];
    let visited = Mutex::new(Vec::<Vec<f64>>::new());
    let objective = |x: &[f64]| {
        weights
            .iter()
            .zip(x)
            .zip(target)
            .map(|((&w, &x), target)| w * (x - target).powi(2))
            .sum()
    };
    let stop = |x: &[f64]| {
        visited.lock().unwrap().push(x.to_vec());
        ControlFlow::Break(())
    };
    let keep_going = |x: &[f64]| {
        visited.lock().unwrap().push(x.to_vec());
        ControlFlow::Continue(())
    };
    let cases = gradient_cases().into_iter().chain([
        (OptimizeMethod::NelderMead, false),
        (OptimizeMethod::Powell, false),
        (OptimizeMethod::Cobyla, false),
    ]);
    for (method, products) in cases {
        visited.lock().unwrap().clear();
        // Preserve the established function-pointer conventions while the
        // capturing ControlFlow callback requests the same stop uniformly.
        let legacy_callback = if matches!(
            method,
            OptimizeMethod::Slsqp | OptimizeMethod::TrustConstr | OptimizeMethod::Cobyla
        ) {
            legacy_stop_on_true
        } else {
            legacy_stop
        };
        let old_options = MinimizeOptions {
            callback: Some(legacy_callback),
            ..legacy_options(method, products)
        };
        let reference = minimize(objective, &[6.0, 3.0], old_options).unwrap();
        let actual = minimize(
            objective,
            &[6.0, 3.0],
            MinimizeOptions {
                callback: Some(|_| panic!("legacy callback must be overridden")),
                callbacks: MinimizeCallbacks {
                    callback: Some(&stop),
                    ..Default::default()
                },
                ..old_options
            },
        )
        .unwrap();
        assert_eq!(
            actual.status,
            ConvergenceStatus::CallbackStop,
            "{method:?}: {actual:?}"
        );
        assert!(!actual.success);
        assert_eq!(visited.lock().unwrap().len(), 1, "{method:?}");
        assert_eq!(actual, reference, "{method:?} products={products}");

        visited.lock().unwrap().clear();
        let uninterrupted = minimize(
            objective,
            &[6.0, 3.0],
            MinimizeOptions {
                callback: None,
                ..old_options
            },
        )
        .unwrap();
        let monitored = minimize(
            objective,
            &[6.0, 3.0],
            MinimizeOptions {
                callback: Some(|_| panic!("legacy callback must be overridden")),
                callbacks: MinimizeCallbacks {
                    callback: Some(&keep_going),
                    ..Default::default()
                },
                ..old_options
            },
        )
        .unwrap();
        assert!(monitored.success, "{method:?}: {monitored:?}");
        assert!(!visited.lock().unwrap().is_empty(), "{method:?}");
        assert_eq!(
            monitored, uninterrupted,
            "Continue: {method:?} products={products}"
        );
    }
}

#[test]
fn captured_gradient_and_curvature_respect_active_bounds() {
    let target = [2.0, -1.0];
    let weights = [1.0, 8.0];
    let objective = |x: &[f64]| {
        weights
            .iter()
            .zip(x)
            .zip(target)
            .map(|((&w, &x), target)| w * (x - target).powi(2))
            .sum()
    };
    let gradient = |x: &[f64]| {
        weights
            .iter()
            .zip(x)
            .zip(target)
            .map(|((&w, &x), target)| 2.0 * w * (x - target))
            .collect()
    };
    let product =
        |_: &[f64], p: &[f64]| weights.iter().zip(p).map(|(&w, &p)| 2.0 * w * p).collect();
    let bounds = [(Some(0.0), Some(1.0)), (Some(0.0), None)];
    for method in [
        OptimizeMethod::LBfgsB,
        OptimizeMethod::Tnc,
        OptimizeMethod::Slsqp,
        OptimizeMethod::TrustConstr,
    ] {
        let result = minimize(
            objective,
            &[0.5, 0.5],
            MinimizeOptions {
                method: Some(method),
                bounds: Some(&bounds),
                callbacks: MinimizeCallbacks {
                    gradient: Some(&gradient),
                    hessp: (method == OptimizeMethod::TrustConstr).then_some(&product),
                    ..Default::default()
                },
                tol: Some(1e-10),
                maxiter: Some(500),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(result.success, "{method:?}: {result:?}");
        assert!(
            (result.x[0] - 1.0).abs() < 1e-4 && result.x[1].abs() < 1e-4,
            "{method:?}: {result:?}"
        );
        assert!(result.x[0] <= 1.0 && result.x[0] >= 0.0 && result.x[1] >= 0.0);
    }
}

#[test]
fn borrowed_model_derivatives_work_in_parallel_multistart() {
    let target = [2.0, -1.0];
    let weights = [1.0, 8.0];
    let calls = AtomicUsize::new(0);
    let objective = |x: &[f64]| {
        weights
            .iter()
            .zip(x)
            .zip(target)
            .map(|((&w, &x), target)| w * (x - target).powi(2))
            .sum()
    };
    let gradient = |x: &[f64]| {
        calls.fetch_add(1, Ordering::Relaxed);
        weights
            .iter()
            .zip(x)
            .zip(target)
            .map(|((&w, &x), target)| 2.0 * w * (x - target))
            .collect()
    };
    let starts: Vec<Vec<f64>> = (0..16).map(|i| vec![f64::from(i) - 5.0, 4.0]).collect();
    let options = MinimizeOptions {
        method: Some(OptimizeMethod::Bfgs),
        callbacks: MinimizeCallbacks {
            gradient: Some(&gradient),
            ..Default::default()
        },
        ..Default::default()
    };
    let batch = minimize_many(objective, &starts, options);
    for (result, start) in batch.into_iter().zip(&starts) {
        let result = result.unwrap();
        assert!(result.success);
        assert_eq!(result, minimize(objective, start, options).unwrap());
    }
    assert!(calls.load(Ordering::Relaxed) >= 32);
}

#[test]
fn captured_model_minima_match_live_scipy() {
    use serde::Deserialize;
    use std::process::Command;
    #[derive(Deserialize)]
    struct Row {
        method: String,
        products: bool,
        x: Vec<f64>,
        fun: f64,
        success: bool,
    }
    #[derive(Deserialize)]
    struct Oracle {
        scipy: String,
        numpy: String,
        rows: Vec<Row>,
    }
    let python = std::env::var("FSCI_PYTHON").unwrap_or_else(|_| "python3".into());
    let required = std::env::var("FSCI_REQUIRE_SCIPY_ORACLE").as_deref() == Ok("1");
    if !Command::new(&python)
        .args(["-c", "import scipy, numpy"])
        .output()
        .is_ok_and(|output| output.status.success())
    {
        assert!(!required, "required SciPy oracle unavailable via {python}");
        eprintln!("SKIP captured minimize callbacks: SciPy unavailable; compared cases = 0");
        return;
    }
    let script = r#"
import json, os, numpy as np, scipy
from scipy.optimize import minimize
if os.environ.get('FSCI_REQUIRE_SCIPY_ORACLE') == '1':
    assert (scipy.__version__, np.__version__) == ('1.17.1', '2.4.3')
target, weights = np.array([2., -1.]), np.array([1., 8.])
fun = lambda x: np.sum(weights*(x-target)**2)
jac = lambda x: 2*weights*(x-target)
hess = lambda x: np.diag(2*weights)
hessp = lambda x, p: 2*weights*p
cases = [(m, False) for m in ['BFGS', 'CG', 'L-BFGS-B', 'TNC', 'SLSQP',
    'Newton-CG', 'trust-exact', 'trust-ncg', 'trust-krylov', 'dogleg', 'trust-constr']]
cases += [(m, True) for m in ['Newton-CG', 'trust-ncg', 'trust-krylov', 'trust-constr']]
rows = []
for method, products in cases:
    kwargs = {}
    if method in ['Newton-CG', 'trust-exact', 'trust-ncg', 'trust-krylov', 'dogleg', 'trust-constr']:
        kwargs = {'hessp':hessp} if products else {'hess':hess}
    result = minimize(fun, [6.,3.], method=method, jac=jac, tol=1e-9, **kwargs)
    assert result.success, (method, products, result)
    rows.append(dict(method=method, products=products, x=result.x.tolist(),
                     fun=float(result.fun), success=bool(result.success)))
assert len(rows) == 15
print(json.dumps(dict(scipy=scipy.__version__, numpy=np.__version__, rows=rows), allow_nan=False))
"#;
    let output = Command::new(&python).args(["-c", script]).output().unwrap();
    assert!(
        output.status.success(),
        "SciPy failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let oracle: Oracle = serde_json::from_slice(&output.stdout).unwrap();
    if required {
        assert_eq!((&*oracle.scipy, &*oracle.numpy), ("1.17.1", "2.4.3"));
    }
    assert_eq!(oracle.rows.len(), 15);
    let target = [2.0, -1.0];
    let weights = [1.0, 8.0];
    let objective = |x: &[f64]| {
        weights
            .iter()
            .zip(x)
            .zip(target)
            .map(|((&w, &x), target)| w * (x - target).powi(2))
            .sum()
    };
    let gradient = |x: &[f64]| {
        weights
            .iter()
            .zip(x)
            .zip(target)
            .map(|((&w, &x), target)| 2.0 * w * (x - target))
            .collect()
    };
    let hessian = |_: &[f64]| vec![vec![2.0 * weights[0], 0.0], vec![0.0, 2.0 * weights[1]]];
    let product =
        |_: &[f64], p: &[f64]| weights.iter().zip(p).map(|(&w, &p)| 2.0 * w * p).collect();
    for row in oracle.rows {
        use OptimizeMethod::*;
        let method = match row.method.as_str() {
            "BFGS" => Bfgs,
            "CG" => ConjugateGradient,
            "L-BFGS-B" => LBfgsB,
            "TNC" => Tnc,
            "SLSQP" => Slsqp,
            "Newton-CG" => NewtonCg,
            "trust-exact" => TrustExact,
            "trust-ncg" => TrustNcg,
            "trust-krylov" => TrustKrylov,
            "dogleg" => Dogleg,
            "trust-constr" => TrustConstr,
            other => panic!("unknown oracle method {other}"),
        };
        let result = minimize(
            objective,
            &[6.0, 3.0],
            MinimizeOptions {
                gradient: None,
                hess: None,
                hessp: None,
                callbacks: MinimizeCallbacks {
                    gradient: Some(&gradient),
                    hess: (uses_curvature(method) && !row.products).then_some(&hessian),
                    hessp: row.products.then_some(&product),
                    ..Default::default()
                },
                ..legacy_options(method, row.products)
            },
        )
        .unwrap();
        assert_eq!(result.success, row.success, "{}: {result:?}", row.method);
        assert_eq!(result.x.len(), row.x.len());
        for (got, want) in result.x.iter().zip(row.x) {
            assert!((got - want).abs() < 1e-6, "{}: {result:?}", row.method);
        }
        assert!((result.fun.unwrap() - row.fun).abs() < 1e-10);
    }
    eprintln!(
        "captured minimize callbacks: compared 15 results against SciPy {} / NumPy {}",
        oracle.scipy, oracle.numpy
    );
}
