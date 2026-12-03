#![forbid(unsafe_code)]

//! Structured differential-evolution constraints, including a mandatory-when-requested
//! live SciPy oracle. This separate target avoids compiling the large inline unit suite.

use std::cell::Cell;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use fsci_opt::{
    Constraint, ConvergenceStatus, DeStrategy, DifferentialEvolutionOptions, LinearConstraint,
    NonlinearConstraint, OptError, differential_evolution, differential_evolution_constrained,
    differential_evolution_with_constraints,
};
use serde::Deserialize;

fn options() -> DifferentialEvolutionOptions {
    DifferentialEvolutionOptions {
        maxiter: 2000,
        popsize: 20,
        tol: 1e-11,
        seed: Some(42),
        ..Default::default()
    }
}

#[test]
fn captured_vector_constraints_gate_objective_calls() {
    let minimum_sum = 1.0;
    let maximum_second = 0.75;
    let constraints = [Constraint::ineq(|x| {
        vec![x[0] + x[1] - minimum_sum, x[0], maximum_second - x[1]]
    })];
    let calls = Cell::new(0);
    let result = differential_evolution_with_constraints(
        |x| {
            assert!(x[0] + x[1] >= minimum_sum);
            assert!(x[0] >= 0.0 && x[1] <= maximum_second);
            calls.set(calls.get() + 1);
            x[0] * x[0] + x[1] * x[1]
        },
        &[(-2.0, 2.0), (-2.0, 2.0)],
        &constraints,
        options(),
    )
    .unwrap();
    assert!(result.success, "{result:?}");
    assert_eq!(result.maxcv, Some(0.0));
    assert_eq!(result.nfev, calls.get());
    assert!((result.x[0] - 0.5).abs() < 2e-5, "{result:?}");
    assert!((result.x[1] - 0.5).abs() < 2e-5, "{result:?}");
    assert!((result.fun.unwrap() - 0.5).abs() < 1e-8);
}

#[test]
fn incompatible_constraints_cannot_trade_one_violation_for_another() {
    // Every x in [0, 1] has violations [1-x, x]. All total violations are one,
    // but no distinct points dominate each other componentwise. The population
    // must therefore remain frozen, even when many more generations are allowed.
    let constraints = [Constraint::ineq(|x| vec![x[0] - 1.0, -x[0]])];
    for seed in [1, 7, 19, 42, 80] {
        let solve = |maxiter| {
            differential_evolution_with_constraints(
                |_| panic!("an infeasible point reached the objective"),
                &[(0.0, 1.0)],
                &constraints,
                DifferentialEvolutionOptions {
                    maxiter,
                    seed: Some(seed),
                    ..options()
                },
            )
            .unwrap()
        };
        let first = solve(1);
        let later = solve(50);
        assert_eq!(first.x, later.x, "population moved for seed {seed}");
        assert_eq!(later.nfev, 0);
        assert_eq!(later.fun, Some(f64::INFINITY));
        assert_eq!(later.status, ConvergenceStatus::Infeasible);
        assert!(!later.success);
        assert_eq!(later.maxcv, Some((1.0 - later.x[0]).max(later.x[0])));
    }
}

#[test]
fn linear_constraints_see_integer_coordinates() {
    let linear = LinearConstraint::new(
        vec![vec![1.0, 0.0], vec![1.0, 1.0]],
        vec![1.0, 2.0],
        vec![1.0, 2.2],
    )
    .unwrap();
    let constraints = Constraint::from_linear(&linear).unwrap();
    assert_eq!(constraints.len(), 2, "mixed equality/inequality conversion");
    let calls = Cell::new(0);
    let result = differential_evolution_with_constraints(
        |x| {
            assert_eq!(x[0], 1.0);
            assert!((2.0..=2.2).contains(&(x[0] + x[1])));
            calls.set(calls.get() + 1);
            (x[0] - 2.0).powi(2) + (x[1] - 0.5).powi(2)
        },
        &[(0.0, 3.0), (0.0, 3.0)],
        &constraints,
        DifferentialEvolutionOptions {
            integrality: vec![true, false],
            ..options()
        },
    )
    .unwrap();
    assert!(result.success, "{result:?}");
    assert_eq!(result.x[0], 1.0);
    assert!((result.x[1] - 1.0).abs() < 1e-8, "{result:?}");
    assert!((result.fun.unwrap() - 1.25).abs() < 1e-8);
    assert_eq!(result.maxcv, Some(0.0));
    assert_eq!(result.nfev, calls.get());
}

thread_local! {
    static NATIVE_CALLS: Cell<usize> = const { Cell::new(0) };
}

fn counted_native_constraint(x: &[f64]) -> Vec<f64> {
    NATIVE_CALLS.with(|calls| calls.set(calls.get() + 1));
    vec![x[0], x[0] + x[1]]
}

#[test]
fn converted_native_object_is_evaluated_once_per_candidate() {
    let nonlinear =
        NonlinearConstraint::new(counted_native_constraint, vec![1.0, 2.0], vec![1.0, 2.2])
            .unwrap();
    let constraints = Constraint::from_nonlinear(&nonlinear).unwrap();
    assert_eq!(constraints.len(), 2);
    NATIVE_CALLS.with(|calls| calls.set(0));
    let objective_calls = Cell::new(0);
    let result = differential_evolution_with_constraints(
        |_| {
            objective_calls.set(objective_calls.get() + 1);
            7.0
        },
        &[(1.0, 1.0), (1.0, 1.0)],
        &constraints,
        DifferentialEvolutionOptions {
            popsize: 5,
            maxiter: 1,
            ..options()
        },
    )
    .unwrap();
    assert!(result.success);
    // Both coordinates are fixed: the population uses max(1, free variables).
    assert_eq!(result.nfev, 10);
    assert_eq!(objective_calls.get(), result.nfev);
    assert_eq!(NATIVE_CALLS.with(Cell::get), result.nfev);
}

#[test]
fn reported_maxcv_is_largest_component_not_the_sum() {
    let constraints = [
        Constraint::eq(|x| vec![x[0] - 1.0]),
        Constraint::ineq(|x| vec![1.0 - x[1]]),
    ];
    let result = differential_evolution_with_constraints(
        |_| panic!("infeasible objective"),
        &[(2.0, 2.0), (3.0, 3.0)],
        &constraints,
        DifferentialEvolutionOptions {
            maxiter: 2,
            ..options()
        },
    )
    .unwrap();
    assert_eq!(result.maxcv, Some(2.0));
    assert_eq!(result.nfev, 0);
    assert_eq!(result.status, ConvergenceStatus::Infeasible);
    assert!(!result.success);
}

#[test]
fn nonfinite_constraints_never_call_the_objective() {
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for equality in [false, true] {
            let fun = move |_: &[f64]| vec![value];
            let constraint = if equality {
                Constraint::eq(fun)
            } else {
                Constraint::ineq(fun)
            };
            let result = differential_evolution_with_constraints(
                |_| panic!("nonfinite constraint established feasibility"),
                &[(0.0, 1.0)],
                &[constraint],
                DifferentialEvolutionOptions {
                    maxiter: 2,
                    ..options()
                },
            )
            .unwrap();
            assert_eq!(result.maxcv, Some(f64::INFINITY));
            assert_eq!(result.nfev, 0);
            assert_eq!(result.status, ConvergenceStatus::Infeasible);
        }
    }
}

#[test]
fn malformed_constraint_shapes_fail_before_objective_evaluation() {
    let changing_calls = AtomicUsize::new(0);
    let changing = [Constraint::ineq(|_| {
        vec![0.0; 1 + usize::from(changing_calls.fetch_add(1, Ordering::SeqCst) > 0)]
    })];
    let objective_calls = Cell::new(0);
    let result = differential_evolution_with_constraints(
        |_| {
            objective_calls.set(objective_calls.get() + 1);
            0.0
        },
        &[(0.0, 1.0)],
        &changing,
        options(),
    );
    assert!(matches!(result, Err(OptError::InvalidArgument { .. })));
    assert_eq!(objective_calls.get(), 1);

    let empty = [Constraint::ineq(|_| Vec::new())];
    assert!(matches!(
        differential_evolution_with_constraints(
            |_| panic!("empty constraint reached objective"),
            &[(0.0, 1.0)],
            &empty,
            options(),
        ),
        Err(OptError::InvalidArgument { .. })
    ));

    let nonlinear =
        NonlinearConstraint::new(|_| vec![0.0], vec![0.0, 0.0], vec![1.0, 1.0]).unwrap();
    assert!(matches!(
        differential_evolution_with_constraints(
            |_| panic!("wrong native dimension reached objective"),
            &[(0.0, 1.0)],
            &Constraint::from_nonlinear(&nonlinear).unwrap(),
            options(),
        ),
        Err(OptError::InvalidArgument { .. })
    ));

    let linear = LinearConstraint::new(vec![vec![1.0, 2.0]], vec![0.0], vec![1.0]).unwrap();
    assert!(matches!(
        differential_evolution_with_constraints(
            |_| panic!("wrong linear dimension reached objective"),
            &[(0.0, 1.0)],
            &Constraint::from_linear(&linear).unwrap(),
            options(),
        ),
        Err(OptError::InvalidArgument { .. })
    ));

    let malformed = NonlinearConstraint {
        fun: |_| vec![0.0],
        lb: vec![f64::NAN],
        ub: vec![1.0],
    };
    assert!(matches!(
        Constraint::from_nonlinear(&malformed),
        Err(OptError::InvalidBounds { .. })
    ));
}

#[test]
fn empty_and_zero_constraints_preserve_existing_seeded_trajectories() {
    let bounds = [(-2.0, 2.0), (-3.0, 3.0)];
    let objective = |x: &[f64]| (x[0] - 0.2).powi(2) + (x[1] + 0.7).powi(2);
    let opts = DifferentialEvolutionOptions {
        maxiter: 8,
        tol: 0.0,
        ..options()
    };
    let ordinary = differential_evolution(objective, &bounds, opts.clone()).unwrap();
    let scalar =
        differential_evolution_constrained(objective, &bounds, |_| 0.0, opts.clone()).unwrap();
    let empty =
        differential_evolution_with_constraints(objective, &bounds, &[], opts.clone()).unwrap();
    let zero = differential_evolution_with_constraints(
        objective,
        &bounds,
        &[Constraint::ineq(|_| vec![0.0, 0.0])],
        opts,
    )
    .unwrap();
    assert_eq!(ordinary.maxcv, None);
    for result in [&scalar, &empty, &zero] {
        assert_eq!(result.x, ordinary.x);
        assert_eq!(result.fun, ordinary.fun);
        assert_eq!(result.nfev, ordinary.nfev);
        assert_eq!(result.nit, ordinary.nit);
        assert_eq!(result.status, ordinary.status);
        assert_eq!(result.maxcv, Some(0.0));
    }
}

#[derive(Deserialize)]
struct Reference {
    x: Vec<f64>,
    fun: Option<f64>,
    success: bool,
    maxcv: f64,
    nfev: usize,
    objective_calls: usize,
}

#[derive(Deserialize)]
struct Oracle {
    scipy: String,
    numpy: String,
    rows: Vec<Reference>,
}

#[test]
fn structured_constraints_match_live_scipy() {
    let required = std::env::var("FSCI_REQUIRE_SCIPY_ORACLE").as_deref() == Ok("1");
    let python = std::env::var("FSCI_PYTHON").unwrap_or_else(|_| "python3".into());
    let available = Command::new(&python)
        .args(["-c", "import scipy; import numpy"])
        .output()
        .is_ok_and(|output| output.status.success());
    if !available {
        assert!(!required, "required SciPy oracle unavailable via {python}");
        eprintln!("SKIP structured DE: missing SciPy; compared cases = 0");
        return;
    }
    let script = r#"
import json
import numpy as np
import scipy
from scipy.optimize import differential_evolution, LinearConstraint, NonlinearConstraint

cases = [
    (lambda x: (x[0]-2.)**2 + (x[1]-.5)**2, [(0., 3.), (0., 3.)],
     LinearConstraint([[1., 0.], [1., 1.]], [1., 2.], [1., 2.2]), [True, False]),
    (lambda x: (x[0]-1.5)**2 + (x[1]-.5)**2, [(-2., 2.), (-2., 2.)],
     NonlinearConstraint(lambda x: [x[0]**2+x[1]**2], [-np.inf], [1.]), None),
    (lambda x: (x[0]-2.)**2 + (x[1]-1.)**2, [(0., 2.), (0., 2.)],
     NonlinearConstraint(lambda x: [1.-x[0]-x[1], .6-x[0]], [0., 0.], [np.inf, np.inf]), None),
    (lambda x: x[0]**2+x[1]**2, [(2., 2.), (3., 3.)],
     NonlinearConstraint(lambda x: [x[0]-1., 1.-x[1]], [0., 0.], [0., np.inf]), None),
]
rows = []
for index, (fun, bounds, constraint, integrality) in enumerate(cases):
    calls = [0]
    def counted(x):
        values = np.asarray(constraint.A @ x if isinstance(constraint, LinearConstraint) else constraint.fun(x))
        assert np.all(values >= constraint.lb) and np.all(values <= constraint.ub)
        if integrality is not None:
            assert x[0] == np.rint(x[0])
        calls[0] += 1
        return fun(x)
    result = differential_evolution(counted, bounds, constraints=(constraint,),
        integrality=integrality, seed=42, popsize=20, maxiter=2000 if index < 3 else 2,
        tol=1e-11, mutation=.8, recombination=.7, polish=False)
    rows.append(dict(x=result.x.tolist(), fun=float(result.fun) if np.isfinite(result.fun) else None,
        success=bool(result.success), maxcv=float(result.maxcv),
        nfev=int(result.nfev), objective_calls=calls[0]))
print(json.dumps(dict(scipy=scipy.__version__, numpy=np.__version__, rows=rows), allow_nan=False))
"#;
    let output = Command::new(&python)
        .args(["-c", script])
        .output()
        .expect("launch structured DE SciPy oracle");
    assert!(
        output.status.success(),
        "SciPy oracle failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let oracle: Oracle = serde_json::from_slice(&output.stdout).expect("SciPy oracle JSON");
    if required {
        assert_eq!((&*oracle.scipy, &*oracle.numpy), ("1.17.1", "2.4.3"));
    }
    assert_eq!(oracle.rows.len(), 4);
    for (case, reference) in oracle.rows.iter().enumerate() {
        let linear = LinearConstraint::new(
            vec![vec![1.0, 0.0], vec![1.0, 1.0]],
            vec![1.0, 2.0],
            vec![1.0, 2.2],
        )
        .unwrap();
        let nonlinear = NonlinearConstraint::new(
            |x| vec![x[0] * x[0] + x[1] * x[1]],
            vec![f64::NEG_INFINITY],
            vec![1.0],
        )
        .unwrap();
        let cap = 0.6;
        let constraints = match case {
            0 => Constraint::from_linear(&linear).unwrap(),
            1 => Constraint::from_nonlinear(&nonlinear).unwrap(),
            2 => vec![Constraint::ineq(|x| vec![1.0 - x[0] - x[1], cap - x[0]])],
            3 => vec![
                Constraint::eq(|x| vec![x[0] - 1.0]),
                Constraint::ineq(|x| vec![1.0 - x[1]]),
            ],
            _ => unreachable!(),
        };
        let bounds = match case {
            0 => [(0.0, 3.0), (0.0, 3.0)],
            1 => [(-2.0, 2.0), (-2.0, 2.0)],
            2 => [(0.0, 2.0), (0.0, 2.0)],
            3 => [(2.0, 2.0), (3.0, 3.0)],
            _ => unreachable!(),
        };
        let calls = Cell::new(0);
        let result = differential_evolution_with_constraints(
            |x| {
                calls.set(calls.get() + 1);
                match case {
                    0 => (x[0] - 2.0).powi(2) + (x[1] - 0.5).powi(2),
                    1 => (x[0] - 1.5).powi(2) + (x[1] - 0.5).powi(2),
                    2 => (x[0] - 2.0).powi(2) + (x[1] - 1.0).powi(2),
                    3 => panic!("infeasible point reached objective"),
                    _ => unreachable!(),
                }
            },
            &bounds,
            &constraints,
            DifferentialEvolutionOptions {
                maxiter: if case == 3 { 2 } else { 2000 },
                integrality: if case == 0 {
                    vec![true, false]
                } else {
                    Vec::new()
                },
                ..options()
            },
        )
        .unwrap();
        assert_eq!(result.success, reference.success, "case {case}: {result:?}");
        assert_eq!(result.maxcv, Some(reference.maxcv), "case {case}");
        assert_eq!(result.nfev, calls.get());
        assert_eq!(reference.nfev, reference.objective_calls);
        assert_eq!(result.x.len(), reference.x.len());
        for (actual, expected) in result.x.iter().zip(&reference.x) {
            assert!(
                (actual - expected).abs() < 2e-5,
                "case {case}: {actual} != {expected}"
            );
        }
        if case < 3 {
            assert!(reference.success, "oracle did not converge for case {case}");
            assert!((result.fun.unwrap() - reference.fun.unwrap()).abs() < 1e-8);
        } else {
            assert_eq!(reference.fun, None);
            assert_eq!(reference.nfev, 0);
            assert_eq!(result.fun, Some(f64::INFINITY));
            assert_eq!(result.status, ConvergenceStatus::Infeasible);
        }
    }
    eprintln!(
        "Structured DE: 4 live SciPy comparisons, including an infeasible negative control; SciPy {}, NumPy {}",
        oracle.scipy, oracle.numpy
    );
}

fn de_feature_oracle(script: &str) -> Option<serde_json::Value> {
    let required = std::env::var("FSCI_REQUIRE_SCIPY_ORACLE").as_deref() == Ok("1");
    let python = std::env::var("FSCI_PYTHON").unwrap_or_else(|_| "python3".into());
    let available = Command::new(&python)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .args(["-c", "import scipy; import numpy"])
        .output()
        .is_ok_and(|output| output.status.success());
    if !available {
        assert!(!required, "required SciPy oracle unavailable via {python}");
        eprintln!("SKIP differential-evolution feature oracle: missing SciPy; compared cases = 0");
        return None;
    }
    let output = Command::new(&python)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .args(["-c", script])
        .output()
        .expect("launch differential-evolution feature oracle");
    assert!(
        output.status.success(),
        "SciPy oracle failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let oracle: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("SciPy oracle JSON");
    if required {
        assert_eq!(oracle["scipy"].as_str(), Some("1.17.1"));
        assert_eq!(oracle["numpy"].as_str(), Some("2.4.3"));
    }
    Some(oracle)
}

#[test]
fn initial_population_warm_start_and_fixed_bounds_match_live_scipy() {
    #[derive(Deserialize)]
    struct Reference {
        x: Vec<f64>,
        fun: f64,
        nfev: usize,
        nit: usize,
        success: bool,
        calls: Vec<Vec<f64>>,
    }

    let script = r#"
import json
import numpy as np
import scipy
from scipy.optimize import differential_evolution

population = [[-3., 5.], [.5, -4.], [.8, 8.], [.1, .7], [1.2, .4], [-.3, -.1]]
integers = [[-2.2, 3.], [.6, -4.], [1.5, 4.], [2.7, .7], [4.2, .4], [3.5, -.1]]
cases = [
    ([(0., 1.), (-2., 2.)], population, None, 1, None),
    ([(0., 1.), (-2., 2.)], population, [.25, -.5], 999, None),
    ([(1., 1.), (2., 2.)], 'random', None, 5, None),
    ([(-1., 1.), (2., 2.)], 'random', [.25, 2.], 7, None),
    ([(0., 4.), (-2., 2.)], integers, [2.25, -.5], 1, [True, False]),
]
rows = []
for bounds, init, x0, popsize, integrality in cases:
    calls = []
    def objective(x):
        calls.append(x.tolist())
        return (x[0]-.25)**2 + (x[1]+.5)**2 + .125
    result = differential_evolution(objective, bounds, init=init, x0=x0,
        integrality=integrality, popsize=popsize, maxiter=0, seed=42, polish=False)
    rows.append(dict(x=result.x.tolist(), fun=float(result.fun), nfev=int(result.nfev),
                     nit=int(result.nit), success=bool(result.success), calls=calls))
print(json.dumps(dict(scipy=scipy.__version__, numpy=np.__version__, rows=rows), allow_nan=False))
"#;
    let Some(oracle) = de_feature_oracle(script) else {
        return;
    };
    let rows: Vec<Reference> = serde_json::from_value(oracle["rows"].clone()).unwrap();
    assert_eq!(rows.len(), 5);
    let population = vec![
        vec![-3.0, 5.0],
        vec![0.5, -4.0],
        vec![0.8, 8.0],
        vec![0.1, 0.7],
        vec![1.2, 0.4],
        vec![-0.3, -0.1],
    ];
    let integers = vec![
        vec![-2.2, 3.0],
        vec![0.6, -4.0],
        vec![1.5, 4.0],
        vec![2.7, 0.7],
        vec![4.2, 0.4],
        vec![3.5, -0.1],
    ];
    let mut compared = 0;
    for (case, reference) in rows.iter().enumerate() {
        let (bounds, initial_population, x0, popsize, integrality) = match case {
            0 => (
                [(0.0, 1.0), (-2.0, 2.0)],
                Some(population.clone()),
                None,
                1,
                Vec::new(),
            ),
            1 => (
                [(0.0, 1.0), (-2.0, 2.0)],
                Some(population.clone()),
                Some(vec![0.25, -0.5]),
                999,
                Vec::new(),
            ),
            2 => ([(1.0, 1.0), (2.0, 2.0)], None, None, 5, Vec::new()),
            3 => (
                [(-1.0, 1.0), (2.0, 2.0)],
                None,
                Some(vec![0.25, 2.0]),
                7,
                Vec::new(),
            ),
            4 => (
                [(0.0, 4.0), (-2.0, 2.0)],
                Some(integers.clone()),
                Some(vec![2.25, -0.5]),
                1,
                vec![true, false],
            ),
            _ => unreachable!(),
        };
        let observed = std::cell::RefCell::new(Vec::new());
        let result = differential_evolution(
            |x| {
                observed.borrow_mut().push(x.to_vec());
                (x[0] - 0.25).powi(2) + (x[1] + 0.5).powi(2) + 0.125
            },
            &bounds,
            DifferentialEvolutionOptions {
                initial_population,
                x0,
                popsize,
                integrality,
                maxiter: 0,
                seed: Some(42),
                ..Default::default()
            },
        )
        .unwrap_or_else(|error| panic!("initialization case {case}: {error}"));
        assert_eq!(result.nfev, reference.nfev, "case {case}");
        assert_eq!(result.nit, reference.nit, "case {case}");
        assert_eq!(result.nit, 0);
        assert_eq!(result.success, reference.success, "case {case}");
        assert!(!result.success, "initialization alone is not convergence");
        assert_eq!(result.status, ConvergenceStatus::MaxIterations);
        assert_eq!(result.x.len(), reference.x.len());
        for (actual, expected) in result.x.iter().zip(&reference.x) {
            assert!((actual - expected).abs() < 1e-12, "case {case}: {result:?}");
        }
        assert!((result.fun.unwrap() - reference.fun).abs() < 1e-12);
        let observed = observed.borrow();
        assert_eq!(observed.len(), result.nfev);
        assert_eq!(reference.calls.len(), reference.nfev);
        for point in observed.iter() {
            for (&value, &(lower, upper)) in point.iter().zip(&bounds) {
                assert!(value.is_finite() && (lower..=upper).contains(&value));
            }
            if case == 4 {
                assert_eq!(point[0].fract(), 0.0);
            }
        }
        // Random generators differ. Case 3 compares its supplied warm start,
        // fixed coordinate, population size and best result instead of RNG bits.
        let count = if case == 3 { 1 } else { observed.len() };
        for (actual, expected) in observed.iter().zip(&reference.calls).take(count) {
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-12, "case {case}");
            }
        }
        compared += 1;
    }
    assert_eq!(compared, rows.len());
    eprintln!("DE initialization: compared {compared}/5 live SciPy cases");
}

#[test]
fn all_mutation_strategies_with_dithering_match_live_scipy_ackley() {
    #[derive(Deserialize)]
    struct Reference {
        strategy: String,
        x: Vec<f64>,
        fun: f64,
        success: bool,
        nit: usize,
        nfev: usize,
    }

    let script = r#"
import json
import numpy as np
import scipy
from scipy.optimize import differential_evolution

grid = [-4.5, -3., -1.5, -.4, .4, 1.5, 3., 4.5]
population = np.array([[x, y] for x in grid for y in grid])
def ackley(x):
    square_mean = .5*(x[0]*x[0] + x[1]*x[1])
    cosine_mean = .5*(np.cos(2*np.pi*x[0]) + np.cos(2*np.pi*x[1]))
    return 20. + np.e - 20.*np.exp(-.2*np.sqrt(square_mean)) - np.exp(cosine_mean)
rows = []
for family in ['best1', 'rand1', 'randtobest1', 'currenttobest1', 'best2', 'rand2']:
    for crossover in ['bin', 'exp']:
        strategy = family + crossover
        result = differential_evolution(ackley, [(-5., 5.)]*2, strategy=strategy,
            init=population, mutation=(.5, 1.), recombination=.7,
            maxiter=1000, tol=1e-9, atol=1e-12, seed=731, polish=False)
        rows.append(dict(strategy=strategy, x=result.x.tolist(), fun=float(result.fun),
                         success=bool(result.success), nit=int(result.nit), nfev=int(result.nfev)))
print(json.dumps(dict(scipy=scipy.__version__, numpy=np.__version__, rows=rows), allow_nan=False))
"#;
    let Some(oracle) = de_feature_oracle(script) else {
        return;
    };
    let rows: Vec<Reference> = serde_json::from_value(oracle["rows"].clone()).unwrap();
    assert_eq!(rows.len(), 12);
    let strategies = [
        DeStrategy::Best1Bin,
        DeStrategy::Best1Exp,
        DeStrategy::Rand1Bin,
        DeStrategy::Rand1Exp,
        DeStrategy::RandToBest1Bin,
        DeStrategy::RandToBest1Exp,
        DeStrategy::CurrentToBest1Bin,
        DeStrategy::CurrentToBest1Exp,
        DeStrategy::Best2Bin,
        DeStrategy::Best2Exp,
        DeStrategy::Rand2Bin,
        DeStrategy::Rand2Exp,
    ];
    let names = [
        "best1bin",
        "best1exp",
        "rand1bin",
        "rand1exp",
        "randtobest1bin",
        "randtobest1exp",
        "currenttobest1bin",
        "currenttobest1exp",
        "best2bin",
        "best2exp",
        "rand2bin",
        "rand2exp",
    ];
    let grid = [-4.5, -3.0, -1.5, -0.4, 0.4, 1.5, 3.0, 4.5];
    let population: Vec<Vec<f64>> = grid
        .iter()
        .flat_map(|&x| grid.iter().map(move |&y| vec![x, y]))
        .collect();
    let ackley = |x: &[f64]| {
        let square_mean = 0.5 * (x[0] * x[0] + x[1] * x[1]);
        let cosine_mean =
            0.5 * ((std::f64::consts::TAU * x[0]).cos() + (std::f64::consts::TAU * x[1]).cos());
        20.0 + std::f64::consts::E - 20.0 * (-0.2 * square_mean.sqrt()).exp() - cosine_mean.exp()
    };
    let mut compared = 0;
    for ((strategy, name), reference) in strategies.into_iter().zip(names).zip(&rows) {
        assert_eq!(reference.strategy, name);
        assert!(
            reference.success && reference.fun.abs() < 1e-6,
            "SciPy {name} did not solve Ackley"
        );
        assert!(reference.nit > 0 && reference.nfev > population.len());
        let result = differential_evolution(
            ackley,
            &[(-5.0, 5.0); 2],
            DifferentialEvolutionOptions {
                strategy,
                initial_population: Some(population.clone()),
                mutation_dither: Some((0.5, 1.0)),
                maxiter: 1000,
                tol: 1e-9,
                atol: 1e-12,
                seed: Some(731),
                ..Default::default()
            },
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(result.success, "{name}: {result:?}");
        assert!(result.nit > 0 && result.nfev > population.len());
        assert!(result.fun.unwrap().abs() < 1e-6, "{name}: {result:?}");
        assert_eq!(result.x.len(), reference.x.len());
        for (actual, expected) in result.x.iter().zip(&reference.x) {
            assert!(actual.abs() < 1e-6 && expected.abs() < 1e-6, "{name}");
            assert!((actual - expected).abs() < 2e-6, "{name}");
        }
        assert!((result.fun.unwrap() - reference.fun).abs() < 1e-6, "{name}");
        compared += 1;
    }
    assert_eq!(compared, rows.len());
    eprintln!("DE strategies and dithering: compared {compared}/12 live SciPy Ackley cases");
}
