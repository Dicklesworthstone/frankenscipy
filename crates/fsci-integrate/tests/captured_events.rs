//! Public regression coverage for IVP events that own or borrow model parameters.

use fsci_integrate::{
    EventSpec, IntegrateValidationError, SolveIvpOptions, SolverKind, ToleranceValue,
    force_next_casp_first_attempt_failure, solve_ivp, solve_ivp_many, solve_ivp_with_casp,
};
use fsci_runtime::{OdeSolverPortfolio, RuntimeMode};

#[test]
fn solve_ivp_captured_event_parameters_and_clones_work_for_all_methods() {
    let velocity = [1.5, -0.25];
    let offset = [-0.2, 0.8];
    let projection = Box::new([0.7, -1.1]);
    let stop_time = 0.63;
    let threshold = projection
        .iter()
        .enumerate()
        .map(|(i, weight)| weight * (offset[i] + velocity[i] * stop_time))
        .sum::<f64>();
    // The callback borrows a heap-backed model projection and a threshold
    // computed at runtime. Neither can be represented by a bare fn pointer.
    let event = EventSpec::terminal(|_t, y| {
        projection
            .iter()
            .zip(y)
            .map(|(weight, state)| weight * state)
            .sum::<f64>()
            - threshold
    });
    assert_eq!(event, event.clone());
    assert_ne!(
        event,
        EventSpec::terminal(|_t, y| {
            projection
                .iter()
                .zip(y)
                .map(|(weight, state)| weight * state)
                .sum::<f64>()
                - threshold
        }),
        "separately constructed callbacks have distinct identities"
    );
    for method in [
        SolverKind::Rk23,
        SolverKind::Rk45,
        SolverKind::Dop853,
        SolverKind::Radau,
        SolverKind::Bdf,
        SolverKind::Lsoda,
    ] {
        for mode in [RuntimeMode::Strict, RuntimeMode::Hardened] {
            for backward in [false, true] {
                let (t0, tf, grid) = if backward {
                    (1.0, 0.0, [1.0, 0.75, 0.25, 0.0])
                } else {
                    (0.0, 1.0, [0.0, 0.25, 0.75, 1.0])
                };
                let y0 = [offset[0] + velocity[0] * t0, offset[1] + velocity[1] * t0];
                let options = SolveIvpOptions {
                    t_span: (t0, tf),
                    y0: &y0,
                    method,
                    mode,
                    t_eval: Some(&grid),
                    dense_output: true,
                    events: Some(vec![event.clone().with_direction(if backward {
                        -1.0
                    } else {
                        1.0
                    })]),
                    first_step: Some(1.0),
                    max_step: 1.0,
                    rtol: 1.0e-9,
                    atol: ToleranceValue::Scalar(1.0e-11),
                    ..SolveIvpOptions::default()
                };
                let cloned = options.clone();
                assert_eq!(options, cloned);
                let result = solve_ivp(&mut |_t, _y| velocity.to_vec(), &cloned)
                    .expect("captured projection event must integrate");
                assert!(result.success, "{method:?} {mode:?} backward={backward}");
                assert_eq!(result.status, 1);
                assert_eq!(result.t.as_slice(), &grid[..2]);
                let times = result.t_events.as_ref().unwrap();
                assert_eq!(times[0].len(), 1);
                let root = times[0][0];
                assert!((root - stop_time).abs() < 5.0e-12);
                let states = result.y_events.as_ref().unwrap();
                for component in 0..2 {
                    let exact = offset[component] + velocity[component] * stop_time;
                    assert!((states[0][0][component] - exact).abs() < 5.0e-12);
                }
                let solution = result.sol.as_ref().unwrap();
                assert_eq!(solution.knots.last(), Some(&root));
                let sample = solution.evaluate(grid[1]).unwrap();
                for component in 0..2 {
                    let exact = offset[component] + velocity[component] * grid[1];
                    assert!((sample[component] - exact).abs() < 5.0e-12);
                }
            }
        }
    }
}

#[test]
fn solve_ivp_captured_event_owned_parameters_preserve_terminal_counts() {
    for method in [
        SolverKind::Rk23,
        SolverKind::Rk45,
        SolverKind::Dop853,
        SolverKind::Radau,
        SolverKind::Bdf,
        SolverKind::Lsoda,
    ] {
        for mode in [RuntimeMode::Strict, RuntimeMode::Hardened] {
            for backward in [false, true] {
                let phase = 0.17;
                let event = {
                    let waveform = Box::new([std::f64::consts::TAU, phase]);
                    EventSpec::new(move |_t, y| (waveform[0] * (y[0] - waveform[1])).sin())
                        .with_max_events(3)
                };
                let (t0, tf) = if backward { (3.0, 0.0) } else { (0.0, 3.0) };
                let y0 = [t0];
                let result = solve_ivp(
                    &mut |_t, _y| vec![1.0],
                    &SolveIvpOptions {
                        t_span: (t0, tf),
                        y0: &y0,
                        method,
                        mode,
                        events: Some(vec![event]),
                        first_step: Some(0.125),
                        max_step: 0.125,
                        rtol: 1.0e-9,
                        atol: ToleranceValue::Scalar(1.0e-11),
                        ..SolveIvpOptions::default()
                    },
                )
                .expect("owned periodic event must integrate");
                assert!(result.success, "{method:?} {mode:?} backward={backward}");
                assert_eq!(result.status, 1);
                let roots = &result.t_events.as_ref().unwrap()[0];
                assert_eq!(roots.len(), 3);
                for (index, &root) in roots.iter().enumerate() {
                    let exact = if backward {
                        phase + 2.5 - 0.5 * index as f64
                    } else {
                        phase + 0.5 * index as f64
                    };
                    assert!((root - exact).abs() < 5.0e-11);
                }
                assert_eq!(result.t.last(), roots.last());
            }
        }
    }
}

#[test]
fn solve_ivp_captured_event_callbacks_work_in_casp_and_parallel_solves() {
    let model = Box::new([1.3_f64, 0.15]);
    let rhs = |_t: f64, y: &[f64]| vec![-model[0] * y[0]];
    let event = EventSpec::terminal(|_t, y| y[0] - model[1]).with_direction(-1.0);
    let initial_states: Vec<_> = (0..8).map(|i| vec![0.5 + 0.125 * f64::from(i)]).collect();
    for mode in [RuntimeMode::Strict, RuntimeMode::Hardened] {
        let template = SolveIvpOptions {
            t_span: (0.0, 3.0),
            y0: &initial_states[0],
            method: SolverKind::Rk45,
            mode,
            events: Some(vec![event.clone()]),
            dense_output: true,
            rtol: 1.0e-10,
            atol: ToleranceValue::Scalar(1.0e-12),
            max_step: 0.1,
            ..SolveIvpOptions::default()
        };
        let batch = solve_ivp_many(rhs, &initial_states, &template);
        assert_eq!(batch.len(), initial_states.len());
        for (initial, actual) in initial_states.iter().zip(batch) {
            let mut options = template.clone();
            options.y0 = initial;
            let serial = solve_ivp(&mut |t, y| rhs(t, y), &options).unwrap();
            let actual = actual.expect("parallel captured event solve");
            assert_eq!(
                actual, serial,
                "each ensemble member preserves callback parameters"
            );
            assert_eq!(actual.status, 1);
            let expected_time = (initial[0] / model[1]).ln() / model[0];
            let time = actual.t_events.as_ref().unwrap()[0][0];
            assert!((time - expected_time).abs() < 1.0e-8);
            assert!((actual.y_events.as_ref().unwrap()[0][0][0] - model[1]).abs() < 1.0e-11);
        }

        for force_retry in [false, true] {
            let mut portfolio = OdeSolverPortfolio::new(mode, 4);
            if force_retry {
                // Existing hook is thread-local and consumed by this call.
                force_next_casp_first_attempt_failure();
            }
            let selected = solve_ivp_with_casp(&mut |t, y| rhs(t, y), &template, &mut portfolio)
                .expect("CASP must preserve captured event callbacks");
            assert!(selected.result.success);
            assert_eq!(selected.result.status, 1);
            assert_eq!(selected.fallback_active, force_retry);
            assert_eq!(selected.attempts.len(), if force_retry { 2 } else { 1 });
            let time = selected.result.t_events.as_ref().unwrap()[0][0];
            let expected_time = (initial_states[0][0] / model[1]).ln() / model[0];
            assert!((time - expected_time).abs() < 1.0e-8);
            // Failed and successful attempts each retain evidence; the
            // conformal calibrator observes the top-level solve only once.
            assert_eq!(portfolio.evidence_len(), selected.attempts.len());
            assert_eq!(portfolio.calibrator().total_predictions(), 1);
        }
    }
}

#[test]
fn solve_ivp_captured_event_non_finite_values_are_rejected() {
    for mode in [RuntimeMode::Strict, RuntimeMode::Hardened] {
        for fail_at_start in [false, true] {
            let forbidden_interval = if fail_at_start {
                (-0.1, 0.1)
            } else {
                (0.4, 0.6)
            };
            let event = EventSpec::terminal(|t, _y| {
                if t > forbidden_interval.0 && t < forbidden_interval.1 {
                    f64::NAN
                } else {
                    t - 0.5
                }
            });
            let error = solve_ivp(
                &mut |_t, _y| vec![1.0],
                &SolveIvpOptions {
                    t_span: (0.0, 1.0),
                    y0: &[0.0],
                    mode,
                    events: Some(vec![event]),
                    first_step: Some(1.0),
                    max_step: 1.0,
                    ..SolveIvpOptions::default()
                },
            )
            .expect_err("captured event must fail at initialization or root refinement");
            assert_eq!(
                error,
                IntegrateValidationError::NonFiniteEventValue { index: 0 }
            );
        }
    }
}
