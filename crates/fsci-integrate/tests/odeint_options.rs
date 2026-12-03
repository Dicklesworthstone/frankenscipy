//! Regression coverage for SciPy odeint's per-component error controls and stiff solver options.

use fsci_integrate::{
    DenseJacobian, IntegrateValidationError, LsodaMethod, OdeintOptions, ToleranceValue, odeint,
    odeint_full_output, odeint_with_options,
};
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn configurable_budget_reaches_distant_output_without_extra_samples() {
    let mut oscillator = |y: &[f64], _: f64| vec![y[1], -y[0]];
    let times = [0.0, 200.0];
    let err = odeint(&mut oscillator, &[1.0, 0.0], &times).unwrap_err();
    assert!(err.to_string().contains("Excess work"));
    let result = odeint_with_options(
        &mut oscillator,
        &[1.0, 0.0],
        &times,
        &OdeintOptions {
            mxstep: 5000,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(result.len(), times.len());
    assert!((result[1][0] - 200_f64.cos()).abs() < 5e-6);
    assert!((result[1][1] + 200_f64.sin()).abs() < 5e-6);
}

fn multiscale(y: &[f64], _: f64) -> Vec<f64> {
    vec![-y[0], -2000.0 * y[1], -0.5 * y[2]]
}

#[test]
fn component_tolerances_resolve_small_fast_state_and_use_banded_jacobian() {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    fn diagonal(_t: f64, _y: &[f64]) -> Vec<Vec<f64>> {
        CALLS.fetch_add(1, Ordering::Relaxed);
        vec![vec![-1.0, -2000.0, -0.5]]
    }
    let y0 = [1.0, 1e-14, 1e8];
    let times = [0.0, 0.0001, 0.002, 0.1, 1.0];
    let opts = OdeintOptions {
        rtol: ToleranceValue::Vector(vec![0.0, 1e-8, 1e-10]),
        atol: ToleranceValue::Vector(vec![1e-10, 1e-26, 0.0]),
        jac: Some(DenseJacobian::new(diagonal)),
        bandwidth: Some((0, 0)),
        ..Default::default()
    };
    let result = odeint_with_options(&mut multiscale, &y0, &times, &opts).unwrap();
    assert!(CALLS.load(Ordering::Relaxed) > 0);
    for (&t, row) in times.iter().zip(result) {
        assert!((row[0] - (-t).exp()).abs() < 2e-9);
        assert!(
            (row[1] - y0[1] * (-2000.0 * t).exp()).abs()
                < 4e-24 + 1e-7 * y0[1] * (-2000.0 * t).exp()
        );
        assert!((row[2] / y0[2] - (-0.5 * t).exp()).abs() < 2e-9);
    }
}

#[test]
fn backward_steps_repeats_and_interval_step_caps() {
    let grid = [1.0, 1.0, 0.5, 0.5, 0.0];
    let mut decay = |y: &[f64], _: f64| vec![-y[0]];
    let opts = OdeintOptions {
        h0: -0.001,
        hmax: 0.01,
        mxstep: 100,
        ..Default::default()
    };
    let out = odeint_with_options(&mut decay, &[1.0], &grid, &opts).unwrap();
    assert_eq!(out[0], out[1]);
    assert_eq!(out[2], out[3]);
    for (row, t) in out.iter().zip(grid) {
        assert!((row[0] - (1.0 - t).exp()).abs() < 1e-6);
    }
    let limited = OdeintOptions {
        mxstep: 10,
        ..opts.clone()
    };
    assert!(
        odeint_with_options(&mut decay, &[1.0], &grid, &limited)
            .unwrap_err()
            .to_string()
            .contains("Excess work")
    );
    assert!(
        odeint_with_options(
            &mut decay,
            &[1.0],
            &grid,
            &OdeintOptions { h0: 0.001, ..opts }
        )
        .is_err()
    );
}

#[test]
fn invalid_options_fail_before_rhs_and_bad_packed_jacobian_is_reported() {
    let invalid = [
        OdeintOptions {
            rtol: ToleranceValue::Vector(vec![1e-7; 2]),
            ..Default::default()
        },
        OdeintOptions {
            atol: ToleranceValue::Vector(vec![]),
            ..Default::default()
        },
        OdeintOptions {
            rtol: ToleranceValue::Scalar(f64::INFINITY),
            ..Default::default()
        },
        OdeintOptions {
            atol: ToleranceValue::Scalar(-1.0),
            ..Default::default()
        },
        OdeintOptions {
            bandwidth: Some((3, 0)),
            ..Default::default()
        },
        OdeintOptions {
            hmax: -1.0,
            ..Default::default()
        },
    ];
    for opt in invalid {
        assert!(
            odeint_with_options(
                &mut |_, _| panic!("invalid option evaluated RHS"),
                &[1.0; 3],
                &[0.0, 1.0],
                &opt
            )
            .is_err()
        );
    }
    let opt = OdeintOptions {
        jac: Some(DenseJacobian::new(|_, _| vec![])),
        bandwidth: Some((0, 0)),
        ..Default::default()
    };
    assert!(matches!(
        odeint_with_options(&mut multiscale, &[1.0; 3], &[0.0, 1.0], &opt),
        Err(IntegrateValidationError::BandedJacobianWrongShape {
            expected_rows: 1,
            expected_cols: 3
        })
    ));
}

#[test]
fn full_output_records_internal_history_without_extra_model_calls() {
    let times = [0.0, 0.0, 0.1, 0.1, 0.5, 1.0];
    let options = OdeintOptions::default();
    let mut plain_calls = 0;
    let plain = odeint_with_options(
        &mut |y, _| {
            plain_calls += 1;
            vec![-y[0]]
        },
        &[1.0],
        &times,
        &options,
    )
    .unwrap();
    let mut diagnostic_calls = 0;
    let detailed = odeint_full_output(
        &mut |y, _| {
            diagnostic_calls += 1;
            vec![-y[0]]
        },
        &[1.0],
        &times,
        &options,
    )
    .unwrap();
    assert_eq!(detailed.y, plain);
    assert_eq!(diagnostic_calls, plain_calls);
    let info = &detailed.diagnostics;
    let count = times.len() - 1;
    for len in [
        info.hu.len(),
        info.tcur.len(),
        info.tsw.len(),
        info.nst.len(),
        info.nfe.len(),
        info.nje.len(),
        info.nqu.len(),
        info.mused.len(),
    ] {
        assert_eq!(len, count);
    }
    assert_eq!(info.hu[0], 0.0);
    assert_eq!(info.tcur[0], times[0]);
    assert_eq!(info.tsw[0], times[0]);
    assert_eq!(info.nst[0], 0);
    assert_eq!(info.nfe[0], 0);
    assert_eq!(info.nje[0], 0);
    assert_eq!(info.nqu[0], 0);
    assert_eq!(info.mused[0], None);
    assert_eq!(info.nfe.last().copied(), Some(diagnostic_calls));
    for values in [&info.nst, &info.nfe, &info.nje] {
        assert!(values.windows(2).all(|w| w[1] >= w[0]));
        assert_eq!(values[1], values[2], "repeated output takes no step");
    }
    for values in [&info.hu, &info.tcur, &info.tsw] {
        assert_eq!(values[1], values[2]);
        assert!(values.iter().all(|value| value.is_finite()));
    }
    for (index, &tout) in times[1..].iter().enumerate() {
        assert!(info.tcur[index] >= tout);
        if index > 0 {
            assert!(info.hu[index] > 0.0);
            assert!((1..=12).contains(&info.nqu[index]));
            assert_eq!(info.mused[index], Some(LsodaMethod::Adams));
        }
    }
    assert!(
        info.tcur
            .iter()
            .zip(&times[1..])
            .any(|(tcur, tout)| tcur > tout),
        "internal times must expose interpolation overshoot"
    );
}

#[test]
fn full_output_handles_reverse_time_and_critical_barriers() {
    let times = [1.0, 0.75, 0.75, 0.0];
    let options = OdeintOptions {
        tcrit: &[0.0],
        ..Default::default()
    };
    let out = odeint_full_output(&mut |y, _| vec![-y[0]], &[1.0], &times, &options).unwrap();
    for ((row, &tout), (&tcur, &hu)) in out.y[1..]
        .iter()
        .zip(&times[1..])
        .zip(out.diagnostics.tcur.iter().zip(&out.diagnostics.hu))
    {
        assert!((row[0] - (1.0 - tout).exp()).abs() < 1e-6);
        assert!(hu < 0.0);
        assert!(tcur <= tout + 1e-14);
        assert!(tcur >= -1e-14, "the critical barrier must not be crossed");
    }
    assert_eq!(out.diagnostics.nst[0], out.diagnostics.nst[1]);
    assert_eq!(out.diagnostics.tcur[0], out.diagnostics.tcur[1]);
}

#[test]
fn full_output_initial_only_and_empty_grids_evaluate_no_rhs() {
    for times in [vec![], vec![2.0], vec![2.0, 2.0, 2.0]] {
        let result = odeint_full_output(
            &mut |_, _| panic!("no integration requested"),
            &[3.0],
            &times,
            &OdeintOptions::default(),
        )
        .unwrap();
        assert_eq!(result.y, vec![vec![3.0]; times.len()]);
        assert_eq!(
            result.diagnostics.nfe,
            vec![0; times.len().saturating_sub(1)]
        );
        assert_eq!(
            result.diagnostics.mused,
            vec![None; times.len().saturating_sub(1)]
        );
        assert!(result.diagnostics.tcur.iter().all(|&value| value == 2.0));
    }
}

#[test]
fn order_limit_normalization_preserves_default_trajectory() {
    let times = [0.0, 0.01, 0.2, 1.0];
    let run = |mxordn, mxords| {
        odeint_full_output(
            &mut |y, _| vec![-y[0]],
            &[1.0],
            &times,
            &OdeintOptions {
                mxordn,
                mxords,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let default = run(12, 5);
    assert_eq!(run(0, 0), default);
    assert_eq!(run(usize::MAX, usize::MAX), default);
}

#[test]
fn adams_order_ceiling_changes_actual_stepping() {
    let times = [0.0, 0.05, 0.2, 1.0];
    let options = OdeintOptions {
        rtol: ToleranceValue::Scalar(1e-5),
        atol: ToleranceValue::Scalar(1e-8),
        mxstep: 100_000,
        ..Default::default()
    };
    let default = odeint_full_output(&mut |y, _| vec![-y[0]], &[1.0], &times, &options).unwrap();
    let first_order = odeint_full_output(
        &mut |y, _| vec![-y[0]],
        &[1.0],
        &times,
        &OdeintOptions {
            mxordn: 1,
            ..options
        },
    )
    .unwrap();
    assert!(first_order.diagnostics.nqu.iter().all(|&order| order == 1));
    assert!(
        first_order
            .diagnostics
            .mused
            .iter()
            .all(|&method| method == Some(LsodaMethod::Adams))
    );
    assert!(default.diagnostics.nqu.iter().any(|&order| order > 1));
    assert!(first_order.diagnostics.nst.last() > default.diagnostics.nst.last());
    // A first-order method controls local O(h^2) errors; its accumulated error
    // is O(sqrt(rtol)), not O(rtol).
    for (row, &time) in first_order.y.iter().zip(&times) {
        assert!((row[0] - (-time).exp()).abs() < 2.0 * 1e-5_f64.sqrt());
    }
}

#[test]
fn bdf_order_ceiling_survives_stiffness_switching() {
    let times = [0.0, 0.01, 0.1, 0.5, 1.0];
    let options = OdeintOptions {
        rtol: ToleranceValue::Scalar(1e-5),
        atol: ToleranceValue::Scalar(1e-8),
        mxords: 1,
        mxstep: 100_000,
        jac: Some(DenseJacobian::new(|_, _| vec![vec![-1000.0]])),
        ..Default::default()
    };
    let out = odeint_full_output(
        &mut |y, t| vec![-1000.0 * (y[0] - t.cos()) - t.sin()],
        &[1.0],
        &times,
        &options,
    )
    .unwrap();
    let mut stiff_outputs = 0;
    for (&method, &order) in out.diagnostics.mused.iter().zip(&out.diagnostics.nqu) {
        if method == Some(LsodaMethod::Bdf) {
            stiff_outputs += 1;
            assert_eq!(order, 1);
        }
    }
    assert!(stiff_outputs > 0, "the fixture must actually enter BDF");
    assert!(out.diagnostics.nje.last().copied().unwrap() > 0);
    for (row, &time) in out.y.iter().zip(&times) {
        assert!((row[0] - time.cos()).abs() < 2.0 * 1e-5_f64.sqrt());
    }
}

#[test]
fn full_output_preserves_solver_failures_and_invalid_input_errors() {
    let failure = odeint_full_output(
        &mut |y, _| vec![y[1], -y[0]],
        &[1.0, 0.0],
        &[0.0, 200.0],
        &OdeintOptions {
            mxstep: 1,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        failure,
        IntegrateValidationError::IntegrationFailed { .. }
    ));
    assert!(matches!(
        odeint_full_output(
            &mut |_, _| panic!("invalid time must be rejected first"),
            &[1.0],
            &[0.0, f64::NAN],
            &OdeintOptions::default(),
        ),
        Err(IntegrateValidationError::NonFiniteSpan)
    ));
}
