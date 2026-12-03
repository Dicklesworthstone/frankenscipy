#![forbid(unsafe_code)]
//! Measurement-error curve fitting through the public API. Closed-form regressions
//! run without Python. The live differential test uses SCIPY_PYTHON (or python3);
//! FSCI_REQUIRE_SCIPY_ORACLE=1 requires SciPy 1.17.1 / NumPy 2.4.3 and all 66 cases.

use std::io::Write;
use std::process::{Command, Stdio};

use fsci_opt::{
    CurveFitNanPolicy, CurveFitOptions, CurveFitSigma, DiffStep, JacobianSparsity,
    LeastSquaresJacobian, LeastSquaresMethod, LeastSquaresOptions, LossKind, OptError, curve_fit,
    curve_fit_bounded, curve_fit_bounded_many, curve_fit_many,
};
use fsci_sparse::{CsrMatrix, Shape2D};
use serde::{Deserialize, Serialize};

const METHODS: [LeastSquaresMethod; 3] = [
    LeastSquaresMethod::Lm,
    LeastSquaresMethod::Trf,
    LeastSquaresMethod::Dogbox,
];

fn correlated_covariance() -> Vec<Vec<f64>> {
    vec![
        vec![4.0, 1.0, 0.0],
        vec![1.0, 1.0, 0.0],
        vec![0.0, 0.0, 9.0],
    ]
}

#[test]
fn nan_omission_preserves_weighted_estimates_and_sample_count() {
    // Keep rows 0, 2, 4. Ignoring x NaNs, dropping only y NaNs, or using the
    // original sample count for relative covariance each gives a wrong result.
    let xdata = [0.0, f64::NAN, 2.0, 3.0, 4.0, 5.0];
    let ydata = [1.0, 500.0, 2.0, f64::NAN, 10.0, f64::NAN];
    let mut covariance = vec![vec![0.1; 6]; 6];
    for i in 0..6 {
        covariance[i][i] = 5.0;
    }
    let retained_covariance = correlated_covariance();
    for (i, &r) in [0, 2, 4].iter().enumerate() {
        for (j, &c) in [0, 2, 4].iter().enumerate() {
            covariance[r][c] = retained_covariance[i][j];
        }
    }
    for method in METHODS {
        for analytic in [false, true] {
            for absolute_sigma in [false, true] {
                for (sigma, mean, variance) in [
                    (CurveFitSigma::Scalar(2.0), 13.0 / 3.0, 4.0 / 3.0),
                    (
                        CurveFitSigma::StandardDeviations(vec![2.0]),
                        13.0 / 3.0,
                        4.0 / 3.0,
                    ),
                    (
                        CurveFitSigma::StandardDeviations(vec![
                            1.0,
                            f64::NAN,
                            1.0,
                            0.0,
                            4.0,
                            f64::INFINITY,
                        ]),
                        58.0 / 33.0,
                        16.0 / 33.0,
                    ),
                    (CurveFitSigma::Covariance(covariance.clone()), 2.8, 0.9),
                ] {
                    let result = curve_fit(
                        |_, p| p[0],
                        &xdata,
                        &ydata,
                        CurveFitOptions {
                            p0: Some(vec![0.0]),
                            sigma: Some(sigma),
                            absolute_sigma,
                            nan_policy: Some(CurveFitNanPolicy::Omit),
                            ls_options: LeastSquaresOptions {
                                method: Some(method),
                                jac: analytic.then(|| {
                                    LeastSquaresJacobian::new(|_| {
                                        vec![
                                            vec![1.0],
                                            vec![f64::NAN],
                                            vec![1.0],
                                            vec![f64::NAN],
                                            vec![1.0],
                                            vec![f64::NAN],
                                        ]
                                    })
                                }),
                                gtol: 1e-12,
                                xtol: 1e-12,
                                ftol: 1e-12,
                                ..LeastSquaresOptions::default()
                            },
                            ..CurveFitOptions::default()
                        },
                    )
                    .expect("fit after paired omission");
                    assert!(
                        (result.popt[0] - mean).abs() < 1e-7,
                        "{method:?}: {result:?}"
                    );
                    assert_eq!(result.ls_result.fun.len(), 3);
                    let expected_variance = if absolute_sigma {
                        variance
                    } else {
                        variance * result.ls_result.cost // 2*cost/(3 - 1)
                    };
                    assert!((result.pcov[0][0] - expected_variance).abs() < 1e-6);
                }
            }
        }
    }
}

#[test]
fn nan_omission_selects_sparse_jacobians_and_numerical_sparsity() {
    let xdata = [0.0, f64::NAN, 2.0, 3.0, 4.0, 5.0];
    let ydata = [1.0, 500.0, 5.2, f64::NAN, 8.9, 11.1];
    let retained = [0, 2, 4, 5];
    let pattern = JacobianSparsity::from_rows(vec![vec![0, 1]; 6], 2).unwrap();
    let callback = LeastSquaresJacobian::new_sparse(move |_| {
        CsrMatrix::from_components(
            Shape2D::new(6, 2),
            xdata.into_iter().flat_map(|x| [x, 1.0]).collect(),
            (0..6).flat_map(|_| [0, 1]).collect(),
            (0..=6).map(|i| 2 * i).collect(),
            true,
        )
        .unwrap()
    });
    let covariance: Vec<Vec<f64>> = (0_i32..6)
        .map(|i| (0_i32..6).map(|j| 0.3_f64.powi((i - j).abs())).collect())
        .collect();
    let cases = [
        (
            CurveFitSigma::StandardDeviations(vec![1.0; 6]),
            CurveFitSigma::Scalar(1.0),
        ),
        (
            CurveFitSigma::Covariance(covariance.clone()),
            CurveFitSigma::Covariance(
                retained
                    .iter()
                    .map(|&i| retained.iter().map(|&j| covariance[i][j]).collect())
                    .collect(),
            ),
        ),
    ];
    for method in [LeastSquaresMethod::Trf, LeastSquaresMethod::Dogbox] {
        for (sigma, selected_sigma) in &cases {
            let options = CurveFitOptions {
                p0: Some(vec![1.0, 1.0]),
                sigma: Some(sigma.clone()),
                absolute_sigma: true,
                nan_policy: Some(CurveFitNanPolicy::Omit),
                ls_options: LeastSquaresOptions {
                    method: Some(method),
                    gtol: 1e-12,
                    xtol: 1e-12,
                    ftol: 1e-12,
                    ..LeastSquaresOptions::default()
                },
                ..CurveFitOptions::default()
            };
            let model = |x: f64, p: &[f64]| p[0] * x + p[1];
            let explicit = curve_fit(
                model,
                &retained.iter().map(|&i| xdata[i]).collect::<Vec<_>>(),
                &retained.iter().map(|&i| ydata[i]).collect::<Vec<_>>(),
                CurveFitOptions {
                    sigma: Some(selected_sigma.clone()),
                    ..options.clone()
                },
            )
            .unwrap();
            for analytic in [false, true] {
                let mut selected_options = options.clone();
                selected_options.ls_options.jac = analytic.then(|| callback.clone());
                selected_options.ls_options.jac_sparsity = (!analytic).then(|| pattern.clone());
                let selected = curve_fit(model, &xdata, &ydata, selected_options).unwrap();
                for (&got, &want) in selected.popt.iter().zip(&explicit.popt) {
                    assert!((got - want).abs() < 1e-7, "{method:?}: {selected:?}");
                }
                for (&got, &want) in selected
                    .pcov
                    .iter()
                    .flatten()
                    .zip(explicit.pcov.iter().flatten())
                {
                    assert!((got - want).abs() < 1e-7);
                }
                assert_eq!(selected.ls_result.fun.len(), 4);
                assert_eq!(
                    selected.ls_result.jac.is_sparse(),
                    !analytic || matches!(sigma, CurveFitSigma::StandardDeviations(_))
                );
            }
        }
    }
}

#[test]
fn nan_policies_validate_inputs_without_silently_dropping_infinities() {
    let base = CurveFitOptions {
        p0: Some(vec![0.0]),
        ..CurveFitOptions::default()
    };
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let model = |_: f64, _: &[f64]| -> f64 { panic!("validate before model evaluation") };
        assert!(matches!(
            curve_fit(model, &[0.0, bad, 2.0], &[1.0, 2.0, 3.0], base.clone()),
            Err(OptError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            curve_fit(model, &[0.0, 1.0, 2.0], &[1.0, bad, 3.0], base.clone()),
            Err(OptError::NonFiniteInput { .. })
        ));
    }
    for nan_policy in [CurveFitNanPolicy::Raise, CurveFitNanPolicy::Omit] {
        let options = CurveFitOptions {
            nan_policy: Some(nan_policy),
            ..base.clone()
        };
        // An explicit NaN policy disables the default finite-input check, as
        // in SciPy. Infinity is still an observation, not missing data.
        let fit = curve_fit(
            |_, p| p[0],
            &[0.0, f64::INFINITY, 2.0],
            &[1.0, 20.0, 3.0],
            options.clone(),
        )
        .unwrap();
        assert!((fit.popt[0] - 8.0).abs() < 1e-6);
        assert_eq!(fit.ls_result.fun.len(), 3);
        assert!(
            curve_fit(
                |_, p| p[0],
                &[0.0, 1.0, 2.0],
                &[1.0, f64::INFINITY, 3.0],
                options.clone()
            )
            .is_err()
        );
        assert!(
            curve_fit(
                |_, p| p[0],
                &[0.0, f64::NAN, 2.0],
                &[1.0, 2.0, 3.0],
                CurveFitOptions {
                    check_finite: Some(true),
                    ..options
                }
            )
            .is_err()
        );
    }
    assert!(
        curve_fit(
            |_, p| p[0],
            &[f64::NAN],
            &[1.0],
            CurveFitOptions {
                nan_policy: Some(CurveFitNanPolicy::Raise),
                ..base.clone()
            }
        )
        .is_err()
    );
    assert!(
        curve_fit(
            |_, p| p[0],
            &[f64::NAN],
            &[1.0],
            CurveFitOptions {
                nan_policy: Some(CurveFitNanPolicy::Omit),
                ..base.clone()
            }
        )
        .is_err()
    );
    assert!(
        curve_fit(
            |_, p| p[0],
            &[0.0, f64::NAN],
            &[1.0],
            CurveFitOptions {
                nan_policy: Some(CurveFitNanPolicy::Omit),
                ..base.clone()
            }
        )
        .is_err()
    );
    // Disabling the finite check is explicit; model-independent NaNs in x
    // remain present when no omission policy was requested.
    let fit = curve_fit(
        |_, p| p[0],
        &[0.0, f64::NAN, 2.0],
        &[1.0, 20.0, 3.0],
        CurveFitOptions {
            check_finite: Some(false),
            ..base
        },
    )
    .unwrap();
    assert!((fit.popt[0] - 8.0).abs() < 1e-6);
}

#[test]
fn nan_omission_validates_original_weight_and_jacobian_shapes() {
    let xdata = [0.0, 1.0, 2.0];
    let ydata = [1.0, f64::NAN, 3.0];
    let base = CurveFitOptions {
        p0: Some(vec![0.0]),
        nan_policy: Some(CurveFitNanPolicy::Omit),
        ..CurveFitOptions::default()
    };
    for sigma in [
        CurveFitSigma::StandardDeviations(vec![1.0, 2.0]),
        CurveFitSigma::Covariance(vec![vec![1.0, 0.0], vec![0.0, 1.0]]),
        CurveFitSigma::Covariance(vec![vec![1.0, 0.0, 0.0], vec![], vec![0.0, 0.0, 1.0]]),
    ] {
        assert!(
            curve_fit(
                |_, _| panic!("invalid original sigma shape"),
                &xdata,
                &ydata,
                CurveFitOptions {
                    sigma: Some(sigma),
                    ..base.clone()
                }
            )
            .is_err()
        );
    }
    // A callback with the already-filtered number of rows is ambiguous and
    // must not be mistaken for the documented original-grid Jacobian.
    assert!(
        curve_fit(
            |_, p| p[0],
            &xdata,
            &ydata,
            CurveFitOptions {
                ls_options: LeastSquaresOptions {
                    jac: Some(LeastSquaresJacobian::new(|_| vec![vec![1.0]; 2])),
                    ..LeastSquaresOptions::default()
                },
                ..base.clone()
            }
        )
        .is_err()
    );
    assert!(
        curve_fit(
            |_, p| p[0],
            &xdata,
            &ydata,
            CurveFitOptions {
                ls_options: LeastSquaresOptions {
                    method: Some(LeastSquaresMethod::Trf),
                    jac_sparsity: Some(JacobianSparsity::from_rows(vec![vec![0]; 2], 1).unwrap()),
                    ..LeastSquaresOptions::default()
                },
                ..base
            }
        )
        .is_err()
    );
}

#[test]
fn nan_omission_batches_apply_each_rows_mask_with_active_bounds() {
    let xdata = [0.0, f64::NAN, 2.0, 3.0, 4.0, 5.0];
    let rows: Vec<Vec<f64>> = (0..12)
        .map(|i| {
            let mut row = vec![1.0, 500.0, 2.0, 4.0, 10.0 + i as f64, 7.0];
            row[if i % 2 == 0 { 3 } else { 5 }] = f64::NAN;
            row
        })
        .collect();
    let covariance: Vec<Vec<f64>> = (0_i32..6)
        .map(|i| (0_i32..6).map(|j| 0.5_f64.powi((i - j).abs())).collect())
        .collect();
    for sigma in [
        CurveFitSigma::StandardDeviations(vec![1.0; 6]),
        CurveFitSigma::Covariance(covariance),
    ] {
        let options = CurveFitOptions {
            p0: Some(vec![1.0]),
            sigma: Some(sigma),
            nan_policy: Some(CurveFitNanPolicy::Omit),
            ls_options: LeastSquaresOptions {
                method: Some(LeastSquaresMethod::Trf),
                jac: Some(LeastSquaresJacobian::new(|_| vec![vec![1.0]; 6])),
                ..LeastSquaresOptions::default()
            },
            ..CurveFitOptions::default()
        };
        for bounded in [false, true] {
            let batch = if bounded {
                curve_fit_bounded_many(|_, p| p[0], &xdata, &rows, &[0.0], &[1.5], options.clone())
            } else {
                curve_fit_many(|_, p| p[0], &xdata, &rows, options.clone())
            }
            .unwrap();
            for (row, parameters) in rows.iter().zip(batch) {
                let fit = if bounded {
                    curve_fit_bounded(|_, p| p[0], &xdata, row, &[0.0], &[1.5], options.clone())
                } else {
                    curve_fit(|_, p| p[0], &xdata, row, options.clone())
                }
                .unwrap();
                assert_eq!(parameters[0].to_bits(), fit.popt[0].to_bits());
                assert_eq!(fit.ls_result.fun.len(), 4);
                if bounded {
                    assert!((fit.popt[0] - 1.5).abs() < 1e-7);
                    assert_eq!(fit.ls_result.active_mask, [1]);
                }
            }
        }
    }
}

#[test]
fn sparse_curve_fit_preserves_whitening_and_covariance() {
    let xdata = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0];
    let ydata = [1.0, 2.0, 3.0, 1.3, 1.8, 3.1];
    let pattern = JacobianSparsity::from_rows((0..6).map(|i| vec![i % 3]).collect(), 3).unwrap();
    let callback = LeastSquaresJacobian::new_sparse(|_| {
        CsrMatrix::from_components(
            Shape2D::new(6, 3),
            vec![1.0; 6],
            (0..6).map(|i| i % 3).collect(),
            (0..=6).collect(),
            true,
        )
        .unwrap()
    });
    let covariance: Vec<Vec<f64>> = (0..6)
        .map(|i: i32| (0..6).map(|j: i32| 0.4_f64.powi((i - j).abs())).collect())
        .collect();
    for method in [LeastSquaresMethod::Trf, LeastSquaresMethod::Dogbox] {
        for sigma in [
            CurveFitSigma::StandardDeviations(vec![1.0, 2.0, 3.0, 2.0, 1.0, 4.0]),
            CurveFitSigma::Covariance(covariance.clone()),
        ] {
            let options = CurveFitOptions {
                p0: Some(vec![0.5; 3]),
                sigma: Some(sigma.clone()),
                absolute_sigma: true,
                ls_options: LeastSquaresOptions {
                    method: Some(method),
                    gtol: 1e-12,
                    xtol: 1e-12,
                    ftol: 1e-12,
                    ..LeastSquaresOptions::default()
                },
                ..CurveFitOptions::default()
            };
            let model = |x: f64, p: &[f64]| p[x as usize];
            let dense = curve_fit(model, &xdata, &ydata, options.clone()).unwrap();
            for analytic in [false, true] {
                let mut sparse_options = options.clone();
                sparse_options.ls_options.jac = analytic.then(|| callback.clone());
                sparse_options.ls_options.jac_sparsity = (!analytic).then(|| pattern.clone());
                let sparse = curve_fit(model, &xdata, &ydata, sparse_options).unwrap();
                for (&a, &b) in sparse.popt.iter().zip(&dense.popt) {
                    assert!(
                        (a - b).abs() < 2e-7,
                        "{method:?} {sigma:?}: {:?} != {:?}",
                        sparse.popt,
                        dense.popt
                    );
                }
                for (a, b) in sparse
                    .pcov
                    .iter()
                    .flatten()
                    .zip(dense.pcov.iter().flatten())
                {
                    assert!((a - b).abs() < 2e-7);
                }
                assert!((sparse.ls_result.cost - dense.ls_result.cost).abs() < 1e-10);
                let stays_sparse =
                    !analytic || matches!(sigma, CurveFitSigma::StandardDeviations(_));
                assert_eq!(sparse.ls_result.jac.is_sparse(), stays_sparse);
            }
        }
    }
}

fn constant_options(
    method: LeastSquaresMethod,
    sigma: CurveFitSigma,
    analytic: bool,
    absolute_sigma: bool,
) -> CurveFitOptions {
    CurveFitOptions {
        p0: Some(vec![0.0]),
        sigma: Some(sigma),
        absolute_sigma,
        ls_options: LeastSquaresOptions {
            method: Some(method),
            jac: analytic.then(|| LeastSquaresJacobian::new(|_| vec![vec![1.0]; 3])),
            gtol: 1e-12,
            xtol: 1e-12,
            ftol: 1e-12,
            ..LeastSquaresOptions::default()
        },
        ..CurveFitOptions::default()
    }
}

#[test]
fn sigma_recovers_weighted_mean_and_parameter_variance() {
    // Independent WLS formula: sum(y/sigma²)/sum(1/sigma²). The unweighted
    // mean is 13/3, so ignoring the measurement errors cannot pass.
    let expected: f64 = 58.0 / 33.0;
    let weighted_cost = 0.5
        * ((expected - 1.0).powi(2) + (expected - 2.0).powi(2) + ((expected - 10.0) / 4.0).powi(2));
    for method in METHODS {
        for analytic in [false, true] {
            for sigma in [
                CurveFitSigma::StandardDeviations(vec![1.0, 1.0, 4.0]),
                CurveFitSigma::StandardDeviations(vec![-1.0, 1.0, -4.0]),
                CurveFitSigma::Covariance(vec![
                    vec![1.0, 0.0, 0.0],
                    vec![0.0, 1.0, 0.0],
                    vec![0.0, 0.0, 16.0],
                ]),
            ] {
                let fit = curve_fit(
                    |_x, p| p[0],
                    &[0.0, 1.0, 2.0],
                    &[1.0, 2.0, 10.0],
                    constant_options(method, sigma, analytic, true),
                )
                .expect("weighted constant fit");
                assert!((fit.popt[0] - expected).abs() < 1e-7, "{method:?}: {fit:?}");
                assert!(
                    (fit.pcov[0][0] - 16.0 / 33.0).abs() < 1e-7,
                    "{method:?}: {fit:?}"
                );
                assert!((fit.ls_result.cost - weighted_cost).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn sigma_whitens_correlated_errors_and_analytic_jacobians() {
    // C⁻¹ 1 = [0, 1, 1/9], hence mean = 2.8, absolute variance = 0.9.
    // Diagonal-only weighting, C⁻¹ in place of L⁻¹, and an unweighted analytic
    // Jacobian each give a different answer and are independently detected.
    for method in METHODS {
        for analytic in [false, true] {
            for absolute_sigma in [false, true] {
                let fit = curve_fit(
                    |_x, p| p[0],
                    &[0.0, 1.0, 2.0],
                    &[1.0, 2.0, 10.0],
                    constant_options(
                        method,
                        CurveFitSigma::Covariance(correlated_covariance()),
                        analytic,
                        absolute_sigma,
                    ),
                )
                .expect("generalized least-squares fit");
                assert!((fit.popt[0] - 2.8).abs() < 1e-7, "{method:?}: {fit:?}");
                let variance = if absolute_sigma { 0.9 } else { 3.03 };
                assert!(
                    (fit.pcov[0][0] - variance).abs() < 1e-7,
                    "{method:?}: {fit:?}"
                );
                assert!((fit.ls_result.cost - 101.0 / 30.0).abs() < 1e-12);
                let jac = fit.ls_result.jac.to_dense().unwrap();
                assert!((jac[0][0] - 0.5).abs() < 1e-7);
                assert!((jac[1][0] - 3.0_f64.sqrt() / 2.0).abs() < 1e-7);
                assert!((jac[2][0] - 1.0 / 3.0).abs() < 1e-7);
            }
        }
    }
}

#[test]
fn scalar_sigma_sets_absolute_covariance_units() {
    for absolute_sigma in [false, true] {
        for sigma in [
            CurveFitSigma::Scalar(2.0),
            CurveFitSigma::StandardDeviations(vec![2.0]),
        ] {
            let fit = curve_fit(
                |_x, p| p[0],
                &[0.0, 1.0, 2.0],
                &[1.0, 2.0, 6.0],
                constant_options(LeastSquaresMethod::Trf, sigma, true, absolute_sigma),
            )
            .expect("scalar sigma broadcasts");
            assert!((fit.popt[0] - 3.0).abs() < 1e-12);
            let variance = if absolute_sigma { 4.0 / 3.0 } else { 7.0 / 3.0 };
            assert!((fit.pcov[0][0] - variance).abs() < 1e-12);
            assert!((fit.ls_result.cost - 1.75).abs() < 1e-12);
        }
    }
}

#[test]
fn subnormal_sigma_scales_finite_residuals_and_jacobians() {
    let scale = 1.0e-320;
    assert!((1.0_f64 / scale).is_infinite());
    for method in METHODS {
        for sigma in [
            CurveFitSigma::Scalar(scale),
            CurveFitSigma::StandardDeviations(vec![scale, -scale, scale]),
        ] {
            let mut options = constant_options(method, sigma, true, true);
            options.ls_options.jac = Some(LeastSquaresJacobian::new(move |_| vec![vec![scale]; 3]));
            let fit = curve_fit(
                |_x, p| scale * p[0],
                &[0.0, 1.0, 2.0],
                &[2.0 * scale; 3],
                options,
            )
            .expect("subnormal errors can have finite scaled residuals and derivatives");
            // Subnormal multiplication quantizes the model at about 5e-4 in
            // parameter space. Do not demand nonexistent extra precision.
            assert!((fit.popt[0] - 2.0).abs() < 1e-3, "{method:?}: {fit:?}");
            assert_eq!(fit.ls_result.cost, 0.0);
            assert!(fit.ls_result.fun.iter().all(|&value| value == 0.0));
            assert!(
                fit.ls_result
                    .jac
                    .to_dense()
                    .unwrap()
                    .iter()
                    .all(|row| row[0].abs() == 1.0)
            );
            assert!((fit.pcov[0][0] - 1.0 / 3.0).abs() < 1e-12);
        }
    }
}

#[test]
fn sigma_supports_active_bounds_and_batches() {
    let xdata = [0.0, 1.0, 2.0];
    let rows: Vec<Vec<f64>> = (0..12)
        .map(|i| vec![1.0, 2.0, 10.0 + f64::from(i)])
        .collect();
    for sigma in [
        CurveFitSigma::StandardDeviations(vec![1.0, 1.0, 4.0]),
        CurveFitSigma::Covariance(correlated_covariance()),
    ] {
        for method in [LeastSquaresMethod::Trf, LeastSquaresMethod::Dogbox] {
            let mut options = constant_options(method, sigma.clone(), true, true);
            options.p0 = Some(vec![1.0]);
            for bounded in [false, true] {
                let batch = if bounded {
                    curve_fit_bounded_many(
                        |_x, p| p[0],
                        &xdata,
                        &rows,
                        &[0.0],
                        &[1.5],
                        options.clone(),
                    )
                } else {
                    curve_fit_many(|_x, p| p[0], &xdata, &rows, options.clone())
                }
                .expect("weighted batch");
                for (row, parameters) in rows.iter().zip(batch) {
                    let fit = if bounded {
                        curve_fit_bounded(
                            |_x, p| p[0],
                            &xdata,
                            row,
                            &[0.0],
                            &[1.5],
                            options.clone(),
                        )
                    } else {
                        curve_fit(|_x, p| p[0], &xdata, row, options.clone())
                    }
                    .expect("weighted single fit");
                    assert_eq!(parameters[0].to_bits(), fit.popt[0].to_bits());
                    if bounded {
                        assert!((fit.popt[0] - 1.5).abs() < 1e-12);
                        assert_eq!(fit.ls_result.active_mask, [1]);
                    }
                }
            }
        }
    }
}

#[test]
fn invalid_sigma_is_rejected_before_calling_model() {
    for sigma in [
        CurveFitSigma::Scalar(0.0),
        CurveFitSigma::Scalar(f64::NAN),
        CurveFitSigma::Scalar(f64::INFINITY),
        CurveFitSigma::StandardDeviations(vec![]),
        CurveFitSigma::StandardDeviations(vec![1.0, 2.0]),
        CurveFitSigma::StandardDeviations(vec![1.0, 0.0, 1.0]),
        CurveFitSigma::Covariance(vec![vec![1.0]; 3]),
        CurveFitSigma::Covariance(vec![vec![1.0; 3]; 3]),
        CurveFitSigma::Covariance(vec![
            vec![1.0, 2.0, 0.0],
            vec![2.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ]),
        CurveFitSigma::Covariance(vec![
            vec![1.0, f64::NAN, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ]),
    ] {
        for bounded in [false, true] {
            let options = CurveFitOptions {
                p0: Some(vec![1.0]),
                sigma: Some(sigma.clone()),
                ..CurveFitOptions::default()
            };
            let model = |_x, _p: &[f64]| -> f64 {
                panic!("invalid sigma must fail before model evaluation")
            };
            let result = if bounded {
                curve_fit_bounded(
                    model,
                    &[0.0, 1.0, 2.0],
                    &[1.0, 2.0, 3.0],
                    &[0.0],
                    &[2.0],
                    options,
                )
            } else {
                curve_fit(model, &[0.0, 1.0, 2.0], &[1.0, 2.0, 3.0], options)
            };
            assert!(
                matches!(
                    result,
                    Err(OptError::InvalidArgument { .. } | OptError::NonFiniteInput { .. })
                ),
                "{sigma:?}"
            );
        }
    }
}

#[test]
fn sigma_preserves_jacobian_validation() {
    for malformed in [
        vec![vec![1.0]],
        vec![vec![1.0], vec![], vec![1.0]],
        vec![vec![f64::NAN]; 3],
    ] {
        let result = curve_fit(
            |_x, p| p[0],
            &[0.0, 1.0, 2.0],
            &[1.0, 2.0, 3.0],
            CurveFitOptions {
                p0: Some(vec![0.0]),
                sigma: Some(CurveFitSigma::Covariance(correlated_covariance())),
                ls_options: LeastSquaresOptions {
                    jac: Some(LeastSquaresJacobian::new(move |_| malformed.clone())),
                    ..LeastSquaresOptions::default()
                },
                ..CurveFitOptions::default()
            },
        );
        assert!(matches!(
            result,
            Err(OptError::InvalidArgument { .. } | OptError::NonFiniteInput { .. })
        ));
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
enum OracleSigma {
    Scalar(f64),
    Deviations(Vec<f64>),
    Covariance(Vec<Vec<f64>>),
}

impl OracleSigma {
    fn options(&self) -> CurveFitSigma {
        match self {
            Self::Scalar(value) => CurveFitSigma::Scalar(*value),
            Self::Deviations(values) => CurveFitSigma::StandardDeviations(values.clone()),
            Self::Covariance(matrix) => CurveFitSigma::Covariance(matrix.clone()),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct WeightedCase {
    case_id: String,
    method: String,
    bounded: bool,
    analytic: bool,
    absolute_sigma: bool,
    robust: bool,
    diff_step: Option<f64>,
    sigma: OracleSigma,
    xdata: Vec<f64>,
    ydata: Vec<f64>,
}

#[derive(Debug, Deserialize)]
struct WeightedOracle {
    case_id: String,
    popt: Option<Vec<f64>>,
    pcov: Option<Vec<Vec<f64>>>,
    cost: Option<f64>,
    error: Option<String>,
}

#[derive(Deserialize)]
struct OracleRun {
    scipy_version: String,
    numpy_version: String,
    cases: Vec<WeightedOracle>,
}

fn scipy_oracle(cases: &[WeightedCase]) -> Option<OracleRun> {
    let required = std::env::var_os("FSCI_REQUIRE_SCIPY_ORACLE").is_some();
    let python = std::env::var_os("SCIPY_PYTHON").unwrap_or_else(|| "python3".into());
    let script = r#"
import json
import sys
import numpy as np
import scipy
from scipy.optimize import curve_fit, least_squares
from scipy.linalg import cholesky, solve_triangular, svd

out = []
for case in json.load(sys.stdin):
    x = np.asarray(case["xdata"], dtype=float)
    y = np.asarray(case["ydata"], dtype=float)
    if case["robust"]:
        def model(x, a, b): return a * np.exp(-b * x)
        def jac(x, a, b):
            e = np.exp(-b * x)
            return np.column_stack((e, -a * x * e))
    else:
        def model(x, a, b): return a * x + b
        def jac(x, a, b): return np.column_stack((x, np.ones_like(x)))
    options = dict(p0=[1.0, 1.0], sigma=np.asarray(case["sigma"], dtype=float),
                   absolute_sigma=case["absolute_sigma"], method=case["method"],
                   ftol=1e-12, xtol=1e-12, gtol=1e-12, full_output=True)
    if case["analytic"]: options["jac"] = jac
    if case["bounded"]: options["bounds"] = ([0.0, -10.0], [1.5, 10.0])
    if case["robust"]: options.update(loss="soft_l1", f_scale=0.2)
    try:
        if case["diff_step"] is None:
            popt, pcov, info, message, status = curve_fit(model, x, y, **options)
        else:
            # curve_fit(method='lm') uses legacy leastsq, whose step option is
            # epsfcn. Compare our modern least_squares diff_step contract with
            # SciPy's corresponding entry point on the same weighted problem.
            assert case["method"] == "lm" and not case["bounded"] and not case["robust"]
            sigma = np.asarray(case["sigma"], dtype=float)
            lower = cholesky(sigma, lower=True) if sigma.ndim == 2 else None
            def residual(p):
                values = model(x, *p) - y
                return solve_triangular(lower, values, lower=True) if lower is not None else values / sigma
            result = least_squares(residual, [1.0, 1.0], method="lm",
                                   diff_step=case["diff_step"],
                                   ftol=1e-12, xtol=1e-12, gtol=1e-12)
            if not result.success:
                raise RuntimeError(result.message)
            popt = result.x
            _, singular, vt = svd(result.jac, full_matrices=False)
            pcov = (vt.T / singular**2) @ vt
            if not case["absolute_sigma"]:
                pcov *= np.dot(result.fun, result.fun) / (len(y) - len(popt))
            info = dict(fvec=result.fun)
        residual = info["fvec"]
        cost = (0.04 * np.sum(np.sqrt(1 + (residual / 0.2)**2) - 1)
                if case["robust"] else 0.5 * np.dot(residual, residual))
        out.append(dict(case_id=case["case_id"], popt=popt.tolist(), pcov=pcov.tolist(), cost=cost, error=None))
    except Exception as error:
        out.append(dict(case_id=case["case_id"], popt=None, pcov=None, cost=None, error=str(error)))
print(json.dumps(dict(scipy_version=scipy.__version__, numpy_version=np.__version__, cases=out), allow_nan=False))
"#;
    let child = Command::new(&python)
        .args(["-c", script])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let mut child = match child {
        Ok(child) => child,
        Err(error) => {
            assert!(
                !required,
                "required SciPy oracle {python:?} failed to start: {error}"
            );
            eprintln!("SKIP weighted curve-fit oracle: {error}");
            return None;
        }
    };
    let input = serde_json::to_vec(cases).expect("serialize weighted-fit inputs");
    let write_result = child.stdin.take().expect("oracle stdin").write_all(&input);
    let output = child
        .wait_with_output()
        .expect("wait for weighted-fit oracle");
    if write_result.is_err() || !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !required,
            "required SciPy oracle failed: {write_result:?}; {stderr}"
        );
        eprintln!("SKIP weighted curve-fit oracle: {write_result:?}; {stderr}");
        return None;
    }
    let oracle: OracleRun = serde_json::from_slice(&output.stdout).expect("parse oracle response");
    if required {
        assert_eq!(
            oracle.scipy_version, "1.17.1",
            "required SciPy oracle version"
        );
        assert_eq!(
            oracle.numpy_version, "2.4.3",
            "required NumPy oracle version"
        );
    }
    eprintln!(
        "weighted curve-fit oracle: scipy={} numpy={}",
        oracle.scipy_version, oracle.numpy_version
    );
    Some(oracle)
}

#[test]
fn diff_opt_curve_fit_measurement_uncertainty() {
    let xdata: Vec<f64> = (0..6).map(|i| 0.5 * f64::from(i)).collect();
    let deviations = [0.2, 0.3, 0.5, 0.8, 1.3, 2.0];
    let covariance: Vec<Vec<f64>> = (0_usize..6)
        .map(|i| {
            (0_usize..6)
                .map(|j| deviations[i] * deviations[j] * 0.5_f64.powi(i.abs_diff(j) as i32))
                .collect()
        })
        .collect();
    let sigmas = [
        ("scalar", OracleSigma::Scalar(1.7)),
        ("diagonal", OracleSigma::Deviations(deviations.to_vec())),
        ("correlated", OracleSigma::Covariance(covariance)),
    ];
    let mut cases = Vec::new();
    for method in ["lm", "trf", "dogbox"] {
        for (name, sigma) in &sigmas {
            for analytic in [false, true] {
                for absolute_sigma in [false, true] {
                    // SciPy 1.17.1's analytic wrapper mistakes scalar sigma for
                    // a Cholesky matrix. Use its singleton-vector broadcast arm;
                    // scalar+analytic is tested above against closed-form values.
                    let (name, sigma) = if *name == "scalar" && analytic {
                        ("singleton", OracleSigma::Deviations(vec![1.7]))
                    } else {
                        (*name, sigma.clone())
                    };
                    cases.push(WeightedCase {
                        case_id: format!(
                            "{method}_{name}_analytic{analytic}_absolute{absolute_sigma}"
                        ),
                        method: method.to_string(),
                        bounded: false,
                        analytic,
                        absolute_sigma,
                        robust: false,
                        diff_step: None,
                        sigma,
                        xdata: xdata.clone(),
                        ydata: vec![1.2, 2.2, 2.9, 4.4, 4.8, 7.5],
                    });
                }
            }
        }
    }
    for method in ["trf", "dogbox"] {
        for (name, sigma) in &sigmas[1..] {
            for analytic in [false, true] {
                for absolute_sigma in [false, true] {
                    cases.push(WeightedCase {
                        case_id: format!(
                            "{method}_{name}_bound_analytic{analytic}_absolute{absolute_sigma}"
                        ),
                        method: method.to_string(),
                        bounded: true,
                        analytic,
                        absolute_sigma,
                        robust: false,
                        diff_step: None,
                        sigma: sigma.clone(),
                        xdata: xdata.clone(),
                        ydata: vec![1.2, 2.2, 2.9, 4.4, 4.8, 7.5],
                    });
                }
                cases.push(WeightedCase {
                    case_id: format!("{method}_{name}_nonlinear_robust_analytic{analytic}"),
                    method: method.to_string(),
                    bounded: false,
                    analytic,
                    absolute_sigma: true,
                    robust: true,
                    diff_step: None,
                    sigma: sigma.clone(),
                    xdata: xdata.clone(),
                    ydata: xdata
                        .iter()
                        .enumerate()
                        .map(|(i, x)| 2.0 * (-0.7 * x).exp() + if i == 4 { 3.0 } else { 0.0 })
                        .collect(),
                });
            }
        }
    }
    // A requested perturbation smaller than one ULP must not become a zero
    // Jacobian and a spurious successful fit at p0. Exercise both ordinary
    // sub-ULP and almost-underflowing relative steps through the public API.
    for diff_step in [1e-18, 1e-300] {
        for (name, sigma) in &sigmas {
            cases.push(WeightedCase {
                case_id: format!("lm_{name}_difference_step_{diff_step:e}"),
                method: "lm".to_string(),
                bounded: false,
                analytic: false,
                absolute_sigma: true,
                robust: false,
                diff_step: Some(diff_step),
                sigma: sigma.clone(),
                xdata: xdata.clone(),
                ydata: vec![1.2, 2.2, 2.9, 4.4, 4.8, 7.5],
            });
        }
    }
    let Some(oracle) = scipy_oracle(&cases) else {
        return;
    };
    assert_eq!(oracle.cases.len(), cases.len());
    let mut compared = 0;
    for (case, expected) in cases.iter().zip(&oracle.cases) {
        assert_eq!(case.case_id, expected.case_id);
        assert!(
            expected.error.is_none(),
            "{}: {:?}",
            case.case_id,
            expected.error
        );
        let method = match case.method.as_str() {
            "lm" => LeastSquaresMethod::Lm,
            "trf" => LeastSquaresMethod::Trf,
            _ => LeastSquaresMethod::Dogbox,
        };
        let robust = case.robust;
        let jac_x = case.xdata.clone();
        let options = CurveFitOptions {
            p0: Some(vec![1.0, 1.0]),
            sigma: Some(case.sigma.options()),
            absolute_sigma: case.absolute_sigma,
            ls_options: LeastSquaresOptions {
                method: Some(method),
                jac: case.analytic.then(|| {
                    LeastSquaresJacobian::new(move |p| {
                        jac_x
                            .iter()
                            .map(|&x| {
                                if robust {
                                    let e = (-p[1] * x).exp();
                                    vec![e, -p[0] * x * e]
                                } else {
                                    vec![x, 1.0]
                                }
                            })
                            .collect()
                    })
                }),
                loss: if robust {
                    LossKind::SoftL1
                } else {
                    LossKind::Linear
                },
                f_scale: 0.2,
                gtol: 1e-12,
                xtol: 1e-12,
                ftol: 1e-12,
                max_nfev: Some(1000),
                diff_step: case.diff_step.map(DiffStep::Scalar),
                ..LeastSquaresOptions::default()
            },
            ..CurveFitOptions::default()
        };
        let model = |x: f64, p: &[f64]| {
            if robust {
                p[0] * (-p[1] * x).exp()
            } else {
                p[0] * x + p[1]
            }
        };
        let fit = if case.bounded {
            curve_fit_bounded(
                model,
                &case.xdata,
                &case.ydata,
                &[0.0, -10.0],
                &[1.5, 10.0],
                options,
            )
        } else {
            curve_fit(model, &case.xdata, &case.ydata, options)
        }
        .unwrap_or_else(|error| panic!("{}: {error}", case.case_id));
        let popt = expected.popt.as_ref().expect("oracle fit");
        let pcov = expected.pcov.as_ref().expect("oracle covariance");
        let cost = expected.cost.expect("oracle cost");
        assert_eq!(fit.popt.len(), popt.len());
        assert_eq!(fit.pcov.len(), pcov.len());
        for (&got, &want) in fit.popt.iter().zip(popt) {
            assert!(
                (got - want).abs() <= 1e-6 * want.abs().max(1e-6),
                "{} parameters {:?} vs {:?}",
                case.case_id,
                fit.popt,
                popt
            );
        }
        for (got_row, want_row) in fit.pcov.iter().zip(pcov) {
            assert_eq!(got_row.len(), want_row.len());
            for (&got, &want) in got_row.iter().zip(want_row) {
                assert!(
                    (got - want).abs() <= 1e-6 * want.abs().max(1e-12),
                    "{} covariance {:?} vs {:?}",
                    case.case_id,
                    fit.pcov,
                    pcov
                );
            }
        }
        assert!(
            (fit.ls_result.cost - cost).abs() <= 1e-8 * cost.abs().max(1e-12),
            "{} cost {} vs {}",
            case.case_id,
            fit.ls_result.cost,
            cost
        );
        println!(
            "{} compared: popt={:?}, cost={}, nfev={}, status={}",
            case.case_id, fit.popt, fit.ls_result.cost, fit.ls_result.nfev, fit.ls_result.status
        );
        compared += 1;
    }
    assert_eq!(
        compared, 66,
        "all scalar/diagonal/correlated, bounded, analytic, variance, robust and finite-difference cases must compare"
    );
    eprintln!("weighted curve-fit compared_cases={compared}");
}
