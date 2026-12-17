//! Qualified Python bindings for `fsci-opt`.

use std::ops::ControlFlow;
use std::sync::Mutex;

use fsci_opt::{
    Bound as OptBound, ConvergenceStatus, LinprogMethod, LinprogOptions, MinimizeCallbacks,
    MinimizeMethodOptions, MinimizeOptions, OptCaspProblem, OptimizeMethod, RootMethod,
    RootOptions, brentq as core_brentq, halley as core_halley, linprog as core_linprog,
    minimize as core_minimize, newton_scalar as core_newton_scalar,
    root_scalar as core_root_scalar, select_minimize_method,
};
use fsci_runtime::{RuntimeMode, catch_warnings};
use numpy::PyArray1;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::convert::{extract_f64_1d, extract_f64_2d, vec1d_to_pyarray};
use crate::errors::{
    emit_core_warnings, emit_warning, map_opt_error, parse_runtime_mode, runtime_mode_name,
    unsupported_err,
};

fn parse_minimize_method(py: Python<'_>, method: Option<&str>) -> PyResult<Option<OptimizeMethod>> {
    match method.map(str::to_ascii_lowercase).as_deref() {
        None => Ok(None),
        Some("bfgs") => Ok(Some(OptimizeMethod::Bfgs)),
        Some("cg") => Ok(Some(OptimizeMethod::ConjugateGradient)),
        Some("powell") => Ok(Some(OptimizeMethod::Powell)),
        Some("nelder-mead") => Ok(Some(OptimizeMethod::NelderMead)),
        Some("l-bfgs-b") => Ok(Some(OptimizeMethod::LBfgsB)),
        Some("newton-cg") => Ok(Some(OptimizeMethod::NewtonCg)),
        Some("trust-ncg") => Ok(Some(OptimizeMethod::TrustNcg)),
        Some("trust-exact") => Ok(Some(OptimizeMethod::TrustExact)),
        Some("trust-krylov") => Ok(Some(OptimizeMethod::TrustKrylov)),
        Some("dogleg") => Ok(Some(OptimizeMethod::Dogleg)),
        Some("cobyla") => Ok(Some(OptimizeMethod::Cobyla)),
        Some("slsqp") => Ok(Some(OptimizeMethod::Slsqp)),
        Some("tnc") => Ok(Some(OptimizeMethod::Tnc)),
        Some(other) => Err(unsupported_err(
            py,
            format!(
                "minimize method='{other}' is not supported in the qualified optimization subset"
            ),
        )),
    }
}

fn minimize_method_name(method: OptimizeMethod) -> &'static str {
    match method {
        OptimizeMethod::Bfgs => "BFGS",
        OptimizeMethod::ConjugateGradient => "CG",
        OptimizeMethod::Powell => "Powell",
        OptimizeMethod::NelderMead => "Nelder-Mead",
        OptimizeMethod::LBfgsB => "L-BFGS-B",
        OptimizeMethod::NewtonCg => "Newton-CG",
        OptimizeMethod::TrustExact => "trust-exact",
        OptimizeMethod::TrustNcg => "trust-ncg",
        OptimizeMethod::TrustKrylov => "trust-krylov",
        OptimizeMethod::Dogleg => "dogleg",
        OptimizeMethod::Tnc => "TNC",
        OptimizeMethod::Slsqp => "SLSQP",
        OptimizeMethod::TrustConstr => "trust-constr",
        OptimizeMethod::Cobyla => "COBYLA",
    }
}

fn parse_root_method(py: Python<'_>, method: Option<&str>) -> PyResult<Option<RootMethod>> {
    match method.map(str::to_ascii_lowercase).as_deref() {
        None => Ok(None),
        Some("brentq") => Ok(Some(RootMethod::Brentq)),
        Some("brenth") => Ok(Some(RootMethod::Brenth)),
        Some("bisect") => Ok(Some(RootMethod::Bisect)),
        Some("ridder") => Ok(Some(RootMethod::Ridder)),
        Some("toms748") => Ok(Some(RootMethod::Toms748)),
        Some("secant") => Ok(Some(RootMethod::Secant)),
        Some("newton") => Ok(Some(RootMethod::Newton)),
        Some("halley") => Ok(Some(RootMethod::Halley)),
        Some(other) => Err(unsupported_err(
            py,
            format!(
                "root_scalar method='{other}' is not supported in the qualified optimization subset"
            ),
        )),
    }
}

fn root_method_name(method: RootMethod) -> &'static str {
    match method {
        RootMethod::Brentq => "brentq",
        RootMethod::Brenth => "brenth",
        RootMethod::Bisect => "bisect",
        RootMethod::Ridder => "ridder",
        RootMethod::Toms748 => "toms748",
        RootMethod::Newton => "newton",
        RootMethod::Secant => "secant",
        RootMethod::Halley => "halley",
    }
}

fn parse_linprog_method(py: Python<'_>, method: &str) -> PyResult<LinprogMethod> {
    match method.to_ascii_lowercase().as_str() {
        "highs" => Ok(LinprogMethod::Highs),
        "highs-ds" => Ok(LinprogMethod::HighsDs),
        "highs-ipm" => Ok(LinprogMethod::HighsIpm),
        other => Err(unsupported_err(
            py,
            format!(
                "linprog method='{other}' is not supported; qualified methods are 'highs', 'highs-ds', and 'highs-ipm'"
            ),
        )),
    }
}

const fn status_code_and_name(status: ConvergenceStatus) -> (i64, &'static str) {
    match status {
        ConvergenceStatus::Success => (0, "success"),
        ConvergenceStatus::MaxIterations => (1, "max_iterations"),
        ConvergenceStatus::MaxEvaluations => (1, "max_evaluations"),
        ConvergenceStatus::PrecisionLoss => (2, "precision_loss"),
        ConvergenceStatus::NanEncountered => (3, "nan_encountered"),
        ConvergenceStatus::OutOfBounds => (3, "out_of_bounds"),
        ConvergenceStatus::LinAlgError => (3, "linalg_error"),
        ConvergenceStatus::Infeasible => (4, "infeasible"),
        ConvergenceStatus::CallbackStop => (5, "callback_stop"),
        ConvergenceStatus::InvalidInput => (9, "invalid_input"),
        ConvergenceStatus::NotImplemented => (99, "not_implemented"),
    }
}

fn parse_bounds_list(
    bounds_obj: Option<&Bound<'_, PyAny>>,
    n_vars: usize,
) -> PyResult<Option<Vec<OptBound>>> {
    let Some(obj) = bounds_obj else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    // Single (lb, ub) pair applied to all variables, or sequence of n_vars pairs.
    let items: Vec<Bound<'_, PyAny>> = obj.try_iter()?.collect::<PyResult<_>>()?;
    if items.len() == 2
        && (items[0].is_none() || items[0].extract::<f64>().is_ok())
        && (items[1].is_none() || items[1].extract::<f64>().is_ok())
    {
        let lo = extract_opt_bound_endpoint(&items[0])?;
        let hi = extract_opt_bound_endpoint(&items[1])?;
        return Ok(Some(vec![(lo, hi); n_vars]));
    }
    if items.len() != n_vars {
        return Err(PyValueError::new_err(format!(
            "bounds length ({}) must match variable count ({n_vars})",
            items.len()
        )));
    }
    let mut out = Vec::with_capacity(n_vars);
    for (idx, pair_obj) in items.iter().enumerate() {
        let pair: Vec<Bound<'_, PyAny>> = pair_obj
            .try_iter()
            .map_err(|_| {
                PyValueError::new_err(format!("bound at index {idx} must be a (low, high) pair"))
            })?
            .collect::<PyResult<_>>()?;
        if pair.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "bound at index {idx} must have length 2, got {}",
                pair.len()
            )));
        }
        out.push((
            extract_opt_bound_endpoint(&pair[0])?,
            extract_opt_bound_endpoint(&pair[1])?,
        ));
    }
    Ok(Some(out))
}

fn extract_opt_bound_endpoint(obj: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    if obj.is_none() {
        return Ok(None);
    }
    let val: f64 = obj.extract()?;
    if val.is_nan() {
        return Err(PyValueError::new_err(
            "bound endpoint must be finite, +-inf, or None (got NaN)",
        ));
    }
    Ok(Some(val))
}

fn call_py_with_x_and_args<'py>(
    py: Python<'py>,
    func: &Py<PyAny>,
    x: &[f64],
    extra_args: &Py<PyTuple>,
) -> PyResult<Bound<'py, PyAny>> {
    let x_arr = PyArray1::from_slice(py, x).into_any();
    let args_bound = extra_args.bind(py);
    let mut call_args = Vec::with_capacity(1 + args_bound.len());
    call_args.push(x_arr);
    for item in args_bound.iter() {
        call_args.push(item);
    }
    let tuple = PyTuple::new(py, call_args)?;
    func.bind(py).call1(&tuple)
}

fn call_py_with_scalar_and_args<'py>(
    py: Python<'py>,
    func: &Py<PyAny>,
    x: f64,
    extra_args: &Py<PyTuple>,
) -> PyResult<Bound<'py, PyAny>> {
    let x_obj = x.into_pyobject(py)?.into_any();
    let args_bound = extra_args.bind(py);
    let mut call_args = Vec::with_capacity(1 + args_bound.len());
    call_args.push(x_obj);
    for item in args_bound.iter() {
        call_args.push(item);
    }
    let tuple = PyTuple::new(py, call_args)?;
    func.bind(py).call1(&tuple)
}

fn store_first_error(slot: &Mutex<Option<PyErr>>, err: PyErr) {
    if let Ok(mut guard) = slot.lock()
        && guard.is_none()
    {
        *guard = Some(err);
    }
}

fn has_stored_error(slot: &Mutex<Option<PyErr>>) -> bool {
    slot.lock().is_ok_and(|g| g.is_some())
}

fn take_stored_error(slot: &Mutex<Option<PyErr>>) -> Option<PyErr> {
    slot.lock().ok().and_then(|mut g| g.take())
}

#[pyfunction]
#[pyo3(signature = (fun, x0, args=None, method=None, jac=None, hess=None, hessp=None, bounds=None, tol=None, callback=None, options=None, mode="strict"))]
#[allow(clippy::too_many_arguments)]
pub fn minimize(
    py: Python<'_>,
    fun: &Bound<'_, PyAny>,
    x0: &Bound<'_, PyAny>,
    args: Option<&Bound<'_, PyTuple>>,
    method: Option<&str>,
    jac: Option<&Bound<'_, PyAny>>,
    hess: Option<&Bound<'_, PyAny>>,
    hessp: Option<&Bound<'_, PyAny>>,
    bounds: Option<&Bound<'_, PyAny>>,
    tol: Option<f64>,
    callback: Option<&Bound<'_, PyAny>>,
    options: Option<&Bound<'_, PyDict>>,
    mode: &str,
) -> PyResult<Py<PyAny>> {
    if !fun.is_callable() {
        return Err(PyTypeError::new_err("fun must be callable"));
    }
    let runtime_mode = parse_runtime_mode(mode)?;
    let parsed_method = parse_minimize_method(py, method)?;
    let x0_vec = extract_f64_1d(py, x0, "x0")?;
    if x0_vec.is_empty() {
        return Err(PyValueError::new_err("x0 must be a non-empty 1-D vector"));
    }
    let parsed_bounds = parse_bounds_list(bounds, x0_vec.len())?;

    // Validate jac, hess, hessp, callback explicitly (fail-closed on unsupported forms).
    let jac_callable: Option<Py<PyAny>> = match jac {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            if let Ok(b) = obj.extract::<bool>() {
                if !b {
                    None
                } else {
                    return Err(unsupported_err(
                        py,
                        "jac=True (combined (fun, grad) return) is not supported; pass a callable jac",
                    ));
                }
            } else if obj.is_callable() {
                Some(obj.clone().unbind())
            } else {
                return Err(unsupported_err(
                    py,
                    "string finite-difference jac specifications are not supported; pass None or a callable jac",
                ));
            }
        }
    };

    let hess_callable: Option<Py<PyAny>> = match hess {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) if obj.is_callable() => Some(obj.clone().unbind()),
        Some(_) => {
            return Err(unsupported_err(
                py,
                "hess must be None or a callable in the qualified optimization subset",
            ));
        }
    };

    let hessp_callable: Option<Py<PyAny>> = match hessp {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) if obj.is_callable() => Some(obj.clone().unbind()),
        Some(_) => {
            return Err(unsupported_err(
                py,
                "hessp must be None or a callable in the qualified optimization subset",
            ));
        }
    };

    let iter_callback: Option<Py<PyAny>> = match callback {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) if obj.is_callable() => Some(obj.clone().unbind()),
        Some(_) => return Err(PyTypeError::new_err("callback must be callable")),
    };

    // Parse per-method solver options dictionary cleanly, reusing Strict warn vs Hardened refuse.
    let mut maxiter: Option<usize> = None;
    let mut maxfev: Option<usize> = None;
    let mut gradient_eps: Option<f64> = None;
    let mut method_opts = MinimizeMethodOptions::default();

    if let Some(opts) = options {
        for (key_obj, val_obj) in opts.iter() {
            let key: String = key_obj.extract()?;
            match key.as_str() {
                "maxiter" => maxiter = Some(val_obj.extract::<usize>()?),
                "maxfev" | "maxfun" => maxfev = Some(val_obj.extract::<usize>()?),
                "eps" => gradient_eps = Some(val_obj.extract::<f64>()?),
                "gtol" => method_opts.gtol = Some(val_obj.extract::<f64>()?),
                "ftol" => method_opts.ftol = Some(val_obj.extract::<f64>()?),
                "xtol" => method_opts.xtol = Some(val_obj.extract::<f64>()?),
                "xatol" => method_opts.xatol = Some(val_obj.extract::<f64>()?),
                "fatol" => method_opts.fatol = Some(val_obj.extract::<f64>()?),
                "norm" => method_opts.norm = Some(val_obj.extract::<f64>()?),
                "c1" => method_opts.c1 = Some(val_obj.extract::<f64>()?),
                "c2" => method_opts.c2 = Some(val_obj.extract::<f64>()?),
                "xrtol" => method_opts.xrtol = Some(val_obj.extract::<f64>()?),
                "maxcor" => method_opts.maxcor = Some(val_obj.extract::<usize>()?),
                "maxls" => method_opts.maxls = Some(val_obj.extract::<usize>()?),
                "adaptive" => method_opts.adaptive = Some(val_obj.extract::<bool>()?),
                "rhobeg" => method_opts.rhobeg = Some(val_obj.extract::<f64>()?),
                "catol" => method_opts.catol = Some(val_obj.extract::<f64>()?),
                "f_target" => method_opts.f_target = Some(val_obj.extract::<f64>()?),
                "inexact" => method_opts.inexact = Some(val_obj.extract::<bool>()?),
                "disp" => {
                    let _ = val_obj.extract::<bool>()?;
                }
                unknown => {
                    if runtime_mode == RuntimeMode::Hardened {
                        return Err(unsupported_err(
                            py,
                            format!(
                                "Unknown solver option '{unknown}' rejected under hardened mode"
                            ),
                        ));
                    }
                    emit_warning(
                        py,
                        "OptimizeWarning",
                        &format!("Unknown solver options: {unknown}"),
                        3,
                    )?;
                }
            }
        }
    }

    let fun_py = fun.clone().unbind();
    let extra_args: Py<PyTuple> = match args {
        Some(t) => t.clone().unbind(),
        None => PyTuple::empty(py).unbind(),
    };
    let cb_err: Mutex<Option<PyErr>> = Mutex::new(None);
    let cb_err_ref = &cb_err;

    let obj_fn = |x: &[f64]| -> f64 {
        if has_stored_error(cb_err_ref) {
            return f64::NAN;
        }
        Python::attach(
            |py| match call_py_with_x_and_args(py, &fun_py, x, &extra_args) {
                Ok(res) => match res.extract::<f64>() {
                    Ok(v) => v,
                    Err(e) => {
                        store_first_error(cb_err_ref, e);
                        f64::NAN
                    }
                },
                Err(e) => {
                    store_first_error(cb_err_ref, e);
                    f64::NAN
                }
            },
        )
    };

    let grad_closure = jac_callable.map(|jac_py| {
        let args_ref = extra_args.clone_ref(py);
        move |x: &[f64]| -> Vec<f64> {
            if has_stored_error(cb_err_ref) {
                return vec![f64::NAN; x.len()];
            }
            Python::attach(
                |py| match call_py_with_x_and_args(py, &jac_py, x, &args_ref) {
                    Ok(res) => match extract_f64_1d(py, &res, "jac(x)") {
                        Ok(v) => v,
                        Err(e) => {
                            store_first_error(cb_err_ref, e);
                            vec![f64::NAN; x.len()]
                        }
                    },
                    Err(e) => {
                        store_first_error(cb_err_ref, e);
                        vec![f64::NAN; x.len()]
                    }
                },
            )
        }
    });

    let hess_closure = hess_callable.map(|hess_py| {
        let args_ref = extra_args.clone_ref(py);
        move |x: &[f64]| -> Vec<Vec<f64>> {
            if has_stored_error(cb_err_ref) {
                return vec![vec![f64::NAN; x.len()]; x.len()];
            }
            Python::attach(
                |py| match call_py_with_x_and_args(py, &hess_py, x, &args_ref) {
                    Ok(res) => match extract_f64_2d(py, &res, "hess(x)") {
                        Ok(m) => m.rows,
                        Err(e) => {
                            store_first_error(cb_err_ref, e);
                            vec![vec![f64::NAN; x.len()]; x.len()]
                        }
                    },
                    Err(e) => {
                        store_first_error(cb_err_ref, e);
                        vec![vec![f64::NAN; x.len()]; x.len()]
                    }
                },
            )
        }
    });

    let hessp_closure = hessp_callable.map(|hessp_py| {
        let args_ref = extra_args.clone_ref(py);
        move |x: &[f64], p: &[f64]| -> Vec<f64> {
            if has_stored_error(cb_err_ref) {
                return vec![f64::NAN; x.len()];
            }
            Python::attach(|py| {
                let x_arr = PyArray1::from_slice(py, x).into_any();
                let p_arr = PyArray1::from_slice(py, p).into_any();
                let args_bound = args_ref.bind(py);
                let mut call_args = Vec::with_capacity(2 + args_bound.len());
                call_args.push(x_arr);
                call_args.push(p_arr);
                for item in args_bound.iter() {
                    call_args.push(item);
                }
                let tuple = match PyTuple::new(py, call_args) {
                    Ok(t) => t,
                    Err(e) => {
                        store_first_error(cb_err_ref, e);
                        return vec![f64::NAN; x.len()];
                    }
                };
                match hessp_py.bind(py).call1(&tuple) {
                    Ok(res) => match extract_f64_1d(py, &res, "hessp(x, p)") {
                        Ok(v) => v,
                        Err(e) => {
                            store_first_error(cb_err_ref, e);
                            vec![f64::NAN; x.len()]
                        }
                    },
                    Err(e) => {
                        store_first_error(cb_err_ref, e);
                        vec![f64::NAN; x.len()]
                    }
                }
            })
        }
    });

    let cb_closure = iter_callback.map(|cb_py| {
        move |x: &[f64]| -> ControlFlow<()> {
            if has_stored_error(cb_err_ref) {
                return ControlFlow::Break(());
            }
            Python::attach(|py| {
                let x_arr = PyArray1::from_slice(py, x);
                match cb_py.bind(py).call1((x_arr,)) {
                    Ok(res) => {
                        if let Ok(stop) = res.extract::<bool>()
                            && stop
                        {
                            return ControlFlow::Break(());
                        }
                        ControlFlow::Continue(())
                    }
                    Err(e) => {
                        store_first_error(cb_err_ref, e);
                        ControlFlow::Break(())
                    }
                }
            })
        }
    });

    let callbacks = MinimizeCallbacks {
        gradient: grad_closure
            .as_ref()
            .map(|g| g as &(dyn Fn(&[f64]) -> Vec<f64> + Sync)),
        hess: hess_closure
            .as_ref()
            .map(|h| h as &(dyn Fn(&[f64]) -> Vec<Vec<f64>> + Sync)),
        hessp: hessp_closure
            .as_ref()
            .map(|hp| hp as &(dyn Fn(&[f64], &[f64]) -> Vec<f64> + Sync)),
        callback: cb_closure
            .as_ref()
            .map(|c| c as &(dyn Fn(&[f64]) -> ControlFlow<()> + Sync)),
    };

    let min_opts = MinimizeOptions {
        method: parsed_method,
        tol,
        maxiter,
        maxfev,
        gradient_eps,
        callbacks,
        bounds: parsed_bounds.as_deref(),
        mode: runtime_mode,
        method_options: method_opts,
        ..MinimizeOptions::default()
    };

    let effective_method = match parsed_method {
        Some(m) => m,
        None => {
            let decision =
                select_minimize_method(OptCaspProblem::from_x0_and_options(&x0_vec, min_opts))
                    .map_err(|e| map_opt_error(py, e))?;
            decision.method
        }
    };

    let (res, core_warnings) =
        py.detach(|| catch_warnings(|| core_minimize(obj_fn, &x0_vec, min_opts)));
    if let Some(py_err) = take_stored_error(&cb_err) {
        return Err(py_err);
    }
    emit_core_warnings(py, core_warnings)?;
    let opt_res = res.map_err(|e| map_opt_error(py, e))?;

    let (status_code, status_name) = status_code_and_name(opt_res.status);
    let dict = PyDict::new(py);
    dict.set_item("x", vec1d_to_pyarray(py, opt_res.x))?;
    match opt_res.fun {
        Some(v) => dict.set_item("fun", v)?,
        None => dict.set_item("fun", py.None())?,
    }
    dict.set_item("success", opt_res.success)?;
    dict.set_item("status", status_code)?;
    dict.set_item("status_name", status_name)?;
    dict.set_item("message", opt_res.message)?;
    dict.set_item("nit", opt_res.nit)?;
    dict.set_item("nfev", opt_res.nfev)?;
    dict.set_item("njev", opt_res.njev)?;
    dict.set_item("nhev", opt_res.nhev)?;
    match opt_res.jac {
        Some(g) => dict.set_item("jac", vec1d_to_pyarray(py, g))?,
        None => dict.set_item("jac", py.None())?,
    }
    dict.set_item("maxcv", opt_res.maxcv)?;
    dict.set_item("method", minimize_method_name(effective_method))?;
    dict.set_item("mode", runtime_mode_name(runtime_mode))?;
    Ok(dict.into_any().unbind())
}

#[pyfunction]
#[pyo3(signature = (x0, has_bounds=false, has_constraints=false, gradient_available=true, hessian_product_available=false))]
pub fn select_method(
    py: Python<'_>,
    x0: &Bound<'_, PyAny>,
    has_bounds: bool,
    has_constraints: bool,
    gradient_available: bool,
    hessian_product_available: bool,
) -> PyResult<Py<PyAny>> {
    let x0_vec = extract_f64_1d(py, x0, "x0")?;
    if x0_vec.is_empty() {
        return Err(PyValueError::new_err("x0 must not be empty"));
    }
    let max_scale = x0_vec
        .iter()
        .map(|v| v.abs().max(1.0))
        .fold(1.0_f64, f64::max);
    let min_scale = x0_vec
        .iter()
        .map(|v| v.abs().max(1.0))
        .fold(f64::INFINITY, f64::min);
    let problem = OptCaspProblem {
        dimension: x0_vec.len(),
        variable_scale_ratio: if min_scale > 0.0 && min_scale.is_finite() {
            (max_scale / min_scale).max(1.0)
        } else {
            1.0
        },
        has_box_bounds: has_bounds,
        has_general_constraints: has_constraints,
        gradient_available,
        hessian_product_available,
    };
    let decision = select_minimize_method(problem).map_err(|e| map_opt_error(py, e))?;
    let dict = PyDict::new(py);
    dict.set_item("method", minimize_method_name(decision.method))?;
    dict.set_item("reason", decision.reason)?;
    dict.set_item("dimension", problem.dimension)?;
    dict.set_item("variable_scale_ratio", problem.variable_scale_ratio)?;
    Ok(dict.into_any().unbind())
}

#[pyfunction]
#[pyo3(signature = (f, args=None, method=None, bracket=None, fprime=None, fprime2=None, x0=None, x1=None, xtol=None, rtol=None, maxiter=None, mode="strict"))]
#[allow(clippy::too_many_arguments)]
pub fn root_scalar(
    py: Python<'_>,
    f: &Bound<'_, PyAny>,
    args: Option<&Bound<'_, PyTuple>>,
    method: Option<&str>,
    bracket: Option<(f64, f64)>,
    fprime: Option<&Bound<'_, PyAny>>,
    fprime2: Option<&Bound<'_, PyAny>>,
    x0: Option<f64>,
    x1: Option<f64>,
    xtol: Option<f64>,
    rtol: Option<f64>,
    maxiter: Option<usize>,
    mode: &str,
) -> PyResult<Py<PyAny>> {
    if !f.is_callable() {
        return Err(PyTypeError::new_err("f must be callable"));
    }
    let runtime_mode = parse_runtime_mode(mode)?;
    let parsed_method = parse_root_method(py, method)?;

    let fprime_py: Option<Py<PyAny>> = match fprime {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) if obj.is_callable() => Some(obj.clone().unbind()),
        Some(_) => return Err(PyTypeError::new_err("fprime must be callable")),
    };
    let fprime2_py: Option<Py<PyAny>> = match fprime2 {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) if obj.is_callable() => Some(obj.clone().unbind()),
        Some(_) => return Err(PyTypeError::new_err("fprime2 must be callable")),
    };

    let mut root_opts = RootOptions {
        method: parsed_method,
        mode: runtime_mode,
        ..RootOptions::default()
    };
    if let Some(v) = xtol {
        root_opts.xtol = v;
    }
    if let Some(v) = rtol {
        root_opts.rtol = v;
    }
    if let Some(v) = maxiter {
        root_opts.maxiter = v;
    }

    let f_py = f.clone().unbind();
    let extra_args: Py<PyTuple> = match args {
        Some(t) => t.clone().unbind(),
        None => PyTuple::empty(py).unbind(),
    };
    let cb_err: Mutex<Option<PyErr>> = Mutex::new(None);

    let eval_f = |x: f64| -> f64 {
        if has_stored_error(&cb_err) {
            return f64::NAN;
        }
        Python::attach(
            |py| match call_py_with_scalar_and_args(py, &f_py, x, &extra_args) {
                Ok(res) => match res.extract::<f64>() {
                    Ok(v) => v,
                    Err(e) => {
                        store_first_error(&cb_err, e);
                        f64::NAN
                    }
                },
                Err(e) => {
                    store_first_error(&cb_err, e);
                    f64::NAN
                }
            },
        )
    };

    let effective_method = parsed_method.or_else(|| {
        if bracket.is_some() {
            Some(RootMethod::Brentq)
        } else if fprime_py.is_some() && fprime2_py.is_some() && x0.is_some() {
            Some(RootMethod::Halley)
        } else if fprime_py.is_some() && x0.is_some() {
            Some(RootMethod::Newton)
        } else if x0.is_some() {
            Some(RootMethod::Secant)
        } else {
            None
        }
    });

    let res = py.detach(|| match effective_method {
        Some(RootMethod::Newton) => {
            let start = match x0 {
                Some(v) => v,
                None => {
                    return Err(fsci_opt::OptError::InvalidArgument {
                        detail: String::from("newton method requires x0"),
                    });
                }
            };
            let fp_py = match fprime_py.as_ref() {
                Some(v) => v,
                None => {
                    return Err(fsci_opt::OptError::InvalidArgument {
                        detail: String::from("newton method requires fprime"),
                    });
                }
            };
            let eval_fp = |x: f64| -> f64 {
                if has_stored_error(&cb_err) {
                    return f64::NAN;
                }
                Python::attach(
                    |py| match call_py_with_scalar_and_args(py, fp_py, x, &extra_args) {
                        Ok(r) => match r.extract::<f64>() {
                            Ok(v) => v,
                            Err(e) => {
                                store_first_error(&cb_err, e);
                                f64::NAN
                            }
                        },
                        Err(e) => {
                            store_first_error(&cb_err, e);
                            f64::NAN
                        }
                    },
                )
            };
            core_newton_scalar(eval_f, eval_fp, start, root_opts)
        }
        Some(RootMethod::Halley) => {
            let start = match x0 {
                Some(v) => v,
                None => {
                    return Err(fsci_opt::OptError::InvalidArgument {
                        detail: String::from("halley method requires x0"),
                    });
                }
            };
            let fp_py = match fprime_py.as_ref() {
                Some(v) => v,
                None => {
                    return Err(fsci_opt::OptError::InvalidArgument {
                        detail: String::from("halley method requires fprime"),
                    });
                }
            };
            let fp2_py = match fprime2_py.as_ref() {
                Some(v) => v,
                None => {
                    return Err(fsci_opt::OptError::InvalidArgument {
                        detail: String::from("halley method requires fprime2"),
                    });
                }
            };
            let eval_fp = |x: f64| -> f64 {
                if has_stored_error(&cb_err) {
                    return f64::NAN;
                }
                Python::attach(
                    |py| match call_py_with_scalar_and_args(py, fp_py, x, &extra_args) {
                        Ok(r) => match r.extract::<f64>() {
                            Ok(v) => v,
                            Err(e) => {
                                store_first_error(&cb_err, e);
                                f64::NAN
                            }
                        },
                        Err(e) => {
                            store_first_error(&cb_err, e);
                            f64::NAN
                        }
                    },
                )
            };
            let eval_fp2 = |x: f64| -> f64 {
                if has_stored_error(&cb_err) {
                    return f64::NAN;
                }
                Python::attach(|py| {
                    match call_py_with_scalar_and_args(py, fp2_py, x, &extra_args) {
                        Ok(r) => match r.extract::<f64>() {
                            Ok(v) => v,
                            Err(e) => {
                                store_first_error(&cb_err, e);
                                f64::NAN
                            }
                        },
                        Err(e) => {
                            store_first_error(&cb_err, e);
                            f64::NAN
                        }
                    }
                })
            };
            core_halley(eval_f, eval_fp, eval_fp2, start, root_opts)
        }
        _ => core_root_scalar(eval_f, bracket, x0, x1, root_opts),
    });

    if let Some(py_err) = take_stored_error(&cb_err) {
        return Err(py_err);
    }
    let root_res = res.map_err(|e| map_opt_error(py, e))?;
    let (status_code, status_name) = status_code_and_name(root_res.status);
    let dict = PyDict::new(py);
    dict.set_item("root", root_res.root)?;
    dict.set_item("converged", root_res.converged)?;
    dict.set_item("flag", root_res.flag)?;
    dict.set_item("iterations", root_res.iterations)?;
    dict.set_item("function_calls", root_res.function_calls)?;
    dict.set_item("method", root_method_name(root_res.method))?;
    dict.set_item("message", root_res.message)?;
    dict.set_item("status", status_code)?;
    dict.set_item("status_name", status_name)?;
    dict.set_item("mode", runtime_mode_name(runtime_mode))?;
    Ok(dict.into_any().unbind())
}

#[pyfunction]
#[pyo3(signature = (f, a, b, args=None, xtol=2e-12, rtol=8.881784197001252e-16, maxiter=100, full_output=false, disp=true, mode="strict"))]
#[allow(clippy::too_many_arguments)]
pub fn brentq(
    py: Python<'_>,
    f: &Bound<'_, PyAny>,
    a: f64,
    b: f64,
    args: Option<&Bound<'_, PyTuple>>,
    xtol: f64,
    rtol: f64,
    maxiter: usize,
    full_output: bool,
    disp: bool,
    mode: &str,
) -> PyResult<Py<PyAny>> {
    if !f.is_callable() {
        return Err(PyTypeError::new_err("f must be callable"));
    }
    let runtime_mode = parse_runtime_mode(mode)?;
    let opts = RootOptions {
        method: Some(RootMethod::Brentq),
        xtol,
        rtol,
        maxiter,
        mode: runtime_mode,
        ..RootOptions::default()
    };
    let f_py = f.clone().unbind();
    let extra_args: Py<PyTuple> = match args {
        Some(t) => t.clone().unbind(),
        None => PyTuple::empty(py).unbind(),
    };
    let cb_err: Mutex<Option<PyErr>> = Mutex::new(None);
    let eval_f = |x: f64| -> f64 {
        if has_stored_error(&cb_err) {
            return f64::NAN;
        }
        Python::attach(
            |py| match call_py_with_scalar_and_args(py, &f_py, x, &extra_args) {
                Ok(res) => match res.extract::<f64>() {
                    Ok(v) => v,
                    Err(e) => {
                        store_first_error(&cb_err, e);
                        f64::NAN
                    }
                },
                Err(e) => {
                    store_first_error(&cb_err, e);
                    f64::NAN
                }
            },
        )
    };
    let res = py.detach(|| core_brentq(eval_f, (a, b), opts));
    if let Some(py_err) = take_stored_error(&cb_err) {
        return Err(py_err);
    }
    let root_res = res.map_err(|e| map_opt_error(py, e))?;
    if !root_res.converged && disp {
        return Err(PyRuntimeError::new_err(format!(
            "Failed to converge after {} iterations: {}",
            root_res.iterations, root_res.message
        )));
    }
    if !full_output {
        return Ok(root_res.root.into_pyobject(py)?.into_any().unbind());
    }
    let (status_code, status_name) = status_code_and_name(root_res.status);
    let dict = PyDict::new(py);
    dict.set_item("root", root_res.root)?;
    dict.set_item("converged", root_res.converged)?;
    dict.set_item("flag", root_res.flag)?;
    dict.set_item("iterations", root_res.iterations)?;
    dict.set_item("function_calls", root_res.function_calls)?;
    dict.set_item("method", root_method_name(root_res.method))?;
    dict.set_item("message", root_res.message)?;
    dict.set_item("status", status_code)?;
    dict.set_item("status_name", status_name)?;
    dict.set_item("mode", runtime_mode_name(runtime_mode))?;
    Ok(PyTuple::new(
        py,
        [root_res.root.into_pyobject(py)?.into_any(), dict.into_any()],
    )?
    .into_any()
    .unbind())
}

#[pyfunction]
#[pyo3(signature = (c, a_ub=None, b_ub=None, a_eq=None, b_eq=None, bounds=None, method="highs", options=None, mode="strict"))]
#[allow(clippy::too_many_arguments)]
pub fn linprog(
    py: Python<'_>,
    c: &Bound<'_, PyAny>,
    a_ub: Option<&Bound<'_, PyAny>>,
    b_ub: Option<&Bound<'_, PyAny>>,
    a_eq: Option<&Bound<'_, PyAny>>,
    b_eq: Option<&Bound<'_, PyAny>>,
    bounds: Option<&Bound<'_, PyAny>>,
    method: &str,
    options: Option<&Bound<'_, PyDict>>,
    mode: &str,
) -> PyResult<Py<PyAny>> {
    let runtime_mode = parse_runtime_mode(mode)?;
    let lp_method = parse_linprog_method(py, method)?;
    let c_vec = extract_f64_1d(py, c, "c")?;
    if c_vec.is_empty() {
        return Err(PyValueError::new_err("c must not be empty"));
    }

    let (a_ub_rows, b_ub_vec) = match (a_ub, b_ub) {
        (None, None) => (Vec::new(), Vec::new()),
        (Some(a), Some(b)) if !a.is_none() && !b.is_none() => (
            extract_f64_2d(py, a, "A_ub")?.rows,
            extract_f64_1d(py, b, "b_ub")?,
        ),
        (Some(a), None) if a.is_none() => (Vec::new(), Vec::new()),
        (None, Some(b)) if b.is_none() => (Vec::new(), Vec::new()),
        (Some(a), Some(b)) if a.is_none() && b.is_none() => (Vec::new(), Vec::new()),
        _ => {
            return Err(PyValueError::new_err(
                "A_ub and b_ub must either both be provided or both be None",
            ));
        }
    };

    let (a_eq_rows, b_eq_vec) = match (a_eq, b_eq) {
        (None, None) => (Vec::new(), Vec::new()),
        (Some(a), Some(b)) if !a.is_none() && !b.is_none() => (
            extract_f64_2d(py, a, "A_eq")?.rows,
            extract_f64_1d(py, b, "b_eq")?,
        ),
        (Some(a), None) if a.is_none() => (Vec::new(), Vec::new()),
        (None, Some(b)) if b.is_none() => (Vec::new(), Vec::new()),
        (Some(a), Some(b)) if a.is_none() && b.is_none() => (Vec::new(), Vec::new()),
        _ => {
            return Err(PyValueError::new_err(
                "A_eq and b_eq must either both be provided or both be None",
            ));
        }
    };

    let parsed_bounds = parse_bounds_list(bounds, c_vec.len())?.unwrap_or_default();

    let mut lp_opts = LinprogOptions {
        method: lp_method,
        ..LinprogOptions::default()
    };
    if let Some(opts) = options {
        for (key_obj, val_obj) in opts.iter() {
            let key: String = key_obj.extract()?;
            match key.as_str() {
                "maxiter" => lp_opts.maxiter = Some(val_obj.extract::<usize>()?),
                "primal_feasibility_tolerance" => {
                    lp_opts.primal_feasibility_tolerance = val_obj.extract::<f64>()?;
                }
                "dual_feasibility_tolerance" => {
                    lp_opts.dual_feasibility_tolerance = val_obj.extract::<f64>()?;
                }
                "ipm_optimality_tolerance" => {
                    lp_opts.ipm_optimality_tolerance = val_obj.extract::<f64>()?;
                }
                "disp" => {
                    let _ = val_obj.extract::<bool>()?;
                }
                unknown => {
                    if runtime_mode == RuntimeMode::Hardened {
                        return Err(unsupported_err(
                            py,
                            format!(
                                "Unknown linprog option '{unknown}' rejected under hardened mode"
                            ),
                        ));
                    }
                    emit_warning(
                        py,
                        "OptimizeWarning",
                        &format!("Unknown solver options: {unknown}"),
                        3,
                    )?;
                }
            }
        }
    }

    let res = core_linprog(
        &c_vec,
        &a_ub_rows,
        &b_ub_vec,
        &a_eq_rows,
        &b_eq_vec,
        &parsed_bounds,
        lp_opts,
    )
    .map_err(|e| map_opt_error(py, e))?;

    let dict = PyDict::new(py);
    let has_sol = !res.x.is_empty();
    if has_sol {
        dict.set_item("x", vec1d_to_pyarray(py, res.x))?;
        dict.set_item("fun", res.fun)?;
        dict.set_item("slack", vec1d_to_pyarray(py, res.slack))?;
        dict.set_item("con", vec1d_to_pyarray(py, res.con))?;
    } else {
        dict.set_item("x", py.None())?;
        dict.set_item("fun", py.None())?;
        dict.set_item("slack", py.None())?;
        dict.set_item("con", py.None())?;
    }
    dict.set_item("success", res.success)?;
    dict.set_item("status", i64::from(res.status))?;
    dict.set_item("message", res.message)?;
    dict.set_item("nit", res.nit)?;
    dict.set_item("crossover_nit", res.crossover_nit)?;
    dict.set_item("mode", runtime_mode_name(runtime_mode))?;

    let sens_to_dict = |residual: Vec<f64>, marginals: Vec<f64>| -> PyResult<Bound<'_, PyDict>> {
        let s = PyDict::new(py);
        if has_sol {
            s.set_item("residual", vec1d_to_pyarray(py, residual))?;
            s.set_item("marginals", vec1d_to_pyarray(py, marginals))?;
        } else {
            s.set_item("residual", py.None())?;
            s.set_item("marginals", py.None())?;
        }
        Ok(s)
    };
    dict.set_item(
        "ineqlin",
        sens_to_dict(res.ineqlin.residual, res.ineqlin.marginals)?,
    )?;
    dict.set_item(
        "eqlin",
        sens_to_dict(res.eqlin.residual, res.eqlin.marginals)?,
    )?;
    dict.set_item(
        "lower",
        sens_to_dict(res.lower.residual, res.lower.marginals)?,
    )?;
    dict.set_item(
        "upper",
        sens_to_dict(res.upper.residual, res.upper.marginals)?,
    )?;

    Ok(dict.into_any().unbind())
}

pub fn register_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "optimize")?;
    m.add_function(wrap_pyfunction!(minimize, &m)?)?;
    m.add_function(wrap_pyfunction!(select_method, &m)?)?;
    m.add_function(wrap_pyfunction!(root_scalar, &m)?)?;
    m.add_function(wrap_pyfunction!(brentq, &m)?)?;
    m.add_function(wrap_pyfunction!(linprog, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
