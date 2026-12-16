use certified_circuits_core::certificate::{
    Breakdown, Certificate, Method, Problem, Settings, certify_with,
};
use certified_circuits_core::circuit::{Circuit, Observable};
use certified_circuits_core::cost::Cost;
use certified_circuits_core::mps::{Mps, SiteTensor};
use certified_circuits_core::pauli::PauliWord;
use certified_circuits_core::planner::{Budget, Outcome, certify};
use cpu_time::ThreadTime;
use faer::c64;
use numpy::PyReadonlyArray3;
use numpy::{Complex64, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct Request {
    circuit: Circuit,
    observable: Vec<(String, f64)>,
    threshold: f64,
}

#[derive(Serialize)]
struct PlannedReply<'a> {
    #[serde(flatten)]
    outcome: &'a Outcome,
    breakdown: Option<Breakdown>,
    modeled_seconds: f64,
    cpu_seconds: f64,
}

#[derive(Serialize)]
struct FixedReply<'a> {
    #[serde(flatten)]
    certificate: &'a Certificate,
    breakdown: Breakdown,
    modeled_seconds: f64,
    cpu_seconds: f64,
}

fn reject(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn read_state(sites: &[PyReadonlyArray3<'_, Complex64>]) -> PyResult<Mps> {
    let tensors = sites
        .iter()
        .map(|site| {
            let shape = site.shape();
            if shape[1] != 2 {
                return Err(reject("each site tensor must have shape (left, 2, right)"));
            }
            Ok(SiteTensor {
                left: shape[0],
                right: shape[2],
                entries: site
                    .as_array()
                    .iter()
                    .map(|v| c64::new(v.re, v.im))
                    .collect(),
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    Mps::from_tensors(&tensors).map_err(reject)
}

fn read_problem(text: &str, initial: Option<Mps>) -> PyResult<Problem> {
    let request: Request = serde_json::from_str(text).map_err(reject)?;
    let terms = request
        .observable
        .iter()
        .map(|(word, weight)| Ok((PauliWord::parse(word)?, *weight)))
        .collect::<Result<Vec<_>, certified_circuits_core::error::Error>>()
        .map_err(reject)?;
    let observable = Observable::new(terms).map_err(reject)?;
    Problem::new(request.circuit, observable, initial, request.threshold).map_err(reject)
}

fn read_problems(
    requests: &[String],
    initial_states: Option<Vec<Vec<PyReadonlyArray3<'_, Complex64>>>>,
) -> PyResult<Vec<Problem>> {
    let states: Vec<Option<Mps>> = match initial_states {
        None => vec![None; requests.len()],
        Some(states) if states.len() == requests.len() => states
            .iter()
            .map(|sites| read_state(sites).map(Some))
            .collect::<PyResult<_>>()?,
        Some(_) => return Err(reject("one initial state is needed per circuit")),
    };
    requests
        .iter()
        .zip(states)
        .map(|(text, initial)| read_problem(text, initial))
        .collect()
}

fn run_all<T, F>(
    python: Python<'_>,
    problems: &[Problem],
    workers: usize,
    solve: F,
) -> PyResult<Vec<T>>
where
    T: Send,
    F: Fn(&Problem) -> Result<T, String> + Sync + Send,
{
    python.detach(|| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .map_err(reject)?;
        pool.install(|| {
            problems
                .par_iter()
                .with_max_len(1)
                .map(&solve)
                .collect::<Result<Vec<T>, String>>()
        })
        .map_err(reject)
    })
}

#[pyfunction]
#[pyo3(signature = (requests, budget, workers, initial_states=None))]
fn certify_many(
    python: Python<'_>,
    requests: Vec<String>,
    budget: &str,
    workers: usize,
    initial_states: Option<Vec<Vec<PyReadonlyArray3<'_, Complex64>>>>,
) -> PyResult<Vec<String>> {
    let budget: Budget = serde_json::from_str(budget).map_err(reject)?;
    let problems = read_problems(&requests, initial_states)?;
    run_all(python, &problems, workers, |problem| {
        let started = ThreadTime::now();
        let outcome = certify(problem, budget).map_err(|e| e.to_string())?;
        serde_json::to_string(&PlannedReply {
            breakdown: outcome.best.as_ref().map(Certificate::breakdown),
            modeled_seconds: outcome.cost.seconds(),
            cpu_seconds: started.elapsed().as_secs_f64(),
            outcome: &outcome,
        })
        .map_err(|e| e.to_string())
    })
}

#[pyfunction]
#[pyo3(signature = (requests, settings, method, workers, initial_states=None))]
fn certify_fixed(
    python: Python<'_>,
    requests: Vec<String>,
    settings: &str,
    method: &str,
    workers: usize,
    initial_states: Option<Vec<Vec<PyReadonlyArray3<'_, Complex64>>>>,
) -> PyResult<Vec<String>> {
    let settings: Settings = serde_json::from_str(settings).map_err(reject)?;
    let method: Method =
        serde_json::from_value(serde_json::Value::String(method.to_owned())).map_err(reject)?;
    let problems = read_problems(&requests, initial_states)?;
    run_all(python, &problems, workers, |problem| {
        let started = ThreadTime::now();
        let certificate = certify_with(problem, settings, method).map_err(|e| e.to_string())?;
        serde_json::to_string(&FixedReply {
            breakdown: certificate.breakdown(),
            modeled_seconds: certificate.cost.seconds(),
            cpu_seconds: started.elapsed().as_secs_f64(),
            certificate: &certificate,
        })
        .map_err(|e| e.to_string())
    })
}

#[pyfunction]
fn verify_certificate(text: &str) -> PyResult<()> {
    let certificate: Certificate = serde_json::from_str(text).map_err(reject)?;
    certificate.verify().map_err(reject)
}

#[pyfunction]
fn modeled_seconds(cost: &str) -> PyResult<f64> {
    let cost: Cost = serde_json::from_str(cost).map_err(reject)?;
    Ok(cost.seconds())
}

#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(certify_many, module)?)?;
    module.add_function(wrap_pyfunction!(certify_fixed, module)?)?;
    module.add_function(wrap_pyfunction!(verify_certificate, module)?)?;
    module.add_function(wrap_pyfunction!(modeled_seconds, module)?)?;
    Ok(())
}
