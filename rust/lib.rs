//! Fast refits for `power_sim`: Python bindings and threading.

mod lmm;

use nalgebra::DMatrix;
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Fit one mixed model per row of `errors` and return the Wald z of column `col`.
///
/// `errors` holds the responses minus `x @ beta`, which keeps the arithmetic
/// accurate whatever the mean of the response; `beta_col` is added back to the
/// estimate. A `None` marks a failed fit.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn wald_z(
    py: Python<'_>,
    x: PyReadonlyArray2<'_, f64>,
    z: PyReadonlyArray2<'_, f64>,
    groups: PyReadonlyArray1<'_, i64>,
    errors: PyReadonlyArray2<'_, f64>,
    reml: bool,
    col: usize,
    beta_col: f64,
) -> PyResult<Vec<Option<f64>>> {
    let (x, z, groups, errors) = (
        x.as_array(),
        z.as_array(),
        groups.as_array(),
        errors.as_array(),
    );
    let n = x.nrows();
    if z.nrows() != n || groups.len() != n || errors.ncols() != n || col >= x.ncols() {
        return Err(PyValueError::new_err("inconsistent array shapes"));
    }
    if n == 0 || groups.iter().any(|&g| g < 0 || g >= n as i64) {
        return Err(PyValueError::new_err("group codes must be in 0..n"));
    }
    let x = DMatrix::from_fn(n, x.ncols(), |i, j| x[[i, j]]);
    let z = DMatrix::from_fn(n, z.ncols(), |i, j| z[[i, j]]);
    let groups: Vec<usize> = groups.iter().map(|&g| g as usize).collect();
    let sims: Vec<Vec<f64>> = errors.outer_iter().map(|row| row.to_vec()).collect();

    Ok(py.detach(|| {
        let design = lmm::Design::new(x, z, groups, reml);
        let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
        let size = sims.len().div_ceil(threads).max(1);
        // Scoped threads rather than a global pool, which would not survive a fork.
        std::thread::scope(|scope| {
            let workers: Vec<_> = sims
                .chunks(size)
                .map(|chunk| {
                    let design = &design;
                    scope.spawn(move || -> Vec<Option<f64>> {
                        chunk
                            .iter()
                            .map(|e| design.wald_z(e, col, beta_col))
                            .collect()
                    })
                })
                .collect();
            workers
                .into_iter()
                .flat_map(|w| w.join().expect("worker panicked"))
                .collect()
        })
    }))
}

#[pymodule]
fn _engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(wald_z, m)?)
}
