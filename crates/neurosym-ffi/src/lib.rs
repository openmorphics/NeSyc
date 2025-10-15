use numpy::{PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

#[pyfunction]
fn lse(x: PyReadonlyArray1<f32>, tau: f32) -> PyResult<f32> {
    let slice = x.as_slice()?;
    Ok(neurosym_core::lse(slice, tau))
}

#[pyfunction]
fn compose_binary_dense_prob_or_py<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f32>,
    b: PyReadonlyArray2<'py, f32>,
) -> PyResult<Py<PyArray2<f32>>> {
    let a_shape = a.shape();
    let b_shape = b.shape();
    if a_shape.len() != 2 || b_shape.len() != 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Expected 2D arrays; got a.shape={:?}, b.shape={:?}",
            a_shape, b_shape
        )));
    }
    let x = a_shape[0];
    let z = a_shape[1];
    let z2 = b_shape[0];
    let y = b_shape[1];
    if z != z2 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Join dimension mismatch: a is [X={}, Z={}], b is [Z'={}, Y={}]",
            x, z, z2, y
        )));
    }

    let a_vec: Vec<f32> = match a.as_slice() {
        Ok(s) => s.to_vec(),
        Err(_) => a.as_array().to_owned().into_raw_vec(),
    };
    let b_vec: Vec<f32> = match b.as_slice() {
        Ok(s) => s.to_vec(),
        Err(_) => b.as_array().to_owned().into_raw_vec(),
    };

    let out = neurosym_core::compose_binary_dense_prob_or(&a_vec, x, z, &b_vec, y);
    // Build PyArray and copy data (row-major). Using explicit copy for broad numpy crate compatibility.
    let out_arr = unsafe { PyArray2::<f32>::new(py, [x, y], false) };
    unsafe {
        out_arr.as_slice_mut().unwrap().copy_from_slice(&out);
    }
    Ok(out_arr.to_owned())
}

#[pyfunction]
fn compose_binary_sparse_prob_or_py<'py>(
    py: Python<'py>,
    r_rows: PyReadonlyArray1<'py, usize>,
    r_cols: PyReadonlyArray1<'py, usize>,
    r_vals: PyReadonlyArray1<'py, f32>,
    x: usize,
    z: usize,
    s_rows: PyReadonlyArray1<'py, usize>,
    s_cols: PyReadonlyArray1<'py, usize>,
    s_vals: PyReadonlyArray1<'py, f32>,
    y: usize,
) -> PyResult<Py<PyArray2<f32>>> {
    let r_rows_v: Vec<usize> = match r_rows.as_slice() {
        Ok(s) => s.to_vec(),
        Err(_) => r_rows.as_array().to_owned().to_vec(),
    };
    let r_cols_v: Vec<usize> = match r_cols.as_slice() {
        Ok(s) => s.to_vec(),
        Err(_) => r_cols.as_array().to_owned().to_vec(),
    };
    let r_vals_v: Vec<f32> = match r_vals.as_slice() {
        Ok(s) => s.to_vec(),
        Err(_) => r_vals.as_array().to_owned().to_vec(),
    };

    let s_rows_v: Vec<usize> = match s_rows.as_slice() {
        Ok(s) => s.to_vec(),
        Err(_) => s_rows.as_array().to_owned().to_vec(),
    };
    let s_cols_v: Vec<usize> = match s_cols.as_slice() {
        Ok(s) => s.to_vec(),
        Err(_) => s_cols.as_array().to_owned().to_vec(),
    };
    let s_vals_v: Vec<f32> = match s_vals.as_slice() {
        Ok(s) => s.to_vec(),
        Err(_) => s_vals.as_array().to_owned().to_vec(),
    };

    let out = neurosym_core::compose_binary_sparse_prob_or(
        &r_rows_v, &r_cols_v, &r_vals_v, x, z, &s_rows_v, &s_cols_v, &s_vals_v, y,
    );
    let out_arr = unsafe { PyArray2::<f32>::new(py, [x, y], false) };
    unsafe {
        out_arr.as_slice_mut().unwrap().copy_from_slice(&out);
    }
    Ok(out_arr.to_owned())
}

#[pymodule]
fn neurosym_rust(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(lse, m)?)?;
    m.add_function(wrap_pyfunction!(compose_binary_dense_prob_or_py, m)?)?;
    m.add_function(wrap_pyfunction!(compose_binary_sparse_prob_or_py, m)?)?;
    Ok(())
}
