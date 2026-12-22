//! Linear mixed model with one grouping factor, fitted by ML or REML.
//!
//! Var(y_g) = scale * (I + Z_g Psi Z_g'), with Psi = L L'. The scale and the fixed
//! effects are profiled out and the likelihood is maximised over L. Every quantity
//! comes from per-group cross-products, so an evaluation does not depend on n.
//! Standard errors use the full Hessian in (beta, Psi), as statsmodels does.

use nalgebra::{Cholesky, DMatrix, DVector, Dyn};

type Mat = DMatrix<f64>;

const MAX_ITER: usize = 200;
const GRAD_TOL: f64 = 1e-8;

pub struct Design {
    x: Mat,
    z: Mat,
    groups: Vec<usize>,
    /// Z_g'Z_g
    zz: Vec<Mat>,
    /// Z_g'[X_g | 0]; the last column receives Z_g'y_g
    zx: Vec<Mat>,
    /// [X | 0]'[X | 0]; the last row and column receive the products with y
    xx: Mat,
    /// Degrees of freedom of the profiled likelihood
    dof: f64,
    reml: bool,
}

struct Eval {
    loglik: f64,
    /// A_g = Z'V^-1 Z, and Z'V^-1 [X | y - X beta]
    groups: Vec<(Mat, Mat)>,
    /// X'V^-1 X
    info: Cholesky<f64, Dyn>,
    beta: DVector<f64>,
    /// Residual quadratic form r'V^-1 r
    qf: f64,
}

impl Design {
    pub fn new(x: Mat, mut z: Mat, groups: Vec<usize>, reml: bool) -> Self {
        let (n, p, q) = (x.nrows(), x.ncols(), z.ncols());
        // Unit-RMS columns: only rescales Psi, but the optimizer starts well placed.
        for mut c in z.column_iter_mut() {
            let rms = c.norm() / (n as f64).sqrt();
            if rms > 0.0 {
                c /= rms;
            }
        }
        let n_groups = groups.iter().max().map_or(0, |g| g + 1);
        let mut zz = vec![Mat::zeros(q, q); n_groups];
        let mut zx = vec![Mat::zeros(q, p + 1); n_groups];
        for (i, &g) in groups.iter().enumerate() {
            for a in 0..q {
                for b in 0..q {
                    zz[g][(a, b)] += z[(i, a)] * z[(i, b)];
                }
                for b in 0..p {
                    zx[g][(a, b)] += z[(i, a)] * x[(i, b)];
                }
            }
        }
        let mut xx = Mat::zeros(p + 1, p + 1);
        xx.view_mut((0, 0), (p, p)).copy_from(&x.tr_mul(&x));
        let dof = (if reml { n - p.min(n) } else { n }) as f64;
        Design {
            x,
            z,
            groups,
            zz,
            zx,
            xx,
            dof,
            reml,
        }
    }

    /// Wald z of `beta_col + beta[col]`; `None` if the fit fails, NaN if the
    /// variance estimate is negative.
    pub fn wald_z(&self, y: &[f64], col: usize, beta_col: f64) -> Option<f64> {
        let p = self.x.ncols();
        let y = DVector::from_column_slice(y);
        let (mut xx, mut zx) = (self.xx.clone(), self.zx.clone());
        let xy = self.x.tr_mul(&y);
        xx.view_mut((0, p), (p, 1)).copy_from(&xy);
        xx.view_mut((p, 0), (1, p)).copy_from(&xy.transpose());
        xx[(p, p)] = y.norm_squared();
        for (i, &g) in self.groups.iter().enumerate() {
            for a in 0..self.z.ncols() {
                zx[g][(a, p)] += self.z[(i, a)] * y[i];
            }
        }
        let fit = self.maximise(&xx, &zx)?;
        let var = self.covariance(&fit)?[(col, col)];
        Some((beta_col + fit.beta[col]) / var.sqrt())
    }

    fn eval(&self, l: &Mat, xx: &Mat, zx: &[Mat]) -> Option<Eval> {
        let (p, q) = (self.x.ncols(), l.nrows());
        let mut k = xx.clone();
        let mut logdet = 0.0;
        let mut groups = Vec::with_capacity(zx.len());
        for (s, zxy) in self.zz.iter().zip(zx) {
            let sl = s * l;
            let chol = Cholesky::new(Mat::identity(q, q) + l.tr_mul(&sl))?;
            logdet += log_det(&chol);
            // h'h = L (I + L'SL)^-1 L', the Woodbury correction
            let h = chol.l_dirty().solve_lower_triangular(&l.transpose())?;
            let hs = &h * s;
            let hzxy = &h * zxy;
            k.gemm_tr(-1.0, &hzxy, &hzxy, 1.0);
            groups.push((s - hs.tr_mul(&hs), zxy - hs.tr_mul(&hzxy)));
        }
        let info = Cholesky::new(k.view((0, 0), (p, p)).into_owned())?;
        let xy = k.view((0, p), (p, 1)).column(0).into_owned();
        let beta = info.solve(&xy);
        let qf = k[(p, p)] - xy.dot(&beta);
        if qf <= 0.0 {
            return None;
        }
        for (_, c) in &mut groups {
            let fitted = c.columns(0, p) * &beta;
            let mut last = c.column_mut(p);
            last -= fitted;
        }
        let mut loglik = -0.5 * (logdet + self.dof * qf.ln());
        if self.reml {
            loglik -= 0.5 * log_det(&info);
        }
        loglik.is_finite().then_some(Eval {
            loglik,
            groups,
            info,
            beta,
            qf,
        })
    }

    /// Gradient of the profile log-likelihood in the lower triangle of L.
    fn gradient(&self, l: &Mat, e: &Eval) -> DVector<f64> {
        let (p, q) = (self.x.ncols(), l.nrows());
        let mut g = Mat::zeros(q, q);
        let info_inv = e.info.inverse();
        for (a, c) in &e.groups {
            let r = c.column(p);
            g -= a;
            g.ger(self.dof / e.qf, &r, &r, 1.0);
            if self.reml {
                let cx = c.columns(0, p);
                g += cx * &info_inv * cx.transpose();
            }
        }
        let g = g * l; // dl/dPsi = g/2 and dPsi = dL L' + L dL'
        DVector::from_iterator(q * (q + 1) / 2, lower(q).map(|(i, j)| g[(i, j)]))
    }

    /// BFGS from Psi = I, the statsmodels starting point.
    fn maximise(&self, xx: &Mat, zx: &[Mat]) -> Option<Eval> {
        let q = self.z.ncols();
        let n = self.x.nrows() as f64;
        let unpack = |v: &DVector<f64>| {
            let mut l = Mat::zeros(q, q);
            for (k, (i, j)) in lower(q).enumerate() {
                l[(i, j)] = v[k];
            }
            l
        };
        let m = q * (q + 1) / 2;
        let mut v = DVector::from_iterator(m, lower(q).map(|(i, j)| f64::from(u8::from(i == j))));
        let l = unpack(&v);
        let mut cur = self.eval(&l, xx, zx)?;
        let mut grad = self.gradient(&l, &cur) / n;
        let mut h = Mat::identity(m, m);
        for _ in 0..MAX_ITER {
            if grad.amax() < GRAD_TOL {
                break;
            }
            let mut dir = &h * &grad;
            if dir.dot(&grad) <= 0.0 {
                h = Mat::identity(m, m);
                dir = grad.clone();
            }
            let slope = dir.dot(&grad);
            // Relative standard deviations rarely move by more than a few units.
            let mut step = (2.0 / dir.amax()).min(1.0);
            let next = loop {
                let v_new = &v + &dir * step;
                let l_new = unpack(&v_new);
                if let Some(e) = self.eval(&l_new, xx, zx) {
                    if (e.loglik - cur.loglik) / n >= 1e-4 * step * slope {
                        break Some((v_new, l_new, e));
                    }
                }
                step *= 0.5;
                if step < 1e-12 {
                    break None;
                }
            };
            // No further progress in floating point: keep the current point.
            let Some((v_new, l_new, e)) = next else { break };
            let grad_new = self.gradient(&l_new, &e) / n;
            let s = &v_new - &v;
            let d = &grad - &grad_new;
            let sd = s.dot(&d);
            if sd > 1e-14 * s.norm() * d.norm() {
                let hd = &h * &d;
                let scale = (1.0 + d.dot(&hd) / sd) / sd;
                h += &s * s.transpose() * scale - (&hd * s.transpose() + &s * hd.transpose()) / sd;
            }
            (v, cur, grad) = (v_new, e, grad_new);
        }
        Some(cur)
    }

    /// Inverse of minus the Hessian in (beta, Psi), at the profiled scale.
    fn covariance(&self, e: &Eval) -> Option<Mat> {
        let (p, q) = (self.x.ncols(), self.z.ncols());
        let m = q * (q + 1) / 2;
        // dPsi/dtheta for each free element of Psi
        let basis: Vec<Mat> = lower(q)
            .map(|(i, j)| {
                let mut b = Mat::zeros(q, q);
                b[(i, j)] = 1.0;
                b[(j, i)] = 1.0;
                b
            })
            .collect();
        let mut trace = Mat::zeros(m, m);
        let mut quad = Mat::zeros(m, m);
        let mut score: DVector<f64> = DVector::zeros(m);
        let mut cross: Mat = Mat::zeros(p, m);
        let mut first = vec![Mat::zeros(p, p); m];
        let mut second = vec![Mat::zeros(p, p); m * m];
        for (a, c) in &e.groups {
            let cx = c.columns(0, p).into_owned();
            let r = c.column(p).into_owned();
            let ba: Vec<Mat> = basis.iter().map(|b| b * a).collect();
            let br: Vec<DVector<f64>> = basis.iter().map(|b| b * &r).collect();
            let bx: Vec<Mat> = basis.iter().map(|b| b * &cx).collect();
            for i in 0..m {
                score[i] += r.dot(&br[i]);
                let mut col = cross.column_mut(i);
                col += cx.tr_mul(&br[i]);
                first[i] += cx.tr_mul(&bx[i]);
                for j in 0..m {
                    trace[(i, j)] += (&ba[i] * &ba[j]).trace();
                    quad[(i, j)] += 2.0 * br[i].dot(&(a * &br[j]));
                    if self.reml {
                        second[i * m + j] += bx[i].tr_mul(&(a * &bx[j]));
                    }
                }
            }
        }
        let mut neg = Mat::zeros(p + m, p + m);
        let f = self.dof / e.qf;
        let info = e.info.l();
        neg.view_mut((0, 0), (p, p))
            .copy_from(&(&info * info.transpose() * f));
        neg.view_mut((0, p), (p, m)).copy_from(&(&cross * f));
        neg.view_mut((p, 0), (m, p))
            .copy_from(&(cross.transpose() * f));
        let solved: Vec<Mat> = first.iter().map(|x| e.info.solve(x)).collect();
        for i in 0..m {
            for j in 0..m {
                let mut h =
                    0.5 * trace[(i, j)] - 0.5 * f * (quad[(i, j)] - score[i] * score[j] / e.qf);
                if self.reml {
                    h += 0.5 * (&solved[i] * &solved[j]).trace()
                        - e.info.solve(&second[i * m + j]).trace();
                }
                neg[(p + i, p + j)] = -h;
            }
        }
        neg.try_inverse()
    }
}

fn log_det(c: &Cholesky<f64, Dyn>) -> f64 {
    2.0 * c.l_dirty().diagonal().iter().map(|d| d.ln()).sum::<f64>()
}

/// Row-major (row, column) indices of a lower triangle.
fn lower(q: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..q).flat_map(|i| (0..=i).map(move |j| (i, j)))
}
