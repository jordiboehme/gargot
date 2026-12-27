//! A matrix times several vectors at once. The weights of the networks are
//! larger than the fast memory of a processor, so most of the time goes into
//! reading them. Rows that go through together share that.
//!
//! Learning needs the same product also with the matrix turned, and the sum
//! of many outer products. On macOS Accelerate does these much faster.
//! Writing never uses it: there a row must not depend on the rows beside it.
//!
//! This is the only file with `unsafe` code.

use std::sync::OnceLock;

use crate::model::Tensor;

/// The outputs worked on at once. Rows of a panel are this long.
const WIDE: usize = 16;

/// A block of the weights: for every input its weight to `WIDE` outputs.
type Panel = [[f32; WIDE]];

/// How the numbers are multiplied. All ways give nearly the same sums, and
/// each one always gives exactly the same.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Way {
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    Plain,
}

impl Way {
    /// The ways this processor knows, the fastest first.
    fn all() -> Vec<Way> {
        let ways = [
            #[cfg(target_arch = "aarch64")]
            Way::Neon,
            #[cfg(target_arch = "x86_64")]
            Way::Avx2,
            Way::Plain,
        ];
        ways.into_iter().filter(|w| w.is_known()).collect()
    }

    fn best() -> Way {
        static BEST: OnceLock<Way> = OnceLock::new();
        *BEST.get_or_init(|| Way::all()[0])
    }

    fn is_known(self) -> bool {
        match self {
            #[cfg(target_arch = "aarch64")]
            Way::Neon => std::arch::is_aarch64_feature_detected!("neon"),
            #[cfg(target_arch = "x86_64")]
            Way::Avx2 => is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
            Way::Plain => true,
        }
    }
}

/// A matrix, laid out for [`Panels::add_product`].
pub(crate) struct Panels {
    outputs: usize,
    cols: usize,
    /// One panel after the other. The last one is filled up with zeros.
    data: Vec<[f32; WIDE]>,
}

impl Panels {
    pub(crate) fn new(w: &Tensor) -> Panels {
        let mut data = vec![[0.0; WIDE]; w.rows.div_ceil(WIDE) * w.cols];
        for (o, row) in w.data.chunks_exact(w.cols).enumerate() {
            for (i, v) in row.iter().enumerate() {
                data[o / WIDE * w.cols + i][o % WIDE] = *v;
            }
        }
        Panels {
            outputs: w.rows,
            cols: w.cols,
            data,
        }
    }

    /// The matrix with its columns as rows: adds `x * w` instead of `w * x`.
    #[cfg(all(feature = "train", any(test, not(target_os = "macos"))))]
    pub(crate) fn turned(w: &Tensor) -> Panels {
        Panels::new(&turned(w))
    }

    /// The numbers of the matrix, row by row.
    pub(crate) fn numbers(&self) -> Vec<f32> {
        let number = |o: usize, i: usize| self.data[o / WIDE * self.cols + i][o % WIDE];
        (0..self.outputs)
            .flat_map(|o| (0..self.cols).map(move |i| number(o, i)))
            .collect()
    }

    /// Adds the matrix times each of the `rows` vectors in `x` to the same
    /// row of `y`. A row gets the same numbers whatever is beside it.
    pub(crate) fn add_product(&self, rows: usize, x: &[f32], y: &mut [f32]) {
        self.add_product_by(Way::best(), rows, x, y);
    }

    fn add_product_by(&self, way: Way, rows: usize, x: &[f32], y: &mut [f32]) {
        assert!(
            x.len() == rows * self.cols && y.len() == rows * self.outputs,
            "the sizes do not fit"
        );
        assert!(way.is_known(), "this processor cannot do it");
        let mut row = 0;
        while row < rows {
            let step = (rows - row).min(4);
            match step {
                4 => self.add_rows::<4, 1>(way, row, x, y),
                3 => self.add_rows::<3, 1>(way, row, x, y),
                2 => self.add_rows::<2, 2>(way, row, x, y),
                _ => self.add_rows::<1, 4>(way, row, x, y),
            }
            row += step;
        }
    }

    /// The `N` rows from `row` on, `P` panels at once. A processor starts
    /// several multiplications before the first is done, so there must be
    /// enough sums that do not wait for each other.
    fn add_rows<const N: usize, const P: usize>(
        &self,
        way: Way,
        row: usize,
        x: &[f32],
        y: &mut [f32],
    ) {
        let size = self.cols;
        let rows: [&[f32]; N] = std::array::from_fn(|r| &x[(row + r) * size..][..size]);
        let count = self.data.len() / size;
        let panel = |p: usize| &self.data[p * size..][..size];
        let mut p = 0;
        while p + P <= count {
            let sums = products::<N, P>(way, std::array::from_fn(|i| panel(p + i)), rows);
            self.add_sums(row, p, &sums, y);
            p += P;
        }
        for p in p..count {
            let sums = products::<N, 1>(way, [panel(p)], rows);
            self.add_sums(row, p, &sums, y);
        }
    }

    /// Adds the sums of `N` rows and `P` panels to their place in `y`.
    fn add_sums<const N: usize, const P: usize>(
        &self,
        row: usize,
        panel: usize,
        sums: &[[[f32; WIDE]; P]; N],
        y: &mut [f32],
    ) {
        for (r, sums) in sums.iter().enumerate() {
            let y = &mut y[(row + r) * self.outputs..][..self.outputs];
            // The last panel can be wider than what is left of the row.
            for (y, sum) in y[panel * WIDE..].iter_mut().zip(sums.as_flattened()) {
                *y += sum;
            }
        }
    }
}

/// A matrix as learning uses it, for many rows at once.
#[cfg(feature = "train")]
pub(crate) struct Factor {
    /// The matrix turned, so that the inputs are its rows.
    #[cfg(target_os = "macos")]
    turned: Tensor,
    #[cfg(not(target_os = "macos"))]
    panels: Panels,
}

#[cfg(feature = "train")]
impl Factor {
    /// For `y += w * x`.
    pub(crate) fn new(w: &Tensor) -> Factor {
        Factor {
            #[cfg(target_os = "macos")]
            turned: turned(w),
            #[cfg(not(target_os = "macos"))]
            panels: Panels::new(w),
        }
    }

    /// For `y += x * w`.
    pub(crate) fn turned(w: &Tensor) -> Factor {
        Factor {
            #[cfg(target_os = "macos")]
            turned: w.clone(),
            #[cfg(not(target_os = "macos"))]
            panels: Panels::turned(w),
        }
    }

    /// Adds the product with each of the `rows` vectors in `x` to the same
    /// row of `y`.
    pub(crate) fn add_product(&self, rows: usize, x: &[f32], y: &mut [f32]) {
        #[cfg(target_os = "macos")]
        accelerate::add_product(&self.turned, rows, x, y);
        #[cfg(not(target_os = "macos"))]
        self.panels.add_product(rows, x, y);
    }
}

/// Adds for each of the `rows` in `d` and `x` every number of `d` times every
/// number of `x` to `g`, which has a row for each number of `d`.
#[cfg(feature = "train")]
pub(crate) fn add_outer(d: &[f32], x: &[f32], rows: usize, g: &mut Tensor) {
    #[cfg(target_os = "macos")]
    accelerate::add_outer(d, x, rows, g);
    #[cfg(not(target_os = "macos"))]
    add_outer_by_panels(d, x, rows, g);
}

/// The outer products as one matrix product: `x` turned is the matrix, and
/// each column of `d` is a vector.
#[cfg(all(feature = "train", any(test, not(target_os = "macos"))))]
fn add_outer_by_panels(d: &[f32], x: &[f32], rows: usize, g: &mut Tensor) {
    /// So many rows of a panel stay in the fastest memory.
    const TOGETHER: usize = 256;
    assert!(
        d.len() == rows * g.rows && x.len() == rows * g.cols,
        "the sizes do not fit"
    );
    let parts = d.chunks(TOGETHER * g.rows).zip(x.chunks(TOGETHER * g.cols));
    for (d, x) in parts {
        let part = |cols: usize, data: &[f32]| Tensor {
            rows: data.len() / cols,
            cols,
            data: data.to_vec(),
        };
        let columns = turned(&part(g.rows, d));
        Panels::turned(&part(g.cols, x)).add_product(g.rows, &columns.data, &mut g.data);
    }
}

/// `w` with its columns as rows.
#[cfg(feature = "train")]
fn turned(w: &Tensor) -> Tensor {
    let column = |i: usize| w.data.iter().skip(i).step_by(w.cols);
    Tensor {
        rows: w.cols,
        cols: w.rows,
        data: (0..w.cols).flat_map(column).copied().collect(),
    }
}

/// The matrix product of Apple's Accelerate.
#[cfg(all(target_os = "macos", feature = "train"))]
mod accelerate {
    use super::Tensor;

    /// The values of `CBLAS_ORDER` and `CBLAS_TRANSPOSE` in `cblas.h`.
    const ROW_MAJOR: i32 = 101;
    const AS_IT_IS: i32 = 111;
    const TURNED: i32 = 112;

    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        /// `c = alpha * a * b + beta * c`, where the product has `m` rows and
        /// `n` columns, and `k` numbers go into each sum. `lda`, `ldb` and
        /// `ldc` say how far the rows of a matrix are apart.
        fn cblas_sgemm(
            order: i32,
            turn_a: i32,
            turn_b: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }

    fn int(n: usize) -> i32 {
        i32::try_from(n).expect("no matrix is that large")
    }

    /// `y += x * w` for each of the `rows` in `x`.
    pub(super) fn add_product(w: &Tensor, rows: usize, x: &[f32], y: &mut [f32]) {
        assert!(
            x.len() == rows * w.rows && y.len() == rows * w.cols && w.data.len() == w.rows * w.cols,
            "the sizes do not fit"
        );
        if rows == 0 {
            return;
        }
        let (m, n, k) = (int(rows), int(w.cols), int(w.rows));
        // SAFETY: `x` has m rows of k numbers, `w` k rows of n and `y` m rows
        // of n, as checked above. `y` is borrowed alone, so nothing overlaps.
        unsafe {
            cblas_sgemm(
                ROW_MAJOR,
                AS_IT_IS,
                AS_IT_IS,
                m,
                n,
                k,
                1.0,
                x.as_ptr(),
                k,
                w.data.as_ptr(),
                n,
                1.0,
                y.as_mut_ptr(),
                n,
            );
        }
    }

    /// `g += d * x` with `d` turned, both with `rows` rows.
    pub(super) fn add_outer(d: &[f32], x: &[f32], rows: usize, g: &mut Tensor) {
        assert!(
            d.len() == rows * g.rows && x.len() == rows * g.cols && g.data.len() == g.rows * g.cols,
            "the sizes do not fit"
        );
        if rows == 0 {
            return;
        }
        let (m, n, k) = (int(g.rows), int(g.cols), int(rows));
        // SAFETY: `d` has k rows of m numbers, `x` k rows of n and `g` m rows
        // of n, as checked above. `g` is borrowed alone, so nothing overlaps.
        unsafe {
            cblas_sgemm(
                ROW_MAJOR,
                TURNED,
                AS_IT_IS,
                m,
                n,
                k,
                1.0,
                d.as_ptr(),
                m,
                x.as_ptr(),
                n,
                1.0,
                g.data.as_mut_ptr(),
                n,
            );
        }
    }
}

/// Every panel times every row. All must have the same length.
fn products<const N: usize, const P: usize>(
    way: Way,
    panels: [&Panel; P],
    rows: [&[f32]; N],
) -> [[[f32; WIDE]; P]; N] {
    let size = panels[0].len();
    assert!(panels.iter().all(|p| p.len() == size) && rows.iter().all(|r| r.len() == size));
    match way {
        // SAFETY: the lengths were checked here, and `add_product_by` checked
        // that the processor knows NEON.
        #[cfg(target_arch = "aarch64")]
        Way::Neon => unsafe { neon(panels, rows) },
        // SAFETY: the same for AVX2 and FMA.
        #[cfg(target_arch = "x86_64")]
        Way::Avx2 => unsafe { avx2(panels, rows) },
        Way::Plain => rows.map(|row| panels.map(|panel| plain(panel, row))),
    }
}

/// Without `mul_add`: where the processor cannot do it, that is a slow call.
fn plain(panel: &Panel, x: &[f32]) -> [f32; WIDE] {
    let mut sums = [0.0; WIDE];
    for (weights, x) in panel.iter().zip(x) {
        for (sum, weight) in sums.iter_mut().zip(weights) {
            *sum += x * weight;
        }
    }
    sums
}

/// # Safety
/// The processor must know NEON, and all panels and rows must have the same
/// length.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon<const N: usize, const P: usize>(
    panels: [&Panel; P],
    x: [&[f32]; N],
) -> [[[f32; WIDE]; P]; N] {
    use std::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vld1q_f32, vst1q_f32};
    let mut sums = [[[vdupq_n_f32(0.0); 4]; P]; N];
    for i in 0..panels[0].len() {
        // SAFETY: `i` is below the length of all rows.
        let x: [_; N] = std::array::from_fn(|r| vdupq_n_f32(unsafe { *x[r].get_unchecked(i) }));
        for p in 0..P {
            // SAFETY: `i` is below the length of all panels.
            let weights = unsafe { panels[p].get_unchecked(i) }.as_ptr();
            // SAFETY: 4 times 4 numbers are the 16 of these weights.
            let weights: [_; 4] = std::array::from_fn(|k| unsafe { vld1q_f32(weights.add(4 * k)) });
            for (sums, x) in sums.iter_mut().zip(&x) {
                for (sum, weights) in sums[p].iter_mut().zip(&weights) {
                    *sum = vfmaq_f32(*sum, *weights, *x);
                }
            }
        }
    }
    let mut out = [[[0.0; WIDE]; P]; N];
    for (out, sums) in out.as_flattened_mut().iter_mut().zip(sums.as_flattened()) {
        for (out, sum) in out.as_chunks_mut::<4>().0.iter_mut().zip(sums) {
            // SAFETY: `out` has room for 4 numbers.
            unsafe { vst1q_f32(out.as_mut_ptr(), *sum) };
        }
    }
    out
}

/// # Safety
/// The processor must know AVX2 and FMA, and all panels and rows must have
/// the same length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2<const N: usize, const P: usize>(
    panels: [&Panel; P],
    x: [&[f32]; N],
) -> [[[f32; WIDE]; P]; N] {
    use std::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };
    let mut sums = [[[_mm256_setzero_ps(); 2]; P]; N];
    for i in 0..panels[0].len() {
        // SAFETY: `i` is below the length of all rows.
        let x: [_; N] = std::array::from_fn(|r| _mm256_set1_ps(unsafe { *x[r].get_unchecked(i) }));
        for p in 0..P {
            // SAFETY: `i` is below the length of all panels.
            let weights = unsafe { panels[p].get_unchecked(i) }.as_ptr();
            // SAFETY: 2 times 8 numbers are the 16 of these weights.
            let weights: [_; 2] =
                std::array::from_fn(|k| unsafe { _mm256_loadu_ps(weights.add(8 * k)) });
            for (sums, x) in sums.iter_mut().zip(&x) {
                for (sum, weights) in sums[p].iter_mut().zip(&weights) {
                    *sum = _mm256_fmadd_ps(*weights, *x, *sum);
                }
            }
        }
    }
    let mut out = [[[0.0; WIDE]; P]; N];
    for (out, sums) in out.as_flattened_mut().iter_mut().zip(sums.as_flattened()) {
        for (out, sum) in out.as_chunks_mut::<8>().0.iter_mut().zip(sums) {
            // SAFETY: `out` has room for 8 numbers.
            unsafe { _mm256_storeu_ps(out.as_mut_ptr(), *sum) };
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::Rng;

    fn numbers(rng: &mut Rng, n: usize) -> Vec<f32> {
        (0..n).map(|_| rng.normal() as f32).collect()
    }

    /// A matrix, `rows` vectors, and what is there before.
    fn case(outputs: usize, cols: usize, rows: usize) -> (Tensor, Vec<f32>, Vec<f32>) {
        let mut rng = Rng::new((outputs * 1000 + cols * 10 + rows) as u64);
        let w = Tensor {
            rows: outputs,
            cols,
            data: numbers(&mut rng, outputs * cols),
        };
        let x = numbers(&mut rng, rows * cols);
        let y = numbers(&mut rng, rows * outputs);
        (w, x, y)
    }

    fn gives_the_product(way: Way) {
        for outputs in [1, 15, 16, 17, 40, 70, 130] {
            for cols in [1, 3, 33] {
                for rows in [1, 2, 3, 4, 5, 9] {
                    let (w, x, start) = case(outputs, cols, rows);
                    let mut y = start.clone();
                    Panels::new(&w).add_product_by(way, rows, &x, &mut y);
                    for r in 0..rows {
                        for o in 0..outputs {
                            let sum: f32 = (0..cols)
                                .map(|i| w.data[o * cols + i] * x[r * cols + i])
                                .sum();
                            let off = y[r * outputs + o] - start[r * outputs + o] - sum;
                            assert!(off.abs() < 1e-4, "{way:?} {outputs} {cols} {rows}: {off}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn every_way_gives_the_product() {
        assert!(Way::all().contains(&Way::best()));
        for way in Way::all() {
            gives_the_product(way);
        }
    }

    #[test]
    fn a_processor_without_vectors_still_works() {
        gives_the_product(Way::Plain);
    }

    #[test]
    fn the_numbers_come_back_in_their_order() {
        for (outputs, cols) in [(1, 1), (15, 3), (16, 1), (17, 3), (40, 33)] {
            let (w, _, _) = case(outputs, cols, 1);
            assert_eq!(Panels::new(&w).numbers(), w.data, "{outputs} {cols}");
        }
    }

    /// The machines of the CI all know them. Else nobody would see that the
    /// slow way runs, or that the fast one was never tested.
    #[test]
    fn the_ci_tests_the_fast_way() {
        if std::env::var_os("GARGOT_FAST").is_some() {
            assert_ne!(Way::best(), Way::Plain);
        }
    }

    #[test]
    fn rows_do_not_change_each_other() {
        let (outputs, cols, rows) = (100, 33, 10);
        let (w, x, start) = case(outputs, cols, rows);
        let panels = Panels::new(&w);
        for way in Way::all() {
            let mut together = start.clone();
            panels.add_product_by(way, rows, &x, &mut together);
            let mut alone = start.clone();
            for (x, y) in x.chunks(cols).zip(alone.chunks_mut(outputs)) {
                panels.add_product_by(way, 1, x, y);
            }
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&together), bits(&alone), "{way:?}");
        }
    }

    #[cfg(feature = "train")]
    fn assert_near(a: &[f32], b: &[f32], what: &str) {
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() < 2e-4, "{what}: {a} {b}");
        }
    }

    /// The own way and the one learning takes here, which is Accelerate on
    /// macOS, against plain sums.
    #[test]
    #[cfg(feature = "train")]
    fn learning_gets_the_product_both_ways_round() {
        for (outputs, cols, rows) in [(1, 1, 1), (17, 33, 1), (40, 3, 5), (130, 70, 9)] {
            let what = format!("{outputs} {cols} {rows}");
            let (w, x, start) = case(outputs, cols, rows);
            let mut ahead = start.clone();
            let mut back = x.clone();
            for r in 0..rows {
                for o in 0..outputs {
                    for i in 0..cols {
                        let weight = w.data[o * cols + i];
                        ahead[r * outputs + o] += weight * x[r * cols + i];
                        back[r * cols + i] += weight * start[r * outputs + o];
                    }
                }
            }
            let mut y = start.clone();
            Factor::new(&w).add_product(rows, &x, &mut y);
            assert_near(&y, &ahead, &what);
            let mut y = x.clone();
            Factor::turned(&w).add_product(rows, &start, &mut y);
            assert_near(&y, &back, &what);
            let mut y = x.clone();
            Panels::turned(&w).add_product(rows, &start, &mut y);
            assert_near(&y, &back, &what);
        }
    }

    #[test]
    #[cfg(feature = "train")]
    fn outer_products_add_up_both_ways() {
        // 600 rows do not go through at once.
        for (outputs, cols, rows) in [(1, 1, 1), (17, 33, 2), (40, 3, 600)] {
            let (g, x, d) = case(outputs, cols, rows);
            let mut expected = g.data.clone();
            for (d, x) in d.chunks(outputs).zip(x.chunks(cols)) {
                for (o, d) in d.iter().enumerate() {
                    for (i, x) in x.iter().enumerate() {
                        expected[o * cols + i] += d * x;
                    }
                }
            }
            for way in [add_outer, add_outer_by_panels] {
                let mut g = g.clone();
                way(&d, &x, rows, &mut g);
                assert_near(&g.data, &expected, &format!("{outputs} {cols} {rows}"));
            }
        }
    }

    #[test]
    #[cfg(feature = "train")]
    fn learning_refuses_wrong_sizes_and_takes_no_rows() {
        let (w, x, y) = case(17, 3, 2);
        let refuses =
            |f: &dyn Fn()| std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err();
        assert!(refuses(&|| Factor::new(&w).add_product(
            2,
            &x[1..],
            &mut y.clone()
        )));
        assert!(refuses(&|| Factor::new(&w).add_product(
            2,
            &x,
            &mut y.clone()[1..]
        )));
        for way in [add_outer, add_outer_by_panels] {
            assert!(refuses(&|| way(&y[1..], &x, 2, &mut w.clone())));
            assert!(refuses(&|| way(&y, &x[1..], 2, &mut w.clone())));
            let mut g = w.clone();
            way(&[], &[], 0, &mut g);
            assert_eq!(g.data, w.data);
        }
        Factor::new(&w).add_product(0, &[], &mut []);
    }

    #[test]
    #[should_panic(expected = "sizes")]
    fn a_short_result_is_refused() {
        let (w, x, mut y) = case(17, 3, 2);
        y.pop();
        Panels::new(&w).add_product(2, &x, &mut y);
    }

    #[test]
    #[should_panic(expected = "sizes")]
    fn a_short_input_is_refused() {
        let (w, x, mut y) = case(17, 3, 2);
        Panels::new(&w).add_product(2, &x[1..], &mut y);
    }
}
