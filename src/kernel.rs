//! A matrix times several vectors at once. The weights of the networks are
//! larger than the fast memory of a processor, so most of the time goes into
//! reading them. Rows that go through together share that.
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
        for (p, panel) in self.data.chunks_exact(self.cols).enumerate() {
            let mut first = 0;
            while first < rows {
                let step = (rows - first).min(4);
                let at = (first, p * WIDE);
                match step {
                    4 => self.add_rows::<4>(way, panel, x, y, at),
                    3 => self.add_rows::<3>(way, panel, x, y, at),
                    2 => self.add_rows::<2>(way, panel, x, y, at),
                    _ => self.add_rows::<1>(way, panel, x, y, at),
                }
                first += step;
            }
        }
    }

    /// One panel times the `N` rows from `first` on, for the outputs from
    /// `output` on.
    fn add_rows<const N: usize>(
        &self,
        way: Way,
        panel: &Panel,
        x: &[f32],
        y: &mut [f32],
        (first, output): (usize, usize),
    ) {
        let rows: [&[f32]; N] =
            std::array::from_fn(|r| &x[(first + r) * self.cols..][..panel.len()]);
        let sums = match way {
            // SAFETY: `add_product_by` checked that the processor knows NEON,
            // and each row is as long as the panel.
            #[cfg(target_arch = "aarch64")]
            Way::Neon => unsafe { neon(panel, rows) },
            // SAFETY: the same for AVX2 and FMA.
            #[cfg(target_arch = "x86_64")]
            Way::Avx2 => unsafe { avx2(panel, rows) },
            Way::Plain => plain(panel, rows),
        };
        let wide = WIDE.min(self.outputs - output);
        for (r, sums) in sums.iter().enumerate() {
            let y = &mut y[(first + r) * self.outputs + output..][..wide];
            for (y, sum) in y.iter_mut().zip(sums) {
                *y += sum;
            }
        }
    }
}

/// Without `mul_add`: where the processor cannot do it, that is a slow call.
fn plain<const N: usize>(panel: &Panel, x: [&[f32]; N]) -> [[f32; WIDE]; N] {
    let mut sums = [[0.0; WIDE]; N];
    for (i, weights) in panel.iter().enumerate() {
        sums = std::array::from_fn(|r| {
            let (sum, x) = (&sums[r], x[r][i]);
            std::array::from_fn(|k| sum[k] + x * weights[k])
        });
    }
    sums
}

/// # Safety
/// The processor must know NEON, and every row must be as long as `panel`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon<const N: usize>(panel: &Panel, x: [&[f32]; N]) -> [[f32; WIDE]; N] {
    use std::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vld1q_f32, vst1q_f32};
    let mut sums = [[vdupq_n_f32(0.0); 4]; N];
    for (i, weights) in panel.iter().enumerate() {
        // SAFETY: 4 times 4 numbers are the 16 of `weights`.
        let weights: [_; 4] =
            std::array::from_fn(|k| unsafe { vld1q_f32(weights.as_ptr().add(4 * k)) });
        for r in 0..N {
            // SAFETY: `i` is below the length of the panel, and so of the row.
            let x = vdupq_n_f32(unsafe { *x[r].get_unchecked(i) });
            for k in 0..4 {
                sums[r][k] = vfmaq_f32(sums[r][k], weights[k], x);
            }
        }
    }
    let mut out = [[0.0; WIDE]; N];
    for (out, sums) in out.iter_mut().zip(&sums) {
        for (out, sum) in out.as_chunks_mut::<4>().0.iter_mut().zip(sums) {
            // SAFETY: `out` has room for 4 numbers.
            unsafe { vst1q_f32(out.as_mut_ptr(), *sum) };
        }
    }
    out
}

/// # Safety
/// The processor must know AVX2 and FMA, and every row must be as long as
/// `panel`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2<const N: usize>(panel: &Panel, x: [&[f32]; N]) -> [[f32; WIDE]; N] {
    use std::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };
    let mut sums = [[_mm256_setzero_ps(); 2]; N];
    for (i, weights) in panel.iter().enumerate() {
        // SAFETY: 2 times 8 numbers are the 16 of `weights`.
        let weights: [_; 2] =
            std::array::from_fn(|k| unsafe { _mm256_loadu_ps(weights.as_ptr().add(8 * k)) });
        for r in 0..N {
            // SAFETY: `i` is below the length of the panel, and so of the row.
            let x = _mm256_set1_ps(unsafe { *x[r].get_unchecked(i) });
            for k in 0..2 {
                sums[r][k] = _mm256_fmadd_ps(weights[k], x, sums[r][k]);
            }
        }
    }
    let mut out = [[0.0; WIDE]; N];
    for (out, sums) in out.iter_mut().zip(&sums) {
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
        for outputs in [1, 15, 16, 17, 40] {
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
    fn rows_do_not_change_each_other() {
        let (outputs, cols, rows) = (40, 33, 9);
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
