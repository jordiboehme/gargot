//! Which tries are made, and on which thread. Every part of a line is tried in
//! rounds until one try of a round passes. A round is always whole, so the
//! number of threads changes the time, but never the result.
//!
//! Free threads do not start a later round early: it is seldom needed, and it
//! slows down the others.

use std::ops::Range;
use std::panic::resume_unwind;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

use crate::control::Control;
use crate::net::Rng;

/// How often a part is written at most.
pub(crate) const TRIES: usize = 16;

/// The work on a part of a line.
pub(crate) struct Work {
    pub seed: u64,
    /// How many tries a round has. `TRIES` is a multiple of it.
    pub round: usize,
}

/// How far a part is.
struct Progress<T> {
    /// The next try to start, and how many go side by side in this round.
    next: usize,
    together: usize,
    /// What was made, by the number of the try, up to the end of this round.
    made: Vec<Option<T>>,
}

impl<T> Progress<T> {
    fn round_is_done(&self) -> bool {
        self.made.iter().all(Option::is_some)
    }
}

/// All parts, and those that need no more tries.
struct Parts<T> {
    all: Vec<Progress<T>>,
    done: Vec<bool>,
    /// A thread panicked or the work was cancelled.
    broken: bool,
}

impl<T> Parts<T> {
    /// The tries to make next, or `None` when all that is needed runs already.
    /// The part with the fewest tries goes first.
    fn next(&mut self, work: &[Work], threads: usize) -> Option<(usize, Range<usize>)> {
        let open = self.done.iter().filter(|done| !**done).count();
        let ready = self.all.iter().enumerate().filter(|(i, p)| {
            let runs = p.next == p.made.len() && !p.round_is_done();
            !self.done[*i] && !runs
        });
        let (part, _) = ready.min_by_key(|(i, p)| (p.next / work[*i].round, *i))?;
        let p = &mut self.all[part];
        if p.next == p.made.len() {
            // Side by side is faster for one thread, but more threads are
            // faster still.
            let round = work[part].round;
            p.together = round.div_ceil((threads / open).max(1));
            p.made.extend((0..round).map(|_| None));
        }
        let first = p.next;
        p.next = (first + p.together).min(p.made.len());
        Some((part, first..p.next))
    }
}

/// Wakes the others up when its thread panics, as they would wait forever.
struct Alarm<'a, T>(&'a Mutex<Parts<T>>, &'a Condvar);

impl<T> Drop for Alarm<'_, T> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            if let Ok(mut parts) = self.0.lock() {
                parts.broken = true;
            }
            self.1.notify_all();
        }
    }
}

/// Tries every part until a round has a try that `passes`. Gives the tries of
/// each part in order, up to the end of that round. `write` makes tries of a
/// part side by side, one for each seed, and gives `None` when `control` was
/// cancelled. Then all is `None`.
pub(crate) fn in_rounds<T: Send>(
    work: &[Work],
    threads: usize,
    control: &Control,
    passes: &(impl Fn(&T) -> bool + Sync),
    write: &(impl Fn(usize, &[u64]) -> Option<Vec<T>> + Sync),
) -> Option<Vec<Vec<T>>> {
    control.start(work.len() * TRIES);
    let threads = threads.max(1);
    let start = |_: &Work| Progress {
        next: 0,
        together: 1,
        made: Vec::new(),
    };
    let parts = Mutex::new(Parts {
        all: work.iter().map(start).collect(),
        done: vec![false; work.len()],
        broken: false,
    });
    let changed = Condvar::new();

    let run = || {
        let _alarm = Alarm(&parts, &changed);
        let mut now = parts.lock().unwrap();
        while !now.broken && now.done.contains(&false) {
            let Some((part, tries)) = now.next(work, threads) else {
                now = changed.wait(now).unwrap();
                continue;
            };
            drop(now);
            let seed = work[part].seed;
            let seeds: Vec<u64> = tries.clone().map(|i| Rng::derive(seed, i as u64)).collect();
            let made = write(part, &seeds).filter(|_| !control.is_cancelled());
            now = parts.lock().unwrap();
            let Some(made) = made else {
                now.broken = true;
                changed.notify_all();
                return;
            };
            let p = &mut now.all[part];
            for (to, one) in p.made[tries].iter_mut().zip(made) {
                *to = Some(one);
            }
            if p.round_is_done() {
                let whole = p.made.len();
                let round = work[part].round;
                let passed = p.made[whole - round..].iter().flatten().any(passes);
                let done = passed || whole >= TRIES;
                // The other rounds are not needed.
                control.add(if done { TRIES - whole + round } else { round });
                now.done[part] = done;
                changed.notify_all();
            }
        }
    };
    std::thread::scope(|s| {
        let running: Vec<_> = (0..threads.min(work.iter().map(|w| w.round).sum()))
            .map(|_| s.spawn(run))
            .collect();
        for r in running {
            r.join().unwrap_or_else(|panic| resume_unwind(panic));
        }
    });
    let parts = parts.into_inner().unwrap();
    if parts.broken {
        return None;
    }
    let all = parts.all.into_iter();
    all.map(|p| p.made.into_iter().collect()).collect()
}

/// `f` of every number, in order, on up to `threads` threads. Each thread
/// takes the next number when it is done with one.
pub(crate) fn in_parallel<T: Send>(
    numbers: std::ops::Range<usize>,
    threads: usize,
    f: &(impl Fn(usize) -> T + Sync),
) -> Vec<T> {
    let next = AtomicUsize::new(numbers.start);
    let work = || {
        let mut done = Vec::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if !numbers.contains(&i) {
                return done;
            }
            done.push((i, f(i)));
        }
    };
    let mut all: Vec<(usize, T)> = std::thread::scope(|s| {
        let running: Vec<_> = (0..threads.clamp(1, numbers.len().max(1)))
            .map(|_| s.spawn(work))
            .collect();
        running
            .into_iter()
            .flat_map(|r| r.join().unwrap_or_else(|panic| resume_unwind(panic)))
            .collect()
    });
    all.sort_by_key(|done| done.0);
    all.into_iter().map(|done| done.1).collect()
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    /// Parts with these sizes of a round. The seed is the part's number.
    fn parts(sizes: &[usize]) -> Vec<Work> {
        let part = |(i, size): (usize, &usize)| Work {
            seed: i as u64,
            round: *size,
        };
        sizes.iter().enumerate().map(part).collect()
    }

    /// Which try of its part a seed is for.
    fn number(part: usize, seed: u64) -> usize {
        let same = |i: &usize| Rng::derive(part as u64, *i as u64) == seed;
        (0..TRIES).find(same).unwrap()
    }

    #[test]
    fn no_round_starts_after_a_pass() {
        // Try 5 passes. Later ones would be better.
        let score = |i: usize| match i {
            0..5 => 0.9,
            5 => 0.1,
            6..8 => 0.8,
            _ => 0.01,
        };
        for threads in [1, 2, 4, 16] {
            let last = AtomicUsize::new(0);
            let write = |part: usize, seeds: &[u64]| {
                let all: Vec<usize> = seeds.iter().map(|s| number(part, *s)).collect();
                last.fetch_max(all[all.len() - 1], Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(2));
                Some(all.into_iter().map(score).collect())
            };
            let control = Control::new();
            let found = in_rounds(&parts(&[4]), threads, &control, &|t| *t < 0.15, &write);
            let expected: Vec<f64> = (0..8).map(score).collect();
            assert_eq!(found, Some(vec![expected]), "{threads} threads");
            assert_eq!(last.into_inner(), 7, "{threads} threads");
            assert_eq!(control.progress(), 1.0);
        }
    }

    #[test]
    fn a_part_that_never_passes_gets_all_tries() {
        for threads in [1, 3, 40] {
            let write = |part: usize, seeds: &[u64]| {
                Some(seeds.iter().map(|s| (part, number(part, *s))).collect())
            };
            let control = Control::new();
            let sizes = parts(&[4, 2, 4]);
            let found = in_rounds(&sizes, threads, &control, &|_| false, &write).unwrap();
            for (part, tries) in found.iter().enumerate() {
                let all: Vec<_> = (0..TRIES).map(|i| (part, i)).collect();
                assert_eq!(*tries, all, "{threads} threads");
            }
            assert_eq!(control.progress(), 1.0);
        }
    }

    /// The most that ran at once, and how many tries went side by side.
    fn busiest(sizes: &[usize], threads: usize) -> (usize, usize) {
        let (now, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let beside = AtomicUsize::new(0);
        let write = |_: usize, seeds: &[u64]| {
            most.fetch_max(now.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
            beside.fetch_max(seeds.len(), Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(2));
            now.fetch_sub(1, Ordering::SeqCst);
            Some(vec![0.0; seeds.len()])
        };
        in_rounds(&parts(sizes), threads, &Control::new(), &|_| false, &write).unwrap();
        (most.into_inner(), beside.into_inner())
    }

    #[test]
    fn every_round_counts() {
        let control = Control::new();
        let write = |part: usize, seeds: &[u64]| {
            let expected = number(part, seeds[0]) as f64 / TRIES as f64;
            assert_eq!(control.progress(), expected);
            Some(vec![0.0; seeds.len()])
        };
        in_rounds(&parts(&[4]), 1, &control, &|_| false, &write).unwrap();
        assert_eq!(control.progress(), 1.0);
    }

    #[test]
    fn one_thread_stays_one_thread() {
        assert_eq!(busiest(&[4, 4, 2], 1), (1, 4));
        assert!(busiest(&[4, 4, 2], 3).0 <= 3);
    }

    #[test]
    fn free_threads_share_a_round() {
        assert_eq!(busiest(&[4, 4], 4).1, 2);
        assert_eq!(busiest(&[4], 8).1, 1);
    }

    #[test]
    fn cancel_ends_inside_a_round() {
        let control = Control::new();
        let write = |_: usize, _: &[u64]| -> Option<Vec<f64>> {
            while !control.is_cancelled() {
                std::thread::yield_now();
            }
            None
        };
        let sizes = parts(&[4, 4]);
        std::thread::scope(|s| {
            let writing = s.spawn(|| in_rounds(&sizes, 2, &control, &|_| true, &write).is_none());
            std::thread::sleep(Duration::from_millis(5));
            assert!(!writing.is_finished());
            control.cancel();
            assert!(writing.join().unwrap());
        });
    }

    #[test]
    #[should_panic(expected = "broken")]
    fn a_panic_leaves_nobody_waiting() {
        let write = |part: usize, seeds: &[u64]| {
            if number(part, seeds[0]) == 0 {
                panic!("broken");
            }
            Some(vec![0.0; seeds.len()])
        };
        in_rounds(&parts(&[4]), 4, &Control::new(), &|_| false, &write);
    }

    #[test]
    fn the_last_part_gets_all_threads() {
        // The first part passes at once, the second one never does.
        let alone = AtomicUsize::new(0);
        let write = |part: usize, seeds: &[u64]| {
            if part == 1 && number(part, seeds[0]) >= 12 {
                alone.fetch_max(seeds.len(), Ordering::SeqCst);
            }
            std::thread::sleep(Duration::from_millis(2));
            Some(vec![part; seeds.len()])
        };
        in_rounds(&parts(&[4, 4]), 4, &Control::new(), &|p| *p == 0, &write).unwrap();
        assert_eq!(alone.into_inner(), 1);
    }

    #[test]
    fn no_parts_are_no_work() {
        let write = |_: usize, _: &[u64]| Some(vec![0.0]);
        let found = in_rounds(&[], 4, &Control::new(), &|_| true, &write);
        assert_eq!(found, Some(Vec::new()));
    }
}
