//! Which tries are made, and on which thread. Every part of a line is tried in
//! rounds until one try of a round passes. Free threads start later rounds
//! early, and what they made is dropped when an earlier round passed. So the
//! number of threads changes the time, but never the result.

use std::panic::resume_unwind;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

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
    /// The next try to start, and how many are started together.
    next: usize,
    together: usize,
    /// How many tries are needed: the rounds up to the first that passed.
    needed: usize,
    /// What was made, by the number of the try.
    made: Vec<Option<T>>,
    /// How many tries `Control` knows of.
    counted: usize,
}

/// Whether one of the flags is set.
pub(crate) fn is_set(flags: &[&AtomicBool]) -> bool {
    flags.iter().any(|f| f.load(Ordering::Relaxed))
}

/// Tries every part until a round has a try that `passes`. Gives the tries of
/// each part in order, up to the end of that round. `write` makes tries of a
/// part side by side, one for each seed, and gives `None` when one of the
/// flags was set meanwhile. `None` when `control` was cancelled.
pub(crate) fn in_rounds<T: Send>(
    parts: &[Work],
    threads: usize,
    control: &Control,
    passes: &(impl Fn(&T) -> bool + Sync),
    write: &(impl Fn(usize, &[u64], &[&AtomicBool]) -> Option<Vec<T>> + Sync),
) -> Option<Vec<Vec<T>>> {
    control.start(parts.len() * TRIES);
    let threads = threads.max(1);
    // Side by side is faster for one thread, but more threads are faster
    // still.
    let share = (threads / parts.len().max(1)).max(1);
    let start = |p: &Work| Progress {
        next: 0,
        together: p.round.div_ceil(share),
        needed: TRIES,
        made: (0..TRIES).map(|_| None).collect(),
        counted: 0,
    };
    let progress: Mutex<Vec<Progress<T>>> = Mutex::new(parts.iter().map(start).collect());
    // One flag for each try. Those of a round are set together.
    let stops: Vec<Vec<AtomicBool>> = parts
        .iter()
        .map(|_| (0..TRIES).map(|_| AtomicBool::new(false)).collect())
        .collect();

    let work = || {
        while !control.is_cancelled() {
            let Some((part, tries)) = next(parts, &mut progress.lock().unwrap()) else {
                return;
            };
            let Work { seed, round } = parts[part];
            let seeds: Vec<u64> = tries.clone().map(|i| Rng::derive(seed, i as u64)).collect();
            let stop = [&control.stop, &stops[part][tries.start]];
            let Some(made) = write(part, &seeds, &stop) else {
                continue;
            };
            let p = &mut progress.lock().unwrap()[part];
            if made.iter().any(passes) {
                p.needed = p.needed.min((tries.start / round + 1) * round);
                for stop in &stops[part][p.needed..] {
                    stop.store(true, Ordering::Relaxed);
                }
            }
            for (i, one) in tries.zip(made) {
                p.made[i] = Some(one);
            }
            let whole = p.made.iter().take_while(|t| t.is_some()).count();
            // The other rounds are not needed.
            let done = if whole >= p.needed { TRIES } else { whole };
            control.add(done - p.counted);
            p.counted = done;
        }
    };
    std::thread::scope(|s| {
        let running: Vec<_> = (0..threads.min(parts.len() * TRIES))
            .map(|_| s.spawn(work))
            .collect();
        for r in running {
            r.join().unwrap_or_else(|panic| resume_unwind(panic));
        }
    });
    let all = progress.into_inner().unwrap().into_iter();
    all.map(|p| p.made.into_iter().take(p.needed).collect())
        .collect()
}

/// The tries to make next: the earliest round first, and there a part that
/// surely needs it before one whose earlier tries still run.
fn next<T>(
    parts: &[Work],
    progress: &mut [Progress<T>],
) -> Option<(usize, std::ops::Range<usize>)> {
    let open = progress
        .iter()
        .enumerate()
        .filter(|(_, p)| p.next < p.needed);
    let (part, _) = open.min_by_key(|(i, p)| {
        let round = p.next / parts[*i].round;
        let before = &p.made[..round * parts[*i].round];
        (round, before.iter().any(Option::is_none), *i)
    })?;
    let p = &mut progress[part];
    let first = p.next;
    p.next += p.together;
    Some((part, first..p.next))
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
    fn a_later_round_never_wins_over_an_earlier_pass() {
        // Try 5 passes slowly. Tries 8 and later pass at once and better.
        let score = |i: usize| match i {
            0..5 => 0.9,
            5 => 0.1,
            6..8 => 0.8,
            _ => 0.01,
        };
        for threads in [1, 2, 4, 16] {
            let write = |part: usize, seeds: &[u64], _: &[&AtomicBool]| {
                let all: Vec<usize> = seeds.iter().map(|s| number(part, *s)).collect();
                std::thread::sleep(Duration::from_millis(if all[0] < 8 { 20 } else { 1 }));
                Some(all.into_iter().map(score).collect())
            };
            let control = Control::new();
            let found = in_rounds(&parts(&[4]), threads, &control, &|t| *t < 0.15, &write);
            let expected: Vec<f64> = (0..8).map(score).collect();
            assert_eq!(found, Some(vec![expected]), "{threads} threads");
            assert_eq!(control.progress(), 1.0);
        }
    }

    #[test]
    fn a_part_that_never_passes_gets_all_tries() {
        for threads in [1, 3, 40] {
            let write = |part: usize, seeds: &[u64], _: &[&AtomicBool]| {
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
        let write = |_: usize, seeds: &[u64], _: &[&AtomicBool]| {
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
        let write = |_: usize, _: &[u64], stop: &[&AtomicBool]| -> Option<Vec<f64>> {
            while !is_set(stop) {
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
    fn a_round_that_is_not_needed_is_stopped() {
        // Only the first round ends by itself.
        let write = |part: usize, seeds: &[u64], stop: &[&AtomicBool]| {
            if number(part, seeds[0]) < 4 {
                return Some(vec![0.0; seeds.len()]);
            }
            while !is_set(stop) {
                std::thread::yield_now();
            }
            None
        };
        let found = in_rounds(&parts(&[4]), 16, &Control::new(), &|_| true, &write);
        assert_eq!(found, Some(vec![vec![0.0; 4]]));
    }

    #[test]
    fn no_parts_are_no_work() {
        let write = |_: usize, _: &[u64], _: &[&AtomicBool]| Some(vec![0.0]);
        let found = in_rounds(&[], 4, &Control::new(), &|_| true, &write);
        assert_eq!(found, Some(Vec::new()));
    }
}
