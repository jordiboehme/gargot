//! Watching and stopping long work from another thread.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Shared with the thread that writes: it tells how far the work is, and
/// stops it. Use a new one for every line.
#[derive(Debug, Default)]
pub struct Control {
    pub(crate) stop: AtomicBool,
    done: AtomicUsize,
    /// How many steps there are; 0 while that is not known.
    of: AtomicUsize,
}

impl Control {
    /// A new one, for one line.
    pub fn new() -> Self {
        Self::default()
    }

    /// Stops the work soon.
    pub fn cancel(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    /// Whether [`cancel`](Self::cancel) was called.
    pub fn is_cancelled(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    /// How much is done, from 0.0 to 1.0. It never goes back.
    pub fn progress(&self) -> f64 {
        let of = self.of.load(Ordering::Relaxed);
        if of == 0 {
            return 0.0;
        }
        (self.done.load(Ordering::Relaxed) as f64 / of as f64).min(1.0)
    }

    /// Called once, before the first step is done.
    pub(crate) fn start(&self, steps: usize) {
        self.of.store(steps.max(1), Ordering::Relaxed);
    }

    pub(crate) fn add(&self, steps: usize) {
        self.done.fetch_add(steps, Ordering::Relaxed);
    }

    /// Whatever is left is not needed.
    pub(crate) fn finish(&self) {
        self.add(self.of.load(Ordering::Relaxed));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_counts_the_steps() {
        let c = Control::new();
        assert_eq!(c.progress(), 0.0);
        c.start(8);
        assert_eq!(c.progress(), 0.0);
        c.add(2);
        assert_eq!(c.progress(), 0.25);
        c.add(20);
        assert_eq!(c.progress(), 1.0);
    }

    #[test]
    fn a_stopped_control_says_so() {
        let c = Control::new();
        assert!(!c.is_cancelled());
        c.cancel();
        assert!(c.is_cancelled());
    }

    #[test]
    fn work_without_steps_can_be_finished() {
        let c = Control::new();
        c.start(0);
        c.finish();
        assert_eq!(c.progress(), 1.0);
    }
}
