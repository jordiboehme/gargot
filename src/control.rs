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
    /// So many steps cancel the work, for tests that cannot depend on time;
    /// 0 never does.
    #[cfg(test)]
    pub(crate) cancel_at: AtomicUsize,
    /// How often steps were added after the cancel.
    #[cfg(test)]
    pub(crate) late: AtomicUsize,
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
        #[cfg(test)]
        self.late
            .fetch_add(usize::from(self.is_cancelled()), Ordering::Relaxed);
        self.done.fetch_add(steps, Ordering::Relaxed);
        #[cfg(test)]
        self.cancel_when_due();
    }

    #[cfg(test)]
    fn cancel_when_due(&self) {
        let at = self.cancel_at.load(Ordering::Relaxed);
        if at > 0 && self.done.load(Ordering::Relaxed) >= at {
            self.cancel();
        }
    }

    /// Whatever is left is not needed.
    pub(crate) fn finish(&self) {
        self.add(self.of.load(Ordering::Relaxed));
    }

    /// The whole work as one stage. Called once, in place of `start`.
    pub(crate) fn whole(&self, steps: usize) -> Stage<'_> {
        self.start(steps);
        Stage {
            control: self,
            each: 1,
            end: steps.max(1),
        }
    }

    /// The next stage of a longer work: its `steps` fill the `share` of what
    /// is still open, from 0.0 to 1.0. The stage before must be finished.
    #[cfg(feature = "train")]
    pub(crate) fn stage(&self, steps: usize, share: f64) -> Stage<'_> {
        let done = self.done.load(Ordering::Relaxed);
        let open = self.of.load(Ordering::Relaxed).saturating_sub(done);
        let own = (open as f64 * share) as usize;
        Stage {
            control: self,
            each: own / steps.max(1),
            end: done + own.min(open),
        }
    }
}

/// A part of the work, with its own steps.
pub(crate) struct Stage<'a> {
    pub control: &'a Control,
    /// How much of the progress one step is.
    each: usize,
    end: usize,
}

impl Stage<'_> {
    pub(crate) fn add(&self, steps: usize) {
        self.control.add(steps * self.each);
    }

    /// Whatever is left of this stage is not needed.
    pub(crate) fn finish(self) {
        self.control.done.fetch_max(self.end, Ordering::Relaxed);
        #[cfg(test)]
        self.control.cancel_when_due();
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
    #[cfg(feature = "train")]
    fn stages_share_the_progress() {
        let c = Control::new();
        c.start(1000);
        let first = c.stage(4, 0.5);
        first.add(1);
        assert_eq!(c.progress(), 0.125);
        // The other steps are not needed.
        first.finish();
        assert_eq!(c.progress(), 0.5);
        // Of the other half.
        let second = c.stage(3, 0.2);
        second.add(3);
        assert!((0.59..=0.6).contains(&c.progress()));
        second.finish();
        assert_eq!(c.progress(), 0.6);
        c.stage(0, 1.0).finish();
        assert_eq!(c.progress(), 1.0);
    }

    #[test]
    fn work_without_steps_can_be_finished() {
        let c = Control::new();
        c.start(0);
        c.finish();
        assert_eq!(c.progress(), 1.0);
    }
}
