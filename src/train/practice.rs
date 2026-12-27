//! Sentences to copy by hand, for the letters a person's lines lack.

use super::sample::Sample;
use crate::letters::clean;
use std::cmp::Reverse;

/// The sentences to choose from, one in each line.
const POOL: &str = include_str!("sentences.txt");
/// The letters and digits that are counted.
const LETTERS: &str = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
/// A letter that the samples hold fewer times is rare.
const ENOUGH: usize = 15;

/// How often each of [`LETTERS`] is there.
type Counts = [usize; LETTERS.len()];

/// The letters a-z, A-Z and digits that the samples hold fewer than 15 times,
/// in this order.
pub fn rare_letters(samples: &[Sample]) -> Vec<char> {
    let rare = LETTERS.chars().zip(counted(samples));
    rare.filter(|(_, n)| *n < ENOUGH).map(|(c, _)| c).collect()
}

/// Up to `count` English sentences for a person to copy by hand, so that the
/// rare letters of the samples get more frequent. The most useful one comes
/// first. There are fewer only when `count` is more than there are sentences.
pub fn practice(samples: &[Sample], count: usize) -> Vec<&'static str> {
    let pool: Vec<&str> = POOL.lines().collect();
    choose(&pool, counted(samples), count)
}

/// As [`practice`], with the sentences of `pool` and what is there already.
/// Each time the sentence that adds most to the letters below [`ENOUGH`] is
/// taken, and when none adds anything, the one with most of the letters that
/// are rarest then among those the sentences left hold.
fn choose<'a>(pool: &[&'a str], mut have: Counts, count: usize) -> Vec<&'a str> {
    let mut left: Vec<(&str, Counts)> = pool.iter().map(|s| (*s, counts(s))).collect();
    let mut chosen = Vec::new();
    while chosen.len() < count && !left.is_empty() {
        let missing = have.map(|n| ENOUGH.saturating_sub(n));
        let adds = |one: &Counts| one.iter().zip(&missing).map(|(n, m)| n.min(m)).sum();
        let mut best = first_best(&left, adds);
        if adds(&left[best].1) == 0 {
            // Of the letters that a sentence left to choose holds: else one
            // that none holds would make every score 0.
            let held = |i: &usize| left.iter().any(|(_, one)| one[*i] > 0);
            let places = (0..LETTERS.len()).filter(held);
            let rarest = places.map(|i| have[i]).min().unwrap_or(0);
            let rare = |one: &Counts| {
                let of_them = one.iter().zip(&have).filter(|(_, n)| **n == rarest);
                of_them.map(|(n, _)| n).sum()
            };
            best = first_best(&left, rare);
        }
        let (sentence, one) = left.remove(best);
        add(&mut have, &one);
        chosen.push(sentence);
    }
    chosen
}

/// Where the first sentence with the highest score is.
fn first_best(left: &[(&str, Counts)], score: impl Fn(&Counts) -> usize) -> usize {
    let places = 0..left.len();
    // Of equal ones `min_by_key` gives the first.
    let best = places.min_by_key(|i| Reverse(score(&left[*i].1)));
    best.unwrap_or(0)
}

/// How often each letter is in `text`.
fn counts(text: &str) -> Counts {
    let mut counts = [0; LETTERS.len()];
    // All of them are ASCII, so the byte of a letter is its number.
    for number in text.chars().filter_map(|c| LETTERS.find(c)) {
        counts[number] += 1;
    }
    counts
}

fn add(to: &mut Counts, one: &Counts) {
    for (sum, n) in to.iter_mut().zip(one) {
        *sum += n;
    }
}

/// How often each letter is in all samples, whether they can be learned from
/// or not.
fn counted(samples: &[Sample]) -> Counts {
    let mut all = [0; LETTERS.len()];
    for sample in samples {
        add(&mut all, &counts(&clean(&sample.text)));
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The alphabet of the real model, as its file says.
    const ALPHABET: &str = concat!(
        " !\"#&'()*+,-./0123456789:;?",
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ[]abcdefghijklmnopqrstuvwxyz"
    );

    fn sample(text: &str) -> Sample {
        Sample {
            text: text.into(),
            strokes: Vec::new(),
            checked: false,
        }
    }

    /// Samples with each of [`LETTERS`] 20 times, but those in `without`.
    fn all_but(without: &str) -> Vec<Sample> {
        let text: String = LETTERS.chars().filter(|c| !without.contains(*c)).collect();
        vec![sample(&text); 20]
    }

    fn times(sentences: &[&str], letter: char) -> usize {
        let letters = sentences.iter().flat_map(|s| s.chars());
        letters.filter(|c| *c == letter).count()
    }

    #[test]
    fn a_letter_is_rare_below_15_times() {
        assert_eq!(rare_letters(&[]), LETTERS.chars().collect::<Vec<_>>());
        assert_eq!(rare_letters(&all_but("7XQb")), ['b', 'Q', 'X', '7']);
        let mut samples = all_but("ab");
        samples.push(sample(&"a".repeat(14)));
        samples.push(sample(&"b".repeat(15)));
        assert_eq!(rare_letters(&samples), ['a']);
    }

    #[test]
    fn letters_are_counted_in_the_cleaned_text() {
        // An e with a separate accent is another letter than an e.
        let mut samples = all_but("e");
        samples.extend(vec![sample("e\u{301}"); 20]);
        assert_eq!(rare_letters(&samples), ['e']);
    }

    #[test]
    fn rare_letters_come_first() {
        let sentences = practice(&all_but("QX7"), 3);
        for letter in ['Q', 'X', '7'] {
            assert!(times(&sentences, letter) > 0, "{letter}: {sentences:?}");
        }
    }

    #[test]
    fn without_samples_every_letter_is_there() {
        let sentences = practice(&[], 40);
        assert_eq!(sentences.len(), 40);
        for letter in LETTERS.chars() {
            let found = times(&sentences, letter);
            assert!(found >= 3, "{letter}: {found}");
        }
    }

    #[test]
    fn the_sentence_that_adds_most_is_next() {
        let pool = ["ab", "abc", "cba", "dd"];
        let none = [0; LETTERS.len()];
        assert_eq!(choose(&pool, none, 3), ["abc", "cba", "ab"]);
        // Only the d is still missing: more than 15 of a letter add nothing.
        let mut have = [ENOUGH; LETTERS.len()];
        have[3] = ENOUGH - 1;
        assert_eq!(choose(&pool, have, 1), ["dd"]);
    }

    #[test]
    fn when_nothing_is_missing_the_rarest_letters_go_on() {
        let pool = ["ab", "cc", "c d", "ddd"];
        let mut have = [ENOUGH + 5; LETTERS.len()];
        have[2] = ENOUGH;
        have[3] = ENOUGH;
        // First c and d are rarest. "ddd" holds 3 of them, then c is.
        assert_eq!(choose(&pool, have, 3), ["ddd", "cc", "c d"]);
    }

    #[test]
    fn a_rare_letter_that_no_sentence_holds_is_passed_over() {
        let pool = ["ab", "cc", "dd"];
        let mut have = [ENOUGH + 5; LETTERS.len()];
        have[25] = 0; // z
        have[3] = ENOUGH; // d
        assert_eq!(choose(&pool, have, 1), ["dd"]);
    }

    #[test]
    fn no_sentence_comes_twice() {
        let all = practice(&[], 1000);
        assert_eq!(all.len(), POOL.lines().count());
        let mut sorted = all.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), all.len());
        assert_eq!(practice(&all_but(""), 10).len(), 10);
        assert!(practice(&[], 0).is_empty());
    }

    #[test]
    fn sentences_can_be_learned_from() {
        assert_eq!(POOL.lines().count(), 150);
        for sentence in POOL.lines() {
            let letters = sentence.chars().filter(|c| *c != ' ').count();
            assert!((15..=45).contains(&letters), "{letters}: {sentence}");
            let known = sentence.chars().all(|c| ALPHABET.contains(c));
            assert!(known, "{sentence}");
            assert_eq!(clean(sentence), sentence);
        }
    }
}
