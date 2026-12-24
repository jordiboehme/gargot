//! The characters that can be written, and how each one is made.
//!
//! The network knows plain letters, digits and some signs. A letter with a
//! mark is written without it and gets the mark afterwards. A few letters
//! are written as another one and replaced. All other signs are drawn by
//! Gargot between the parts the network writes.

/// The longest text the network writes at once. The longer it is, the more
/// tries fail. When this was chosen, 51 % of the sample sentences' tries
/// passed at 14, 27 % at 24 and 6 % at 40.
pub(crate) const MAX_RUN: usize = 14;

/// A mark a letter gets after it was written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mark {
    Diaeresis,
    Acute,
    Grave,
    Circumflex,
    Tilde,
    Cedilla,
    Ring,
    Caron,
    Ogonek,
    DoubleAcute,
    Breve,
    Dot,
    CommaBelow,
    /// The caron of `ď`, `ť`, `ľ` and `Ľ`, which looks like an apostrophe.
    Hook,
    Bar,
    Slash,
}

/// How a character is made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum How {
    /// The network writes it.
    Net(char),
    /// The network writes the letter, then it gets the mark.
    Marked(char, Mark),
    /// The network writes the stand-in, then `letter` takes its place.
    Special { stand_in: char, letter: char },
    /// Gargot draws it.
    Sign(char),
}

impl How {
    /// The character the network gets, if any.
    pub(crate) fn sent(self) -> Option<char> {
        match self {
            How::Net(c) | How::Marked(c, _) => Some(c),
            How::Special { stand_in, .. } => Some(stand_in),
            How::Sign(_) => None,
        }
    }
}

/// Each mark: the letters it is on, the same letters without it, and the
/// character that adds it to the letter before.
const MARKED: [(Mark, &str, &str, char); 16] = [
    (Mark::Diaeresis, "äëïöüÿÄËÏÖÜŸ", "aeiouyAEIOUY", '\u{308}'),
    (
        Mark::Acute,
        "áéíóúýćńśźŕĺÁÉÍÓÚÝĆŃŚŹŔĹ",
        "aeiouycnszrlAEIOUYCNSZRL",
        '\u{301}',
    ),
    (Mark::Grave, "àèìòùÀÈÌÒÙ", "aeiouAEIOU", '\u{300}'),
    (Mark::Circumflex, "âêîôûÂÊÎÔÛ", "aeiouAEIOU", '\u{302}'),
    (Mark::Tilde, "ãñõÃÑÕ", "anoANO", '\u{303}'),
    (Mark::Cedilla, "çşţÇŞŢ", "cstCST", '\u{327}'),
    (Mark::Ring, "åůÅŮ", "auAU", '\u{30a}'),
    (
        Mark::Caron,
        "čěňřšžǎČĚŇŘŠŽǍĎŤ",
        "cenrszaCENRSZADT",
        '\u{30c}',
    ),
    (Mark::Hook, "ďťľĽ", "dtlL", '\u{30c}'),
    (Mark::Ogonek, "ąęĄĘ", "aeAE", '\u{328}'),
    (Mark::DoubleAcute, "őűŐŰ", "ouOU", '\u{30b}'),
    (Mark::Breve, "ăĂ", "aA", '\u{306}'),
    (Mark::Dot, "żŻ", "zZ", '\u{307}'),
    (Mark::CommaBelow, "șțȘȚ", "stST", '\u{326}'),
    (Mark::Bar, "đłĐŁ", "dlDL", '\u{335}'),
    (Mark::Slash, "øØ", "oO", '\u{338}'),
];

/// Signs Gargot draws in every text.
const SIGNS: &str = "$€£%@#*+/\\|=~_[]{}<>¿¡„“”‚‘`´^°«»‹›–—…·";

/// Signs the network writes when they stand with letters or digits.
const NET_SIGNS: &str = ".,;:!?'\"-()& ";

/// How `c` is made, or `None` when it cannot be written.
pub(crate) fn how(c: char) -> Option<How> {
    if c.is_ascii_alphanumeric() || NET_SIGNS.contains(c) {
        return Some(How::Net(c));
    }
    if SIGNS.contains(c) {
        return Some(How::Sign(c));
    }
    let stand_in = match c {
        '\u{2019}' => return Some(How::Net('\'')),
        '\u{2010}' | '\u{2011}' => return Some(How::Net('-')),
        'ß' | 'ẞ' => 'B',
        'æ' => 'a',
        'Æ' => 'A',
        'œ' => 'o',
        'Œ' => 'O',
        _ => {
            return MARKED.iter().find_map(|(mark, letters, bases, _)| {
                let at = letters.chars().position(|l| l == c)?;
                Some(How::Marked(bases.chars().nth(at)?, *mark))
            });
        }
    };
    Some(How::Special {
        stand_in,
        letter: c,
    })
}

/// The letter that `base` with `mark` is.
pub(crate) fn marked(base: char, mark: Mark) -> Option<char> {
    let (_, letters, bases, _) = MARKED.iter().find(|m| m.0 == mark)?;
    letters.chars().nth(bases.chars().position(|b| b == base)?)
}

/// `base` followed by the combining character `mark`, as one letter.
fn compose(base: char, mark: char) -> Option<char> {
    MARKED
        .iter()
        .filter(|(.., combining)| *combining == mark)
        .find_map(|(_, letters, bases, _)| {
            let at = bases.chars().position(|b| b == base)?;
            letters.chars().nth(at)
        })
}

/// The soft hyphen, zero-width spaces, joiners and direction marks, the byte
/// order mark, and the choice between two looks of a character.
const INVISIBLE: [std::ops::RangeInclusive<char>; 5] = [
    '\u{ad}'..='\u{ad}',
    '\u{200b}'..='\u{200f}',
    '\u{2060}'..='\u{2060}',
    '\u{feff}'..='\u{feff}',
    '\u{fe00}'..='\u{fe0f}',
];

/// `line` as it is written: letters with a separate mark become one
/// character, every kind of space a plain one, runs of spaces one space,
/// and none at the ends. Characters nobody can see, such as the soft hyphens
/// in text from a web page, are left out.
pub(crate) fn clean(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    for c in line.chars() {
        if INVISIBLE.iter().any(|some| some.contains(&c)) {
            continue;
        }
        // The Catalan l with a dot as one character, as in old files.
        let c = match c {
            'ŀ' | 'Ŀ' => {
                out.push(if c == 'ŀ' { 'l' } else { 'L' });
                '·'
            }
            c => c,
        };
        if c.is_whitespace() {
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
        } else if let Some(one) = out.chars().last().and_then(|last| compose(last, c)) {
            out.pop();
            out.push(one);
        } else {
            out.push(c);
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// The characters of `text` that cannot be written, each once, in order of
/// first use.
pub fn unsupported(text: &str) -> Vec<char> {
    let mut out = Vec::new();
    for c in clean(text).chars() {
        if how(c).is_none() && !out.contains(&c) {
            out.push(c);
        }
    }
    out
}

/// What a letter gets after the network wrote it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Extra {
    Mark(Mark),
    /// This letter takes the place of the stand-in.
    Special(char),
}

/// A piece of a line, in reading order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Part {
    /// Written by the network; `extra` names letters by their place in `text`.
    Net {
        text: String,
        extra: Vec<(usize, Extra)>,
    },
    /// One letter of a word in capitals, written on its own; `extra` as in
    /// `Net`, with the place 0.
    Capital {
        letter: char,
        extra: Vec<(usize, Extra)>,
    },
    /// Drawn by Gargot.
    Sign(char),
    Space,
}

impl Part {
    /// Whether the network writes it.
    pub(crate) fn is_written(&self) -> bool {
        matches!(self, Part::Net { .. } | Part::Capital { .. })
    }
}

/// How `c` is made between its neighbours. The network learned from English
/// and cannot write some of what it never saw there.
fn how_between(before: Option<char>, c: char, after: Option<char>) -> Option<How> {
    let base = |c: Option<char>| c.and_then(how).and_then(How::sent);
    let digit = |c: Option<char>| c.is_some_and(|c| c.is_ascii_digit());
    let vowel = |c: char| "aeiou".contains(c.to_ascii_lowercase());
    match c {
        // `job` and `vijak` work; `moj`, `stoji` and `ljubav` nearly never.
        'j' => {
            let open = base(after).is_some_and(|c| vowel(c) && c != 'i');
            let free = base(before).is_none_or(|c| vowel(c) || !c.is_ascii_alphabetic());
            Some(if open && free {
                How::Net('j')
            } else {
                How::Special {
                    stand_in: 'g',
                    letter: 'j',
                }
            })
        }
        ':' if digit(before) && digit(after) => Some(How::Sign(c)),
        '!' | '?' if digit(before) => Some(How::Sign(c)),
        _ => how(c),
    }
}

/// Which characters stand on their own: all in a word in capitals, a single
/// capital next to one, and the capitals that follow each other in a word like `USB-Stick`. The network
/// learned from sentences and cannot write two capitals in a row.
fn alone(line: &[char]) -> Vec<bool> {
    let several = |part: &[char]| {
        let capitals = part.iter().filter(|c| c.is_uppercase()).count();
        capitals >= 2 && !part.iter().any(|c| c.is_lowercase())
    };
    let words: Vec<&[char]> = line.split(|c| *c == ' ').collect();
    // The A in `OVER A LAZY DOG` belongs to its neighbours.
    let beside = |i: usize| {
        let near = [i.checked_sub(1), Some(i + 1)].into_iter().flatten();
        matches!(words[i], [c] if c.is_uppercase())
            && near.filter_map(|k| words.get(k)).any(|w| several(w))
    };
    let mut out = Vec::new();
    for (i, word) in words.iter().enumerate() {
        if i > 0 {
            out.push(false);
        }
        for run in word.chunk_by(|a, b| a.is_alphabetic() == b.is_alphabetic()) {
            let alone = several(word) || several(run) || beside(i);
            out.extend(run.iter().map(|_| alone));
        }
    }
    out
}

/// The parts of a line that [`clean`] made. Characters that cannot be
/// written are left out: [`unsupported`] names them first.
pub(crate) fn parts(clean: &str) -> Vec<Part> {
    let mut out = Vec::new();
    let mut run = Vec::new();
    let all: Vec<char> = clean.chars().collect();
    let alone = alone(&all);
    for (i, c) in all.iter().enumerate() {
        let before = i.checked_sub(1).map(|i| all[i]);
        if alone[i] && !c.is_ascii_digit() {
            let (letter, extra) = match how(*c) {
                Some(How::Net(letter)) => (letter, None),
                Some(How::Marked(base, mark)) => (base, Some(Extra::Mark(mark))),
                Some(How::Special { stand_in, letter }) => (stand_in, Some(Extra::Special(letter))),
                Some(How::Sign(c)) => (c, None),
                None => continue,
            };
            end_run(&mut out, &mut run);
            out.push(if letter.is_ascii_alphabetic() {
                Part::Capital {
                    letter,
                    extra: extra.into_iter().map(|e| (0, e)).collect(),
                }
            } else {
                Part::Sign(letter)
            });
            continue;
        }
        match how_between(before, *c, all.get(i + 1).copied()) {
            Some(How::Net(c)) => run.push((c, None)),
            Some(How::Marked(base, mark)) => run.push((base, Some(Extra::Mark(mark)))),
            Some(How::Special { stand_in, letter }) => {
                run.push((stand_in, Some(Extra::Special(letter))));
            }
            Some(How::Sign(c)) => {
                end_run(&mut out, &mut run);
                out.push(Part::Sign(c));
            }
            None => {}
        }
    }
    end_run(&mut out, &mut run);
    out
}

/// Where the words with a letter or digit end that `run` starts with, or
/// its first word when that has none.
fn words_end(run: &[(char, Option<Extra>)]) -> usize {
    let mut end = 0;
    for word in run.split_inclusive(|(c, _)| *c == ' ') {
        if !word.iter().any(|(c, _)| c.is_ascii_alphanumeric()) {
            return if end == 0 { word.len() } else { end };
        }
        end += word.len();
    }
    end
}

fn net_part(run: &[(char, Option<Extra>)]) -> Part {
    let extra = |(i, (_, extra)): (usize, &(char, Option<Extra>))| Some((i, (*extra)?));
    Part::Net {
        text: run.iter().map(|(c, _)| c).collect(),
        extra: run.iter().enumerate().filter_map(extra).collect(),
    }
}

/// Adds the parts of `run` to `out` and empties it.
fn end_run(out: &mut Vec<Part>, run: &mut Vec<(char, Option<Extra>)>) {
    let run = std::mem::take(run);
    let mut rest = &run[..];
    while let Some((first, after)) = rest.split_first() {
        if first.0 == ' ' {
            out.push(Part::Space);
            rest = after;
            continue;
        }
        // Up to a word of signs only: `?` after a space, or `&`.
        let mut end = words_end(rest);
        if end > MAX_RUN {
            // At the last space that fits, else in the middle of a word.
            let space = rest[..=MAX_RUN].iter().rposition(|(c, _)| *c == ' ');
            end = space.unwrap_or(MAX_RUN);
        }
        let (now, later) = rest.split_at(end);
        let spaces = now.iter().rev().take_while(|(c, _)| *c == ' ').count();
        let now = &now[..now.len() - spaces];
        // Without a letter or digit there is nothing the network does well.
        if now.iter().any(|(c, _)| c.is_ascii_alphanumeric()) {
            out.push(net_part(now));
        } else {
            out.extend(now.iter().map(|(c, _)| match c {
                ' ' => Part::Space,
                c => Part::Sign(*c),
            }));
        }
        if spaces > 0 {
            out.push(Part::Space);
        }
        rest = later;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The characters of the Ductus base model.
    const NETWORK: &str =
        " !\"#&'()*+,-./0123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZ[]abcdefghijklmnopqrstuvwxyz";
    const MARKED: &str = "äëïöüÿáéíóúýćńśźŕĺàèìòùâêîôûãñõçşţåůčěňřšžǎąęőűăżșțďťľđłø\
        ÄËÏÖÜŸÁÉÍÓÚÝĆŃŚŹŔĹÀÈÌÒÙÂÊÎÔÛÃÑÕÇŞŢÅŮČĚŇŘŠŽǍĄĘŐŰĂŻȘȚĎŤĽĐŁØ";
    const SIGNS: &str = "$€%@#*+/=_[]{}<>¿¡„“”‚‘«»‹›–—…`~^|\\´°£";

    fn net(text: &str) -> Part {
        Part::Net {
            text: text.into(),
            extra: Vec::new(),
        }
    }

    /// The parts of `text`: capitals on their own as `A`, the others in quotes.
    fn listed(text: &str) -> String {
        let one = |p: &Part| match p {
            Part::Net { text, .. } => format!("'{text}'"),
            Part::Capital { letter, .. } => letter.to_string(),
            Part::Sign(c) => format!("({c})"),
            Part::Space => "_".into(),
        };
        parts(&clean(text)).iter().map(one).collect()
    }

    #[test]
    fn words_in_capitals_are_written_letter_by_letter() {
        for (text, expected) in [
            ("HAPPY BIRTHDAY!", "HAPPY_BIRTHDAY(!)"),
            ("to my MUM", "'to my'_MUM"),
            ("DON'T", "DON(')T"),
            ("U.S.A. now", "U(.)S(.)A(.)_'now'"),
            ("USB-Stick", "USB'-Stick'"),
            ("8PM", "'8'PM"),
            ("OVER A LAZY DOG", "OVER_A_LAZY_DOG"),
            ("I LOVE YOU", "I_LOVE_YOU"),
            ("MUM and I", "MUM_'and I'"),
            // One capital is what the network knows.
            ("I am Tim", "'I am Tim'"),
            ("A4", "'A4'"),
            ("McDonald", "'McDonald'"),
        ] {
            assert_eq!(listed(text), expected, "{text}");
        }
    }

    #[test]
    fn a_capital_keeps_its_mark() {
        let capital = |letter, extra| Part::Capital { letter, extra };
        let umlaut = vec![(0, Extra::Mark(Mark::Diaeresis))];
        let sharp = vec![(0, Extra::Special('ẞ'))];
        assert_eq!(
            parts("ÜẞT"),
            [
                capital('U', umlaut),
                capital('B', sharp),
                capital('T', Vec::new())
            ]
        );
    }

    #[test]
    fn every_promised_character_has_a_way() {
        for c in MARKED.chars() {
            let Some(How::Marked(base, mark)) = how(c) else {
                panic!("{c}");
            };
            assert_eq!(marked(base, mark), Some(c));
        }
        for c in SIGNS.chars() {
            assert_eq!(how(c), Some(How::Sign(c)));
        }
        for c in "ßẞæÆœŒ".chars() {
            assert!(matches!(how(c), Some(How::Special { letter, .. }) if letter == c));
        }
        for c in "azAZ09.,;:!?'\"-()& ".chars() {
            assert_eq!(how(c), Some(How::Net(c)));
        }
        assert_eq!(how('\u{2019}'), Some(How::Net('\'')));
        assert_eq!(how('Ж'), None);
    }

    #[test]
    fn net_letters_are_in_the_alphabet() {
        for c in (' '..='\u{2fff}').filter(|c| how(*c).is_some()) {
            let Some(sent) = how(c).and_then(How::sent) else {
                continue;
            };
            assert!(NETWORK.contains(sent), "{c} -> {sent}");
        }
    }

    /// What the network gets for `text`, and where the drawn j are.
    fn sent(text: &str) -> (String, Vec<usize>) {
        let mut all = (String::new(), Vec::new());
        for part in parts(text) {
            let Part::Net { text, extra } = part else {
                panic!("{part:?}");
            };
            let drawn = extra.iter().filter(|e| e.1 == Extra::Special('j'));
            all.1.extend(drawn.map(|e| all.0.len() + e.0));
            all.0 += &text;
        }
        all
    }

    #[test]
    fn a_j_english_does_not_know_is_drawn() {
        for (text, network, drawn) in [
            ("stojí", "stogi", vec![3]),
            ("moj", "mog", vec![2]),
            ("knjigom", "kngigom", vec![2]),
            ("ljubav", "lgubav", vec![1]),
            ("najboljše", "nagbolgse", vec![2, 6]),
            // These the network writes well.
            ("vijak", "vijak", vec![]),
            ("job", "job", vec![]),
            ("jäh", "jah", vec![]),
            ("Jörg", "Jorg", vec![]),
        ] {
            assert_eq!(sent(text), (network.to_owned(), drawn), "{text}");
        }
    }

    #[test]
    fn some_signs_next_to_digits_are_drawn() {
        let sign = Part::Sign;
        assert_eq!(parts("7:30"), [net("7"), sign(':'), net("30")]);
        assert_eq!(parts("12!"), [net("12"), sign('!')]);
        assert_eq!(parts("12?"), [net("12"), sign('?')]);
        assert_eq!(parts("at 7: go!"), [net("at 7: go!")]);
        assert_eq!(parts("1.5"), [net("1.5")]);
    }

    #[test]
    fn invisible_characters_are_left_out() {
        let line = "Donau\u{ad}dampf\u{200b}schiff\u{feff} o\u{200d}\u{2060}\u{308}\u{fe0f}";
        assert_eq!(clean(line), "Donaudampfschiff ö");
        assert!(unsupported(line).is_empty());
    }

    /// The sentences of the sample sheet.
    #[test]
    fn the_sentences_cover_every_letter() {
        let file = include_str!("../tests/sentences.txt");
        let mut all = String::new();
        for line in file.lines() {
            let (_, text) = line.split_once(": ").unwrap();
            assert!(unsupported(text).is_empty(), "{line}");
            assert_eq!(clean(text), text);
            all.push_str(text);
        }
        let lower = MARKED.chars().filter(|c| c.is_lowercase());
        for c in lower.chain("ßæœ".chars()).chain(SIGNS.chars()) {
            assert!(all.contains(c), "{c}");
        }
    }

    #[test]
    fn marks_are_the_right_ones() {
        for (c, base, mark) in [
            ('ü', 'u', Mark::Diaeresis),
            ('Ñ', 'N', Mark::Tilde),
            ('ş', 's', Mark::Cedilla),
            ('ș', 's', Mark::CommaBelow),
            ('ő', 'o', Mark::DoubleAcute),
            ('ť', 't', Mark::Hook),
            ('Ť', 'T', Mark::Caron),
            ('Ľ', 'L', Mark::Hook),
            ('Đ', 'D', Mark::Bar),
            ('ø', 'o', Mark::Slash),
            ('ż', 'z', Mark::Dot),
        ] {
            assert_eq!(how(c), Some(How::Marked(base, mark)), "{c}");
        }
    }

    #[test]
    fn decomposed_is_the_same_as_composed() {
        assert_eq!(clean("Gru\u{308}ße"), "Grüße");
        assert_eq!(clean("s\u{326}t\u{30c}A\u{30a}"), "șťÅ");
        // A mark on a letter that never has it stays, and is refused.
        assert_eq!(unsupported("q\u{308}"), ['\u{308}']);
    }

    #[test]
    fn the_catalan_l_with_a_dot() {
        for text in ["col·lecció", "co\u{140}lecció"] {
            assert!(unsupported(text).is_empty(), "{text}");
            assert_eq!(listed(text), listed("col·lecció"));
        }
        assert!(parts("col·lecció").contains(&Part::Sign('·')));
        assert_eq!(clean("PARA\u{13f}LEL"), "PARAL·LEL");
    }

    #[test]
    fn spaces_are_cleaned() {
        assert_eq!(clean("  a\u{a0}\u{202f} b\t"), "a b");
        assert_eq!(clean(" \n "), "");
    }

    #[test]
    fn unsupported_names_each_once() {
        assert_eq!(unsupported("Hi 😀 Ж😀"), ['😀', 'Ж']);
        assert!(unsupported("Grüße\u{a0}aus Köln!\tJa’s").is_empty());
    }

    #[test]
    fn signs_split_a_run() {
        let found = parts(&clean("10 € (5 %)"));
        let expected = [
            net("10"),
            Part::Space,
            Part::Sign('€'),
            Part::Space,
            net("(5"),
            Part::Space,
            Part::Sign('%'),
            Part::Sign(')'),
        ];
        assert_eq!(found, expected);
    }

    #[test]
    fn signs_only() {
        assert_eq!(parts("***"), vec![Part::Sign('*'); 3]);
        let dash = [Part::Sign('-'), Part::Space, Part::Sign('.')];
        assert_eq!(parts("- ."), dash);
        assert!(parts("").is_empty());
    }

    #[test]
    fn long_runs_are_split() {
        let long = "x".repeat(MAX_RUN + 5);
        assert_eq!(parts(&long), [net(&"x".repeat(MAX_RUN)), net("xxxxx")]);
        // A sign left over by the split is drawn.
        let found = parts("la grande joie ?");
        assert_eq!(found, [net("la grande joie"), Part::Space, Part::Sign('?')]);
        let found = parts("ma joie ! & tu");
        let expected = [
            net("ma joie"),
            Part::Space,
            Part::Sign('!'),
            Part::Space,
            Part::Sign('&'),
            Part::Space,
            net("tu"),
        ];
        assert_eq!(found, expected);
        let sentence = "Falsches Üben von Xylophonmusik quält jeden größeren Zwerg und \
            zwar sehr lange und jeden Tag";
        let found = parts(sentence);
        let mut joined = String::new();
        for part in &found {
            match part {
                Part::Net { text, .. } => {
                    assert!(text.chars().count() <= MAX_RUN && text.trim() == text);
                    joined.push_str(text);
                }
                Part::Space => joined.push(' '),
                Part::Capital { .. } | Part::Sign(_) => panic!("only the network's parts"),
            }
        }
        let plain: String = sentence
            .chars()
            .map(|c| match c {
                'Ü' => 'U',
                'ä' => 'a',
                'ö' => 'o',
                'ß' => 'B',
                c => c,
            })
            .collect();
        assert_eq!(joined, plain);
    }

    #[test]
    fn extras_point_at_their_letter() {
        let extra = vec![(0, Extra::Mark(Mark::Diaeresis)), (3, Extra::Special('ß'))];
        let text = "UbuB".to_string();
        assert_eq!(parts("Übuß"), [Part::Net { text, extra }]);
        // Counted anew in each part.
        let found = parts("a€bü");
        let extra = vec![(1, Extra::Mark(Mark::Diaeresis))];
        let text = "bu".to_string();
        assert_eq!(found[2], Part::Net { text, extra });
    }
}
