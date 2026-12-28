//! The pen strokes of a page, as the lines that were written.

/// The points of one pen stroke as x and y, y down.
///
/// In a [`Line`](crate::Line) they can have any unit, see [`Line::strokes`](crate::Line::strokes).
/// [`ink_lines`] and [`pair`] need the pixels of a Supernote page: 1404 x 1872, 300 per inch.
pub type Stroke = Vec<[f64; 2]>;

/// A box on a page in page pixels, y down.
#[derive(Debug, Clone, Copy)]
pub struct Area {
    /// The left edge.
    pub x0: f64,
    /// The top edge.
    pub y0: f64,
    /// The right edge.
    pub x1: f64,
    /// The bottom edge.
    pub y1: f64,
}

/// A line of text and the pen strokes that wrote it, in pen order.
///
/// It has no `Debug`: texts and strokes must not reach a log.
#[non_exhaustive]
pub struct Pair {
    /// What the line says.
    pub text: String,
    /// Its strokes.
    pub strokes: Vec<Stroke>,
}

/// The box of a stroke as `[x0, y0, x1, y1]`. `None` for a stroke that is
/// ignored: no points or a number that is not finite. One point is a dot.
fn bounds(stroke: &Stroke) -> Option<[f64; 4]> {
    let first = stroke.first()?;
    if !stroke.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    let start = [first[0], first[1], first[0], first[1]];
    Some(stroke.iter().fold(start, |b, p| {
        [
            b[0].min(p[0]),
            b[1].min(p[1]),
            b[2].max(p[0]),
            b[3].max(p[1]),
        ]
    }))
}

/// A line that is being collected.
struct Line {
    /// The sum of the middles of its strokes, each times its weight.
    sum: f64,
    weight: f64,
    points: usize,
    /// The numbers of its strokes.
    strokes: Vec<usize>,
}

impl Line {
    fn middle(&self) -> f64 {
        self.sum / self.weight
    }

    fn join(&mut self, other: Line) {
        self.sum += other.sum;
        self.weight += other.weight;
        self.points += other.points;
        self.strokes.extend(other.strokes);
    }
}

/// The height of a letter: the 70th percentile of the heights of the strokes
/// that are higher than a dot.
fn letter_height(boxes: &[(usize, [f64; 4])]) -> f64 {
    let mut heights: Vec<f64> = boxes
        .iter()
        .map(|(_, b)| b[3] - b[1])
        .filter(|h| *h > 4.0)
        .collect();
    heights.sort_by(f64::total_cmp);
    heights.get(heights.len() * 7 / 10).copied().unwrap_or(20.0)
}

/// Splits the strokes of a text into its lines, from top to bottom. The
/// strokes of a line stay in pen order. Broken strokes are left out.
///
/// The strokes are in the pixels of a Supernote page (1404 x 1872, 300 per inch): what is a dot
/// or a line is told with numbers made for them. Scale other strokes to that first.
pub fn ink_lines(strokes: &[Stroke]) -> Vec<Vec<Stroke>> {
    let boxes: Vec<_> = strokes
        .iter()
        .enumerate()
        .filter_map(|(i, s)| Some((i, bounds(s)?)))
        .collect();
    let height = letter_height(&boxes);

    let mut found: Vec<Line> = Vec::new();
    for &(i, b) in &boxes {
        let middle = (b[1] + b[3]) / 2.0;
        let weight = (b[3] - b[1]).max(2.0);
        let stroke = Line {
            sum: middle * weight,
            weight,
            points: strokes[i].len(),
            strokes: vec![i],
        };
        let away = |line: &Line| (line.middle() - middle).abs();
        match found.iter_mut().min_by(|a, b| away(a).total_cmp(&away(b))) {
            Some(line) if away(line) < 0.85 * height => line.join(stroke),
            _ => found.push(stroke),
        }
    }

    found.sort_by(|a, b| a.middle().total_cmp(&b.middle()));
    let mut lines: Vec<Line> = Vec::new();
    for line in found {
        match lines.last_mut() {
            Some(above) if line.middle() - above.middle() < 0.6 * height || line.points < 25 => {
                above.join(line);
            }
            _ => lines.push(line),
        }
    }
    // The top line has none above it: a few points there join the one below.
    if lines.len() > 1 && lines[0].points < 25 {
        let top = lines.remove(0);
        lines[0].join(top);
    }

    lines
        .into_iter()
        .map(|mut line| {
            line.strokes.sort_unstable();
            line.strokes.iter().map(|&i| strokes[i].clone()).collect()
        })
        .collect()
}

/// Pairs the lines of a text with the strokes of its page. `area` is the box of the
/// text on the page. Strokes whose centre is more than 8 px outside it are left out.
/// Without the same number of ink lines and text lines there is no pair.
///
/// `area` and `page` are in the pixels of a Supernote page, as for [`ink_lines`].
pub fn pair(lines: Vec<String>, area: Area, page: &[Stroke]) -> Vec<Pair> {
    let across = area.x0 - 8.0..=area.x1 + 8.0;
    let down = area.y0 - 8.0..=area.y1 + 8.0;
    let inside: Vec<Stroke> = page
        .iter()
        .filter(|s| {
            bounds(s).is_some_and(|b| {
                across.contains(&((b[0] + b[2]) / 2.0)) && down.contains(&((b[1] + b[3]) / 2.0))
            })
        })
        .cloned()
        .collect();
    let ink = ink_lines(&inside);
    if ink.len() != lines.len() {
        return Vec::new();
    }
    lines
        .into_iter()
        .zip(ink)
        .map(|(text, strokes)| Pair { text, strokes })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A made-up letter: a zigzag of 6 points, 10 px wide and 20 px high.
    fn letter(x: f64, top: f64) -> Stroke {
        (0..6)
            .map(|i| [x + 2.0 * f64::from(i), top + 20.0 * f64::from(i % 2)])
            .collect()
    }

    /// A row of 8 letters that climbs `climb` px from left to right.
    fn row(top: f64, climb: f64) -> Vec<Stroke> {
        (0..8)
            .map(|i| {
                letter(
                    100.0 + 14.0 * f64::from(i),
                    top - climb * f64::from(i) / 7.0,
                )
            })
            .collect()
    }

    fn rows(tops: &[f64]) -> Vec<Stroke> {
        tops.iter().flat_map(|&top| row(top, 0.0)).collect()
    }

    fn area(y0: f64, y1: f64) -> Area {
        Area {
            x0: 90.0,
            y0,
            x1: 220.0,
            y1,
        }
    }

    fn text(lines: &[&str]) -> Vec<String> {
        lines.iter().map(|&line| line.to_string()).collect()
    }

    #[test]
    fn two_rows_are_two_lines_from_top_to_bottom() {
        // The lower row is written first.
        let lines = ink_lines(&rows(&[160.0, 100.0]));
        assert_eq!(lines, [row(100.0, 0.0), row(160.0, 0.0)]);
    }

    #[test]
    fn a_late_dot_above_the_first_row_is_the_last_stroke_of_line_1() {
        // Near the letters, and too far up to join them in pen order.
        for y in [96.0, 80.0] {
            let dot = vec![[120.0, y], [121.0, y + 1.0]];
            let mut page = rows(&[100.0, 160.0]);
            page.push(dot.clone());
            let lines = ink_lines(&page);
            assert_eq!(lines.len(), 2, "{y}");
            assert_eq!(lines[0].len(), 9);
            assert_eq!(lines[0].last(), Some(&dot));
        }
    }

    #[test]
    fn a_comma_below_a_row_is_no_line_of_its_own() {
        let comma = vec![[214.0, 130.0], [212.0, 136.0]];
        let mut page = rows(&[100.0, 160.0]);
        page.insert(8, comma.clone());
        let lines = ink_lines(&page);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].last(), Some(&comma));
    }

    #[test]
    fn rows_that_climb_stay_apart() {
        let page: Vec<Stroke> = [100.0, 160.0, 220.0]
            .iter()
            .flat_map(|&top| row(top, 15.0))
            .collect();
        let lines = ink_lines(&page);
        assert_eq!(
            lines,
            [row(100.0, 15.0), row(160.0, 15.0), row(220.0, 15.0)]
        );
    }

    #[test]
    fn no_strokes_give_no_lines() {
        assert!(ink_lines(&[]).is_empty());
    }

    #[test]
    fn a_dot_of_one_point_stays_at_its_place_in_the_pen_order() {
        for dot in [vec![[120.0, 90.0]], vec![[120.0, 90.0], [120.0, 90.0]]] {
            let mut page = rows(&[100.0, 160.0]);
            page.insert(3, dot.clone());
            let lines = ink_lines(&page);
            assert_eq!(lines.len(), 2);
            assert_eq!(lines[0].len(), 9);
            assert_eq!(lines[0][3], dot);
            let pairs = pair(text(&["one", "two"]), area(90.0, 180.0), &page);
            assert_eq!(pairs.len(), 2);
            assert_eq!(pairs[0].strokes, lines[0]);
        }
    }

    #[test]
    fn broken_strokes_are_ignored() {
        let broken: Vec<Stroke> = vec![
            vec![],
            vec![[f64::NAN, 110.0]],
            vec![[120.0, 110.0], [121.0, f64::NAN]],
            vec![[120.0, 110.0], [f64::INFINITY, 111.0]],
            vec![[120.0, f64::NEG_INFINITY]],
        ];
        assert!(ink_lines(&broken).is_empty());
        let mut page = rows(&[100.0]);
        page.extend(broken);
        assert_eq!(ink_lines(&page), [row(100.0, 0.0)]);
        let pairs = pair(text(&["one"]), area(100.0, 120.0), &page);
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].strokes, row(100.0, 0.0));
    }

    #[test]
    fn huge_numbers_do_not_panic() {
        let huge = vec![[-f64::MAX, -f64::MAX], [f64::MAX, f64::MAX]];
        let mut page = rows(&[100.0]);
        page.extend([huge.clone(), huge]);
        assert!(!ink_lines(&page).is_empty());
    }

    #[test]
    fn as_many_rows_as_lines_pair_in_order() {
        let pairs = pair(
            text(&["one", "two"]),
            area(100.0, 180.0),
            &rows(&[100.0, 160.0]),
        );
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs[0].text, "one");
        assert_eq!(pairs[0].strokes, row(100.0, 0.0));
        assert_eq!(pairs[1].text, "two");
        assert_eq!(pairs[1].strokes, row(160.0, 0.0));
    }

    #[test]
    fn other_counts_give_no_pair() {
        let page = rows(&[100.0, 160.0]);
        assert!(pair(text(&["one", "two", "three"]), area(100.0, 180.0), &page).is_empty());
        assert!(pair(text(&["one"]), area(100.0, 180.0), &page).is_empty());
        assert!(pair(text(&[]), area(100.0, 180.0), &[]).is_empty());
    }

    #[test]
    fn strokes_outside_the_block_are_ignored() {
        // The centres of the rows are at y 110 and 170.
        let page = rows(&[100.0, 160.0]);
        let pairs = pair(text(&["one"]), area(100.0, 161.0), &page);
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].strokes, row(100.0, 0.0));
        // 8 px outside is still inside.
        assert_eq!(
            pair(text(&["one", "two"]), area(118.0, 162.0), &page).len(),
            2
        );
        assert_eq!(pair(text(&["two"]), area(119.0, 162.0), &page).len(), 1);
        let narrow = Area {
            x0: 300.0,
            ..area(100.0, 180.0)
        };
        assert!(pair(text(&["one"]), narrow, &page).is_empty());
        let broken = Area {
            x0: f64::NAN,
            ..area(100.0, 180.0)
        };
        assert!(pair(text(&["one"]), broken, &page).is_empty());
    }
}
