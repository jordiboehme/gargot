//! Writes one line of text by hand into an SVG file.
//!
//! `cargo run --release --example write -- ductus-base-1.fchw out.svg "Hello there"`

use gargot::{Control, Model, Options};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, out, text] = &args[..] else {
        return Err("usage: write MODEL OUT.svg TEXT".into());
    };
    let model = Model::from_bytes(&std::fs::read(model)?)?;
    // Another number, another try.
    let seed = std::time::UNIX_EPOCH.elapsed()?.as_nanos() as u64;
    let line = model.write(text, &Options::default().seed(seed), &Control::new())?;

    // A capital letter is 1.0 high. Make it 10 mm, with 5 mm around the ink.
    let points = || line.strokes.iter().flatten();
    let right = points().map(|p| p[0]).fold(0.0, f64::max);
    let top = points().map(|p| p[1]).fold(0.0, f64::min);
    let bottom = points().map(|p| p[1]).fold(0.0, f64::max);
    let (width, height) = (right * 10.0 + 10.0, (bottom - top) * 10.0 + 10.0);
    let mut paths = String::new();
    for stroke in &line.strokes {
        let points: Vec<String> = stroke
            .iter()
            .map(|[x, y]| format!("{:.2},{:.2}", x * 10.0 + 5.0, (y - top) * 10.0 + 5.0))
            .collect();
        paths += &format!("<polyline points=\"{}\"/>\n", points.join(" "));
    }
    std::fs::write(
        out,
        format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width:.2}mm\" height=\"{height:.2}mm\" \
             viewBox=\"0 0 {width:.2} {height:.2}\">\n<g fill=\"none\" stroke=\"#1f2a44\" stroke-width=\"0.6\" \
             stroke-linecap=\"round\" stroke-linejoin=\"round\">\n{paths}</g>\n</svg>\n"
        ),
    )?;
    if line.hard_to_read {
        println!("This one may be hard to read. Try again for another one.");
    }
    Ok(())
}
