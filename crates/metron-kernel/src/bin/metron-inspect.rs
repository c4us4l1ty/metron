//! Query a stored Metron result envelope (JSON) without re-running analysis.
//!
//! The tool decodes the document with the kernel's own decoder, which also
//! validates version, references, and uncertainty metadata.

use metron_kernel::result::parse_json;
use metron_kernel::ResultEnvelope;
use std::env;
use std::error::Error;

fn usage() -> &'static str {
    "Usage: metron-inspect --input result.json [--summary | --measurement ID | --event ID | --evidence ID]\nDecodes and validates a v3 result envelope; the default mode prints a summary."
}

struct Options {
    input: Option<String>,
    mode: String,
    target: Option<String>,
}

fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Options, String> {
    let mut options = Options {
        input: None,
        mode: "summary".into(),
        target: None,
    };
    let mut args = args.into_iter();
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--input" => {
                options.input = Some(args.next().ok_or("missing value for --input")?);
            }
            "--summary" => options.mode = "summary".into(),
            "--measurement" | "--event" | "--evidence" => {
                options.mode = flag.trim_start_matches("--").to_string();
                options.target = Some(
                    args.next()
                        .ok_or_else(|| format!("missing value for {flag}"))?,
                );
            }
            "--help" | "-h" => return Err(usage().into()),
            _ => return Err(format!("unknown option {flag}\n{}", usage())),
        }
    }
    if options.input.is_none() {
        return Err(usage().into());
    }
    if options.mode != "summary" && options.target.is_none() {
        return Err("query modes require an identifier".into());
    }
    Ok(options)
}

fn escape(text: &str) -> String {
    let mut output = String::with_capacity(text.len() + 2);
    output.push('"');
    for character in text.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            other if (other as u32) < 0x20 => {
                output.push_str(&format!("\\u{:04x}", other as u32));
            }
            other => output.push(other),
        }
    }
    output.push('"');
    output
}

fn encode_status(envelope: &ResultEnvelope, options: &Options) -> Result<String, Box<dyn Error>> {
    let model = &envelope.world_model;
    match options.mode.as_str() {
        "summary" => Ok(format!(
            "{{\"schema_version\":{},\"analysis_id\":{},\"observations\":{},\"entities\":{},\"calibrations\":{},\"measurements\":{},\"relationships\":{},\"event_hypotheses\":{}}}",
            envelope.schema_version,
            escape(&envelope.analysis_id),
            model.observations.len(),
            model.entities.len(),
            model.calibrations.len(),
            model.measurements.len(),
            model.relationships.len(),
            model.event_hypotheses.len()
        )),
        "measurement" => {
            let target = options.target.as_deref().unwrap_or_default();
            let measurement = model
                .measurements
                .iter()
                .find(|item| item.id == target)
                .ok_or_else(|| format!("measurement {target:?} not found"))?;
            Ok(format!(
                "{{\"id\":{},\"quantity\":{},\"unit\":{},\"coordinate_frame\":{},\"status\":{},\"event_status\":{},\"method\":{},\"evidence_ids\":{},\"value\":{},\"uncertainty\":{}}}",
                escape(&measurement.id),
                escape(&measurement.quantity),
                escape(&measurement.unit),
                escape(&measurement.coordinate_frame),
                escape(measurement.status.as_str()),
                escape(measurement.event_status.as_str()),
                escape(&measurement.method),
                format_string_array(&measurement.evidence_ids),
                measurement
                    .value
                    .as_ref()
                    .map(|values| format_number_array(values))
                    .unwrap_or_else(|| "null".into()),
                measurement
                    .uncertainty
                    .as_ref()
                    .map(|values| format_number_array(values))
                    .unwrap_or_else(|| "null".into()),
            ))
        }
        "event" => {
            let target = options.target.as_deref().unwrap_or_default();
            let event = model
                .event_hypotheses
                .iter()
                .find(|item| item.id == target)
                .ok_or_else(|| format!("event {target:?} not found"))?;
            Ok(format!(
                "{{\"id\":{},\"event_type\":{},\"start_time_s\":{},\"end_time_s\":{},\"event_status\":{},\"confidence\":{},\"confidence_basis\":{},\"participant_entity_ids\":{},\"evidence_observation_ids\":{}}}",
                escape(&event.id),
                escape(&event.event_type),
                event.start_time_s,
                event.end_time_s,
                escape(event.event_status.as_str()),
                event.confidence.map(|value| value.to_string()).unwrap_or_else(|| "null".into()),
                event.confidence_basis.as_deref().map(escape).unwrap_or_else(|| "null".into()),
                format_string_array(&event.participant_entity_ids),
                format_string_array(&event.evidence_observation_ids),
            ))
        }
        "evidence" => {
            let target = options.target.as_deref().unwrap_or_default();
            let mut measurement_ids: Vec<String> = model
                .measurements
                .iter()
                .filter(|item| item.evidence_ids.iter().any(|id| id == target))
                .map(|item| item.id.clone())
                .collect();
            measurement_ids.sort();
            let mut event_ids: Vec<String> = model
                .event_hypotheses
                .iter()
                .filter(|item| item.evidence_observation_ids.iter().any(|id| id == target))
                .map(|item| item.id.clone())
                .collect();
            event_ids.sort();
            let observation = model.observation(target);
            Ok(format!(
                "{{\"evidence_id\":{},\"observation_present\":{},\"measurements\":{},\"events\":{}}}",
                escape(target),
                observation.is_some(),
                format_string_array(&measurement_ids),
                format_string_array(&event_ids),
            ))
        }
        other => Err(format!("unknown mode {other:?}").into()),
    }
}

fn format_string_array(values: &[String]) -> String {
    format!(
        "[{}]",
        values
            .iter()
            .map(|value| escape(value))
            .collect::<Vec<_>>()
            .join(",")
    )
}

fn format_number_array(values: &[f64]) -> String {
    format!(
        "[{}]",
        values
            .iter()
            .map(f64::to_string)
            .collect::<Vec<_>>()
            .join(",")
    )
}

fn run(options: &Options) -> Result<String, Box<dyn Error>> {
    let path = options.input.as_ref().expect("required by argument parser");
    let contents = std::fs::read_to_string(path)?;
    // Parse first so the error type tells the user whether the file is valid JSON.
    parse_json(&contents)?;
    let envelope = ResultEnvelope::from_json(&contents)?;
    encode_status(&envelope, options)
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() == 1 && matches!(args[0].as_str(), "--help" | "-h") {
        println!("{}", usage());
        return;
    }
    match parse_args(args).and_then(|options| run(&options).map_err(|error| error.to_string())) {
        Ok(output) => println!("{output}"),
        Err(error) => {
            eprintln!("metron-inspect: {error}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_query_modes() {
        let options = parse_args([
            "--input".into(),
            "result.json".into(),
            "--measurement".into(),
            "velocity".into(),
        ])
        .unwrap();
        assert_eq!(options.mode, "measurement");
        assert_eq!(options.target.as_deref(), Some("velocity"));
        assert!(parse_args(["--summary".into()]).is_err());
    }

    #[test]
    fn escapes_control_characters() {
        assert_eq!(escape("a\"b\n"), "\"a\\\"b\\n\"");
    }
}
