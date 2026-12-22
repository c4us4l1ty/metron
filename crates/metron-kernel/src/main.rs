//! Minimal batch adapter for turning timestamped 2D tracks into Metron JSON.
//!
//! This consumes tracked coordinates, not video pixels or raw video. Perception
//! remains a replaceable upstream component; this executable exercises the
//! observation -> measurement -> event hypothesis -> evidence-linked result path
//! end to end.

use metron_kernel::{
    detect_bounce, fit_calibrated_planar_trajectory_with_options,
    fit_linear_trajectory_with_options, fit_quadratic_trajectory_with_options, Entity, EventStatus,
    FitOptions, Observation, PerceptionScore, PlanarScaleCalibration, ResultEnvelope, ResultStatus,
    WorldModel,
};
use std::env;
use std::error::Error;
use std::fs;
use std::io::{self, Read};

#[derive(Debug, Default)]
struct Options {
    input: Option<String>,
    analysis_id: Option<String>,
    reference_px: Option<f64>,
    reference_m: Option<f64>,
    origin_x: Option<f64>,
    origin_y: Option<f64>,
    confidence_level: Option<f64>,
    acceleration_significance: Option<f64>,
}

impl Options {
    fn fit_options(&self) -> FitOptions {
        let defaults = FitOptions::default();
        FitOptions {
            confidence_level: self.confidence_level.unwrap_or(defaults.confidence_level),
            acceleration_significance: self
                .acceleration_significance
                .unwrap_or(defaults.acceleration_significance),
        }
    }
}

fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Options, String> {
    let mut options = Options::default();
    let mut args = args.into_iter();
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag.as_str() {
            "--input" => options.input = Some(value),
            "--analysis-id" => options.analysis_id = Some(value),
            "--reference-px" => options.reference_px = Some(parse_number(&flag, &value)?),
            "--reference-m" => options.reference_m = Some(parse_number(&flag, &value)?),
            "--origin-x" => options.origin_x = Some(parse_number(&flag, &value)?),
            "--origin-y" => options.origin_y = Some(parse_number(&flag, &value)?),
            "--confidence-level" => options.confidence_level = Some(parse_number(&flag, &value)?),
            "--acceleration-significance" => {
                options.acceleration_significance = Some(parse_number(&flag, &value)?)
            }
            "--help" | "-h" => return Err(usage().into()),
            _ => return Err(format!("unknown option {flag}\n{}", usage())),
        }
    }
    if options.input.is_none() || options.analysis_id.as_deref().is_none_or(str::is_empty) {
        return Err(usage().into());
    }
    let any_calibration = options.reference_px.is_some()
        || options.reference_m.is_some()
        || options.origin_x.is_some()
        || options.origin_y.is_some();
    if any_calibration
        && (options.reference_px.is_none()
            || options.reference_m.is_none()
            || options.origin_x.is_none()
            || options.origin_y.is_none())
    {
        return Err(
            "calibration requires --reference-px, --reference-m, --origin-x, and --origin-y".into(),
        );
    }
    if let Some(level) = options.confidence_level {
        if !(level > 0.0 && level < 1.0) {
            return Err("--confidence-level must be strictly between 0 and 1".into());
        }
    }
    if let Some(significance) = options.acceleration_significance {
        if !(significance > 0.0 && significance < 1.0) {
            return Err("--acceleration-significance must be strictly between 0 and 1".into());
        }
    }
    Ok(options)
}

fn parse_number(flag: &str, value: &str) -> Result<f64, String> {
    let number = value
        .parse::<f64>()
        .map_err(|_| format!("{flag} must be a number, got {value:?}"))?;
    if !number.is_finite() {
        return Err(format!("{flag} must be finite"));
    }
    Ok(number)
}

fn usage() -> &'static str {
    "Usage: metron-kernel --input track.csv --analysis-id ID [--reference-px N --reference-m N --origin-x N --origin-y N] [--confidence-level P] [--acceleration-significance A]\nCSV header: id,source_id,timestamp_s,x_px,y_px[,perception_score,perception_score_metric,perception_provider]\nWithout calibration, output remains in image_px and image_px/s. Outputs a validated v3 result envelope with velocity (and calibrated velocity), quadratic motion measurements when at least three observations exist, and a bounce event hypothesis when at least four exist."
}

/// Parse a single RFC-4180-style row (quoted commas and doubled quotes).
/// Multiline quoted fields are intentionally not supported by this first adapter.
fn parse_csv_row(line: &str) -> Result<Vec<String>, String> {
    let mut fields = Vec::new();
    let mut field = String::new();
    let mut chars = line.chars().peekable();
    let mut quoted = false;
    let mut closed_quote = false;
    while let Some(character) = chars.next() {
        if quoted {
            match character {
                '"' if chars.peek() == Some(&'"') => {
                    field.push('"');
                    chars.next();
                }
                '"' => {
                    quoted = false;
                    closed_quote = true;
                }
                value => field.push(value),
            }
        } else {
            match character {
                ',' => {
                    fields.push(std::mem::take(&mut field));
                    closed_quote = false;
                }
                '"' if field.is_empty() && !closed_quote => quoted = true,
                '"' => return Err("quote inside an unquoted CSV field".into()),
                value if closed_quote && !value.is_whitespace() => {
                    return Err("unexpected character after closing CSV quote".into());
                }
                _value if closed_quote => {}
                value => field.push(value),
            }
        }
    }
    if quoted {
        return Err("unterminated quoted CSV field".into());
    }
    fields.push(field);
    Ok(fields)
}

fn parse_observations(csv: &str) -> Result<Vec<Observation>, String> {
    let mut lines = csv
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty());
    let (header_line, header) = lines.next().ok_or("CSV input is empty")?;
    let columns =
        parse_csv_row(header).map_err(|error| format!("line {}: {error}", header_line + 1))?;
    let expected_base = ["id", "source_id", "timestamp_s", "x_px", "y_px"];
    let expected_scored = [
        "id",
        "source_id",
        "timestamp_s",
        "x_px",
        "y_px",
        "perception_score",
        "perception_score_metric",
        "perception_provider",
    ];
    let actual_header = columns.iter().map(String::as_str).collect::<Vec<_>>();
    let has_score = actual_header.as_slice() == expected_scored.as_slice();
    if !has_score && actual_header.as_slice() != expected_base.as_slice() {
        return Err(format!(
            "line {}: expected header {} (optionally followed by perception_score,perception_score_metric,perception_provider)",
            header_line + 1,
            expected_base.join(",")
        ));
    }

    let mut observations = Vec::new();
    for (line_number, line) in lines {
        let fields =
            parse_csv_row(line).map_err(|error| format!("line {}: {error}", line_number + 1))?;
        let expected_columns = if has_score {
            expected_scored.len()
        } else {
            expected_base.len()
        };
        if fields.len() != expected_columns {
            return Err(format!(
                "line {}: expected {} columns, got {}",
                line_number + 1,
                expected_columns,
                fields.len()
            ));
        }
        let parse_field = |index: usize, name: &str| -> Result<f64, String> {
            parse_number(name, &fields[index])
                .map_err(|error| format!("line {}: {error}", line_number + 1))
        };
        if fields[0].trim().is_empty() || fields[1].trim().is_empty() {
            return Err(format!(
                "line {}: id and source_id cannot be empty",
                line_number + 1
            ));
        }
        let perception_score =
            if !has_score || fields[5..8].iter().all(|field| field.trim().is_empty()) {
                None
            } else {
                if fields[5..8].iter().any(|field| field.trim().is_empty()) {
                    return Err(format!(
                        "line {}: perception score, metric, and provider must be supplied together",
                        line_number + 1
                    ));
                }
                Some(PerceptionScore {
                    value: parse_field(5, "perception_score")?,
                    metric: fields[6].clone(),
                    provider: fields[7].clone(),
                })
            };
        observations.push(Observation {
            id: fields[0].clone(),
            source_id: fields[1].clone(),
            timestamp_s: parse_field(2, "timestamp_s")?,
            coordinates: vec![parse_field(3, "x_px")?, parse_field(4, "y_px")?],
            coordinate_frame: "image_px".into(),
            perception_score,
        });
    }
    if observations.len() < 2 {
        return Err("at least two observation rows are required".into());
    }
    Ok(observations)
}

fn transform_observations(
    observations: &[Observation],
    calibration: &PlanarScaleCalibration,
) -> Result<Vec<Observation>, Box<dyn Error>> {
    let mut transformed = Vec::with_capacity(observations.len());
    for observation in observations {
        let position = calibration
            .transform_point([observation.coordinates[0], observation.coordinates[1]])?;
        transformed.push(Observation {
            id: observation.id.clone(),
            source_id: observation.source_id.clone(),
            timestamp_s: observation.timestamp_s,
            coordinates: position.to_vec(),
            coordinate_frame: calibration.world_frame.clone(),
            perception_score: observation.perception_score.clone(),
        });
    }
    Ok(transformed)
}

fn attach_calibration_evidence(
    measurement: &mut metron_kernel::Measurement,
    calibration: &PlanarScaleCalibration,
) {
    if !measurement
        .evidence_ids
        .contains(&calibration.calibration_id)
    {
        measurement
            .evidence_ids
            .push(calibration.calibration_id.clone());
    }
    if measurement.status != ResultStatus::Indeterminate {
        measurement.status = ResultStatus::CalibratedEstimate;
    }
    // One metric unit system per envelope: calibrated results always report
    // SI metres (m/s, m/s^2) regardless of which estimator produced them, so
    // consumers never see two different unit strings for one quantity.
    if measurement.unit.ends_with("/s^2") {
        measurement.unit = "m/s^2".into();
    } else if measurement.unit.ends_with("/s") {
        measurement.unit = "m/s".into();
    }
}

fn run(options: Options) -> Result<String, Box<dyn Error>> {
    let contents = if options.input.as_deref() == Some("-") {
        let mut input = String::new();
        io::stdin().read_to_string(&mut input)?;
        input
    } else {
        fs::read_to_string(options.input.as_ref().expect("required by argument parser"))?
    };
    let observations = parse_observations(&contents).map_err(io::Error::other)?;
    // Envelope observation order is time order, independent of CSV row order,
    // so the Rust backend and the Python mirror emit identical ordering.
    let mut observations = observations;
    observations.sort_by(|a, b| a.timestamp_s.total_cmp(&b.timestamp_s));
    let fit_options = options.fit_options();

    let calibration = match (
        options.reference_px,
        options.reference_m,
        options.origin_x,
        options.origin_y,
    ) {
        (Some(reference_px), Some(reference_m), Some(origin_x), Some(origin_y)) => {
            Some(PlanarScaleCalibration::from_reference_length(
                "user-scale-reference",
                "image_px",
                "calibrated_plane_m",
                [origin_x, origin_y],
                reference_px,
                reference_m,
            )?)
        }
        _ => None,
    };

    let linear_fit = if let Some(calibration) = &calibration {
        fit_calibrated_planar_trajectory_with_options(&observations, calibration, &fit_options)?
    } else {
        fit_linear_trajectory_with_options(&observations, &fit_options)?
    };
    let mut measurements = vec![linear_fit.velocity];

    let analysis_observations = match &calibration {
        Some(calibration) => transform_observations(&observations, calibration)?,
        None => observations.clone(),
    };
    if analysis_observations.len() >= 3 {
        let quadratic =
            fit_quadratic_trajectory_with_options(&analysis_observations, &fit_options)?;
        let mut velocity = quadratic.velocity_at_reference;
        let mut acceleration = quadratic.acceleration;
        if let Some(calibration) = &calibration {
            attach_calibration_evidence(&mut velocity, calibration);
            attach_calibration_evidence(&mut acceleration, calibration);
        }
        measurements.push(velocity);
        measurements.push(acceleration);
    }

    let mut event_hypotheses = Vec::new();
    if analysis_observations.len() >= 4 {
        let detection = detect_bounce(&analysis_observations, &fit_options)?;
        let mut measurement = detection.measurement;
        let mut event = detection.event;
        if let Some(calibration) = &calibration {
            attach_calibration_evidence(&mut measurement, calibration);
        }
        event.participant_entity_ids = vec!["track-1".into()];
        measurements.push(measurement);
        event_hypotheses.push(event);
    }

    let mut entities = vec![Entity {
        id: "track-1".into(),
        entity_type: "tracked_object".into(),
        label: Some("Input track".into()),
    }];
    let mut relationships = Vec::new();
    if let Some(event) = event_hypotheses.first() {
        // A contact surface is only claimed when the event hypothesis is
        // actually supported; indeterminate events assert no relationship
        // (matches the Python mirror's world-model contract).
        if event.event_status != EventStatus::Indeterminate {
            entities.push(Entity {
                id: "surface-1".into(),
                entity_type: "contact_surface_hypothesis".into(),
                label: None,
            });
            relationships.push(metron_kernel::Relationship {
                id: "contact-1".into(),
                subject_id: "track-1".into(),
                predicate: "contacts".into(),
                object_id: "surface-1".into(),
                evidence_observation_ids: event.evidence_observation_ids.clone(),
            });
        }
    }
    let mut model = WorldModel {
        observations,
        entities,
        measurements,
        relationships,
        event_hypotheses,
        ..WorldModel::default()
    };
    if let Some(calibration) = calibration {
        model.calibrations.push(calibration);
    }
    Ok(ResultEnvelope::new(
        options.analysis_id.expect("required by argument parser"),
        model,
    )
    .to_json()?)
}

fn is_help_request(arguments: &[String]) -> bool {
    arguments.len() == 1 && matches!(arguments[0].as_str(), "--help" | "-h")
}

fn main() {
    let arguments = env::args().skip(1).collect::<Vec<_>>();
    if is_help_request(&arguments) {
        println!("{}", usage());
        return;
    }
    let result =
        parse_args(arguments).and_then(|options| run(options).map_err(|error| error.to_string()));
    match result {
        Ok(json) => println!("{json}"),
        Err(error) => {
            eprintln!("metron-kernel: {error}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_help_as_successful_cli_mode() {
        assert!(is_help_request(&["--help".into()]));
        assert!(is_help_request(&["-h".into()]));
        assert!(!is_help_request(&["--input".into(), "--help".into()]));
        assert!(!is_help_request(&[]));
    }

    #[test]
    fn parses_csv_rows_with_quoted_commas() {
        let input =
            "id,source_id,timestamp_s,x_px,y_px\n\"object,center\",clip-1,0,1,2\nnext,clip-1,0.5,3,4\n";
        let observations = parse_observations(input).unwrap();
        assert_eq!(observations.len(), 2);
        assert_eq!(observations[0].id, "object,center");
    }

    #[test]
    fn rejects_partial_calibration_options() {
        let result = parse_args([
            "--input".into(),
            "track.csv".into(),
            "--analysis-id".into(),
            "test".into(),
            "--reference-px".into(),
            "100".into(),
        ]);
        assert!(result.unwrap_err().contains("calibration requires"));
    }

    #[test]
    fn rejects_out_of_range_confidence_and_significance() {
        let result = parse_args([
            "--input".into(),
            "track.csv".into(),
            "--analysis-id".into(),
            "test".into(),
            "--confidence-level".into(),
            "1.2".into(),
        ]);
        assert!(result.unwrap_err().contains("--confidence-level"));
        let result = parse_args([
            "--input".into(),
            "track.csv".into(),
            "--analysis-id".into(),
            "test".into(),
            "--acceleration-significance".into(),
            "0".into(),
        ]);
        assert!(result.unwrap_err().contains("--acceleration-significance"));
    }

    #[test]
    fn parses_provider_specific_perception_scores() {
        let csv = "id,source_id,timestamp_s,x_px,y_px,perception_score,perception_score_metric,perception_provider\na,clip,0,1,2,,,\nb,clip,1,3,4,-0.2,tm_ccoeff_normed,opencv_template_matching\n";
        let observations = parse_observations(csv).unwrap();
        assert!(observations[0].perception_score.is_none());
        let score = observations[1].perception_score.as_ref().unwrap();
        assert_eq!(score.value, -0.2);
        assert_eq!(score.metric, "tm_ccoeff_normed");
    }

    #[test]
    fn rejects_incomplete_perception_score_metadata() {
        let csv = "id,source_id,timestamp_s,x_px,y_px,perception_score,perception_score_metric,perception_provider\na,clip,0,1,2,0.9,,\nb,clip,1,3,4,0.8,metric,provider\n";
        assert!(parse_observations(csv)
            .unwrap_err()
            .contains("supplied together"));
    }

    #[test]
    fn rejects_bad_csv_shape() {
        assert!(parse_observations("id,time\na,0\n")
            .unwrap_err()
            .contains("expected header"));
    }

    fn run_with_csv(csv: &str, extra: &[&str]) -> String {
        let mut arguments: Vec<String> = vec![
            "--input".into(),
            "-".into(),
            "--analysis-id".into(),
            "test-run".into(),
        ];
        arguments.extend(extra.iter().map(|value| value.to_string()));
        let options = parse_args(arguments).unwrap();
        // Replace stdin with an in-memory CSV by calling the internal pieces.
        let observations = parse_observations(csv).unwrap();
        let fit_options = options.fit_options();
        let linear = fit_linear_trajectory_with_options(&observations, &fit_options).unwrap();
        let mut measurements = vec![linear.velocity];
        if observations.len() >= 3 {
            let quadratic =
                fit_quadratic_trajectory_with_options(&observations, &fit_options).unwrap();
            measurements.push(quadratic.velocity_at_reference);
            measurements.push(quadratic.acceleration);
        }
        let mut event_hypotheses = Vec::new();
        if observations.len() >= 4 {
            let detection = detect_bounce(&observations, &fit_options).unwrap();
            let measurement = detection.measurement;
            let mut event = detection.event;
            event.participant_entity_ids = vec!["track-1".into()];
            measurements.push(measurement);
            event_hypotheses.push(event);
        }
        let model = WorldModel {
            observations,
            entities: vec![Entity {
                id: "track-1".into(),
                entity_type: "tracked_object".into(),
                label: Some("Input track".into()),
            }],
            measurements,
            event_hypotheses,
            ..WorldModel::default()
        };
        ResultEnvelope::new("test-run", model).to_json().unwrap()
    }

    #[test]
    fn emits_valid_v2_json_for_simple_linear_track() {
        let json = run_with_csv(
            "id,source_id,timestamp_s,x_px,y_px\na,clip,0,0,0\nb,clip,1,1,1\n",
            &[],
        );
        assert!(json.contains("\"schema_version\":3"));
        assert!(json.contains("\"quantity\":\"mean_coordinate_velocity\""));
        assert!(json.contains("\"unit\":\"image_px/s\""));
        assert!(!json.contains("\"event_hypotheses\":[{"));
    }

    #[test]
    fn emits_quadratic_and_bounce_measurements_for_curved_track() {
        let csv = "id,source_id,timestamp_s,x_px,y_px\n\
f0,clip,0.0,10,100\n\
f1,clip,0.05,12,115.5\n\
f2,clip,0.1,14,131\n\
f3,clip,0.15,16,146.5\n\
f4,clip,0.2,18,162\n\
f5,clip,0.25,20,177.5\n\
f6,clip,0.3,22,193\n\
f7,clip,0.35,24,208.5\n\
f8,clip,0.4,26,214\n\
f9,clip,0.45,28,209.5\n\
f10,clip,0.5,30,195\n\
f11,clip,0.55,32,170.5\n";
        let json = run_with_csv(csv, &[]);
        assert!(json.contains("\"quantity\":\"coordinate_acceleration\""));
        assert!(json.contains("\"event_type\":\"bounce\""));
        assert!(
            json.contains("\"event_status\":\"confirmed\"")
                || json.contains("\"event_status\":\"provisional\"")
        );
        assert!(json.contains("\"uncertainty_status\":{\"status\":\"quantified\""));
    }
}
