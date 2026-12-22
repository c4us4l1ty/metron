//! Versioned analysis-result envelope for downstream consumers.

use crate::world::{Entity, EventHypothesis, Relationship, WorldModel, WorldModelError};
use crate::{
    EventStatus, Measurement, Observation, PerceptionScore, PlanarScaleCalibration, ResultStatus,
    UncertaintyStatus,
};
use std::fmt;

pub const RESULT_SCHEMA_VERSION: u32 = 3;

#[derive(Debug, Clone, PartialEq)]
pub struct ResultEnvelope {
    pub schema_version: u32,
    pub analysis_id: String,
    pub world_model: WorldModel,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResultValidationError {
    EmptyAnalysisId,
    UnsupportedSchemaVersion { found: u32, supported: u32 },
    InvalidWorldModel(WorldModelError),
    InvalidJson { message: String },
}

impl fmt::Display for ResultValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ResultValidationError {}

impl ResultEnvelope {
    pub fn new(analysis_id: impl Into<String>, world_model: WorldModel) -> Self {
        Self {
            schema_version: RESULT_SCHEMA_VERSION,
            analysis_id: analysis_id.into(),
            world_model,
        }
    }

    /// Validate envelope version and the contained model before publishing it.
    pub fn validate(&self) -> Result<(), ResultValidationError> {
        if self.schema_version != RESULT_SCHEMA_VERSION {
            return Err(ResultValidationError::UnsupportedSchemaVersion {
                found: self.schema_version,
                supported: RESULT_SCHEMA_VERSION,
            });
        }
        if self.analysis_id.trim().is_empty() {
            return Err(ResultValidationError::EmptyAnalysisId);
        }
        self.world_model
            .validate()
            .map_err(ResultValidationError::InvalidWorldModel)
    }

    /// Encode this validated result using the current JSON Schema field names.
    ///
    /// Kept dependency-free for the kernel. The schema fixture is the wire
    /// contract; this method is covered by CI JSON parsing and round-trip shape
    /// tests. It refuses invalid models rather than serializing broken claims.
    pub fn to_json(&self) -> Result<String, ResultValidationError> {
        self.validate()?;
        let model = &self.world_model;
        let observations = model
            .observations
            .iter()
            .map(encode_observation)
            .collect::<Vec<_>>()
            .join(",");
        let entities = model
            .entities
            .iter()
            .map(|entity| {
                format!(
                    "{{\"id\":{},\"entity_type\":{},\"label\":{}}}",
                    json_string(&entity.id),
                    json_string(&entity.entity_type),
                    entity
                        .label
                        .as_deref()
                        .map(json_string)
                        .unwrap_or_else(|| "null".into())
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let calibrations = model
            .calibrations
            .iter()
            .map(encode_calibration)
            .collect::<Vec<_>>()
            .join(",");
        let measurements = model
            .measurements
            .iter()
            .map(encode_measurement)
            .collect::<Vec<_>>()
            .join(",");
        let relationships = model.relationships.iter().map(|relationship| format!(
            "{{\"id\":{},\"subject_id\":{},\"predicate\":{},\"object_id\":{},\"evidence_observation_ids\":{}}}",
            json_string(&relationship.id), json_string(&relationship.subject_id),
            json_string(&relationship.predicate), json_string(&relationship.object_id),
            json_string_array(&relationship.evidence_observation_ids)
        )).collect::<Vec<_>>().join(",");
        let events = model.event_hypotheses.iter().map(|event| format!(
            "{{\"id\":{},\"event_type\":{},\"start_time_s\":{},\"end_time_s\":{},\"participant_entity_ids\":{},\"evidence_observation_ids\":{},\"confidence\":{},\"confidence_basis\":{},\"event_status\":{},\"uncertainty\":{}}}",
            json_string(&event.id), json_string(&event.event_type), event.start_time_s,
            event.end_time_s, json_string_array(&event.participant_entity_ids),
            json_string_array(&event.evidence_observation_ids),
            event.confidence.map(|value| value.to_string()).unwrap_or_else(|| "null".into()),
            event.confidence_basis.as_deref().map(json_string).unwrap_or_else(|| "null".into()),
            json_string(event.event_status.as_str()),
            encode_uncertainty_status(&event.uncertainty_status)
        )).collect::<Vec<_>>().join(",");
        Ok(format!(
            "{{\"schema_version\":{},\"analysis_id\":{},\"world_model\":{{\"observations\":[{}],\"entities\":[{}],\"calibrations\":[{}],\"measurements\":[{}],\"relationships\":[{}],\"event_hypotheses\":[{}]}}}}",
            self.schema_version, json_string(&self.analysis_id), observations, entities,
            calibrations, measurements, relationships, events
        ))
    }
}

fn json_string(value: &str) -> String {
    let mut result = String::from("\"");
    for character in value.chars() {
        match character {
            '"' => result.push_str("\\\""),
            '\\' => result.push_str("\\\\"),
            '\u{08}' => result.push_str("\\b"),
            '\u{0C}' => result.push_str("\\f"),
            '\n' => result.push_str("\\n"),
            '\r' => result.push_str("\\r"),
            '\t' => result.push_str("\\t"),
            character if character <= '\u{1F}' || character == '\u{7F}' => {
                result.push_str(&format!("\\u{:04x}", character as u32));
            }
            character => result.push(character),
        }
    }
    result.push('"');
    result
}

fn json_string_array(values: &[String]) -> String {
    format!(
        "[{}]",
        values
            .iter()
            .map(|value| json_string(value))
            .collect::<Vec<_>>()
            .join(",")
    )
}

fn json_number_array(values: &[f64]) -> String {
    format!(
        "[{}]",
        values
            .iter()
            .map(f64::to_string)
            .collect::<Vec<_>>()
            .join(",")
    )
}

/// Minimal dependency-free JSON value used for decoding stored results.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(entries) => entries
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value),
            _ => None,
        }
    }
}

fn json_error<T>(message: impl Into<String>) -> Result<T, ResultValidationError> {
    Err(ResultValidationError::InvalidJson {
        message: message.into(),
    })
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    position: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            position: 0,
            depth: 0,
        }
    }

    fn skip_whitespace(&mut self) {
        while let Some(byte) = self.bytes.get(self.position) {
            if matches!(byte, b' ' | b'\t' | b'\n' | b'\r') {
                self.position += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.position).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue, ResultValidationError> {
        if self.depth > 64 {
            return json_error("JSON nesting depth exceeded");
        }
        self.skip_whitespace();
        match self.peek() {
            Some(b'n') => self.parse_literal("null", JsonValue::Null),
            Some(b't') => self.parse_literal("true", JsonValue::Bool(true)),
            Some(b'f') => self.parse_literal("false", JsonValue::Bool(false)),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_object(),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number(),
            Some(other) => json_error(format!(
                "unexpected character {:?} at byte {}",
                other as char, self.position
            )),
            None => json_error("unexpected end of JSON input"),
        }
    }

    fn parse_literal(
        &mut self,
        literal: &str,
        value: JsonValue,
    ) -> Result<JsonValue, ResultValidationError> {
        if self.bytes[self.position..].starts_with(literal.as_bytes()) {
            self.position += literal.len();
            Ok(value)
        } else {
            json_error(format!("invalid literal at byte {}", self.position))
        }
    }

    fn parse_string(&mut self) -> Result<String, ResultValidationError> {
        if self.peek() != Some(b'"') {
            return json_error("expected string");
        }
        self.position += 1;
        let mut output = String::new();
        while let Some(byte) = self.peek() {
            self.position += 1;
            match byte {
                b'"' => return Ok(output),
                b'\\' => {
                    let escape = match self.peek() {
                        Some(value) => value,
                        None => return json_error("unterminated escape sequence"),
                    };
                    self.position += 1;
                    match escape {
                        b'"' => output.push('"'),
                        b'\\' => output.push('\\'),
                        b'/' => output.push('/'),
                        b'b' => output.push('\u{08}'),
                        b'f' => output.push('\u{0C}'),
                        b'n' => output.push('\n'),
                        b'r' => output.push('\r'),
                        b't' => output.push('\t'),
                        b'u' => {
                            let first = self.parse_hex_quad()?;
                            if (0xD800..=0xDBFF).contains(&first) {
                                if self.peek() == Some(b'\\') {
                                    self.position += 1;
                                    if self.peek() != Some(b'u') {
                                        return json_error("invalid surrogate pair");
                                    }
                                    self.position += 1;
                                    let second = self.parse_hex_quad()?;
                                    if !(0xDC00..=0xDFFF).contains(&second) {
                                        return json_error("invalid surrogate pair");
                                    }
                                    let combined =
                                        0x10000 + ((first - 0xD800) << 10) + (second - 0xDC00);
                                    output.push(char::from_u32(combined).ok_or_else(|| {
                                        ResultValidationError::InvalidJson {
                                            message: "invalid unicode escape".into(),
                                        }
                                    })?);
                                } else {
                                    return json_error("unpaired surrogate escape");
                                }
                            } else {
                                output.push(char::from_u32(first).ok_or_else(|| {
                                    ResultValidationError::InvalidJson {
                                        message: "invalid unicode escape".into(),
                                    }
                                })?);
                            }
                        }
                        _ => {
                            return json_error(format!("invalid escape at byte {}", self.position))
                        }
                    }
                }
                byte if byte < 0x20 => {
                    return json_error("unescaped control character in string");
                }
                byte if byte < 0x80 => output.push(byte as char),
                _ => {
                    // Decode a UTF-8 sequence starting at position - 1.
                    let start = self.position - 1;
                    let width = match byte {
                        0xC0..=0xDF => 2,
                        0xE0..=0xEF => 3,
                        0xF0..=0xF7 => 4,
                        _ => return json_error("invalid UTF-8 in string"),
                    };
                    if start + width > self.bytes.len() {
                        return json_error("truncated UTF-8 in string");
                    }
                    let slice =
                        std::str::from_utf8(&self.bytes[start..start + width]).map_err(|_| {
                            ResultValidationError::InvalidJson {
                                message: "invalid UTF-8 in string".into(),
                            }
                        })?;
                    output.push_str(slice);
                    self.position = start + width;
                }
            }
        }
        json_error("unterminated string")
    }

    fn parse_hex_quad(&mut self) -> Result<u32, ResultValidationError> {
        let slice = self
            .bytes
            .get(self.position..self.position + 4)
            .ok_or_else(|| ResultValidationError::InvalidJson {
                message: "truncated unicode escape".into(),
            })?;
        let text = std::str::from_utf8(slice).map_err(|_| ResultValidationError::InvalidJson {
            message: "invalid unicode escape".into(),
        })?;
        let value =
            u32::from_str_radix(text, 16).map_err(|_| ResultValidationError::InvalidJson {
                message: "invalid unicode escape".into(),
            })?;
        self.position += 4;
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<JsonValue, ResultValidationError> {
        let start = self.position;
        if self.peek() == Some(b'-') {
            self.position += 1;
        }
        while let Some(byte) = self.peek() {
            if matches!(byte, b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-') {
                self.position += 1;
            } else {
                break;
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.position]).map_err(|_| {
            ResultValidationError::InvalidJson {
                message: "invalid number".into(),
            }
        })?;
        let value = text
            .parse::<f64>()
            .map_err(|_| ResultValidationError::InvalidJson {
                message: format!("invalid number literal {text:?}"),
            })?;
        if !value.is_finite() {
            return json_error("number is not finite");
        }
        Ok(JsonValue::Number(value))
    }

    fn parse_array(&mut self) -> Result<JsonValue, ResultValidationError> {
        self.position += 1;
        self.depth += 1;
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(b']') {
            self.position += 1;
            self.depth -= 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_whitespace();
            match self.peek() {
                Some(b',') => {
                    self.position += 1;
                }
                Some(b']') => {
                    self.position += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return json_error("expected ',' or ']' in array"),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, ResultValidationError> {
        self.position += 1;
        self.depth += 1;
        let mut entries = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(b'}') {
            self.position += 1;
            self.depth -= 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_whitespace();
            let key = self.parse_string()?;
            self.skip_whitespace();
            if self.peek() != Some(b':') {
                return json_error("expected ':' after object key");
            }
            self.position += 1;
            let value = self.parse_value()?;
            entries.push((key, value));
            self.skip_whitespace();
            match self.peek() {
                Some(b',') => {
                    self.position += 1;
                }
                Some(b'}') => {
                    self.position += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Object(entries));
                }
                _ => return json_error("expected ',' or '}' in object"),
            }
        }
    }
}

/// Parse a JSON document into a generic value tree.
pub fn parse_json(input: &str) -> Result<JsonValue, ResultValidationError> {
    let mut parser = JsonParser::new(input);
    let value = parser.parse_value()?;
    parser.skip_whitespace();
    if parser.position != parser.bytes.len() {
        return json_error("trailing content after JSON document");
    }
    Ok(value)
}

fn required<'a>(value: &'a JsonValue, key: &str) -> Result<&'a JsonValue, ResultValidationError> {
    value
        .get(key)
        .ok_or_else(|| ResultValidationError::InvalidJson {
            message: format!("missing required field {key:?}"),
        })
}

fn as_string(value: &JsonValue, context: &str) -> Result<String, ResultValidationError> {
    match value {
        JsonValue::String(text) => Ok(text.clone()),
        _ => json_error(format!("{context} must be a string")),
    }
}

fn as_number(value: &JsonValue, context: &str) -> Result<f64, ResultValidationError> {
    match value {
        JsonValue::Number(number) => Ok(*number),
        _ => json_error(format!("{context} must be a number")),
    }
}

fn as_optional_number(
    value: &JsonValue,
    context: &str,
) -> Result<Option<f64>, ResultValidationError> {
    match value {
        JsonValue::Null => Ok(None),
        JsonValue::Number(number) => Ok(Some(*number)),
        _ => json_error(format!("{context} must be a number or null")),
    }
}

fn as_string_array(value: &JsonValue, context: &str) -> Result<Vec<String>, ResultValidationError> {
    match value {
        JsonValue::Array(items) => items.iter().map(|item| as_string(item, context)).collect(),
        _ => json_error(format!("{context} must be an array of strings")),
    }
}

fn as_optional_number_array(
    value: &JsonValue,
    context: &str,
) -> Result<Option<Vec<f64>>, ResultValidationError> {
    match value {
        JsonValue::Null => Ok(None),
        JsonValue::Array(items) => items
            .iter()
            .map(|item| as_number(item, context))
            .collect::<Result<Vec<_>, _>>()
            .map(Some),
        _ => json_error(format!("{context} must be an array of numbers or null")),
    }
}

fn as_number_array(value: &JsonValue, context: &str) -> Result<Vec<f64>, ResultValidationError> {
    match value {
        JsonValue::Array(items) => items.iter().map(|item| as_number(item, context)).collect(),
        _ => json_error(format!("{context} must be an array of numbers")),
    }
}

fn decode_uncertainty_status(
    value: &JsonValue,
) -> Result<UncertaintyStatus, ResultValidationError> {
    let status = as_string(required(value, "status")?, "uncertainty_status.status")?;
    match status.as_str() {
        "not_quantified" => Ok(UncertaintyStatus::NotQuantified {
            reason: as_string(required(value, "reason")?, "uncertainty_status.reason")?,
        }),
        "quantified" => Ok(UncertaintyStatus::Quantified {
            method: as_string(required(value, "method")?, "uncertainty_status.method")?,
            confidence_level: as_number(
                required(value, "confidence_level")?,
                "uncertainty_status.confidence_level",
            )?,
            assumptions: as_string_array(
                required(value, "assumptions")?,
                "uncertainty_status.assumptions",
            )?,
        }),
        other => json_error(format!("unknown uncertainty status {other:?}")),
    }
}

fn decode_event_status(value: &JsonValue) -> Result<EventStatus, ResultValidationError> {
    match as_string(value, "event_status")?.as_str() {
        "indeterminate" => Ok(EventStatus::Indeterminate),
        "provisional" => Ok(EventStatus::Provisional),
        "confirmed" => Ok(EventStatus::Confirmed),
        other => json_error(format!("unknown event status {other:?}")),
    }
}

fn decode_observation(value: &JsonValue) -> Result<Observation, ResultValidationError> {
    let perception_score = match required(value, "perception_score")? {
        JsonValue::Null => None,
        score @ JsonValue::Object(_) => Some(PerceptionScore {
            value: as_number(required(score, "value")?, "perception_score.value")?,
            metric: as_string(required(score, "metric")?, "perception_score.metric")?,
            provider: as_string(required(score, "provider")?, "perception_score.provider")?,
        }),
        _ => return json_error("perception_score must be an object or null"),
    };
    Ok(Observation {
        id: as_string(required(value, "id")?, "observation.id")?,
        source_id: as_string(required(value, "source_id")?, "observation.source_id")?,
        timestamp_s: as_number(required(value, "timestamp_s")?, "observation.timestamp_s")?,
        coordinates: as_number_array(required(value, "coordinates")?, "observation.coordinates")?,
        coordinate_frame: as_string(
            required(value, "coordinate_frame")?,
            "observation.coordinate_frame",
        )?,
        perception_score,
    })
}

fn decode_entity(value: &JsonValue) -> Result<Entity, ResultValidationError> {
    let label = match required(value, "label")? {
        JsonValue::Null => None,
        JsonValue::String(text) => Some(text.clone()),
        _ => return json_error("entity.label must be a string or null"),
    };
    Ok(Entity {
        id: as_string(required(value, "id")?, "entity.id")?,
        entity_type: as_string(required(value, "entity_type")?, "entity.entity_type")?,
        label,
    })
}

fn decode_calibration(value: &JsonValue) -> Result<PlanarScaleCalibration, ResultValidationError> {
    let origin = as_number_array(required(value, "origin_px")?, "calibration.origin_px")?;
    if origin.len() != 2 {
        return json_error("calibration.origin_px must contain exactly two numbers");
    }
    Ok(PlanarScaleCalibration {
        calibration_id: as_string(
            required(value, "calibration_id")?,
            "calibration.calibration_id",
        )?,
        source_frame: as_string(required(value, "source_frame")?, "calibration.source_frame")?,
        world_frame: as_string(required(value, "world_frame")?, "calibration.world_frame")?,
        origin_px: [origin[0], origin[1]],
        meters_per_pixel: as_number(
            required(value, "meters_per_pixel")?,
            "calibration.meters_per_pixel",
        )?,
    })
}

fn decode_measurement(value: &JsonValue) -> Result<Measurement, ResultValidationError> {
    let status = match as_string(required(value, "status")?, "measurement.status")?.as_str() {
        "estimated" => ResultStatus::Estimated,
        "calibrated_estimate" => ResultStatus::CalibratedEstimate,
        "indeterminate" => ResultStatus::Indeterminate,
        other => return json_error(format!("unknown measurement status {other:?}")),
    };
    Ok(Measurement {
        id: as_string(required(value, "id")?, "measurement.id")?,
        quantity: as_string(required(value, "quantity")?, "measurement.quantity")?,
        value: as_optional_number_array(required(value, "value")?, "measurement.value")?,
        uncertainty: as_optional_number_array(
            required(value, "uncertainty")?,
            "measurement.uncertainty",
        )?,
        unit: as_string(required(value, "unit")?, "measurement.unit")?,
        coordinate_frame: as_string(
            required(value, "coordinate_frame")?,
            "measurement.coordinate_frame",
        )?,
        status,
        event_status: decode_event_status(required(value, "event_status")?)?,
        method: as_string(required(value, "method")?, "measurement.method")?,
        evidence_ids: as_string_array(
            required(value, "evidence_ids")?,
            "measurement.evidence_ids",
        )?,
        limitations: as_string_array(required(value, "limitations")?, "measurement.limitations")?,
        uncertainty_status: decode_uncertainty_status(required(value, "uncertainty_status")?)?,
    })
}

fn decode_relationship(value: &JsonValue) -> Result<Relationship, ResultValidationError> {
    Ok(Relationship {
        id: as_string(required(value, "id")?, "relationship.id")?,
        subject_id: as_string(required(value, "subject_id")?, "relationship.subject_id")?,
        predicate: as_string(required(value, "predicate")?, "relationship.predicate")?,
        object_id: as_string(required(value, "object_id")?, "relationship.object_id")?,
        evidence_observation_ids: as_string_array(
            required(value, "evidence_observation_ids")?,
            "relationship.evidence_observation_ids",
        )?,
    })
}

fn decode_event(value: &JsonValue) -> Result<EventHypothesis, ResultValidationError> {
    let confidence_basis = match required(value, "confidence_basis")? {
        JsonValue::Null => None,
        JsonValue::String(text) => Some(text.clone()),
        _ => return json_error("event.confidence_basis must be a string or null"),
    };
    Ok(EventHypothesis {
        id: as_string(required(value, "id")?, "event.id")?,
        event_type: as_string(required(value, "event_type")?, "event.event_type")?,
        start_time_s: as_number(required(value, "start_time_s")?, "event.start_time_s")?,
        end_time_s: as_number(required(value, "end_time_s")?, "event.end_time_s")?,
        participant_entity_ids: as_string_array(
            required(value, "participant_entity_ids")?,
            "event.participant_entity_ids",
        )?,
        evidence_observation_ids: as_string_array(
            required(value, "evidence_observation_ids")?,
            "event.evidence_observation_ids",
        )?,
        confidence: as_optional_number(required(value, "confidence")?, "event.confidence")?,
        confidence_basis,
        event_status: decode_event_status(required(value, "event_status")?)?,
        uncertainty_status: decode_uncertainty_status(required(value, "uncertainty")?)?,
    })
}

fn decode_array<T>(
    value: &JsonValue,
    context: &str,
    decoder: impl Fn(&JsonValue) -> Result<T, ResultValidationError>,
) -> Result<Vec<T>, ResultValidationError> {
    match value {
        JsonValue::Array(items) => items.iter().map(decoder).collect(),
        _ => json_error(format!("{context} must be an array")),
    }
}

impl ResultEnvelope {
    /// Decode and validate a result envelope from JSON.
    ///
    /// Only the current schema version is accepted. The decoded model is
    /// validated with the same structural rules as `validate`, so a document
    /// that passes this decoder is safe to treat as a `WorldModel`.
    pub fn from_json(input: &str) -> Result<Self, ResultValidationError> {
        let document = parse_json(input)?;
        if !matches!(document, JsonValue::Object(_)) {
            return json_error("result envelope must be a JSON object");
        }
        let version_value = required(&document, "schema_version")?;
        let version_number = match version_value {
            JsonValue::Number(value) => *value,
            _ => return json_error("schema_version must be a number"),
        };
        if version_number.fract() != 0.0 || version_number < 0.0 {
            return json_error("schema_version must be a non-negative integer");
        }
        let schema_version = version_number as u32;
        if schema_version != RESULT_SCHEMA_VERSION {
            return Err(ResultValidationError::UnsupportedSchemaVersion {
                found: schema_version,
                supported: RESULT_SCHEMA_VERSION,
            });
        }
        let analysis_id = as_string(required(&document, "analysis_id")?, "analysis_id")?;
        let world = required(&document, "world_model")?;
        let world_model = WorldModel {
            observations: decode_array(
                required(world, "observations")?,
                "world_model.observations",
                decode_observation,
            )?,
            entities: decode_array(
                required(world, "entities")?,
                "world_model.entities",
                decode_entity,
            )?,
            calibrations: decode_array(
                required(world, "calibrations")?,
                "world_model.calibrations",
                decode_calibration,
            )?,
            measurements: decode_array(
                required(world, "measurements")?,
                "world_model.measurements",
                decode_measurement,
            )?,
            relationships: decode_array(
                required(world, "relationships")?,
                "world_model.relationships",
                decode_relationship,
            )?,
            event_hypotheses: decode_array(
                required(world, "event_hypotheses")?,
                "world_model.event_hypotheses",
                decode_event,
            )?,
        };
        let envelope = Self {
            schema_version,
            analysis_id,
            world_model,
        };
        envelope.validate()?;
        Ok(envelope)
    }
}

fn encode_observation(observation: &Observation) -> String {
    let perception_score = observation
        .perception_score
        .as_ref()
        .map(|score: &PerceptionScore| {
            format!(
                "{{\"value\":{},\"metric\":{},\"provider\":{}}}",
                score.value,
                json_string(&score.metric),
                json_string(&score.provider)
            )
        })
        .unwrap_or_else(|| "null".into());
    format!(
        "{{\"id\":{},\"source_id\":{},\"timestamp_s\":{},\"coordinates\":{},\"coordinate_frame\":{},\"perception_score\":{}}}",
        json_string(&observation.id), json_string(&observation.source_id),
        observation.timestamp_s, json_number_array(&observation.coordinates),
        json_string(&observation.coordinate_frame), perception_score
    )
}

fn encode_calibration(calibration: &PlanarScaleCalibration) -> String {
    format!(
        "{{\"calibration_id\":{},\"source_frame\":{},\"world_frame\":{},\"origin_px\":[{},{}],\"meters_per_pixel\":{}}}",
        json_string(&calibration.calibration_id), json_string(&calibration.source_frame),
        json_string(&calibration.world_frame), calibration.origin_px[0],
        calibration.origin_px[1], calibration.meters_per_pixel
    )
}

fn encode_uncertainty_status(status: &UncertaintyStatus) -> String {
    match status {
        UncertaintyStatus::NotQuantified { reason } => format!(
            "{{\"status\":\"not_quantified\",\"reason\":{}}}",
            json_string(reason)
        ),
        UncertaintyStatus::Quantified {
            method,
            confidence_level,
            assumptions,
        } => format!(
            "{{\"status\":\"quantified\",\"method\":{},\"confidence_level\":{},\"assumptions\":{}}}",
            json_string(method),
            confidence_level,
            json_string_array(assumptions)
        ),
    }
}

fn encode_measurement(measurement: &Measurement) -> String {
    let status = measurement.status.as_str();
    let value = measurement
        .value
        .as_deref()
        .map(json_number_array)
        .unwrap_or_else(|| "null".into());
    let uncertainty = measurement
        .uncertainty
        .as_deref()
        .map(json_number_array)
        .unwrap_or_else(|| "null".into());
    format!(
        "{{\"id\":{},\"quantity\":{},\"value\":{},\"uncertainty\":{},\"unit\":{},\"coordinate_frame\":{},\"status\":{},\"event_status\":{},\"method\":{},\"evidence_ids\":{},\"limitations\":{},\"uncertainty_status\":{}}}",
        json_string(&measurement.id), json_string(&measurement.quantity), value, uncertainty,
        json_string(&measurement.unit), json_string(&measurement.coordinate_frame),
        json_string(status), json_string(measurement.event_status.as_str()),
        json_string(&measurement.method),
        json_string_array(&measurement.evidence_ids),
        json_string_array(&measurement.limitations),
        encode_uncertainty_status(&measurement.uncertainty_status)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EventStatus, ResultStatus};

    #[test]
    fn envelope_sets_and_validates_current_schema() {
        let envelope = ResultEnvelope::new("analysis-123", WorldModel::default());
        assert_eq!(envelope.schema_version, RESULT_SCHEMA_VERSION);
        assert_eq!(envelope.validate(), Ok(()));
    }

    #[test]
    fn json_encoding_escapes_strings_and_preserves_indeterminate_values() {
        let model = WorldModel {
            observations: vec![Observation {
                id: "obs\"\\\\\n".into(),
                source_id: "source-1".into(),
                timestamp_s: 0.0,
                coordinates: vec![1.0, 2.0],
                coordinate_frame: "image_px".into(),
                perception_score: Some(PerceptionScore {
                    value: -0.25,
                    metric: "tm_ccoeff_normed".into(),
                    provider: "opencv_template_matching".into(),
                }),
            }],
            measurements: vec![Measurement {
                id: "depth-1".into(),
                quantity: "depth".into(),
                value: None,
                uncertainty: None,
                unit: "m".into(),
                coordinate_frame: "camera".into(),
                status: ResultStatus::Indeterminate,
                event_status: EventStatus::Indeterminate,
                method: "identifiability_check".into(),
                evidence_ids: vec!["obs\"\\\\\n".into()],
                limitations: vec!["not identifiable".into()],
                uncertainty_status: UncertaintyStatus::NotQuantified {
                    reason: "insufficient evidence".into(),
                },
            }],
            ..WorldModel::default()
        };
        let json = ResultEnvelope::new("analysis-1", model).to_json().unwrap();
        assert!(json.contains("\"value\":null"));
        assert!(json.contains(&format!("\"id\":{}", json_string("obs\"\\\\\n"))));
        assert!(json.contains("\"perception_score\":{\"value\":-0.25,\"metric\":\"tm_ccoeff_normed\",\"provider\":\"opencv_template_matching\"}"));
        assert!(json.starts_with("{\"schema_version\":3,"));
        assert!(json.ends_with("}}"));
    }

    #[test]
    fn envelope_rejects_unknown_schema_and_empty_id() {
        let mut envelope = ResultEnvelope::new("analysis-123", WorldModel::default());
        envelope.schema_version = RESULT_SCHEMA_VERSION + 1;
        assert!(matches!(
            envelope.validate(),
            Err(ResultValidationError::UnsupportedSchemaVersion { .. })
        ));
        envelope.schema_version = RESULT_SCHEMA_VERSION;
        envelope.analysis_id = "  ".into();
        assert_eq!(
            envelope.validate(),
            Err(ResultValidationError::EmptyAnalysisId)
        );
    }

    #[test]
    fn json_encoding_emits_quantified_uncertainty_and_event_status() {
        use crate::world::EventHypothesis;
        let model = WorldModel {
            observations: vec![
                Observation {
                    id: "a".into(),
                    source_id: "s".into(),
                    timestamp_s: 0.0,
                    coordinates: vec![0.0, 0.0],
                    coordinate_frame: "image_px".into(),
                    perception_score: None,
                },
                Observation {
                    id: "b".into(),
                    source_id: "s".into(),
                    timestamp_s: 1.0,
                    coordinates: vec![1.0, 1.0],
                    coordinate_frame: "image_px".into(),
                    perception_score: None,
                },
            ],
            measurements: vec![Measurement {
                id: "v".into(),
                quantity: "mean_coordinate_velocity".into(),
                value: Some(vec![1.0, 1.0]),
                uncertainty: Some(vec![0.1, 0.2]),
                unit: "image_px/s".into(),
                coordinate_frame: "image_px".into(),
                status: ResultStatus::Estimated,
                event_status: EventStatus::Indeterminate,
                method: "ols".into(),
                evidence_ids: vec!["a".into(), "b".into()],
                limitations: vec!["model".into()],
                uncertainty_status: UncertaintyStatus::Quantified {
                    method: "ols_slope_se".into(),
                    confidence_level: 0.95,
                    assumptions: vec!["independent residuals".into()],
                },
            }],
            event_hypotheses: vec![EventHypothesis {
                id: "bounce-1".into(),
                event_type: "bounce".into(),
                start_time_s: 0.0,
                end_time_s: 1.0,
                participant_entity_ids: vec![],
                evidence_observation_ids: vec!["a".into(), "b".into()],
                confidence: None,
                confidence_basis: None,
                event_status: EventStatus::Confirmed,
                uncertainty_status: UncertaintyStatus::Quantified {
                    method: "student_t".into(),
                    confidence_level: 0.95,
                    assumptions: vec!["independent residuals".into()],
                },
            }],
            ..WorldModel::default()
        };
        let json = ResultEnvelope::new("analysis-u", model).to_json().unwrap();
        assert!(json.contains("\"uncertainty\":[0.1,0.2]"), "{json}");
        assert!(json.contains("\"uncertainty_status\":{\"status\":\"quantified\",\"method\":\"ols_slope_se\",\"confidence_level\":0.95,\"assumptions\":[\"independent residuals\"]}"), "{json}");
        assert!(json.contains("\"event_status\":\"confirmed\""), "{json}");
        assert!(
            json.contains("\"uncertainty\":{\"status\":\"quantified\",\"method\":\"student_t\""),
            "{json}"
        );
    }

    #[test]
    fn json_round_trip_preserves_validated_envelope() {
        use crate::world::EventHypothesis;
        use crate::{EventStatus, ResultStatus};
        let model = WorldModel {
            observations: vec![
                Observation {
                    id: "a".into(),
                    source_id: "s".into(),
                    timestamp_s: 0.0,
                    coordinates: vec![0.0, 1.5],
                    coordinate_frame: "image_px".into(),
                    perception_score: Some(PerceptionScore {
                        value: 0.9,
                        metric: "tm_ccoeff_normed".into(),
                        provider: "opencv_template_matching".into(),
                    }),
                },
                Observation {
                    id: "b".into(),
                    source_id: "s".into(),
                    timestamp_s: 0.1,
                    coordinates: vec![1.0, 2.5],
                    coordinate_frame: "image_px".into(),
                    perception_score: None,
                },
            ],
            entities: vec![Entity {
                id: "track-1".into(),
                entity_type: "tracked_object".into(),
                label: Some("Track \"quoted\"".into()),
            }],
            measurements: vec![Measurement {
                id: "v".into(),
                quantity: "mean_coordinate_velocity".into(),
                value: Some(vec![10.0, 10.0]),
                uncertainty: Some(vec![0.5, 0.25]),
                unit: "image_px/s".into(),
                coordinate_frame: "image_px".into(),
                status: ResultStatus::Estimated,
                event_status: EventStatus::Indeterminate,
                method: "ols".into(),
                evidence_ids: vec!["a".into(), "b".into()],
                limitations: vec!["model".into()],
                uncertainty_status: UncertaintyStatus::Quantified {
                    method: "ols_slope_se".into(),
                    confidence_level: 0.95,
                    assumptions: vec!["independent residuals".into()],
                },
            }],
            event_hypotheses: vec![EventHypothesis {
                id: "bounce-1".into(),
                event_type: "bounce".into(),
                start_time_s: 0.0,
                end_time_s: 0.1,
                participant_entity_ids: vec!["track-1".into()],
                evidence_observation_ids: vec!["a".into(), "b".into()],
                confidence: None,
                confidence_basis: None,
                event_status: EventStatus::Provisional,
                uncertainty_status: UncertaintyStatus::NotQuantified {
                    reason: "test".into(),
                },
            }],
            ..WorldModel::default()
        };
        let envelope = ResultEnvelope::new("round-trip", model);
        let encoded = envelope.to_json().unwrap();
        let decoded = ResultEnvelope::from_json(&encoded).unwrap();
        assert_eq!(decoded, envelope);
    }

    #[test]
    fn json_decoder_rejects_unsupported_versions_and_bad_input() {
        assert!(matches!(
            ResultEnvelope::from_json(
                "{\"schema_version\":2,\"analysis_id\":\"x\",\"world_model\":{}}"
            ),
            Err(ResultValidationError::UnsupportedSchemaVersion { found: 2, .. })
        ));
        assert!(matches!(
            ResultEnvelope::from_json("not json"),
            Err(ResultValidationError::InvalidJson { .. })
        ));
        assert!(matches!(
            ResultEnvelope::from_json("[]"),
            Err(ResultValidationError::InvalidJson { .. })
        ));
        // Strings with escapes and unicode survive decoding.
        let document = parse_json("{\"k\":\"a\\\"b\\n\\u00e9\"}").unwrap();
        assert_eq!(
            document.get("k"),
            Some(&JsonValue::String("a\"b\né".into()))
        );
    }

    #[test]
    fn json_decoder_rejects_structurally_invalid_measurements() {
        let json = r#"{"schema_version":3,"analysis_id":"x","world_model":{"observations":[],"entities":[],"calibrations":[],"measurements":[{"id":"m","quantity":"q","value":[1.0],"uncertainty":null,"unit":"u","coordinate_frame":"f","status":"estimated","event_status":"indeterminate","method":"method","evidence_ids":["missing"],"limitations":[],"uncertainty_status":{"status":"not_quantified","reason":"r"}}],"relationships":[],"event_hypotheses":[]}}"#;
        assert!(matches!(
            ResultEnvelope::from_json(json),
            Err(ResultValidationError::InvalidWorldModel(_))
        ));
    }
}
