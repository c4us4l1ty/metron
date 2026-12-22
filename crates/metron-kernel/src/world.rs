//! Minimal evidence-linked world-state records.
//!
//! These are hypotheses about a world, not declarations of objective truth.
//! Validation ensures references and time intervals are coherent; it does not
//! validate whether an event actually occurred in the physical world.

use crate::{
    EventStatus, Measurement, Observation, PlanarScaleCalibration, ResultStatus, UncertaintyStatus,
};
use std::collections::{HashMap, HashSet};
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub struct Entity {
    pub id: String,
    pub entity_type: String,
    pub label: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Relationship {
    pub id: String,
    pub subject_id: String,
    pub predicate: String,
    pub object_id: String,
    pub evidence_observation_ids: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EventHypothesis {
    pub id: String,
    pub event_type: String,
    pub start_time_s: f64,
    pub end_time_s: f64,
    pub participant_entity_ids: Vec<String>,
    pub evidence_observation_ids: Vec<String>,
    pub confidence: Option<f64>,
    pub confidence_basis: Option<String>,
    /// Whether the supporting estimators confirm the hypothesis, treat it as
    /// provisional, or leave it indeterminate.
    pub event_status: EventStatus,
    pub uncertainty_status: UncertaintyStatus,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct WorldModel {
    pub observations: Vec<Observation>,
    pub entities: Vec<Entity>,
    pub calibrations: Vec<PlanarScaleCalibration>,
    pub measurements: Vec<Measurement>,
    pub relationships: Vec<Relationship>,
    pub event_hypotheses: Vec<EventHypothesis>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorldModelError {
    EmptyId { kind: &'static str },
    DuplicateId { kind: &'static str, id: String },
    MissingEntity { id: String },
    MissingObservation { id: String },
    MissingCalibration { id: String },
    InvalidEventInterval { event_id: String },
    InvalidConfidence { event_id: String },
    ConfidenceWithoutBasis { event_id: String },
    ClaimWithoutEvidence { claim_id: String },
    EmptyClaimType { claim_id: String },
    EvidenceOutsideEventWindow { event_id: String },
    InvalidObservation { id: String },
    InvalidMeasurementValue { id: String },
    InvalidMeasurementMetadata { id: String },
    InvalidUncertainty { id: String },
    InvalidEventStatus { id: String },
    InvalidCalibration { id: String },
}

impl fmt::Display for WorldModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for WorldModelError {}

fn insert_unique(
    seen: &mut HashSet<String>,
    id: &str,
    kind: &'static str,
) -> Result<(), WorldModelError> {
    if id.trim().is_empty() {
        return Err(WorldModelError::EmptyId { kind });
    }
    if !seen.insert(id.to_owned()) {
        return Err(WorldModelError::DuplicateId {
            kind,
            id: id.to_owned(),
        });
    }
    Ok(())
}

fn validate_uncertainty(
    status: &UncertaintyStatus,
    value_components: Option<usize>,
    uncertainty: Option<&Vec<f64>>,
    claim_id: &str,
) -> Result<(), WorldModelError> {
    match (status, uncertainty) {
        (UncertaintyStatus::NotQuantified { reason }, width) => {
            if reason.trim().is_empty() || width.is_some() {
                return Err(WorldModelError::InvalidUncertainty {
                    id: claim_id.to_owned(),
                });
            }
        }
        (
            UncertaintyStatus::Quantified {
                method,
                confidence_level,
                assumptions,
            },
            widths,
        ) => {
            let some_widths = widths.ok_or_else(|| WorldModelError::InvalidUncertainty {
                id: claim_id.to_owned(),
            })?;
            let components = value_components.unwrap_or(some_widths.len());
            let valid = !method.trim().is_empty()
                && confidence_level.is_finite()
                && *confidence_level > 0.0
                && *confidence_level < 1.0
                && !assumptions.is_empty()
                && assumptions.iter().all(|item| !item.trim().is_empty())
                && some_widths.len() == components
                && some_widths
                    .iter()
                    .all(|width| width.is_finite() && *width >= 0.0);
            if !valid {
                return Err(WorldModelError::InvalidUncertainty {
                    id: claim_id.to_owned(),
                });
            }
        }
    }
    Ok(())
}

impl WorldModel {
    /// Check internal referential integrity, not semantic/physical truth.
    pub fn validate(&self) -> Result<(), WorldModelError> {
        let mut observation_ids = HashSet::new();
        let mut observation_times: HashMap<&str, f64> = HashMap::new();
        for observation in &self.observations {
            insert_unique(&mut observation_ids, &observation.id, "observation")?;
            observation_times.insert(observation.id.as_str(), observation.timestamp_s);
            if !observation.timestamp_s.is_finite()
                || observation.coordinates.is_empty()
                || observation
                    .coordinates
                    .iter()
                    .any(|value| !value.is_finite())
                || observation.source_id.trim().is_empty()
                || observation.coordinate_frame.trim().is_empty()
                || observation.perception_score.as_ref().is_some_and(|score| {
                    !score.value.is_finite()
                        || score.metric.trim().is_empty()
                        || score.provider.trim().is_empty()
                })
            {
                return Err(WorldModelError::InvalidObservation {
                    id: observation.id.clone(),
                });
            }
        }
        let mut entity_ids = HashSet::new();
        for entity in &self.entities {
            insert_unique(&mut entity_ids, &entity.id, "entity")?;
            if entity.entity_type.trim().is_empty() {
                return Err(WorldModelError::EmptyClaimType {
                    claim_id: entity.id.clone(),
                });
            }
        }
        let mut calibration_ids = HashSet::new();
        for calibration in &self.calibrations {
            insert_unique(
                &mut calibration_ids,
                &calibration.calibration_id,
                "calibration",
            )?;
            if calibration.source_frame.trim().is_empty()
                || calibration.world_frame.trim().is_empty()
                || !calibration.meters_per_pixel.is_finite()
                || calibration.meters_per_pixel <= 0.0
                || calibration.origin_px.iter().any(|value| !value.is_finite())
            {
                return Err(WorldModelError::InvalidCalibration {
                    id: calibration.calibration_id.clone(),
                });
            }
        }
        let mut measurement_ids = HashSet::new();
        for measurement in &self.measurements {
            insert_unique(&mut measurement_ids, &measurement.id, "measurement")?;
            let valid_value = match (&measurement.status, &measurement.value) {
                (ResultStatus::Indeterminate, None) => true,
                (ResultStatus::Estimated | ResultStatus::CalibratedEstimate, Some(values)) => {
                    !values.is_empty() && values.iter().all(|value| value.is_finite())
                }
                _ => false,
            };
            if !valid_value {
                return Err(WorldModelError::InvalidMeasurementValue {
                    id: measurement.id.clone(),
                });
            }
            if measurement.quantity.trim().is_empty()
                || measurement.unit.trim().is_empty()
                || measurement.coordinate_frame.trim().is_empty()
                || measurement.method.trim().is_empty()
                || measurement
                    .limitations
                    .iter()
                    .any(|limitation| limitation.trim().is_empty())
            {
                return Err(WorldModelError::InvalidMeasurementMetadata {
                    id: measurement.id.clone(),
                });
            }
            validate_uncertainty(
                &measurement.uncertainty_status,
                measurement.value.as_ref().map(Vec::len),
                measurement.uncertainty.as_ref(),
                &measurement.id,
            )?;
            if measurement.evidence_ids.is_empty() {
                return Err(WorldModelError::ClaimWithoutEvidence {
                    claim_id: measurement.id.clone(),
                });
            }
            for evidence_id in &measurement.evidence_ids {
                if !observation_ids.contains(evidence_id) && !calibration_ids.contains(evidence_id)
                {
                    return Err(WorldModelError::MissingObservation {
                        id: evidence_id.clone(),
                    });
                }
            }
        }
        let mut relation_ids = HashSet::new();
        for relationship in &self.relationships {
            insert_unique(&mut relation_ids, &relationship.id, "relationship")?;
            if relationship.predicate.trim().is_empty() {
                return Err(WorldModelError::EmptyClaimType {
                    claim_id: relationship.id.clone(),
                });
            }
            if relationship.evidence_observation_ids.is_empty() {
                return Err(WorldModelError::ClaimWithoutEvidence {
                    claim_id: relationship.id.clone(),
                });
            }
            for entity_id in [&relationship.subject_id, &relationship.object_id] {
                if !entity_ids.contains(entity_id) {
                    return Err(WorldModelError::MissingEntity {
                        id: entity_id.clone(),
                    });
                }
            }
            for evidence_id in &relationship.evidence_observation_ids {
                if !observation_ids.contains(evidence_id) {
                    return Err(WorldModelError::MissingObservation {
                        id: evidence_id.clone(),
                    });
                }
            }
        }
        let mut event_ids = HashSet::new();
        for event in &self.event_hypotheses {
            insert_unique(&mut event_ids, &event.id, "event")?;
            if event.event_type.trim().is_empty() {
                return Err(WorldModelError::EmptyClaimType {
                    claim_id: event.id.clone(),
                });
            }
            if event.evidence_observation_ids.is_empty() {
                return Err(WorldModelError::ClaimWithoutEvidence {
                    claim_id: event.id.clone(),
                });
            }
            if !event.start_time_s.is_finite()
                || !event.end_time_s.is_finite()
                || event.end_time_s < event.start_time_s
            {
                return Err(WorldModelError::InvalidEventInterval {
                    event_id: event.id.clone(),
                });
            }
            if let Some(confidence) = event.confidence {
                if !confidence.is_finite() || !(0.0..=1.0).contains(&confidence) {
                    return Err(WorldModelError::InvalidConfidence {
                        event_id: event.id.clone(),
                    });
                }
                if event
                    .confidence_basis
                    .as_deref()
                    .is_none_or(|basis| basis.trim().is_empty())
                {
                    return Err(WorldModelError::ConfidenceWithoutBasis {
                        event_id: event.id.clone(),
                    });
                }
            } else if event
                .confidence_basis
                .as_deref()
                .is_some_and(|basis| !basis.trim().is_empty())
            {
                return Err(WorldModelError::InvalidConfidence {
                    event_id: event.id.clone(),
                });
            }
            if event.event_status == EventStatus::Confirmed
                && !event.uncertainty_status.is_quantified()
            {
                return Err(WorldModelError::InvalidEventStatus {
                    id: event.id.clone(),
                });
            }
            if event.event_status == EventStatus::Indeterminate
                && event.evidence_observation_ids.len() < 2
            {
                return Err(WorldModelError::InvalidEventStatus {
                    id: event.id.clone(),
                });
            }
            match &event.uncertainty_status {
                UncertaintyStatus::NotQuantified { reason } => {
                    if reason.trim().is_empty() {
                        return Err(WorldModelError::InvalidUncertainty {
                            id: event.id.clone(),
                        });
                    }
                }
                UncertaintyStatus::Quantified {
                    method,
                    confidence_level,
                    assumptions,
                } => {
                    if method.trim().is_empty()
                        || !confidence_level.is_finite()
                        || !(*confidence_level > 0.0 && *confidence_level < 1.0)
                        || assumptions.is_empty()
                        || assumptions.iter().any(|item| item.trim().is_empty())
                    {
                        return Err(WorldModelError::InvalidUncertainty {
                            id: event.id.clone(),
                        });
                    }
                }
            }
            for entity_id in &event.participant_entity_ids {
                if !entity_ids.contains(entity_id) {
                    return Err(WorldModelError::MissingEntity {
                        id: entity_id.clone(),
                    });
                }
            }
            for evidence_id in &event.evidence_observation_ids {
                if !observation_ids.contains(evidence_id) {
                    return Err(WorldModelError::MissingObservation {
                        id: evidence_id.clone(),
                    });
                }
            }
            let evidence_times = event
                .evidence_observation_ids
                .iter()
                .filter_map(|id| observation_times.get(id.as_str()).copied());
            let minimum_time = evidence_times.clone().fold(f64::INFINITY, f64::min);
            let maximum_time = evidence_times.fold(f64::NEG_INFINITY, f64::max);
            if event.end_time_s < minimum_time || event.start_time_s > maximum_time {
                return Err(WorldModelError::EvidenceOutsideEventWindow {
                    event_id: event.id.clone(),
                });
            }
        }
        Ok(())
    }

    pub fn observation(&self, id: &str) -> Option<&Observation> {
        self.observations.iter().find(|item| item.id == id)
    }

    pub fn entity(&self, id: &str) -> Option<&Entity> {
        self.entities.iter().find(|item| item.id == id)
    }

    pub fn measurement(&self, id: &str) -> Option<&Measurement> {
        self.measurements.iter().find(|item| item.id == id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observation(id: &str, time: f64) -> Observation {
        Observation {
            id: id.into(),
            source_id: "clip-1".into(),
            timestamp_s: time,
            coordinates: vec![time * 10.0, 0.0],
            coordinate_frame: "image_px".into(),
            perception_score: None,
        }
    }

    fn bounce_model() -> WorldModel {
        WorldModel {
            observations: vec![observation("frame-10", 1.0), observation("frame-11", 1.1)],
            entities: vec![
                Entity {
                    id: "ball-1".into(),
                    entity_type: "ball".into(),
                    label: Some("Ball".into()),
                },
                Entity {
                    id: "surface-1".into(),
                    entity_type: "surface".into(),
                    label: None,
                },
            ],
            calibrations: vec![],
            measurements: vec![Measurement {
                id: "speed-before-impact".into(),
                quantity: "speed".into(),
                value: Some(vec![2.5]),
                uncertainty: None,
                unit: "m/s".into(),
                coordinate_frame: "table_plane".into(),
                status: ResultStatus::CalibratedEstimate,
                event_status: EventStatus::Indeterminate,
                method: "example".into(),
                evidence_ids: vec!["frame-10".into()],
                limitations: vec!["planar".into()],
                uncertainty_status: UncertaintyStatus::NotQuantified {
                    reason: "test record".into(),
                },
            }],
            relationships: vec![Relationship {
                id: "contact-1".into(),
                subject_id: "ball-1".into(),
                predicate: "contacts".into(),
                object_id: "surface-1".into(),
                evidence_observation_ids: vec!["frame-10".into(), "frame-11".into()],
            }],
            event_hypotheses: vec![EventHypothesis {
                id: "bounce-1".into(),
                event_type: "bounce".into(),
                start_time_s: 1.0,
                end_time_s: 1.1,
                participant_entity_ids: vec!["ball-1".into(), "surface-1".into()],
                evidence_observation_ids: vec!["frame-10".into(), "frame-11".into()],
                confidence: Some(0.8),
                confidence_basis: Some("example model score; not calibrated probability".into()),
                event_status: EventStatus::Provisional,
                uncertainty_status: UncertaintyStatus::NotQuantified {
                    reason: "test record".into(),
                },
            }],
        }
    }

    #[test]
    fn rejects_invalid_perception_score_metadata() {
        let mut model = bounce_model();
        model.observations[0].perception_score = Some(crate::PerceptionScore {
            value: f64::NAN,
            metric: "tm_ccoeff_normed".into(),
            provider: "opencv".into(),
        });
        assert!(matches!(
            model.validate(),
            Err(WorldModelError::InvalidObservation { .. })
        ));
    }

    #[test]
    fn valid_world_model_resolves_evidence_and_entities() {
        let model = bounce_model();
        assert_eq!(model.validate(), Ok(()));
        assert_eq!(model.entity("ball-1").unwrap().entity_type, "ball");
        assert_eq!(model.observation("frame-10").unwrap().timestamp_s, 1.0);
        assert_eq!(
            model.measurement("speed-before-impact").unwrap().unit,
            "m/s"
        );
    }

    #[test]
    fn rejects_unknown_evidence_and_entities() {
        let mut model = bounce_model();
        model.event_hypotheses[0]
            .evidence_observation_ids
            .push("missing-frame".into());
        assert_eq!(
            model.validate(),
            Err(WorldModelError::MissingObservation {
                id: "missing-frame".into()
            })
        );

        let mut model = bounce_model();
        model.relationships[0].object_id = "missing-surface".into();
        assert_eq!(
            model.validate(),
            Err(WorldModelError::MissingEntity {
                id: "missing-surface".into()
            })
        );
    }

    #[test]
    fn rejects_event_with_evidence_outside_its_time_window() {
        let mut model = bounce_model();
        model.event_hypotheses[0].start_time_s = 2.0;
        model.event_hypotheses[0].end_time_s = 3.0;
        assert_eq!(
            model.validate(),
            Err(WorldModelError::EvidenceOutsideEventWindow {
                event_id: "bounce-1".into()
            })
        );
    }

    #[test]
    fn rejects_claims_without_evidence() {
        let mut model = bounce_model();
        model.event_hypotheses[0].evidence_observation_ids.clear();
        assert_eq!(
            model.validate(),
            Err(WorldModelError::ClaimWithoutEvidence {
                claim_id: "bounce-1".into()
            })
        );

        let mut model = bounce_model();
        model.measurements[0].evidence_ids.clear();
        assert_eq!(
            model.validate(),
            Err(WorldModelError::ClaimWithoutEvidence {
                claim_id: "speed-before-impact".into()
            })
        );
    }

    #[test]
    fn rejects_bad_event_time_and_unexplained_confidence() {
        let mut model = bounce_model();
        model.event_hypotheses[0].end_time_s = f64::NAN;
        assert!(matches!(
            model.validate(),
            Err(WorldModelError::InvalidEventInterval { .. })
        ));

        let mut model = bounce_model();
        model.event_hypotheses[0].confidence_basis = None;
        assert!(matches!(
            model.validate(),
            Err(WorldModelError::ConfidenceWithoutBasis { .. })
        ));
    }

    #[test]
    fn rejects_malformed_or_contradictory_uncertainty() {
        let mut model = bounce_model();
        model.measurements[0].uncertainty = Some(vec![0.1]);
        assert!(matches!(
            model.validate(),
            Err(WorldModelError::InvalidUncertainty { .. })
        ));

        let mut model = bounce_model();
        model.measurements[0].uncertainty = Some(vec![0.1]);
        model.measurements[0].uncertainty_status = UncertaintyStatus::Quantified {
            method: "ols".into(),
            confidence_level: 0.95,
            assumptions: vec!["independent residuals".into()],
        };
        assert_eq!(model.validate(), Ok(()));

        let mut model = bounce_model();
        model.measurements[0].uncertainty_status = UncertaintyStatus::Quantified {
            method: "ols".into(),
            confidence_level: 1.0,
            assumptions: vec!["assumption".into()],
        };
        assert!(matches!(
            model.validate(),
            Err(WorldModelError::InvalidUncertainty { .. })
        ));
    }

    #[test]
    fn rejects_confirmed_event_without_quantified_support() {
        let mut model = bounce_model();
        model.event_hypotheses[0].event_status = EventStatus::Confirmed;
        assert!(matches!(
            model.validate(),
            Err(WorldModelError::InvalidEventStatus { .. })
        ));
        model.event_hypotheses[0].uncertainty_status = UncertaintyStatus::Quantified {
            method: "student_t_interval".into(),
            confidence_level: 0.95,
            assumptions: vec!["independent residuals".into()],
        };
        assert_eq!(model.validate(), Ok(()));
    }
}
