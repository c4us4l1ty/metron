export const ANALYSIS_LINEAR_CSV = `id,source_id,timestamp_s,x_px,y_px
f0,clip,0.0,10.0,80.0
f1,clip,0.1,14.0,78.5
f2,clip,0.2,18.0,77.0
f3,clip,0.3,22.0,75.5
f4,clip,0.4,26.0,74.0
f5,clip,0.5,30.0,72.5
f6,clip,0.6,34.0,71.0
f7,clip,0.7,38.0,69.5
`;

function bounceCsv(): string {
  const rows = ["id,source_id,timestamp_s,x_px,y_px"];
  for (let index = 0; index < 30; index += 1) {
    const t = Number((index * 0.05).toFixed(3));
    const y =
      t <= 0.7
        ? 60 + 250 * t + 0.5 * 110 * t * t
        : 60 + 250 * 0.7 + 0.5 * 110 * 0.49 - 170 * (t - 0.7) + 0.5 * 110 * (t - 0.7) ** 2;
    rows.push(`frame-${index},clip,${t},${(20 + 45 * t).toFixed(4)},${y.toFixed(4)}`);
  }
  return rows.join("\n") + "\n";
}

export const ANALYSIS_BOUNCE_CSV = bounceCsv();

export const ANALYSIS_BOUNCE_OBSERVATIONS = JSON.stringify(
  Array.from({ length: 15 }, (_, index) => {
    const t = Number((index * 0.1).toFixed(3));
    const y =
      t <= 0.7
        ? 60 + 250 * t + 0.5 * 110 * t * t
        : 60 + 250 * 0.7 + 0.5 * 110 * 0.49 - 170 * (t - 0.7) + 0.5 * 110 * (t - 0.7) ** 2;
    return { id: `obs-${index}`, source_id: "clip", timestamp_s: t, coordinates: [Number((20 + 45 * t).toFixed(3)), Number(y.toFixed(3))] };
  }),
  null,
  2,
);

export interface DomainSample {
  csv: string;
  parameters: Record<string, unknown>;
}

export const DOMAIN_SAMPLES: Record<string, Record<string, DomainSample>> = {
  chemistry: {
    spectrum: {
      csv: `wavelength_nm,absorbance
400,0.02
410,0.03
420,0.05
430,0.09
440,0.18
450,0.31
460,0.42
470,0.38
480,0.24
490,0.11
500,0.06
510,0.04
520,0.03
530,0.025
540,0.02
`,
      parameters: { baseline_correction: "none", min_prominence_fraction: 0.05 },
    },
    calibration: {
      csv: `concentration,absorbance
0.0,0.01
0.1,0.12
0.2,0.23
0.3,0.34
0.4,0.45
0.5,0.56
`,
      parameters: { absorbance: 0.28, confidence_level: 0.95 },
    },
  },
  biology: {
    growth: {
      csv: `time_min,od600
0,0.05
20,0.072
40,0.103
60,0.148
80,0.212
100,0.304
120,0.436
140,0.625
160,0.896
`,
      parameters: { confidence_level: 0.95 },
    },
    michaelis_menten: {
      csv: `substrate,velocity
0.2,0.18
0.5,0.31
1.0,0.46
2.0,0.64
4.0,0.83
8.0,0.94
16.0,0.98
`,
      parameters: { confidence_level: 0.95 },
    },
  },
  physics: {
    decay: {
      csv: `time_s,value
0,100.0
5,78.3
10,61.4
15,48.1
20,37.7
25,29.5
30,23.1
40,14.2
50,8.7
`,
      parameters: { confidence_level: 0.95 },
    },
    oscillation: {
      csv: Array.from({ length: 60 }, (_, index) => {
        const t = Number((index * 0.1).toFixed(2));
        const y = 2.0 * Math.exp(-0.06 * t) * Math.sin(2 * Math.PI * t / 2.4);
        return `${t},${y.toFixed(5)}`;
      }).join("\n").replace(/^/, "time_s,displacement\n"),
      parameters: { confidence_level: 0.95 },
    },
    diffusion: {
      csv: Array.from({ length: 10 }, (_, index) => {
        const lag = Number(((index + 1) * 0.1).toFixed(2));
        const msd = 4 * 0.42 * lag + 0.03 * Math.sin(index * 1.7);
        return `${lag},${msd.toFixed(5)}`;
      }).join("\n").replace(/^/, "time_s,msd\n"),
      parameters: { dimension: 2, confidence_level: 0.95 },
    },
  },
  astronomy: {
    periodicity: {
      csv: Array.from({ length: 64 }, (_, index) => {
        const t = Number((index * 0.85 + 0.02 * index * index).toFixed(4));
        const y = 1.0 + 0.18 * Math.sin((2 * Math.PI * t) / 12.4 + 0.4) + 0.02 * Math.cos(index * 1.7);
        return `${t},${y.toFixed(5)}`;
      }).join("\n").replace(/^/, "time_days,flux\n"),
      parameters: { min_period: 3, max_period: 40, bootstrap_samples: 32, seed: 7 },
    },
  },
  materials: {
    stress_strain: {
      csv: `strain,stress_mpa
0.0,0.2
0.0005,105.3
0.001,210.1
0.0015,315.4
0.002,420.2
0.0025,525.6
0.003,630.1
0.0035,735.4
`,
      parameters: { strain_min: 0.0, strain_max: 0.0035, confidence_level: 0.95 },
    },
  },
  earth: {
    seasonal_trend: {
      csv: Array.from({ length: 36 }, (_, index) => {
        const year = 2000 + index / 12;
        const month = index % 12;
        const seasonal = 1.6 * Math.cos((2 * Math.PI * (month - 0.5)) / 12);
        const value = 369 + 2.4 * (year - 2000) + seasonal;
        return `${year.toFixed(4)},${value.toFixed(3)}`;
      }).join("\n").replace(/^/, "time_year,co2\n"),
      parameters: { period: 1.0, confidence_level: 0.95 },
    },
  },
  neuroscience: {
    spike_rate: {
      csv: Array.from({ length: 500 }, (_, index) => {
        const t = Number((index * 0.002).toFixed(4));
        const noise = 0.04 * Math.sin(index * 1.3) + 0.02 * Math.cos(index * 0.37);
        const spike1 = 1.4 * Math.exp(-0.5 * ((index - 100) / 3) ** 2);
        const spike2 = 1.2 * Math.exp(-0.5 * ((index - 340) / 3) ** 2);
        return `${t},${(noise + spike1 + spike2).toFixed(5)}`;
      }).join("\n").replace(/^/, "time_s,voltage_mv\n"),
      parameters: { threshold: 0.6, min_interval_s: 0.01, time_unit: "s", confidence_level: 0.95 },
    },
  },
};

export const TOOL_SAMPLES = {
  compare: {
    input: {
      type: "csv",
      csv_text: `x,y
0,1.02
0.5,1.21
1,1.42
1.5,1.55
2,1.73
2.5,1.88
3,2.01
3.5,2.17
4,2.31
`,
    },
    parameters: {},
  },
  uncertainty: {
    uncertainty: {
      calibration_relative_uncertainty: 0.01,
      timing_uncertainty_s: 0.004,
      tracking_position_uncertainty: 1.5,
      tracking_correlation_time_s: 0.2,
      confidence_level: 0.95,
    },
  },
  advice: {
    timing: { duplicate_timestamps: 0, non_monotonic_steps: 0 },
    calibration: { reference_px: 100, reference_m: 0.5 },
  },
  plan: {
    existing_x: [0, 0.5, 1, 2, 3],
    model: "linear",
    budget: 2,
    objective: "D",
    target_parameter: "slope",
    noise_sigma: 1.0,
    candidate_count: 120,
  },
  validate: {
    model: "linear",
    trials: 80,
    budget: 2,
    seed: 11,
    noise_sigma: 0.05,
  },
};

export const CORRECTION_EXAMPLES: Record<string, Record<string, unknown>> = {
  observation_correction: {
    kind: "observation_correction",
    observation_id: "frame-7",
    coordinates: [320.5, 210.0],
    timestamp_s: 0.35,
  },
  entity_update: {
    kind: "entity_update",
    entity_id: "track-1",
    label: "Ball",
    entity_type: "tracked_object",
  },
  calibration_update: {
    kind: "calibration_update",
    calibration: { reference_px: 120, reference_m: 0.6, origin_x: 0, origin_y: 0 },
  },
  recompute: {
    kind: "recompute",
    calibration: { reference_px: 120, reference_m: 0.6, origin_x: 0, origin_y: 0 },
  },
  add_hypothesis: {
    kind: "add_hypothesis",
    hypothesis: {
      id: "bounce-alternative",
      event_type: "bounce",
      start_time_s: 0.3,
      end_time_s: 0.4,
      participant_entity_ids: ["track-1"],
      evidence_observation_ids: ["frame-6", "frame-7"],
      event_status: "provisional",
    },
  },
  update_hypothesis: {
    kind: "update_hypothesis",
    hypothesis_id: "bounce-1",
    event_status: "provisional",
    start_time_s: 0.3,
    end_time_s: 0.4,
  },
  remove_hypothesis: { kind: "remove_hypothesis", hypothesis_id: "bounce-1" },
};

export const WORLD_QUERY_EXAMPLE = {
  time_range: [0, 1.0],
  statuses: ["estimated", "calibrated_estimate"],
};

export const SAMPLE_ENVELOPE = {
  schema_version: 3,
  analysis_id: "imported-demo",
  world_model: {
    observations: [
      { id: "f0", source_id: "clip", timestamp_s: 0.0, coordinates: [10, 80], coordinate_frame: "image_px", perception_score: null },
      { id: "f1", source_id: "clip", timestamp_s: 0.1, coordinates: [14, 78.5], coordinate_frame: "image_px", perception_score: null },
      { id: "f2", source_id: "clip", timestamp_s: 0.2, coordinates: [18, 77], coordinate_frame: "image_px", perception_score: null },
    ],
    entities: [{ id: "track-1", entity_type: "tracked_object", label: "Input track" }],
    calibrations: [],
    measurements: [
      {
        id: "trajectory-velocity-fit",
        quantity: "mean_coordinate_velocity",
        value: [40, -15],
        uncertainty: null,
        unit: "image_px/s",
        coordinate_frame: "image_px",
        status: "estimated",
        event_status: "indeterminate",
        method: "ordinary_least_squares_linear_trajectory",
        evidence_ids: ["f0", "f1", "f2"],
        limitations: ["constant-velocity model over the selected interval"],
      },
    ],
    relationships: [],
    event_hypotheses: [],
  },
};
