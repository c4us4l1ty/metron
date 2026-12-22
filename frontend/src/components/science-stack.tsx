"use client";

import * as React from "react";
import { ShieldCheck } from "lucide-react";

type Entry = {
  name: string;
  /** Logo file in /public/logos, or a short monogram when no clean mark exists. */
  logo?: string;
  mark?: string;
};

const GROUPS: Array<{ label: string; items: Entry[] }> = [
  {
    label: "Chemistry",
    items: [
      { name: "SpectroChemPy", logo: "/logos/spectrochempy.png" },
      { name: "RamPy", mark: "RP" },
      { name: "spectrapepper", mark: "SP" },
      { name: "pybaselines", mark: "PB" },
      { name: "nmrglue", mark: "NG" },
      { name: "Radis", logo: "/logos/radis.png" },
      { name: "RDKit", logo: "/logos/rdkit.png" },
      { name: "Open Babel", logo: "/logos/openbabel.png" },
      { name: "ChemPy", mark: "CP" },
      { name: "Cantera", logo: "/logos/Cantera.png" },
    ],
  },
  {
    label: "Life science",
    items: [
      { name: "Biopython", logo: "/logos/biopython.png" },
      { name: "SciPy", logo: "/logos/scipy.png" },
      { name: "statsmodels", logo: "/logos/statsmodels.png" },
      { name: "PyMC", logo: "/logos/pymc-devs.png" },
    ],
  },
  {
    label: "Space & beam",
    items: [
      { name: "Astropy", logo: "/logos/astropy.png" },
      { name: "SunPy", logo: "/logos/sunpy.png" },
      { name: "ObsPy", logo: "/logos/obspy.png" },
      { name: "scikit-beam", logo: "/logos/scikit-beam.png" },
      { name: "Pint", mark: "PT" },
    ],
  },
  {
    label: "Materials",
    items: [
      { name: "pymatgen", logo: "/logos/materialsproject.png" },
      { name: "ASE", logo: "/logos/ase.png" },
      { name: "pyiron", logo: "/logos/pyiron.png" },
    ],
  },
  {
    label: "Data & pipelines",
    items: [
      { name: "yadg", mark: "YD" },
      { name: "obsarray", mark: "OA" },
      { name: "CoMet Toolkit", mark: "CT" },
      { name: "punpy", mark: "PP" },
      { name: "datalab", logo: "/logos/datalab.png" },
      { name: "Sensor Management System", mark: "SM" },
      { name: "time.IO", mark: "TI" },
      { name: "Snakemake", logo: "/logos/snakemake.png" },
      { name: "Dask", logo: "/logos/dask.png" },
      { name: "Prefect", logo: "/logos/PrefectHQ.png" },
    ],
  },
  {
    label: "Tracking",
    items: [
      { name: "SAM 2", mark: "S2" },
      { name: "Norfair", logo: "/logos/tryolabs.png" },
      { name: "ByteTrack", mark: "BT" },
      { name: "OC-SORT", mark: "OC" },
      { name: "Roboflow Trackers", logo: "/logos/roboflow.png" },
      { name: "OpenCV", logo: "/logos/opencv.png" },
    ],
  },
];

const ALL = GROUPS.flatMap((group) => group.items);

function Chip({ entry }: { entry: Entry }) {
  return (
    <span className="group inline-flex shrink-0 items-center gap-2 px-3 py-1.5">
      <span className="relative flex size-[24px] shrink-0 items-center justify-center overflow-hidden rounded-[7px] ring-1 ring-white/[0.1] transition-all duration-300 group-hover:ring-white/25">
        {entry.logo ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img
            src={entry.logo}
            alt=""
            width={24}
            height={24}
            loading="lazy"
            draggable={false}
            className="size-full object-cover opacity-85 saturate-[0.85] transition-all duration-300 group-hover:opacity-100 group-hover:saturate-100"
          />
        ) : (
          <span className="flex size-full items-center justify-center bg-gradient-to-br from-white/[0.14] to-white/[0.04] text-[9px] font-semibold leading-none tracking-tight text-white/70 transition-colors duration-300 group-hover:text-white">
            {entry.mark}
          </span>
        )}
      </span>
      <span className="whitespace-nowrap text-[11.5px] font-medium tracking-[-0.01em] text-white/50 transition-colors duration-300 group-hover:text-white/90">
        {entry.name}
      </span>
    </span>
  );
}

function Strip({ ariaHidden }: { ariaHidden?: boolean }) {
  return (
    <div className="flex shrink-0 items-center" aria-hidden={ariaHidden}>
      {ALL.map((entry) => (
        <Chip key={entry.name} entry={entry} />
      ))}
    </div>
  );
}

export function ScienceStack({ className }: { className?: string }) {
  return (
    <div className={className}>
      <div className="flex flex-wrap items-center justify-center gap-x-3 gap-y-1.5 text-[10px] uppercase tracking-[0.16em] text-white/40">
        <span className="inline-flex items-center gap-1.5 text-white/75">
          <ShieldCheck className="size-3.5 text-emerald-400" />
          Grounded in open science
        </span>
        <span className="hidden h-3 w-px bg-white/15 sm:block" />
        <span className="normal-case tracking-normal text-white/45">
          Every number is computed locally from the footage
        </span>
      </div>

      <div className="marquee-shell edge-fade mt-3 overflow-hidden">
        <div className="marquee-track flex w-max">
          <Strip />
          <Strip ariaHidden />
        </div>
      </div>
    </div>
  );
}

export default ScienceStack;
