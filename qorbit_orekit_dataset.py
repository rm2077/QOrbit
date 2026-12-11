"""Generate synthetic two-body orbit-propagation training data with Orekit.

Each CSV row is one supervised example:
    (initial Cartesian state, elapsed time) -> future Cartesian state

CSV position units: km; velocity units: km/s; elapsed time: s.
Frame: EME2000 (J2000-compatible inertial frame).
Epoch columns are ISO-8601 UTC strings.

This creates simulated state histories from user-specified initial conditions.
It does NOT retrieve measured orbit-determination/ tracking observations.

Requires the JPype-based Orekit wrapper (Orekit 13.x):
    pip install "orekit-jpype[jdk4py]" numpy pandas

Orekit data can be loaded from the packaged orekitdata Python library, or from
an unpacked local directory using --orekit-data /path/to/orekit-data.
"""
from __future__ import annotations

import argparse
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# Start the JVM before importing any Java/Orekit classes.
import orekit_jpype as orekit
orekit.initVM()

from orekit_jpype.pyhelpers import setup_orekit_data  # noqa: E402
from java.io import File  # noqa: E402
from org.hipparchus.ode.nonstiff import DormandPrince853Integrator  # noqa: E402
from org.orekit.data import DataContext, DirectoryCrawler  # noqa: E402
from org.orekit.frames import FramesFactory  # noqa: E402
from org.orekit.orbits import KeplerianOrbit, OrbitType, PositionAngleType  # noqa: E402
from org.orekit.propagation import SpacecraftState  # noqa: E402
from org.orekit.propagation.numerical import NumericalPropagator  # noqa: E402
from org.orekit.forces.gravity import NewtonianAttraction  # noqa: E402
from org.orekit.time import AbsoluteDate, TimeScalesFactory  # noqa: E402
from org.orekit.utils import Constants, PVCoordinates  # noqa: E402
from org.hipparchus.geometry.euclidean.threed import Vector3D  # noqa: E402

# SI constants for Orekit internals. Convert only at the CSV boundary.
MU_M3_S2 = float(Constants.WGS84_EARTH_MU)
EARTH_RADIUS_M = float(Constants.WGS84_EARTH_EQUATORIAL_RADIUS)
SPACECRAFT_MASS_KG = 100.0


def configure_orekit(data_dir: str | None) -> None:
    """Load Orekit's auxiliary data (UTC/time-scale data, etc.)."""
    if data_dir:
        path = Path(data_dir).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Orekit data directory not found: {path}")
        manager = DataContext.getDefault().getDataProvidersManager()
        manager.clearProviders()
        manager.addProvider(DirectoryCrawler(File(str(path))))
    else:
        # Uses the orekitdata package if it is installed.
        setup_orekit_data()


def sample_elements(orbit_class: str, rng: random.Random) -> tuple[float, float, float, float, float, float]:
    """Return a, e, i, argument of perigee, RAAN, true anomaly (SI/radians)."""
    re = EARTH_RADIUS_M
    if orbit_class == "LEO":
        # Keep both perigee and apogee inside the < 2,000 km LEO band.
        hp_km = rng.uniform(300.0, 1500.0)
        e = rng.uniform(0.0, 0.045)
        rp = re + hp_km * 1000.0
        a = rp / (1.0 - e)
        if a * (1.0 + e) - re > 2_000_000.0:
            e = min(e, 0.02)
            a = rp / (1.0 - e)
        inc = math.radians(rng.uniform(0.0, 180.0))
    elif orbit_class == "MEO":
        # Broad MEO coverage, including the commonly used ~20,000 km altitude region.
        altitude_km = rng.uniform(8_000.0, 30_000.0)
        e = rng.uniform(0.0, 0.08)
        a = re + altitude_km * 1000.0
        inc = math.radians(rng.uniform(0.0, 120.0))
    elif orbit_class == "GEO":
        # Near-geostationary semi-major axis; this is a two-body GEO-like orbit,
        # not a full Earth-fixed station-keeping model.
        a = re + 35_786_000.0 + rng.uniform(-20_000.0, 20_000.0)
        e = rng.uniform(0.0, 0.005)
        inc = math.radians(rng.uniform(0.0, 5.0))
    elif orbit_class == "HEO":
        # High eccentricity while keeping perigee above the atmosphere.
        e = rng.uniform(0.55, 0.75)
        hp_km = rng.uniform(500.0, 3_000.0)
        rp = re + hp_km * 1000.0
        a = rp / (1.0 - e)
        inc = math.radians(rng.uniform(0.0, 120.0))
    else:
        raise ValueError(f"Unknown orbit class: {orbit_class}")

    argp = math.radians(rng.uniform(0.0, 360.0))
    raan = math.radians(rng.uniform(0.0, 360.0))
    true_anomaly = math.radians(rng.uniform(0.0, 360.0))
    return a, e, inc, argp, raan, true_anomaly


def vector_to_km_and_km_s(pv: PVCoordinates) -> tuple[float, ...]:
    p = pv.getPosition()
    v = pv.getVelocity()
    return (
        p.getX() / 1000.0, p.getY() / 1000.0, p.getZ() / 1000.0,
        v.getX() / 1000.0, v.getY() / 1000.0, v.getZ() / 1000.0,
    )


def make_numerical_propagator(initial_orbit: KeplerianOrbit, position_tol_m: float,
                              min_step_s: float, max_step_s: float,
                              initial_step_s: float) -> NumericalPropagator:
    """Numerically integrate with central Newtonian attraction only."""
    tolerances = NumericalPropagator.tolerances(
        position_tol_m, initial_orbit, OrbitType.CARTESIAN
    )
    integrator = DormandPrince853Integrator(
        min_step_s, max_step_s, tolerances[0], tolerances[1]
    )
    integrator.setInitialStepSize(initial_step_s)
    propagator = NumericalPropagator(integrator)
    propagator.setOrbitType(OrbitType.CARTESIAN)
    propagator.setInitialState(SpacecraftState(initial_orbit, SPACECRAFT_MASS_KG))
    # Add Newtonian central attraction only. No J2, drag, third-body,
    # SRP, or other perturbation models are added.
    propagator.addForceModel(NewtonianAttraction(MU_M3_S2))
    return propagator


def generate(args: argparse.Namespace) -> Path:
    configure_orekit(args.orekit_data)
    utc = TimeScalesFactory.getUTC()
    frame = FramesFactory.getEME2000()
    epoch_dt = datetime.fromisoformat(args.epoch.replace("Z", "+00:00"))
    if epoch_dt.tzinfo is None:
        epoch_dt = epoch_dt.replace(tzinfo=timezone.utc)
    epoch_dt = epoch_dt.astimezone(timezone.utc)
    initial_date = AbsoluteDate(
        epoch_dt.year, epoch_dt.month, epoch_dt.day,
        epoch_dt.hour, epoch_dt.minute,
        epoch_dt.second + epoch_dt.microsecond / 1e6, utc
    )

    rng = random.Random(args.seed)
    rows: list[dict] = []
    orbit_classes = [c.strip().upper() for c in args.orbit_classes.split(",") if c.strip()]
    allowed = {"LEO", "MEO", "GEO", "HEO"}
    if not orbit_classes or not set(orbit_classes).issubset(allowed):
        raise ValueError(f"orbit-classes must be a comma-separated subset of {sorted(allowed)}")

    sample_times = np.arange(0.0, args.duration_s + 1e-9, args.sample_step_s)
    if sample_times[-1] < args.duration_s:
        sample_times = np.append(sample_times, float(args.duration_s))

    orbit_counter = 0
    for orbit_class in orbit_classes:
        for _ in range(args.orbits_per_class):
            orbit_counter += 1
            a, e, inc, argp, raan, anomaly = sample_elements(orbit_class, rng)
            initial_orbit = KeplerianOrbit(
                a, e, inc, argp, raan, anomaly,
                PositionAngleType.TRUE, frame, initial_date, MU_M3_S2
            )
            initial_pv = initial_orbit.getPVCoordinates(frame)
            x0, y0, z0, vx0, vy0, vz0 = vector_to_km_and_km_s(initial_pv)
            propagator = make_numerical_propagator(
                initial_orbit, args.position_tolerance_m,
                args.min_step_s, args.max_step_s, args.initial_step_s
            )

            for dt_s in sample_times:
                target_date = initial_date.shiftedBy(float(dt_s))
                state = propagator.propagate(target_date)
                future = vector_to_km_and_km_s(state.getPVCoordinates(frame))
                target_dt = epoch_dt + timedelta(seconds=float(dt_s))
                rows.append({
                    "orbit_id": f"{orbit_class}_{orbit_counter:05d}",
                    "orbit_class": orbit_class,
                    "epoch_utc": epoch_dt.isoformat().replace("+00:00", "Z"),
                    "target_epoch_utc": target_dt.isoformat().replace("+00:00", "Z"),
                    "dt": float(dt_s),
                    "x0": x0, "y0": y0, "z0": z0,
                    "vx0": vx0, "vy0": vy0, "vz0": vz0,
                    "x": future[0], "y": future[1], "z": future[2],
                    "vx": future[3], "vy": future[4], "vz": future[5],
                    # Initial orbital elements retained for filtering/analysis.
                    "semi_major_axis_km": a / 1000.0,
                    "eccentricity": e,
                    "inclination_deg": math.degrees(inc),
                    "argument_of_perigee_deg": math.degrees(argp),
                    "raan_deg": math.degrees(raan),
                    "true_anomaly_deg": math.degrees(anomaly),
                })
            print(f"Generated {orbit_class} trajectory {orbit_counter}: {len(sample_times)} samples")

    df = pd.DataFrame(rows)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, float_format="%.12g")

    # Small manifest makes generation settings reproducible.
    manifest = out.with_suffix(".manifest.txt")
    manifest.write_text(
        "QOrbit Orekit two-body dataset\n"
        f"Output: {out.name}\n"
        f"Epoch UTC: {epoch_dt.isoformat()}\n"
        f"Orbit classes: {','.join(orbit_classes)}\n"
        f"Orbits per class: {args.orbits_per_class}\n"
        f"Duration (s): {args.duration_s}\n"
        f"Sample step (s): {args.sample_step_s}\n"
        f"Position tolerance (m): {args.position_tolerance_m}\n"
        f"Random seed: {args.seed}\n"
        f"Rows: {len(df)}\n"
        "Frame: EME2000\nPosition units: km\nVelocity units: km/s\n"
        "Force model: Newtonian central attraction only\n"
    )
    print(f"\nSaved {len(df):,} rows to {out.resolve()}")
    print(f"Manifest: {manifest.resolve()}")
    print(df.groupby("orbit_class").size().to_string())
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="qorbit_two_body_dataset.csv")
    p.add_argument("--orekit-data", default=None,
                   help="Path to unpacked orekit-data directory; omit to use pip orekitdata library")
    p.add_argument("--epoch", default="2026-01-01T00:00:00Z",
                   help="Common initial epoch in ISO-8601 UTC")
    p.add_argument("--orbit-classes", default="LEO,MEO,HEO,GEO")
    p.add_argument("--orbits-per-class", type=int, default=10)
    p.add_argument("--duration-s", type=float, default=40000.0)
    p.add_argument("--sample-step-s", type=float, default=60.0)
    p.add_argument("--position-tolerance-m", type=float, default=1.0)
    p.add_argument("--min-step-s", type=float, default=0.01)
    p.add_argument("--max-step-s", type=float, default=300.0)
    p.add_argument("--initial-step-s", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.orbits_per_class < 1 or args.duration_s <= 0 or args.sample_step_s <= 0:
        p.error("orbits-per-class, duration-s, and sample-step-s must be positive")
    if args.min_step_s <= 0 or args.max_step_s < args.min_step_s:
        p.error("Require 0 < min-step-s <= max-step-s")
    return args


if __name__ == "__main__":
    generate(parse_args())
