import orekit
from orekit.pyhelpers import download_orekit_data_curdir, setup_orekit_curdir
from org.orekit.frames import FramesFactory
from org.orekit.orbits import KeplerianOrbit, PositionAngleType
from org.orekit.propagation.analytical import KeplerianPropagator
from orekit.pyhelpers import datetime_to_absolutedate, absolutedate_to_datetime
from org.orekit.utils import Constants as orekit_constants
import pandas as pd
import numpy as np
import datetime as datetime
from dataclasses import dataclass


@dataclass
class Parameters:
    orbit_epoch: datetime.datetime
    sma: float
    ecc: float
    inc: float
    raan: float
    aop: float
    ta: float
    n_orbits: float
    T: float
    dataset_path: str

def generate_dataset(orbit_epoch, duration, T, inertial_frame, propagator, path):

    orekit.initVM()
    download_orekit_data_curdir()
    setup_orekit_curdir()


    date_start = datetime_to_absolutedate(orbit_epoch)
    date_end = date_start.shiftedBy(duration)
    date_current = date_start


    state_vector_df = pd.DataFrame(columns=["X", "Y", "Z", "Vx", "Vy", "Vz"])

    while date_current.compareTo(date_end) < 0:
        pv_gcrf = propagator.getPvProvider().getPVCoordinates(date_current, inertial_frame)
        X, Y, Z = pv_gcrf.getPosition().getX(), pv_gcrf.getPosition().getY(), pv_gcrf.getPosition().getZ()
        Vx, Vy, Vz = pv_gcrf.getVelocity().getX(), pv_gcrf.getVelocity().getY(), pv_gcrf.getVelocity().getZ()

        state_vector_df.loc[absolutedate_to_datetime(date_current)] = np.array([X, Y, Z, Vx, Vy, Vz])

        date_current = date_current.shiftedBy(T)


    state_vector_df.to_csv(path)

def main(obj: Parameters):
    orekit.initVM() #start orekit
    download_orekit_data_curdir()
    setup_orekit_curdir()


    orbit_epoch = obj.orbit_epoch
    sma = obj.sma  # Semi-major axis in meters
    ecc = obj.ecc  # Eccentricity
    inc = float(np.deg2rad(obj.inc))  # Inclination in radians
    raan = float(np.deg2rad(obj.raan))  # Right-ascension of ascending node in radians
    aop = float(np.deg2rad(obj.aop))  # Argument of perigee in radians
    ta = float(np.deg2rad(obj.ta)) # Initial true anomaly in radians

    sigma_position = 100e3  # Noise (in terms of standard deviation of gaussian distribution) of output position data in meters
    sigma_velocity = 100.0  # Noise of output velocity data in meters per second

    n_orbits = obj.n_orbits  # Number of orbits to generate
    T = obj.T  # Sample time of output data in seconds

    orbit_period = 2*np.pi*np.sqrt(sma**3 / 3.98600e14)
    duration = float(n_orbits*orbit_period) #in seconds


    gcrf = FramesFactory.getEME2000() #Inertial Frame
    orbit = KeplerianOrbit(sma, ecc, inc, aop, raan, ta,
                        PositionAngleType.TRUE, 
                        gcrf,
                        datetime_to_absolutedate(orbit_epoch),
                        orekit_constants.G0_STANDARD_GRAVITY)
    propagator = KeplerianPropagator(orbit)

    generate_dataset(orbit_epoch, duration, obj.T, gcrf, propagator, obj.dataset_path)


if __name__ == "__main__":
    parameters = Parameters(
        orbit_epoch=datetime.datetime(2020, 1, 1),
        sma = 5000e3,
        ecc = 0.1,
        inc = 60.0,
        raan = 0,
        aop = 10.0,
        ta = 10.0,
        n_orbits = 20.0,
        T = 100.0,
        dataset_path="LEO_5000_20.csv"
    )
    main(parameters)