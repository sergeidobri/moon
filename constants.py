import numpy as np

MU_EARTH = 3.986004418e14                # м³/с²
MU_MOON = 4.9028e12                      # м³/с²
R0 = 6378136.0                           # м
KEPLER_EPSILON = 0.001 * np.pi / 180.0   # рад

MOON_ORBIT = {
    'i_deg': 5.145,                # град
    'ra_km': 405696,               # км
    'rp_km': 363104,               # км
    'omega_deg': 0,                # град
    'Omega_deg': 30,               # град
    'u_deg': 0,                    # град
}
T_MOON = 27.3 * 86400.0            # с

# вар. 6
ORBITAL_ELEMENTS = {
    'i_deg': 82.1,                 # град
    'ha_km': 154000,               # км
    'hp_km': 125000,               # км
    'Omega_deg': 20,               # град
    'U_deg': 70,                   # град
    'nu0_deg': 0,                  # град
    'Sa': 12,                      # м²
    'm': 1500,                     # кг
    'cxa': 2,                      
    'Fa': 100,                     # Вт/м²
}

NUM_ORBITS = 3                     # Количество витков для моделирования
POINTS_PER_ORBIT = 1000            # Точек на один виток