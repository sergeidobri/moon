import numpy as np
from constants import R0

def deg_to_rad(degrees):
    """Перевод градусов в радианы"""
    return np.asarray(degrees) * np.pi / 180.0


def rad_to_deg(radians):
    """Перевод радиан в градусы"""
    return np.asarray(radians) * 180.0 / np.pi


def calculate_semimajor_axis(ha, hp):
    """Расчёт большой полуоси по высотам апогея и перигея"""
    ra = (ha + R0 / 1000.0) * 1000.0  # м
    rp = (hp + R0 / 1000.0) * 1000.0  # м
    a = (ra + rp) / 2.0
    return a


def calculate_eccentricity(ha, hp):
    """Расчёт эксцентриситета по высотам апогея и перигея"""
    ra = ha + R0 / 1000.0  # км
    rp = hp + R0 / 1000.0  # км
    e = (ra - rp) / (ra + rp)
    return e


def calculate_focal_parameter(a, e):
    """Расчёт фокального параметра"""
    return a * (1.0 - e**2)


def calculate_radius_vector(a, e, nu):
    """Расчёт радиус-вектора по истинной аномалии"""
    p = calculate_focal_parameter(a, e)
    r = p / (1.0 + e * np.cos(nu))
    return r



def calculate_height(r_geo, R0=R0):
    """Расчёт высоты над поверхностью Земли"""
    return np.asarray(r_geo) - R0
