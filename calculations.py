import numpy as np 
from constants import MU_EARTH, MU_MOON, R0, MOON_ORBIT, T_MOON 
from utils import ( 
    deg_to_rad, 
    calculate_focal_parameter, calculate_radius_vector 
) 
 
def calculate_satellite_position(a, e, i, Omega, omega, nu): 
    """ 
    Расчёт положения КА в геоцентрической системе координат 
    """ 
 
    r = calculate_radius_vector(a, e, nu) 
     
    u = omega + nu 
     
    x_orb = r * np.cos(u) 
    y_orb = r * np.sin(u) 
     
    x = x_orb * np.cos(Omega) - y_orb * np.sin(Omega) * np.cos(i) 
    y = x_orb * np.sin(Omega) + y_orb * np.cos(Omega) * np.cos(i) 
    z = y_orb * np.sin(i) 
     
    return x, y, z, r 
 
def calculate_lunar_perturbation_acceleration(x_s, y_s, z_s, x_m, y_m, z_m, r_m): 
    """ 
    Расчёт компонент возмущающего ускорения от Луны 
    """ 
    r_s = np.sqrt(x_s**2 + y_s**2 + z_s**2) 
     
    r2x = x_m - x_s 
    r2y = y_m - y_s 
    r2z = z_m - z_s 
    r2 = np.sqrt(r2x**2 + r2y**2 + r2z**2) 
     
    r12 = r_m 
     
    Fx = -MU_MOON / r2**3 * r2x + MU_MOON / r12**3 * x_m 
    Fy = -MU_MOON / r2**3 * r2y + MU_MOON / r12**3 * y_m 
    Fz = -MU_MOON / r2**3 * r2z + MU_MOON / r12**3 * z_m 
     
    return Fx, Fy, Fz 
 
def calculate_STW_components(Fx_eci, Fy_eci, Fz_eci, Omega, i, u):
    """Преобразование ускорения из ECI в орбитальные компоненты S, T, W."""
    cO, sO = np.cos(Omega), np.sin(Omega)
    ci, si = np.cos(i), np.sin(i)
    cu, su = np.cos(u), np.sin(u)

    r_hat = np.array([
        cO * cu - sO * su * ci,
        sO * cu + cO * su * ci,
        su * si
    ])
    t_hat = np.array([
        -cO * su - sO * cu * ci,
        -sO * su + cO * cu * ci,
        cu * si
    ])
    w_hat = np.array([
        sO * si,
        -cO * si,
        ci
    ])

    a_vec = np.array([Fx_eci, Fy_eci, Fz_eci])
    S = np.dot(a_vec, r_hat)
    T = np.dot(a_vec, t_hat)
    W = np.dot(a_vec, w_hat)
    return S, T, W
 
def calculate_orbital_element_derivatives(a, e, i, Omega, omega, nu, S, T, W): 
    """Расчёт производных элементов орбиты по аргументу широты u""" 
    p = calculate_focal_parameter(a, e) 
    r = calculate_radius_vector(a, e, nu) 
    u = omega + nu 
 
    sin_i_safe = np.where(np.abs(np.sin(i)) > 1e-10, np.sin(i), 1e-10) 
    tan_i_safe = np.where(np.abs(np.tan(i)) > 1e-10, np.tan(i), 1e-10) 
     
    dOmega_du = r**3 / (MU_EARTH * p) * np.sin(u) / sin_i_safe * W 
    di_du = r**3 / (MU_EARTH * p) * np.cos(u) * W 
    dp_du = 2 * r**3 / MU_EARTH * T 
     
    de_du = r**2 / (MU_EARTH) * ( 
        np.sin(nu) * S +  
        np.cos(nu) * (1 + r/p) * T 
    ) 
     
    domega_du = r**2 / (MU_EARTH) * ( 
        np.cos(nu) * S +  
        e * np.sin(nu) * (1 + r/p) * T -  
        e * r/p / tan_i_safe * np.sin(u) * W 
    ) 
     
    return dOmega_du, di_du, dp_du, de_du, domega_du 
 
def calculate_derivatives(state, u, t, moon_params, n_moon):
    Omega, i, p, e, omega = state 
    a_moon, e_moon, i_moon, Omega_moon, omega_moon, u_moon0 = moon_params 
     
    nu = u - omega 
    a = p / (1 - e**2) if e < 1.0 else p 
     
    x_s, y_s, z_s, _ = calculate_satellite_position(a, e, i, Omega, omega, nu) 
    x_m, y_m, z_m, r_m, _, _ = calculate_moon_position_at_time( 
        t, a_moon, e_moon, i_moon, Omega_moon, omega_moon, n_moon, u_moon0 
    ) 
     
    Fx_eci, Fy_eci, Fz_eci = calculate_lunar_perturbation_acceleration( 
        x_s, y_s, z_s, x_m, y_m, z_m, r_m 
    ) 
     
    u_arg = omega + nu
    S, T, W = calculate_STW_components(Fx_eci, Fy_eci, Fz_eci, Omega, i, u_arg)
     
    r = calculate_radius_vector(a, e, nu) 
    sin_i_safe = np.sin(i) if abs(np.sin(i)) > 1e-10 else 1e-10 
    cot_i = np.cos(i) / sin_i_safe 

    dOmega_du = (r**3 / (MU_EARTH * p)) * (np.sin(u_arg) / sin_i_safe) * W 
    di_du     = (r**3 / (MU_EARTH * p)) * np.cos(u_arg) * W 
    dp_du     = 2.0 * (r**3 / MU_EARTH) * T 
    de_du     = (r**2 / MU_EARTH) * ( 
        np.sin(nu) * S + np.cos(nu) * (1 + r/p) * T
    ) 
 
    domega_du = (r**2 / MU_EARTH) * ( 
        np.cos(nu) * S + e * np.sin(nu) * (1 + r/p) * T - (e * r / p) * cot_i * 
np.sin(u_arg) * W 
    ) 
     
    h = np.sqrt(MU_EARTH * p) 
    dt_du = r**2 / h 
     
    return np.array([dOmega_du, di_du, dp_du, de_du, domega_du]), S, T, W, dt_du 
 
def rk4_step(state, u, du, t, moon_params, n_moon): 
    def f(u_val, t_val, s_val): 
        return calculate_derivatives(s_val, u_val, t_val, moon_params, n_moon) 
     
    k1, S1, T1, W1, dt1 = f(u, t, state) 
     
    k2, S2, T2, W2, dt2 = f(u + du/2, t + dt1*du/2, state + k1*du/2) 
    k3, S3, T3, W3, dt3 = f(u + du/2, t + dt2*du/2, state + k2*du/2) 
    k4, S4, T4, W4, dt4 = f(u + du,   t + dt3*du,   state + k3*du) 
     
    state_new = state + (k1 + 2*k2 + 2*k3 + k4) * du / 6.0 
    dt_avg = (dt1 + 2*dt2 + 2*dt3 + dt4) / 6.0 
     
    return state_new, (S1+2*S2+2*S3+S4)/6, (T1+2*T2+2*T3+T4)/6, (W1+2*W2+2*W3+W4)/6, dt_avg 
 
def solve_kepler_equation(M, e, tol=1e-10, max_iter=100): 
    """ 
    Решение уравнения Кеплера M = E - e*sin(E) методом Ньютона 
    M - средняя аномалия 
    e - эксцентриситет 
    Возвращает эксцентрическую аномалию E 
    """ 
    M = np.mod(M, 2.0 * np.pi)
    # Начальное приближение 
    E = M if e < 0.8 else np.pi 
     
    for _ in range(max_iter): 
        f = E - e * np.sin(E) - M 
        f_prime = 1 - e * np.cos(E) 
        dE = -f / f_prime 
        E = E + dE 
      
        if np.all(np.abs(dE) < tol): 
            break 
     
    return E 
 
def calculate_moon_position_at_time(t, a_moon, e_moon, i_moon, Omega_moon, omega_moon, n_moon, u_moon0): 
    """ 
    Расчёт положения Луны в геоцентрической системе координат на момент времени t 
    """ 
    M_moon = u_moon0 + n_moon * t 
     
    E_moon = solve_kepler_equation(M_moon, e_moon) 
     
    cos_E = np.cos(E_moon) 
    sin_E = np.sin(E_moon) 
     
    nu_moon = np.arctan2(
        np.sqrt(1.0 - e_moon**2) * sin_E,
        cos_E - e_moon
    )
     
    nu_moon = np.where(nu_moon < 0, nu_moon + 2*np.pi, nu_moon) 
     
    r_moon = a_moon * (1.0 - e_moon * np.cos(E_moon)) 
    u_moon = omega_moon + nu_moon 
     
    x_orb = r_moon * np.cos(u_moon) 
    y_orb = r_moon * np.sin(u_moon) 
     
    x_m = x_orb * np.cos(Omega_moon) - y_orb * np.sin(Omega_moon) * np.cos(i_moon) 
    y_m = x_orb * np.sin(Omega_moon) + y_orb * np.cos(Omega_moon) * np.cos(i_moon) 
    z_m = y_orb * np.sin(i_moon) 
 
    r_m = np.sqrt(x_m**2 + y_m**2 + z_m**2) 
     
    return x_m, y_m, z_m, r_m, nu_moon, E_moon 
 
def integrate_orbital_elements(a0, e0, i0, Omega0, omega0,  
                                num_orbits=3, points_per_orbit=100): 
    """Метод Рунге-Кутты 4-го порядка (RK4) с учётом движения Луны по эллиптической 
орбите""" 
    # Параметры Луны 
    a_moon_km = (MOON_ORBIT['ra_km'] + MOON_ORBIT['rp_km']) / 2.0 
    a_moon = a_moon_km * 1000.0  # м 
    e_moon = (MOON_ORBIT['ra_km'] - MOON_ORBIT['rp_km']) / (MOON_ORBIT['ra_km'] + MOON_ORBIT['rp_km']) 
    i_moon = deg_to_rad(MOON_ORBIT['i_deg']) 

 
    omega_moon = deg_to_rad(MOON_ORBIT['omega_deg']) 
    Omega_moon = deg_to_rad(MOON_ORBIT['Omega_deg']) 
    u_moon0 = deg_to_rad(MOON_ORBIT['u_deg']) 
     
    nu_moon0 = u_moon0 - omega_moon
    E_moon0 = 2.0 * np.arctan2(
        np.sqrt(1.0 - e_moon) * np.sin(nu_moon0 / 2.0),
        np.sqrt(1.0 + e_moon) * np.cos(nu_moon0 / 2.0)
    )
    M_moon0 = E_moon0 - e_moon * np.sin(E_moon0)
     
    n_moon = 2 * np.pi / T_MOON  
     
    moon_params = (a_moon, e_moon, i_moon, Omega_moon, omega_moon, M_moon0) 
     
    total_points = num_orbits * points_per_orbit 
    u_values = np.linspace(0, 2 * np.pi * num_orbits, total_points) 
     
    t_values = np.zeros(total_points) 
     
    history = { 
        'u': u_values, 
        't': t_values, 
        'a': np.zeros(total_points), 
        'e': np.zeros(total_points), 
        'i': np.zeros(total_points), 
        'Omega': np.zeros(total_points), 
        'omega': np.zeros(total_points), 
        'p': np.zeros(total_points), 
        'S': np.zeros(total_points), 
        'T': np.zeros(total_points), 
        'W': np.zeros(total_points), 
        'height_peri': np.zeros(total_points), 
        'height_apo': np.zeros(total_points), 
        'x_moon': np.zeros(total_points), 
        'y_moon': np.zeros(total_points), 
        'z_moon': np.zeros(total_points), 
        'r_moon': np.zeros(total_points), 
        'nu_moon': np.zeros(total_points), 
        'E_moon': np.zeros(total_points), 
        'x_sat': np.zeros(total_points), 
        'y_sat': np.zeros(total_points), 
        'z_sat': np.zeros(total_points), 
    } 
     
    p0 = calculate_focal_parameter(a0, e0) 
    state = np.array([Omega0, i0, p0, e0, omega0])  # [Omega, i, p, e, omega] 
     
    du = u_values[1] - u_values[0] 
    current_time = 0.0 
     
    for idx, u in enumerate(u_values): 
        Omega, i, p, e, omega = state 
         
        history['Omega'][idx] = Omega 
        history['i'][idx] = i 
        history['p'][idx] = p 
        history['e'][idx] = e 
        history['omega'][idx] = omega 
        history['t'][idx] = current_time 
         
        if e < 1.0: 
            a = p / (1 - e**2) 
        else: 
            a = p 
        history['a'][idx] = a 
 
        rp = a * (1 - e) 
        ra = a * (1 + e) 
        history['height_peri'][idx] = (rp - R0) / 1000.0  # км 
        history['height_apo'][idx] = (ra - R0) / 1000.0   # км 
         
        x_m, y_m, z_m, r_m, nu_m, E_m = calculate_moon_position_at_time( 
            current_time, a_moon, e_moon, i_moon, Omega_moon, omega_moon, n_moon, 
M_moon0 
        ) 
        history['x_moon'][idx] = x_m 
        history['y_moon'][idx] = y_m 
        history['z_moon'][idx] = z_m 
        history['r_moon'][idx] = r_m 
        history['nu_moon'][idx] = nu_m 
        history['E_moon'][idx] = E_m 
         
        nu = u - omega 
        state, S, T, W, dt_avg = rk4_step(state, u, du, current_time, moon_params, 
n_moon) 
        current_time += dt_avg * du 
         
        history['S'][idx] = S 
        history['T'][idx] = T 
        history['W'][idx] = W 
 
        x_s, y_s, z_s, r_s = calculate_satellite_position(a, e, i, Omega, omega, 
nu) 
        history['x_sat'][idx] = x_s 
        history['y_sat'][idx] = y_s 
        history['z_sat'][idx] = z_s 
 
        state[0] = state[0] % (2 * np.pi)  # Omega 
        state[1] = state[1] % (2 * np.pi)  # i 
        state[4] = state[4] % (2 * np.pi)  # omega 
     
    return history 
 
def calculate_orbit_polar_coordinates(p, e, nu_values): 
    """Расчет полярных координат орбиты""" 

    r = p / (1.0 + e * np.cos(nu_values)) 
    x = r * np.cos(nu_values) 
    y = r * np.sin(nu_values) 
     
    return r, x, y 
 
def calculate_orbit_3d_position(a, e, i, Omega, omega, nu_values): 
    """Расчет 3D положения КА на орбите в геоцентрической системе координат""" 
    p = calculate_focal_parameter(a, e) 
    r = p / (1.0 + e * np.cos(nu_values)) 
     
    u = omega + nu_values 
     
    x_orb = r * np.cos(u) 
    y_orb = r * np.sin(u) 
    z_orb = np.zeros_like(r) 
     
    x = x_orb * np.cos(Omega) - y_orb * np.sin(Omega) * np.cos(i) 
    y = x_orb * np.sin(Omega) + y_orb * np.cos(Omega) * np.cos(i) 
    z = y_orb * np.sin(i) 
     
    return x, y, z, r 
