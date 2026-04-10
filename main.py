import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os

from constants import (
    ORBITAL_ELEMENTS, 
    NUM_ORBITS, POINTS_PER_ORBIT, R0
)
from utils import (
    deg_to_rad, rad_to_deg, calculate_semimajor_axis, calculate_eccentricity,
)
from calculations import integrate_orbital_elements, calculate_orbit_polar_coordinates, calculate_orbit_3d_position

FIGURES_DIR = "figures"

def plot_results(history):
    """Построение и сохранение графиков"""
    figures_dir = FIGURES_DIR
    
    # u_deg = rad_to_deg(history['u'])
    t_hours = history['t'] / 3600

    plt.figure(figsize=(10, 6))
    plt.plot(t_hours, history['p']/1000, 'b-', linewidth=2)
    plt.xlabel('Время t, ч')
    plt.ylabel('Фокальный параметр p, км')
    plt.title(f'Изменение фокального параметра')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(figures_dir, 'focal_parameter.png'), dpi=150, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(t_hours, history['e'], 'r-', linewidth=2)
    plt.xlabel('Время t, ч')
    plt.ylabel('Эксцентриситет e')
    plt.title(f'Изменение эксцентриситета')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(figures_dir, 'eccentricity.png'), dpi=150, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(t_hours, rad_to_deg(history['omega']), 'g-', linewidth=2)
    plt.xlabel('Время t, ч')
    plt.ylabel('Аргумент перицентра ω, град')
    plt.title(f'Изменение аргумента перицентра')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(figures_dir, 'argument_of_pericenter.png'), dpi=150, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(t_hours, rad_to_deg(history['Omega']), 'm-', linewidth=2)
    plt.xlabel('Время t, ч')
    plt.ylabel('Долгота восходящего узла Ω, град')
    plt.title(f'Изменение долготы восходящего узла')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(figures_dir, 'longitude_of_node.png'), dpi=150, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(t_hours, rad_to_deg(history['i']), 'c-', linewidth=2)
    plt.xlabel('Время t, ч')
    plt.ylabel('Наклонение i, град')
    plt.title(f'Изменение наклонения орбиты')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(figures_dir, 'inclination.png'), dpi=150, bbox_inches='tight')
    plt.close()

    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    
    # Радиальная компонента S (отдельный график)
    plt.figure(figsize=(10, 6))
    plt.plot(t_hours, history['S'], 'b-', linewidth=2, label='S (радиальная)')
    plt.xlabel('Время t, ч')
    plt.ylabel('Ускорение, м/с²')
    plt.title('Радиальная компонента возмущающего ускорения')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(os.path.join(figures_dir, 'perturbation_S.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # Трансверсальная компонента T (отдельный график)
    plt.figure(figsize=(10, 6))
    plt.plot(t_hours, history['T'], 'r--', linewidth=2, label='T (трансверсальная)')
    plt.xlabel('Время t, ч')
    plt.ylabel('Ускорение, м/с²')
    plt.title('Трансверсальная компонента возмущающего ускорения')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(os.path.join(figures_dir, 'perturbation_T.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # Бинормальная компонента W (отдельный график)
    plt.figure(figsize=(10, 6))
    plt.plot(t_hours, history['W'], 'g-.', linewidth=2, label='W (бинормальная)')
    plt.xlabel('Время t, ч')
    plt.ylabel('Ускорение, м/с²')
    plt.title('Бинормальная компонента возмущающего ускорения')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(os.path.join(figures_dir, 'perturbation_W.png'), dpi=150, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(t_hours, history['height_peri'], 'b-', linewidth=2, label='Перигей')
    plt.plot(t_hours, history['height_apo'], 'r--', linewidth=2, label='Апогей')
    plt.xlabel('Время t, ч')
    plt.ylabel('Высота, км')
    plt.title('Изменение высот перигея и апогея под действием лунных возмущений')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(os.path.join(figures_dir, 'heights.png'), dpi=150, bbox_inches='tight')
    plt.close()

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    
    axes[0, 0].plot(t_hours, history['a']/1000, 'b-', linewidth=2)
    axes[0, 0].set_xlabel('Время t, ч')
    axes[0, 0].set_ylabel('a, км')
    axes[0, 0].set_title('Большая полуось')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(t_hours, history['e'], 'r-', linewidth=2)
    axes[0, 1].set_xlabel('Время t, ч')
    axes[0, 1].set_ylabel('e')
    axes[0, 1].set_title('Эксцентриситет')
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[0, 2].plot(t_hours, rad_to_deg(history['i']), 'g-', linewidth=2)
    axes[0, 2].set_xlabel('Время t, ч')
    axes[0, 2].set_ylabel('i, град')
    axes[0, 2].set_title('Наклонение')
    axes[0, 2].grid(True, alpha=0.3)
    
    axes[1, 0].plot(t_hours, rad_to_deg(history['Omega']), 'm-', linewidth=2)
    axes[1, 0].set_xlabel('Время t, ч')
    axes[1, 0].set_ylabel('Ω, град')
    axes[1, 0].set_title('Долгота восходящего узла')
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(t_hours, rad_to_deg(history['omega']), 'c-', linewidth=2)
    axes[1, 1].set_xlabel('Время t, ч')
    axes[1, 1].set_ylabel('ω, град')
    axes[1, 1].set_title('Аргумент перицентра')
    axes[1, 1].grid(True, alpha=0.3)
    
    axes[1, 2].plot(t_hours, history['p']/1000, 'y-', linewidth=2)
    axes[1, 2].set_xlabel('Время t, ч')
    axes[1, 2].set_ylabel('p, км')
    axes[1, 2].set_title('Фокальный параметр')
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'all_elements.png'), dpi=150, bbox_inches='tight')
    plt.close()


def plot_polar_orbit(history, num_orbits=3):
    """
    Построение орбиты ИСЗ в полярной системе координат
    с учетом изменения параметров от лунных возмущений
    """
    figures_dir = FIGURES_DIR
    
    nu_plot = np.linspace(0, 2 * np.pi, 360)
    
    total_points = len(history['u'])
    indices = [0, total_points // 4, total_points // 2, 3 * total_points // 4, total_points - 1]
    labels = ['Начало', f'После {num_orbits/4:.1f} витков', f'После {num_orbits/2:.1f} витков', 
              f'После {3*num_orbits/4:.1f} витков', f'После {num_orbits} витков']
    
    plt.figure(figsize=(12, 10))
    
    for idx, label in zip(indices, labels):
        p = history['p'][idx]
        e = history['e'][idx]
        
        r, x, y = calculate_orbit_polar_coordinates(p, e, nu_plot)
        
        plt.plot(x / 1000, y / 1000, '-', linewidth=2, label=label, alpha=0.7)
        
        rp = p / (1 + e)
        ra = p / (1 - e)
        plt.plot(rp / 1000, 0, 'o', markersize=6)
        plt.plot(-ra / 1000, 0, 'x', markersize=8)
    
    earth_circle = plt.Circle((0, 0), R0/1000, color='blue', alpha=0.3, label='Земля')
    plt.gca().add_patch(earth_circle)
    
    plt.xlabel('x, км', fontsize=12)
    plt.ylabel('y, км', fontsize=12)
    plt.title('Орбита ИСЗ в полярной системе координат (орбитальная плоскость)', 
              fontsize=14)
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'polar_orbit_evolution.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    for idx, label in zip([0, total_points - 1], ['Начальная орбита', 'Конечная орбита']):
        a = history['a'][idx]
        e = history['e'][idx]
        i = history['i'][idx]
        Omega = history['Omega'][idx]
        omega = history['omega'][idx]
        
        x, y, z, r = calculate_orbit_3d_position(a, e, i, Omega, omega, nu_plot)
        
        ax.plot(x / 1000, y / 1000, z / 1000, '-', linewidth=2, label=label, alpha=0.7)
    
    # Земля
    u_sphere = np.linspace(0, 2 * np.pi, 50)
    v_sphere = np.linspace(0, np.pi, 50)
    x_sphere = R0/1000 * np.outer(np.cos(u_sphere), np.sin(v_sphere))
    y_sphere = R0/1000 * np.outer(np.sin(u_sphere), np.sin(v_sphere))
    z_sphere = R0/1000 * np.outer(np.ones(np.size(u_sphere)), np.cos(v_sphere))
    ax.plot_surface(x_sphere, y_sphere, z_sphere, color='blue', alpha=0.3)
    
    ax.set_xlabel('x, км', fontsize=12)
    ax.set_ylabel('y, км', fontsize=12)
    ax.set_zlabel('z, км', fontsize=12)
    ax.set_title('3D визуализация орбиты ИСЗ с учетом лунных возмущений', fontsize=14)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'orbit_3d.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    plt.figure(figsize=(10, 6))
    u_deg = rad_to_deg(history['u'])
    
    rp_history = history['p'] / (1 + history['e'])
    ra_history = history['p'] / (1 - history['e'])
    
    plt.plot(u_deg, rp_history / 1000, 'b-', linewidth=2, label='Перицентр')
    plt.plot(u_deg, ra_history / 1000, 'r--', linewidth=2, label='Апоцентр')
    
    plt.xlabel('Аргумент широты u, градусы', fontsize=12)
    plt.ylabel('Радиус, км', fontsize=12)
    plt.title('Изменение расстояний до перицентра и апоцентра под действием Луны', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'pericenter_apocenter_distance.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    ax_polar = axes[0]
    for idx, label in zip([0, total_points//2, total_points-1], 
                          ['Начало', 'Середина', 'Конец']):
        p = history['p'][idx]
        e = history['e'][idx]
        r, x, y = calculate_orbit_polar_coordinates(p, e, nu_plot)
        
        ax_polar.plot(x / 1000, y / 1000, '-', linewidth=2, label=label, alpha=0.7)
    
    earth_circle = plt.Circle((0, 0), R0/1000, color='blue', alpha=0.3)
    ax_polar.add_patch(earth_circle)
    ax_polar.set_xlabel('x, км')
    ax_polar.set_ylabel('y, км')
    ax_polar.set_title('Эволюция формы орбиты')
    ax_polar.legend()
    ax_polar.grid(True, alpha=0.3)
    ax_polar.axis('equal')
    
    axes[1].plot(
        u_deg, 
        (history['p'] / (1 + history['e'] * np.cos(history['u'] - history['omega'])))/1000,
        'b--',
        linewidth=2,
        label='Радиус-вектор'
    )
    axes[1].set_xlabel('Аргумент широты u, градусы')
    axes[1].set_ylabel('Расстояние до ИСЗ r, км')
    axes[1].set_title('Изменение формы орбиты')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'orbit_shape_evolution.png'), dpi=150, bbox_inches='tight')
    plt.close()

def plot_moon_satellite_distance(history):
    """График расстояния между Луной и спутником"""
    figures_dir = FIGURES_DIR
    
    t_days = history['t'] / 3600
    
    # Рассчитать расстояние Луна-ИСЗ
    dx = history['x_moon'] - history['x_sat']
    dy = history['y_moon'] - history['y_sat']
    dz = history['z_moon'] - history['z_sat']
    r_moon_sat = np.sqrt(dx**2 + dy**2 + dz**2) / 1000  # в км
    
    plt.figure(figsize=(12, 6))
    plt.plot(t_days, r_moon_sat, 'm-', linewidth=2)
    plt.xlabel('Время, ч', fontsize=12)
    plt.ylabel('Расстояние Луна-ИСЗ, км', fontsize=12)
    plt.title('Изменение расстояния между Луной и спутником', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'moon_satellite_distance.png'), 
                dpi=150, bbox_inches='tight')
    plt.close()

# def plot_orbit_animation(history, save_path="moon_sat_animation.gif", fps=24, frame_step=5):
#     """
#     Создает GIF-анимацию взаимного движения Луны и ИСЗ вокруг Земли.
#     """
#     # 1. Подготовка данных
#     t_hours = history['t'] / 3600.0
#     idx_frames = np.arange(0, len(history['t']), frame_step)
    
#     def to_km(arr): return arr[idx_frames] / 1000.0
#     xm, ym, zm = to_km(history['x_moon']), to_km(history['y_moon']), to_km(history['z_moon'])
#     xs, ys, zs = to_km(history['x_sat']), to_km(history['y_sat']), to_km(history['z_sat'])
#     th = t_hours[idx_frames]
    
#     # 2. Настройка 3D-сцены
#     fig = plt.figure(figsize=(10, 8))
#     ax = fig.add_subplot(111, projection='3d')
    
#     u, v = np.mgrid[0:2*np.pi:30j, 0:np.pi:20j]
#     R_E = 6378.137  # км
#     xe, ye, ze = R_E*np.cos(u)*np.sin(v), R_E*np.sin(u)*np.sin(v), R_E*np.cos(v)
#     ax.plot_surface(xe, ye, ze, color='dodgerblue', alpha=0.25, zorder=1)
#     ax.text(0, 0, -R_E*1.2, 'Земля', color='navy', ha='center', fontweight='bold')
    
#     lim = 450_000
#     ax.set_xlim(-lim, lim)
#     ax.set_ylim(-lim, lim)
#     ax.set_zlim(-lim, lim)
#     ax.set_box_aspect([1, 1, 1])  # Равный масштаб по осям
#     ax.set_xlabel('X, км', labelpad=10)
#     ax.set_ylabel('Y, км', labelpad=10)
#     ax.set_zlabel('Z, км', labelpad=10)
#     ax.set_title('Взаимное движение Луны и ИСЗ в геоцентрической СК', pad=15)
    
#     moon_dot, = ax.plot([], [], [], 'o', color='silver', markersize=8, label='Луна')
#     sat_dot, = ax.plot([], [], [], 'o', color='red', markersize=5, label='ИСЗ')
#     moon_trail, = ax.plot([], [], [], '-', color='gray', alpha=0.4, lw=1.5)
#     sat_trail, = ax.plot([], [], [], '-', color='red', alpha=0.6, lw=1.5)
#     time_txt = ax.text2D(0.05, 0.95, '', transform=ax.transAxes, fontsize=12, fontweight='bold')
#     ax.legend(loc='upper right')
    
#     trail_len = 40
    
#     def init():
#         for obj in [moon_dot, sat_dot, moon_trail, sat_trail]:
#             obj.set_data([], [])
#             obj.set_3d_properties([])
#         time_txt.set_text('')
#         return moon_dot, sat_dot, moon_trail, sat_trail, time_txt

#     def update(i):
#         moon_dot.set_data([xm[i]], [ym[i]])
#         moon_dot.set_3d_properties([zm[i]])
#         sat_dot.set_data([xs[i]], [ys[i]])
#         sat_dot.set_3d_properties([zs[i]])
        
#         start = max(0, i - trail_len)
#         moon_trail.set_data(xm[start:i+1], ym[start:i+1])
#         moon_trail.set_3d_properties(zm[start:i+1])
#         sat_trail.set_data(xs[start:i+1], ys[start:i+1])
#         sat_trail.set_3d_properties(zs[start:i+1])
        
#         # Время
#         time_txt.set_text(f'Время: {th[i]:.1f} ч')
#         return moon_dot, sat_dot, moon_trail, sat_trail, time_txt

#     anim = FuncAnimation(fig, update, frames=len(idx_frames), init_func=init,
#                          blit=False, interval=1000/fps, repeat=True)
    
#     anim.save(save_path, writer='pillow', fps=fps)
#     plt.close(fig)


def main():
    a0 = calculate_semimajor_axis(
        ORBITAL_ELEMENTS['ha_km'], 
        ORBITAL_ELEMENTS['hp_km']
    )  # м

    e0 = calculate_eccentricity(
        ORBITAL_ELEMENTS['ha_km'], 
        ORBITAL_ELEMENTS['hp_km']
    )
    
    i0 = deg_to_rad(ORBITAL_ELEMENTS['i_deg'])
    Omega0 = deg_to_rad(ORBITAL_ELEMENTS['Omega_deg'])
    omega0 = deg_to_rad(ORBITAL_ELEMENTS['U_deg']) - deg_to_rad(ORBITAL_ELEMENTS['nu0_deg'])

    history = integrate_orbital_elements(
        a0, e0, i0, Omega0, omega0,
        num_orbits=NUM_ORBITS,
        points_per_orbit=POINTS_PER_ORBIT,
    )

    plot_results(history)
    plot_polar_orbit(history, num_orbits=NUM_ORBITS)
    plot_moon_satellite_distance(history)
    # plot_orbit_animation(history, save_path="lunar_perturbation.gif", fps=30, frame_step=4)


if __name__ == "__main__":
    main()
