"""Pygame visualisation: rocket, landing pad, trajectory trail and a live physics HUD.

The camera zooms in as the rocket descends so the final metres are legible. Pygame is
imported only when rendering is requested, so training works on machines without a display.
Set ``headless=True`` (``render_mode="rgb_array"``) to draw off-screen.
"""
from __future__ import annotations

import os
from math import cos, sin

import numpy as np

from .config import EnvConfig

WIDTH, HEIGHT, HUD_W = 1100, 720, 260
SKY_TOP, SKY_BOTTOM = (10, 14, 40), (110, 150, 200)
GROUND, PAD, BODY, FLAME = (60, 60, 66), (200, 200, 60), (235, 235, 240), (255, 160, 40)


class Renderer:
    def __init__(self, cfg: EnvConfig, headless: bool = False) -> None:
        if headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame  # lazy import

        self.pg = pygame
        self.cfg = cfg
        pygame.display.init()
        pygame.font.init()
        self.view_w = WIDTH - HUD_W
        if headless:
            self.screen = pygame.Surface((WIDTH, HEIGHT))
        else:
            self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
            pygame.display.set_caption("Autonomous Rocket Landing - PPO")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas,dejavusansmono,monospace", 15)
        self.big = pygame.font.SysFont("consolas,dejavusansmono,monospace", 20, bold=True)
        self.sky = self._gradient()
        self.cam_h = 800.0  # visible height in metres (smoothed)

    def _gradient(self):
        surf = self.pg.Surface((self.view_w, HEIGHT))
        for y in range(HEIGHT):
            t = y / HEIGHT
            c = [int(a + (b - a) * t) for a, b in zip(SKY_TOP, SKY_BOTTOM)]
            self.pg.draw.line(surf, c, (0, y), (self.view_w, y))
        return surf

    # ------------------------------------------------------------------ camera
    def _camera(self, env):
        x, y = env.physics.state[0], env.physics.state[1]
        target = max(90.0, 1.5 * y + 40.0)
        self.cam_h += 0.1 * (target - self.cam_h)
        scale = HEIGHT * 0.88 / self.cam_h  # pixels per metre
        cx = 0.5 * x
        ground_y = HEIGHT * 0.94

        def to_screen(wx, wy):
            return (self.view_w / 2 + (wx - cx) * scale, ground_y - wy * scale)

        return to_screen, scale

    # ------------------------------------------------------------------- draw
    def draw(self, env, human: bool):
        pg = self.pg
        if human:
            for event in pg.event.get():
                if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                    raise KeyboardInterrupt("Render window closed")
        to_s, k = self._camera(env)
        c = self.cfg
        self.screen.blit(self.sky, (0, 0))

        # Ground and landing pad
        gy = to_s(0, 0)[1]
        pg.draw.rect(self.screen, GROUND, (0, gy, self.view_w, HEIGHT - gy))
        half = c.pad_width / 2
        pg.draw.rect(self.screen, PAD, (*to_s(-half, 0), c.pad_width * k, max(3, 1.5 * k)))

        # Trajectory trail
        pts = [to_s(px, py) for px, py in env.trail]
        if len(pts) > 1:
            pg.draw.lines(self.screen, (120, 220, 255), False, pts, 2)

        self._draw_rocket(env, to_s, k)
        self._draw_hud(env, human)

        if human:
            pg.display.flip()
            self.clock.tick(env.metadata["render_fps"] * 2)
            return None
        return np.transpose(pg.surfarray.array3d(self.screen), (1, 0, 2))

    def _draw_rocket(self, env, to_s, k):
        pg, phys, c = self.pg, env.physics, self.cfg.physics
        x, y, vx, vy, th = phys.state[:5]
        up = (-sin(th), cos(th))  # body axis
        side = (cos(th), sin(th))
        half_h, r = c.height / 2, 1.85

        def pt(a, b):  # a along body axis from COM, b across it
            return to_s(x + a * up[0] + b * side[0], y + a * up[1] + b * side[1])

        # Flame (length ~ throttle) pointing along the thrust direction
        tel = phys.telemetry
        if tel.throttle > 0.01:
            ang = th + tel.gimbal
            length = (4 + 22 * tel.throttle)
            base = (x - half_h * up[0], y - half_h * up[1])
            tip = (base[0] + length * sin(ang), base[1] - length * cos(ang))
            w = 1.2 * side[0], 1.2 * side[1]
            pg.draw.polygon(self.screen, FLAME, [to_s(base[0] - w[0], base[1] - w[1]),
                                                 to_s(base[0] + w[0], base[1] + w[1]), to_s(*tip)])
        # Landing legs, body, nose cone
        for sgn in (-1, 1):
            pg.draw.line(self.screen, (170, 170, 175), pt(-half_h + 8, sgn * r),
                         pt(-half_h, sgn * c.leg_span / 2), max(2, int(0.5 * k)))
        pg.draw.polygon(self.screen, BODY, [pt(-half_h, -r), pt(-half_h, r), pt(half_h - 6, r), pt(half_h - 6, -r)])
        pg.draw.polygon(self.screen, (200, 60, 60), [pt(half_h - 6, -r), pt(half_h - 6, r), pt(half_h, 0)])
        # Velocity vector
        sx, sy = to_s(x, y)
        pg.draw.line(self.screen, (90, 255, 120), (sx, sy), (sx + vx * k * 0.8, sy - vy * k * 0.8), 2)

    def _draw_hud(self, env, human: bool):
        pg, phys, c = self.pg, env.physics, self.cfg
        x, y, vx, vy, th, om, fuel = phys.state
        tel = phys.telemetry
        px = self.view_w
        pg.draw.rect(self.screen, (18, 20, 28), (px, 0, HUD_W, HEIGHT))
        rows = [
            ("TELEMETRY", None),
            (f"time      {phys.time:6.1f} s", None),
            (f"altitude  {max(0.0, phys.lowest_point_height()):6.1f} m", None),
            (f"x offset  {x:6.1f} m", None),
            (f"vy        {vy:6.1f} m/s", (255, 120, 120) if vy < -c.max_land_vy else None),
            (f"vx        {vx:6.1f} m/s", None),
            (f"tilt      {np.degrees(th):6.1f} deg", None),
            (f"spin      {np.degrees(om):6.1f} deg/s", None),
            ("", None),
            ("PROPULSION", None),
            (f"throttle  {100 * tel.throttle:5.0f} %", None),
            (f"gimbal    {np.degrees(tel.gimbal):5.1f} deg", None),
            (f"thrust    {tel.thrust / 1000:6.0f} kN", None),
            (f"drag      {tel.drag / 1000:6.1f} kN", None),
            (f"mass      {phys.mass:6.0f} kg", None),
            (f"fuel      {fuel:6.0f} kg", (255, 120, 120) if fuel < 150 else None),
            ("", None),
        ]
        y0 = 14
        for text, color in rows:
            font = self.big if text.isupper() else self.font
            self.screen.blit(font.render(text, True, color or (210, 220, 235)), (px + 14, y0))
            y0 += 26 if text.isupper() else 21
        # Fuel and throttle bars
        for label, frac, col in (("FUEL", fuel / c.physics.fuel_mass, (80, 200, 120)),
                                 ("THR", tel.throttle, (255, 170, 60))):
            self.screen.blit(self.font.render(label, True, (210, 220, 235)), (px + 14, y0))
            pg.draw.rect(self.screen, (50, 55, 70), (px + 60, y0 + 2, 170, 13))
            pg.draw.rect(self.screen, col, (px + 60, y0 + 2, 170 * max(0.0, min(1.0, frac)), 13))
            y0 += 24
        if env.outcome:
            ok = env.outcome == "success"
            msg = "LANDED" if ok else env.outcome.upper().replace("_", " ")
            self.screen.blit(self.big.render(msg, True, (90, 255, 120) if ok else (255, 90, 90)), (px + 14, y0 + 10))

    def close(self) -> None:
        if self.pg.get_init():
            self.pg.quit()
