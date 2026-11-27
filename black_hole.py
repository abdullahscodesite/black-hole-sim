"""
Black Hole - cinematic edition
------------------------------
A near edge-on accretion disk around a black hole, ray traced through real
Schwarzschild geometry: the far side of the disk is bent up over the top of
the shadow and under the bottom, the side spinning toward you is brighter and
bluer (Doppler beaming), and the starfield is warped around the hole.

The light paths are traced once at startup; every frame just spins the disk
texture through that map, which is what makes 200 fps possible in Python.

Controls:
  UP / DOWN    - tilt the camera (re-traces when you let go)
  Mouse wheel  - zoom
  H            - toggle FPS overlay
  F            - toggle fullscreen
  ESC          - quit

Requires: pip install pygame-ce numpy
"""
import math
import os
import sys
import time

os.environ.setdefault("SDL_RENDER_SCALE_QUALITY", "1")  # smooth GPU upscaling
import numpy as np
import pygame

# Internal render resolution; the GPU scales it up to fill your screen.
RW, RH = 960, 540
TARGET_FPS = 200
ASPECT = 2.39                          # cinemascope letterbox
BAR = int(round((RH - RW / ASPECT) / 2))

M = 0.5                                # mass, so the event horizon is r = 1
R_IN, R_OUT = 3.0, 16.0                # disk edges (inner = last stable orbit)
CAM_DIST = 60.0
TIME_SCALE = 30.0                      # how fast the disk spins
TEX_R, TEX_P = 256, 1024               # disk texture: radial x azimuthal
FLOW_PERIOD = 6.0                      # seconds between hidden texture resets
EXPOSURE = 3.0
BLOOM = 0.9
N_HUE, N_Q, Q_SCALE = 128, 1024, 256.0  # colour lookup table layout
STAR_CELLS = 10000                     # sky cells around 360 degrees

rng = np.random.default_rng()


def make_palette():
    """Blackbody-ish colour ramp: deep red -> orange -> white -> blue-white."""
    stops = np.array([
        [0.00, 60, 8, 0],
        [0.22, 180, 50, 6],
        [0.45, 255, 135, 40],
        [0.68, 255, 205, 140],
        [0.85, 255, 242, 225],
        [1.00, 205, 225, 255],
    ], dtype=np.float32)
    t = np.linspace(0, 1, N_HUE)
    return np.stack([np.interp(t, stops[:, 0], stops[:, i]) for i in (1, 2, 3)],
                    axis=1).astype(np.float32) / 255.0


def make_color_lut():
    """Packed RGBX colour for every (temperature, sqrt-intensity) pair, tonemapped."""
    x = (np.arange(N_Q) / Q_SCALE) ** 2
    c = make_palette()[:, None, :] * x[None, :, None]
    rgb = (255 * c / (1 + c)).astype(np.uint32)
    return (rgb[..., 0] | rgb[..., 1] << 8 | rgb[..., 2] << 16).ravel()


def trace_geodesics(b_max, n_b=3000, n_phi=2048):
    """Trace photon orbits for a range of impact parameters b.

    Integrates d2u/dphi2 = -u + 3M u^2 (u = 1/r) starting at the camera.
    Returns a table of u(b, phi) where captured rays read 2 and escaped rays
    read -1, plus the angle at which each escaping ray reaches infinity.
    """
    bs = np.linspace(1e-3, b_max, n_b)
    dphi = 2 * np.pi / (n_phi - 1)
    u = np.full(n_b, 1 / CAM_DIST)
    w = np.sqrt(np.maximum(1 / bs ** 2 - u * u * (1 - u), 0))
    U = np.empty((n_b, n_phi), np.float32)
    phi_esc = np.full(n_b, np.nan)
    state = np.zeros(n_b, np.int8)     # 0 flying, 1 captured, 2 escaped

    def f(u):
        return -u + 3 * M * u * u

    for j in range(n_phi):
        U[:, j] = np.where(state == 0, u, np.where(state == 1, 2.0, -1.0))
        k1u, k1w = w, f(u)
        k2u, k2w = w + 0.5 * dphi * k1w, f(u + 0.5 * dphi * k1u)
        k3u, k3w = w + 0.5 * dphi * k2w, f(u + 0.5 * dphi * k2u)
        k4u, k4w = w + dphi * k3w, f(u + dphi * k3u)
        un = u + dphi / 6 * (k1u + 2 * k2u + 2 * k3u + k4u)
        w = w + dphi / 6 * (k1w + 2 * k2w + 2 * k3w + k4w)
        flying = state == 0
        esc = flying & (un <= 0)
        phi_esc[esc] = (j + u[esc] / (u[esc] - un[esc])) * dphi
        state[esc] = 2
        state[flying & (un >= 1)] = 1
        u = un
        u[state != 0] = 0              # freeze finished rays
        w[state != 0] = 0
    return bs, dphi, U, phi_esc


def lookup_u(table, b, phi):
    """Bilinear lookup of u(b, phi) in the geodesic table."""
    bs, dphi, U, _ = table
    nb, nphi = U.shape
    fb = (b - bs[0]) / (bs[1] - bs[0])
    ib = np.clip(fb.astype(np.int32), 0, nb - 2)
    tb = np.clip(fb - ib, 0, 1)
    fp = phi / dphi
    ip = np.clip(fp.astype(np.int32), 0, nphi - 2)
    tp = np.clip(fp - ip, 0, 1)
    u0 = U[ib, ip] * (1 - tp) + U[ib, ip + 1] * tp
    u1 = U[ib + 1, ip] * (1 - tp) + U[ib + 1, ip + 1] * tp
    return u0 * (1 - tb) + u1 * tb


def fft_noise(shape, scales):
    """Sum of smooth anisotropic noise octaves (periodic in both axes)."""
    k0 = np.fft.fftfreq(shape[0])[:, None]
    k1 = np.fft.fftfreq(shape[1])[None, :]
    out = np.zeros(shape)
    for amp, s0, s1 in scales:
        filt = np.exp(-(k0 / s0) ** 2 - (k1 / s1) ** 2)
        layer = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=shape)) * filt))
        out += amp * layer / layer.std()
    return out


def make_disk_texture():
    """Streaky gas, long along the orbit and fine across it (stored as sqrt)."""
    n = fft_noise((TEX_R, TEX_P), [(1.0, 0.03, 0.004), (0.6, 0.08, 0.012),
                                   (0.35, 0.2, 0.03)])
    tex = np.exp(0.5 * n)
    return np.sqrt(tex / tex.mean()).ravel().astype(np.float32)


def make_galaxy_band(h=256, w=512):
    """Faint milky-way band across the sky (equirectangular)."""
    lat = (0.5 - (np.arange(h) + 0.5) / h)[:, None] * np.pi
    lon = ((np.arange(w) + 0.5) / w - 0.5)[None, :] * 2 * np.pi
    d = np.stack([np.cos(lat) * np.cos(lon), np.sin(lat) * np.ones_like(lon),
                  np.cos(lat) * np.sin(lon)], axis=-1)
    pole = np.array([0.3, 0.85, 0.42])
    ang = np.arcsin(np.clip(d @ (pole / np.linalg.norm(pole)), -1, 1))
    cloud = np.exp(0.8 * fft_noise((h, w), [(1.0, 0.05, 0.05), (0.5, 0.15, 0.15)]))
    band = np.exp(-(ang / 0.16) ** 2) * cloud * 0.035
    return (band[:, :, None] * np.array([0.9, 0.8, 1.0])).astype(np.float32)


def stars_at(lon, lat):
    """Procedural stars: hash each sky cell, a few cells hold a star."""
    ilon = ((lon + np.pi) * (STAR_CELLS / (2 * np.pi))).astype(np.uint64)
    ilat = ((lat + np.pi / 2) * (STAR_CELLS / (2 * np.pi))).astype(np.uint64)
    h = (ilon * np.uint64(73856093)) ^ (ilat * np.uint64(19349663))
    h ^= h >> np.uint64(13)
    h *= np.uint64(0x5BD1E995)
    h ^= h >> np.uint64(15)
    h &= np.uint64(0xFFFFFFFF)
    is_star = (h & np.uint64(1023)) < 5
    mag = ((h >> np.uint64(10)) & np.uint64(1023)).astype(np.float32) / 1023
    mag = mag ** 8 * 1.6 + 0.06
    tints = np.array([[1.0, 0.8, 0.6], [1, 1, 1], [0.75, 0.85, 1.0]], np.float32)
    tint = tints[((h >> np.uint64(20)) % np.uint64(3)).astype(np.int32)]
    return tint * (mag * is_star)[:, None]


class Scene:
    def __init__(self):
        self.stex = make_disk_texture()
        self.band = make_galaxy_band()
        self.lut = make_color_lut()
        self.img = np.zeros(RH * RW, np.uint32)
        self.disk_surf = pygame.image.frombuffer(self.img, (RW, RH), "RGBX")
        self.grain = []
        for _ in range(6):
            g = np.clip(rng.normal(3, 3, (RW, RH - 2 * BAR)), 0, 255).astype(np.uint8)
            self.grain.append(pygame.surfarray.make_surface(np.repeat(g[:, :, None], 3, 2)))

        yy, xx = np.mgrid[0:RH, 0:RW]
        d2 = ((xx - RW / 2) / (RW / 2)) ** 2 + ((yy - RH / 2) / (RH / 2.2)) ** 2
        self.vignette = np.clip(1.1 - 0.45 * d2, 0, 1).astype(np.float32)

        e_r = np.linspace(R_IN, R_OUT, 4000)
        self.emit_max = (e_r ** -3 * (1 - np.sqrt(R_IN / e_r))).max()

    def build(self, tilt, zoom):
        """Ray trace every pixel for this camera; done once per camera change."""
        table = trace_geodesics(math.hypot(RW / 2, RH / 2) / zoom + 0.5)
        ys, xs = np.mgrid[BAR:RH - BAR, 0:RW]
        pix = (ys * RW + xs).ravel()
        px = ((xs - RW / 2 + 0.5) / zoom).ravel()
        py = ((RH / 2 - ys - 0.5) / zoom).ravel()
        b = np.hypot(px, py) + 1e-9
        ca, sa = px / b, py / b
        st, ct = math.sin(tilt), math.cos(tilt)

        # --- disk: first and second crossings of the equatorial plane ---
        phi_c = np.arctan2(-st, sa * ct) % np.pi
        layers = []
        opacity = np.zeros(RW * RH, np.float32)
        for k in range(2):
            phi = phi_c + k * np.pi
            u = lookup_u(table, b, phi)
            hit = (u > 1 / R_OUT) & (u < 1 / R_IN)
            r = 1 / u[hit]
            ph, hc, hs, hb = phi[hit], ca[hit], sa[hit], b[hit]
            p_x = r * np.sin(ph) * hc
            p_z = r * (-np.cos(ph) * ct + np.sin(ph) * hs * st)
            disk_phi = np.arctan2(p_z, p_x)

            omega = np.sqrt(M / r ** 3)
            g = np.sqrt(1 - 3 * M / r) / (1 + omega * hb * hc * ct)   # Doppler + gravity
            emit = r ** -3 * (1 - np.sqrt(R_IN / r)) / self.emit_max
            emit *= np.clip((R_OUT - r) / 5, 0, 1) ** 2
            temp = emit ** 0.25 * g
            hue = np.clip((temp - 0.35) * 1.3 * N_HUE, 0, N_HUE - 1).astype(np.int32)
            bright = (emit * g ** 3) ** 0.8

            hp = pix[hit]
            bright *= self.vignette.ravel()[hp] * EXPOSURE
            if k == 0:
                opacity[hp] = np.clip(emit * 3, 0, 0.8)     # the near disk hides what's behind
            else:
                bright *= 1 - opacity[hp]
            ridx = np.clip(((r - R_IN) / (R_OUT - R_IN) * TEX_R).astype(np.int32), 0, TEX_R - 1)
            layers.append(dict(
                pix=hp,
                roff=ridx * TEX_P,
                phi0=(disk_phi / (2 * np.pi) * TEX_P).astype(np.float32),
                spin=(omega * TIME_SCALE * TEX_P / (2 * np.pi)).astype(np.float32),
                sb=(np.sqrt(bright) * Q_SCALE).astype(np.float32),
                hoff=hue * N_Q,
            ))

        # Second-image pixels that overlap the first get added into the first.
        L0, L1 = layers
        in0 = np.full(RW * RH, -1, np.int64)
        in0[L0["pix"]] = np.arange(L0["pix"].size)
        where0 = in0[L1["pix"]]
        over = where0 >= 0
        self.overlap = {key: val[over] for key, val in L1.items()}
        self.overlap_idx = where0[over]
        # where the second image is the brighter one, it sets the colour
        brighter = self.overlap["sb"] > L0["sb"][self.overlap_idx]
        L0["hoff"][self.overlap_idx[brighter]] = self.overlap["hoff"][brighter]
        self.layers = [L0, {key: val[~over] for key, val in L1.items()}]
        for L in self.layers + [self.overlap]:   # scratch buffers for the hot loop
            L["bf"] = np.empty(L["pix"].size, np.float32)
            L["bi"] = np.empty(L["pix"].size, np.int32)
            L["bs"] = np.empty(L["pix"].size, np.float32)
            L["v"] = np.empty(L["pix"].size, np.float32)

        allpix = np.concatenate([L["pix"] for L in self.layers])
        y, x = allpix // RW, allpix % RW
        self.disk_rect = pygame.Rect(x.min(), y.min(), x.max() - x.min() + 1, y.max() - y.min() + 1)

        # --- background stars, seen along each escaping ray ---
        phe = np.interp(b, table[0], table[3])
        esc = ~np.isnan(phe)
        pe, ec, es = phe[esc], ca[esc], sa[esc]
        dx = np.sin(pe) * ec
        dy = np.cos(pe) * st + np.sin(pe) * es * ct
        dz = -np.cos(pe) * ct + np.sin(pe) * es * st
        lon = np.arctan2(dz, dx)
        lat = np.arcsin(np.clip(dy, -1, 1))
        bh, bw = self.band.shape[:2]
        biy = np.clip(((0.5 - lat / np.pi) * bh).astype(np.int32), 0, bh - 1)
        bix = ((lon / (2 * np.pi) + 0.5) * bw).astype(np.int32) % bw
        bg = np.zeros((RH * RW, 3), np.float32)
        bg[pix[esc]] = stars_at(lon, lat) + self.band[biy, bix]

        # --- bloom from the average disk, baked into the background ---
        self.img.fill(0)
        self._render_disk(0.0, static=True)
        disk = self.img.view(np.uint8).reshape(RH, RW, 4)[:, :, :3].astype(np.float32) / 255
        bg *= np.exp(-4 * disk.reshape(-1, 3).mean(1, keepdims=True))   # disk hides stars
        surf = pygame.image.frombuffer(self.img.tobytes(), (RW, RH), "RGBX")
        bloom = np.zeros((RW, RH, 3), np.float32)
        for div, amt in ((8, 0.5), (32, 0.8)):
            small = pygame.transform.smoothscale(surf, (RW // div, RH // div))
            small = pygame.transform.smoothscale(small, (RW // 4, RH // 4))
            bloom += amt * pygame.surfarray.array3d(
                pygame.transform.smoothscale(small, (RW, RH))).astype(np.float32) / 255
        bg = bg.reshape(RH, RW, 3) + BLOOM * bloom.transpose(1, 0, 2)
        bg *= self.vignette[:, :, None]
        bg[:BAR] = 0
        bg[RH - BAR:] = 0
        bg8 = (np.clip(bg, 0, 1) * 255).astype(np.uint8)
        self.background = pygame.image.frombuffer(bg8.tobytes(), (RW, RH), "RGB").convert()

    def _intensity(self, L, phases, static):
        """sqrt-intensity of each pixel of a layer at the current time."""
        if static:
            return L["sb"].copy()
        mask = TEX_P - 1
        bf, bi, bs, v = L["bf"], L["bi"], L["bs"], L["v"]
        for n, (t_ph, w_ph, off) in enumerate(phases):
            np.multiply(L["spin"], -t_ph, out=bf)
            bf += L["phi0"]
            bf += off
            np.copyto(bi, bf, casting="unsafe")
            bi &= mask
            bi += L["roff"]
            np.take(self.stex, bi, out=bs)
            if n == 0:
                np.multiply(bs, w_ph, out=v)
            else:
                bs *= w_ph
                v += bs
        v *= L["sb"]
        return v

    def _render_disk(self, t, static=False):
        P = FLOW_PERIOD
        t1, t2 = t % P, (t + P / 2) % P
        w1 = 1 - abs(2 * t1 / P - 1)                    # crossfade two phases so the
        phases = ((t1, w1, (int(t // P) * 397) % TEX_P),  # texture never shears too far
                  (t2, 1 - w1, (int((t + P / 2) // P) * 397 + 512) % TEX_P))
        q_over = self._intensity(self.overlap, phases, static)
        for k, L in enumerate(self.layers):
            q = self._intensity(L, phases, static)
            if k == 0:
                np.add.at(q, self.overlap_idx, q_over)
            qi = q.astype(np.int32)
            np.minimum(qi, N_Q - 1, out=qi)
            qi += L["hoff"]
            self.img[L["pix"]] = self.lut[qi]

    def draw(self, screen, t, frame):
        self._render_disk(t)
        screen.blit(self.background, (0, 0))
        screen.blit(self.disk_surf, self.disk_rect, self.disk_rect,
                    special_flags=pygame.BLEND_ADD)
        screen.blit(self.grain[frame % len(self.grain)], (0, BAR),
                    special_flags=pygame.BLEND_ADD)


def main():
    shot = "--screenshot" in sys.argv          # headless test mode
    if shot:
        os.environ["SDL_VIDEODRIVER"] = "dummy"

    pygame.init()
    flags = 0 if shot else pygame.SCALED | pygame.FULLSCREEN
    screen = pygame.display.set_mode((RW, RH), flags, vsync=0)
    pygame.display.set_caption("Black Hole")
    pygame.mouse.set_visible(False)
    font = pygame.font.SysFont("consolas", 12)

    screen.fill((0, 0, 0))
    pygame.display.flip()

    tilt, zoom = math.radians(6), 26.0
    scene = Scene()
    scene.build(tilt, zoom)

    clock = pygame.time.Clock()
    show_hud = False
    pending_zoom_at = None
    tilt_dirty = False
    t = 0.0
    frame = 0
    frame_times = []
    running = True
    while running:
        dt = min(clock.tick_busy_loop(TARGET_FPS) / 1000.0, 0.05)   # precise frame cap
        t += dt
        frame += 1

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_h:
                    show_hud = not show_hud
                elif event.key == pygame.K_f:
                    pygame.display.toggle_fullscreen()
            elif event.type == pygame.KEYUP and event.key in (pygame.K_UP, pygame.K_DOWN):
                tilt_dirty = True
            elif event.type == pygame.MOUSEWHEEL:
                zoom = max(10.0, min(60.0, zoom * 1.08 ** event.y))
                pending_zoom_at = time.perf_counter() + 0.3

        keys = pygame.key.get_pressed()
        if keys[pygame.K_UP]:
            tilt = min(math.radians(75), tilt + dt * 0.5)
        if keys[pygame.K_DOWN]:
            tilt = max(math.radians(1), tilt - dt * 0.5)
        if tilt_dirty or (pending_zoom_at and time.perf_counter() > pending_zoom_at):
            scene.build(tilt, zoom)
            tilt_dirty, pending_zoom_at = False, None
            clock.tick()                       # don't count the rebuild as a frame

        t0 = time.perf_counter()
        scene.draw(screen, t, frame)
        frame_times.append(time.perf_counter() - t0)

        if show_hud or keys[pygame.K_UP] or keys[pygame.K_DOWN]:
            hud = f"{clock.get_fps():4.0f} fps   tilt {math.degrees(tilt):4.1f} deg"
            screen.blit(font.render(hud, True, (140, 140, 140)), (8, BAR + 6))

        if not shot and (fade := max(0.0, 1.0 - t / 3.0)):   # fade in from black
            veil = pygame.Surface((RW, RH))
            veil.set_alpha(int(255 * fade))
            screen.blit(veil, (0, 0))

        pygame.display.flip()

        if shot and frame >= 400:
            pygame.image.save(screen, sys.argv[-1])
            ms = 1000 * sum(frame_times[50:]) / len(frame_times[50:])
            print(f"avg render {ms:.2f} ms/frame -> max ~{1000 / ms:.0f} fps, real {clock.get_fps():.0f} fps")
            running = False

    pygame.quit()


if __name__ == "__main__":
    main()
