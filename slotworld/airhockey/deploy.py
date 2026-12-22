"""Real-table inference without the robot: camera frame -> SlotWorld latents -> probe readings -> policy -> mallet target.

    python -m airhockey.deploy --left <policy.pt> [--right <policy.pt>] --h5 <dataset> --episode <key> [--out t.npz]
    python -m airhockey.deploy --left <policy.pt> --video table.mp4 --quad x0 y0 x1 y1 x2 y2 x3 y3 [--out t.npz]

A video must be a 60 fps recording of the overhead camera, and --quad must give the table's corners in it.

Everything a deployed policy computes from the overhead camera, as on the real table, but nothing that drives the
arms (the Cartesian controller, its acceleration limit and back-wall margin are robot-side and not included).
Per 60 Hz frame:

    rectify   the table quad of the camera image -> 640 x 360 (bilinear) -> 128 x 72 (area), RGB (rectify())
    encode    SlotWorld encoder + Slot Attention -> four slots; ten-frame window, oldest first
    probes    puck position and presence, both mallets (metres), from the window
    referee   the training rules on the live readings: centre-stall timer and possession timer (airhockey/rules.py)
    policy    the training observation (env.py) -> mean action every `repeat` frames, held in between
    target    the per-frame filter and speed cap of training -> the player's next mallet target (table metres)

A frame is encoded in a batch of 32 copies: the slot cache the policies trained on was encoded 32 frames per call,
and with cuDNN TF32 (PyTorch's default, as in the cache) batch-1 encoding differs from it by up to 4e-4.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from airhockey import rules
from airhockey.env import N_MALLET, N_OPP, N_OWN, N_PUCK
from airhockey.heads import TemporalMalletHead, TemporalPuckHead
from airhockey.ppo import ActorCritic
from airhockey.world import MALLET_HEAD, PUCK_HEAD, WORLD_DIR, calibration, load_head, load_world_model

F32 = np.float32
HISTORY = 10
CENTRE_LIMIT = 4 * 60           # frames of a centre stall
POSSESSION_LIMIT = 15 * 60      # frames of a possession fault
CENTRE_BAND = 0.15
FPS = 60                        # the rate of the recordings the world model, probes and policies were trained on
VIEW = (640, 360)


def rectify(image_bgr, quad):
    """A BGR camera image -> the uint8 RGB [72, 128, 3] table crop the world model sees."""
    import cv2
    dst = np.float32([[0, 0], [VIEW[0], 0], [VIEW[0], VIEW[1]], [0, VIEW[1]]])
    homography = cv2.getPerspectiveTransform(np.float32(quad).reshape(4, 2), dst)
    view = cv2.warpPerspective(image_bgr, homography, VIEW, flags=cv2.INTER_LINEAR)
    return cv2.cvtColor(cv2.resize(view, (128, 72), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


class Perception:
    """Frames -> per-frame readings: the normalized ten-frame window, probe readings and the referee's timers."""

    def __init__(self, world_dir=WORLD_DIR, puck_head=PUCK_HEAD, mallet_head=MALLET_HEAD, device="cuda", encode_batch=32):
        self.device = torch.device(device)
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = False, True     # PyTorch defaults
        self.model = load_world_model(world_dir, self.device)
        self.puck = load_head(TemporalPuckHead, puck_head, self.device)
        self.mallet = load_head(TemporalMalletHead, mallet_head, self.device)
        cal = calibration()
        self.pixel_scale = torch.tensor([cal["pixel_per_metre_x"], cal["pixel_per_metre_y"]], device=self.device)
        self.pixel_offset = torch.tensor([cal["pixel_offset_x"], cal["pixel_offset_y"]], device=self.device)
        table = cal["table_metres"]
        self.half_extent = torch.tensor([max(abs(table["x_low"]), abs(table["x_high"])),
                                         max(abs(table["y_low"]), abs(table["y_high"]))], device=self.device)
        self.mean = self.puck.slot_mean.reshape(1, -1)
        self.std = self.puck.slot_std.reshape(1, -1).clamp_min(1e-3)
        self.encode_batch = encode_batch
        self.window = torch.zeros(1, HISTORY, 4, 256, device=self.device)
        self.count = 0
        self.last_puck = np.zeros(2, F32)
        self.rally = None

    def reset(self):
        """Clear the frame window (the last trusted puck position is kept, as across training rallies)."""
        self.window.zero_()
        self.count = 0
        self.rally = None

    @torch.no_grad()
    def encode(self, frame):
        """uint8 [72, 128, 3] -> slots [1, 4, 256]."""
        x = torch.as_tensor(frame, device=self.device).permute(2, 0, 1).float()[None]
        x = x.expand(self.encode_batch, -1, -1, -1)[:, None] / 255
        perceived = self.model._perceive(self.model._encode(x))
        perceived = perceived[0] if isinstance(perceived, (tuple, list)) else perceived
        return self.model._apply_slot_norm(perceived)[:1, 0].float()

    @torch.no_grad()
    def step(self, frame, rally_reset=False):
        """One camera frame (uint8 RGB [72, 128, 3]). Returns None until ten frames are buffered, then a reading.
        rally_reset: a new rally starts on this frame (the referee's timers restart)."""
        self.window = torch.cat([self.window[:, 1:], self.encode(frame)[:, None]], 1)
        self.count = min(self.count + 1, HISTORY)
        if self.count < HISTORY:
            return None
        xy, presence = self.puck.predict(self.window)
        metres = (xy - self.pixel_offset) / self.pixel_scale
        puck = metres / self.half_extent
        trusted = (presence >= rules.TRUSTED_PRESENCE) & torch.isfinite(presence) & torch.isfinite(puck).all(-1)
        mallets_m = self.mallet.predict(self.window)
        inside = bool(rules.trusted(xy, presence)[0] & ((2 * xy[0, 0] / 127 - 1).abs() < CENTRE_BAND))
        if bool(trusted[0]):
            self.last_puck = puck[0].cpu().numpy().astype(F32)
        xy_c, presence_c = xy.cpu(), presence.cpu()
        if rally_reset or self.rally is None:
            zero = torch.zeros(1, dtype=torch.long)
            goal = rules.goal_step(zero.bool(), zero, zero, zero, zero.bool(), xy_c, presence_c)[0]
            self.rally = dict(goal=goal, possession=(zero, zero), centre=0)
            events = dict(goal=0, unknown=False, terminal=False, possession_frames=0, possession_side=0)
        else:
            r = self.rally
            r["goal"], goal, event, unknown = rules.goal_step(*r["goal"], xy_c, presence_c)
            r["centre"] = r["centre"] + 1 if inside else 0
            frames, side, fault = rules.possession_step(*r["possession"], xy_c, presence_c, POSSESSION_LIMIT, CENTRE_BAND)
            r["possession"] = (frames, side)
            stall = r["centre"] >= CENTRE_LIMIT and not bool(event[0])
            events = dict(goal=int(goal[0]), unknown=bool(unknown[0]), centre_stall=stall,
                          terminal=bool(event[0]) or stall or bool(fault[0]),
                          possession_frames=int(frames[0]), possession_side=int(side[0]))
        return dict(slots_norm=((self.window[0].flatten(1) - self.mean) / self.std).cpu().numpy(),
                    state_puck=self.last_puck.copy(), state_mallets=(mallets_m.reshape(2, 2) / self.half_extent).cpu().numpy(),
                    centre_inside=inside, puck_px=xy[0].cpu().numpy(), puck_presence=float(presence[0]),
                    mallets_m=mallets_m[0].cpu().numpy(), events=events)


class ActionMapper:
    """One player's per-frame target update, in float32: the filter (0.75 old + 0.25 new action), the normalized
    target in metres, and a step toward it of at most the policy's per-frame speed cap, inside the recorded range."""

    def __init__(self, action_map, side, max_step_scale=1.0):
        index = slice(0, 2) if side == "left" else slice(2, 4)
        self.low = np.asarray(action_map["low"], F32)[index]
        self.high = np.asarray(action_map["high"], F32)[index]
        self.max_step = F32(np.asarray(action_map["max_step"], F32)[0 if side == "left" else 1]) * F32(max_step_scale)
        self.span = np.maximum(self.high - self.low, F32(1e-6))
        self.previous = self.filtered = None

    def normalize(self, xy):
        return F32(2) * (np.asarray(xy, F32) - self.low) / self.span - F32(1)

    def reset(self, previous_m):
        self.previous = np.asarray(previous_m, F32).copy()
        self.filtered = self.normalize(self.previous)

    def step(self, action):
        joint = np.clip(np.asarray(action, F32), F32(-1), F32(1))
        self.filtered = F32(.75) * self.filtered + F32(.25) * joint
        target = self.low + F32(.5) * (self.filtered + F32(1)) * (self.high - self.low)
        delta = (target - self.previous) / self.max_step
        delta = delta / max(F32(np.sqrt(np.sum(delta * delta, dtype=F32))), F32(1))
        self.previous = np.maximum(np.minimum(self.previous + delta * self.max_step, self.high), self.low).astype(F32)
        return self.previous.copy()


class Player:
    """A trained policy controlling one mallet ("left" = orange, "right" = blue) from Perception readings."""

    def __init__(self, path, side, device="cpu"):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        cfg = blob["cfg"]
        self.side, self.kind = side, blob["obs"]          # "latents" (SlotWorld policy) or "states" (simulator policy)
        self.net = ActorCritic.from_policy(blob, device)
        self.device = device
        self.possession = bool(cfg.get("possession_obs", False))
        self.past = 1024 * int(cfg.get("past_frames", 9)) if self.kind == "latents" else 0
        self.repeat = int(cfg.get("repeat", 1))
        self.mirror = bool(blob.get("mirror_actions", False)) and side == "right"
        self.mapper = ActionMapper(blob["action_map"], side, float(cfg.get("speed_scale", 1.0)))
        self.first, self.ended, self.t, self.held = True, False, 0, None

    def reset(self, own_target_m):
        """New rally; own_target_m: where this mallet is now (metres)."""
        self.first, self.ended, self.t, self.held = True, False, 0, None
        self.mapper.reset(own_target_m)

    def _states(self, reading):
        """The 35 probe states in the player's own frame (rotated by 180 degrees for the right player)."""
        puck, mallets = np.asarray(reading["state_puck"], F32), np.asarray(reading["state_mallets"], F32)
        if self.first:
            self.puck_hist = np.repeat(puck[None], N_PUCK, 0)
            self.mallet_hist = np.repeat(mallets[None], N_MALLET, 0)
        else:
            self.puck_hist = np.concatenate([self.puck_hist[1:], puck[None]], 0)
            self.mallet_hist = np.concatenate([self.mallet_hist[1:], mallets[None]], 0)
        s = 0 if self.side == "left" else 1
        flip = F32(1.0) if s == 0 else F32(-1.0)
        own = (self.mallet_hist[:, s] * flip)[-N_OWN:].reshape(-1)
        opp = (self.mallet_hist[:, 1 - s] * flip)[-N_OPP:].reshape(-1)
        timer = np.array([self._centre() * flip], F32)
        return np.clip(np.concatenate([timer, (self.puck_hist * flip).reshape(-1), own, opp]), F32(-1), F32(1))

    def _centre(self):
        return F32(min(max(F32(self.centre) / F32(CENTRE_LIMIT), F32(0)), F32(1)))

    def inputs(self, reading):
        """The training observation of this player (env.py observe(), one row)."""
        if self.kind == "states":
            vector = self._states(reading)
        else:
            s = 0 if self.side == "left" else 1
            identity = np.zeros(2, F32)
            identity[s] = 1
            sign = F32(1.0) if s == 0 else F32(-1.0)
            vector = np.concatenate([reading["slots_norm"][-1], identity, np.array([self._centre() * sign], F32)])
        if self.possession:
            e = reading["events"]
            frac = min(max(float(e["possession_frames"]) / POSSESSION_LIMIT, 0.0), 1.0) * float(e["possession_side"])
            vector = np.concatenate([vector, np.array([-frac if self.side == "left" else frac], F32)])
        if self.past:       # the newest past frames, rounded to bfloat16 as stored in training
            past = torch.as_tensor(reading["slots_norm"][:-1].reshape(-1)[-self.past:]).to(torch.bfloat16).float().numpy()
            vector = np.concatenate([vector, past])
        return torch.as_tensor(vector, dtype=torch.float32, device=self.device)[None]

    @torch.no_grad()
    def step(self, reading):
        """-> (the policy's action [2], the mallet's next target [2] in metres). A centre stall ends the rally: the
        mallet holds its target, and the next call starts a new rally."""
        if self.ended:
            self.first, self.ended, self.t, self.held = True, False, 0, None
            self.mapper.reset(self.mapper.previous)
        first = self.first
        # The centre-stall timer of the rally, as the training environment counts it (zero on the first frame).
        self.centre = 0 if first else (self.centre + 1 if reading["centre_inside"] else 0)
        if self.held is None or self.t % self.repeat == 0:
            action = self.net.dist(self.inputs(reading)).mean[0].cpu().numpy().astype(F32)
            self.held = -action if self.mirror else action
        elif self.kind == "states":
            self._states(reading)                          # the histories advance every frame
        stall = (not first) and self.centre >= CENTRE_LIMIT
        if stall:
            target, self.ended = self.mapper.previous.copy(), True
        else:
            target = self.mapper.step(self.held)
        self.first = False
        self.t += 1
        return self.held, target


def load_rally(h5_root, key):
    import h5py
    manifest = json.loads((Path(h5_root) / "h5_manifest.json").read_text())
    entry = next(e for split in manifest["splits"].values() for e in split if e["key"] == key)
    with h5py.File(Path(h5_root) / entry["shard"]) as f:
        group = f["episodes"][key]
        return group["images"][:, 28:100], group["actions"][:]          # the 72-row table crop, mallet telemetry


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--left", type=Path, help="policy file for the left (orange) mallet")
    parser.add_argument("--right", type=Path, help="policy file for the right (blue) mallet")
    parser.add_argument("--h5", type=Path, help="air hockey dataset root (h5_manifest.json)")
    parser.add_argument("--episode", help="rally key in the dataset")
    parser.add_argument("--video", type=Path, help="a recording of the overhead camera instead of a dataset rally")
    parser.add_argument("--quad", type=float, nargs=8, default=None,
                        help="table corners in the video, x y pixel pairs: top-left top-right bottom-right bottom-left "
                             "(required with --video)")
    parser.add_argument("--frames", type=int, default=0, help="at most this many frames (0 = all)")
    parser.add_argument("--world-dir", type=Path, default=WORLD_DIR)
    parser.add_argument("--puck-head", type=Path, default=PUCK_HEAD)
    parser.add_argument("--mallet-head", type=Path, default=MALLET_HEAD)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, help="write targets, actions, readings and latencies to this .npz")
    args = parser.parse_args()
    if args.video is not None:
        import imageio.v3 as iio
        if args.quad is None:
            parser.error("--video needs the table corners: --quad x0 y0 x1 y1 x2 y2 x3 y3 (TL TR BR BL)")
        fps = iio.immeta(args.video).get("fps")
        if fps is None or abs(float(fps) - FPS) > 0.5:
            parser.error(f"{args.video} is {fps} fps; the models were trained on {FPS} fps recordings "
                         f"(re-record, or resample it to {FPS} fps first)")
        frames = np.stack([rectify(np.ascontiguousarray(f[..., ::-1]), args.quad) for f in iio.imiter(args.video)])
        actions = None
    else:
        frames, actions = load_rally(args.h5, args.episode)
    if args.frames:
        frames = frames[:args.frames]
    perception = Perception(args.world_dir, args.puck_head, args.mallet_head, args.device)
    players = {side: Player(p, side, args.device) for side, p in (("left", args.left), ("right", args.right)) if p}
    log = {k: [] for k in ("frame", "left_target", "right_target", "left_action", "right_action", "puck_px",
                           "presence", "perception_ms", "policy_ms")}
    started = False
    for t, frame in enumerate(frames):
        t0 = time.perf_counter()
        reading = perception.step(frame, rally_reset=not started)
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        if reading is None:
            continue
        if not started:          # the mallets start where they are (telemetry, or the probe in a video)
            here = actions[t] if actions is not None else reading["mallets_m"]
            for side, player in players.items():
                player.reset(here[:2] if side == "left" else here[2:])
            started = True
        for side in ("left", "right"):
            action, target = players[side].step(reading) if side in players else (np.full(2, np.nan), np.full(2, np.nan))
            log[f"{side}_action"].append(action)
            log[f"{side}_target"].append(target)
        t2 = time.perf_counter()
        log["frame"].append(t)
        log["puck_px"].append(reading["puck_px"])
        log["presence"].append(reading["puck_presence"])
        log["perception_ms"].append((t1 - t0) * 1e3)
        log["policy_ms"].append((t2 - t1) * 1e3)
    out = {k: np.asarray(v) for k, v in log.items()}
    print(f"{len(out['frame'])} frames: perception {np.median(out['perception_ms']):.1f} ms, "
          f"policies {np.median(out['policy_ms']):.1f} ms (median per frame, {args.device})")
    if args.out is not None:
        np.savez(args.out, **out)


if __name__ == "__main__":
    main()
