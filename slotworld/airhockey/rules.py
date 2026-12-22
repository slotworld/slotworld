"""The referee: game rules on the puck probe's readings, as pure functions of batched tensors.

Puck readings are crop pixels (x in [0, 127] left to right, y in [0, 71]) and a presence probability. A reading is
trusted when it is finite, inside the crop and its presence is at least 0.95. Player 0 is the left (orange) mallet,
player 1 the right (blue) one; side -1 is the left half, +1 the right half.

    goal          the puck disappears for 30 frames after it was last seen in a goal mouth: +-1 (goal_step)
    vanish        it disappears anywhere else: -1 to the player on whose half it was last trusted (event "unknown")
    centre stall  it rests in the centre band for 4 s: the rally ends, -1/3 to both
    possession    it stays on one half for 15 s (frames on that half, reset when it crosses): -1/3 to that player
    stuck         its trusted position moves less than 2 cm for 4 s outside the centre band: -1/3 to that half's player
    timeout       20 s without any of these: a draw, bootstrapped as a truncation
"""
import torch

EVENTS = ("win", "loss", "unknown", "centre_stall", "own_fault", "timeout", "own_vanish")
TRUSTED_PRESENCE = 0.95
CONFIRMATION_FRAMES = 30        # absent frames that confirm a goal or a vanish
GOAL_MEMORY_FRAMES = 90         # how long the last goal-mouth sighting counts
STUCK_MOVE_PX = 0.02 * 170.2    # 2 cm in crop pixels (table_calibration.json pixel_per_metre_x)


def trusted(xy, presence):
    return ((presence >= TRUSTED_PRESENCE) & torch.isfinite(presence) & torch.isfinite(xy).all(-1)
            & (xy[:, 1] >= 0) & (xy[:, 1] <= 71))


def goal_step(seen, missing, side, age, latched, xy, presence, confirmation=CONFIRMATION_FRAMES,
              memory_frames=GOAL_MEMORY_FRAMES):
    """Goal memory: once-only, delayed goals with hysteresis on the goal-mouth evidence.

    State per rally: seen (the puck was present once), missing (consecutive absent frames), side (-1/+1 the goal mouth
    it was last trusted in, 0 none), age (frames since that sighting), latched (an event has fired).
    Returns the new state, the goal for the left player (+1 / -1 / 0), the event (goal or vanish) and the vanish.
    """
    finite = torch.isfinite(xy).all(-1) & torch.isfinite(presence)
    present = finite & (presence >= .5)
    confident = finite & (presence >= TRUSTED_PRESENCE) & ~latched
    seen = seen | present
    age = age + 1
    x, y = xy.unbind(-1)
    middle = confident & (x > 32) & (x < 95)
    side = torch.where(middle | (age > memory_frames), 0, side)
    mouth = confident & (y >= 18) & (y <= 54)
    left, right = mouth & (x <= 16) & (x >= -8), mouth & (x >= 111) & (x <= 135)
    side = torch.where(left, -1, side)
    side = torch.where(right, 1, side)
    age = torch.where(left | right, 0, age)
    absent = finite & (presence < .5) & seen & ~latched
    missing = torch.where(absent, missing + 1, torch.zeros_like(missing))
    event = (missing >= confirmation) & ~latched
    latched = latched | event
    goal_left = side.float() * event
    return (seen, missing, side, age, latched), goal_left, event, event & (side == 0)


def possession_step(frames, side, xy, presence, limit, band):
    """Possession timer: frames the trusted puck has spent on its current half (hidden frames pause it, crossing the
    centre line resets it). Returns frames, side, and the fault (limit reached outside the centre band)."""
    x = 2 * xy[:, 0] / 127 - 1
    ok = trusted(xy, presence)
    s = x.sign().long()
    change = ok & (s != side)
    frames = torch.where(change, torch.zeros_like(frames), frames)
    side = torch.where(ok, s, side)
    frames = frames + (ok & ~change & (s != 0)).long()
    return frames, side, ok & (x.abs() >= band) & (frames >= limit)


def stuck_step(anchor, last, frames, xy, presence, limit, band):
    """Stuck-puck timer: frames since the last trusted position moved more than STUCK_MOVE_PX from `anchor`.
    Returns anchor, last trusted position, frames, stuck (limit reached outside the centre band), side of the puck."""
    ok = trusted(xy, presence)
    px = torch.where(ok[:, None], xy, last)
    moved = (px - anchor).norm(dim=-1) > STUCK_MOVE_PX
    anchor = torch.where(moved[:, None], px, anchor)
    frames = torch.where(moved, torch.zeros_like(frames), frames + 1)
    x = 2 * px[:, 0] / 127 - 1
    return anchor, px, frames, (frames >= limit) & (limit > 0) & (x.abs() >= band), x.sign().long()


def centre_step(frames, xy, presence, band):
    """Frames the trusted puck has rested inside the centre band |2 x / 127 - 1| < band."""
    inside = trusted(xy, presence) & ((2 * xy[:, 0] / 127 - 1).abs() < band)
    return torch.where(inside, frames + 1, torch.zeros_like(frames))


def puck_potential(xy, presence):
    """Progress of the puck toward the right goal in [-1, 1] (the left player's shaping potential)."""
    return (2 * xy[:, 0] / 127 - 1).clamp(-1, 1) * presence


def margin(a, b, games):
    """Head-to-head margin of player A per game from the event totals of both players: goals count twice (a goal is +1
    for the scorer and -1 for the other), faults 1/3, a vanish charged to a player a full goal."""
    return (2 * (a["win"] - b["win"]) - (a["own_fault"] - b["own_fault"]) / 3
            - (a["own_vanish"] - b["own_vanish"])) / max(1, games)
