"""swarm_pusher.py -- RBE511 Team-4 collective transport controller.

A decentralized, non-communicative, heterogeneous, three-state pusher. Every
Pioneer 3-AT runs this identical controller but decides entirely on its own:
robots never exchange messages and never share plans.

Each robot is instantiated as a Webots supervisor only so that it can sense
the ground-truth pose of the box, the goal and its peers.  This models the
"semi-omniscient sensing". Set SEMI_OMNISCIENT = False to instead make each 
robot explore the arena first and only build its world representation once 
it has seen both the block and the goal, then plan and push.

Three phases
------------
1. Search      Sense/locate box + goal, build a local representation, plan the
               robot's OWN path for the box around the wall (grid A* in
               planner.py), and drive to the push-point behind the box.
               (In search mode this phase first EXPLOREs until box+goal seen.)
2. Push        Push the box toward the current waypoint but only while the
               robot can push within <= PUSH_CONE_DEG (45 deg) of the desired
               waypoint direction and the box keeps making progress.
3. Refractory  Entered when the robot cannot push within 45 deg of its waypoint
               or the box stalls.  The robot backs off, path-finds home, waits 
               out a refractory period, then rejoins theeffort (-> SEARCH).  
               This is the "stagnation" state that keeps the swarm to three phases.
"""

import math # for trig, hypot, fmod, pi
import os # for env vars, makedirs
import re # for parsing robot index from DEF name

from controller import Supervisor # for Webots supervisor robot

import planner as P # planner.py contains the AABB, grid A*, and geometry utilities used by this controller

# configuration :)

NUM_ROBOTS = 5

# sensing model
SEMI_OMNISCIENT = TRUE     # True: box + goal known instantly (assignment default)
                           # False: explore until both are seen, THEN plan+push
SENSE_RADIUS = 2.5         # (search mode only) range at which box/goal are seen

# task tolerances
GOAL_TOL = 0.55            # box within this of goal center  -> transport done
PUSH_CONE_DEG = 45.0       # <-- max angle between push dir and waypoint dir
PUSH_CONE = math.radians(PUSH_CONE_DEG)

# motion scalars
CONTROL_MS = 32            # controller period (snapped to world basic step)
MAX_WHEEL = 6.3            # rad/s (proto max is 6.4)
CRUISE_SPEED = 5.0         # wheel speed while repositioning
PUSH_SPEED = 6.0           # wheel speed while pushing
TURN_GAIN = 3.2            # P gain: heading error -> wheel differential
FACE_LIMIT = 1.15          # rad; above this heading error, turn in place
ROBOT_HALF = 0.27          # approx Pioneer half-length (contact geometry)
APPROACH_GAP = 0.06        # clearance between robot front and box face at pp
ARRIVE_TOL = 0.25          # within this of the push-point -> start pushing
LOST_CONTACT = 0.95        # box farther than box_half + this -> re-approach

# collision avoidance (robots know the wall + all peers, being supervisors)
WALL_MARGIN = 0.55         # start repelling from the wall within this range (m)
WALL_GAIN = 1.4
PEER_AVOID_RADIUS = 0.6    # start separating from a peer within this range (m)
PEER_GAIN = 1.0
BOX_AVOID_MARGIN = 0.5     # keep robots orbiting outside the box while in transit
BOX_GAIN = 1.3             # (relaxed near a robot's own slot so it can settle)
NAV_REPLAN_S = 0.5         # re-plan a robot's own route around the wall this often
NAV_ADVANCE = 0.35         # advance to the next nav waypoint within this range

# stagnation / refractory 
REFRACTORY_S = 10.0        # base refractory pause (progress report ~10 s)
STALL_WINDOW_S = 4.0       # look-back window for the progress check
STALL_MIN_GAIN = 0.05      # min box progress toward goal (m) over the window
APPROACH_TIMEOUT_S = 25.0  # abandon a push-point we never reach -> REFRACTORY

# collective pushing / peers 
# Contact slots ring the box on a circle of (box radius + robot radius),
# spaced by (robot diameter * (1 + SLOT_OFFSET_FRAC)). A slot is usable only if
# pushing from it drives the box within PUSH_CONE (45 deg) of this robot's own direction
SLOT_OFFSET_FRAC = 0.05    # gap between adjacent slots, as a fraction of diameter
QUEUE_STANDOFF = 0.9       # extra stand-off where slot-less robots wait their turn
RETREAT_DIST = 1.6         # how far a refractory robot backs off from the box

# visualization (robot 0 only; env-gated, off by default)
VISUALIZE = bool(os.environ.get("SWARM_VIZ"))   # draw slots + planned path + picks

# planner 
ARENA_HALF = 4.6           # usable half-extent inside the arena walls
GRID_CELL = 0.2
REPLAN_S = 1.5             # how often each robot re-plans from the live box pose

# phases 
SEARCH, PUSH, REFRACTORY, DONE = "SEARCH", "PUSH", "REFRACTORY", "DONE"

# optional demo capture (robot 0 only; all env-gated, off by default) 
CAPTURE_DIR = os.environ.get("SWARM_CAPTURE_DIR")      # save PNG frames here
CAPTURE_EVERY_S = float(os.environ.get("SWARM_CAPTURE_EVERY_S", "2.0"))
MAX_SIM_S = float(os.environ.get("SWARM_MAX_S", "0") or 0)  # 0 = unlimited


def parse_index(name):
    m = re.search(r"\((\d+)\)", name or "")
    return int(m.group(1)) if m else 0


class Pusher:
    def __init__(self):
        self.robot = Supervisor()
        self.self_node = self.robot.getSelf()
        self.name = self.robot.getName()
        self.index = parse_index(self.name)

        step = int(self.robot.getBasicTimeStep())
        self.dt = max(step, (CONTROL_MS // step) * step) if step else CONTROL_MS

        #  wheels (skid steer: left = FL+BL, right = FR+BR) 
        def motor(n):
            m = self.robot.getDevice(n)
            m.setPosition(float("inf"))
            m.setVelocity(0.0)
            return m

        self.fl = motor("front left wheel")
        self.fr = motor("front right wheel")
        self.bl = motor("back left wheel")
        self.br = motor("back right wheel")

        # Pose is read from the supervisor self-node for robustness; GPS and
        # compass are enabled too so the sensor suite is present.
        self.gps = self.robot.getDevice("gps")
        if self.gps:
            self.gps.enable(self.dt)
        self.compass = self.robot.getDevice("compass")
        if self.compass:
            self.compass.enable(self.dt)

        # semi-omniscient world handles
        self.box_node = self.robot.getFromDef("BOX")
        self.goal_node = self.robot.getFromDef("GOAL")
        self.wall_node = self.robot.getFromDef("WALL")
        # (node, index) for each peer. DEF ROBOTk maps exactly to index k, so
        # peer priority is known without any per-step field parsing.
        self.peers = []
        for k in range(NUM_ROBOTS):
            if k == self.index:
                continue
            n = self.robot.getFromDef("ROBOT%d" % k)
            if n is not None:
                self.peers.append((n, k))

        # static map / planner
        self.box_size = self._box_size()
        self.box_half = max(self.box_size[0], self.box_size[1]) / 2.0
        # circumscribed ("radius") of the box footprint, so a robot at ANY slot
        # around the ring including the corners never overlaps the box.
        self.box_radius = 0.5 * math.hypot(self.box_size[0], self.box_size[1])
        self.ring_radius = self.box_radius + ROBOT_HALF + APPROACH_GAP
        self.ring_spacing = (2.0 * ROBOT_HALF) * (1.0 + SLOT_OFFSET_FRAC)
        self.standoff = self.ring_radius
        self.wall = self._wall_aabb()
        bounds = P.AABB(-ARENA_HALF, ARENA_HALF, -ARENA_HALF, ARENA_HALF)
        # box path: wall inflated by the box half-extent PLUS a full slot ring +
        # robot, so the planned route keeps the box far enough off the wall that
        # a robot can fit on the far (wall-side) slots to push it along
        self.grid = P.GridPlanner(
            bounds, GRID_CELL,
            [self.wall.inflated(self.box_half + ROBOT_HALF + 0.75)])
        # each robot's OWN route: wall inflated by the ROBOT radius + clearance,
        # so robots path AROUND the wall (through the left gap) to reach slots.
        # The BOX is added as a second obstacle on demand (see _set_nav_obstacles)
        # so a crossing robot routes AROUND the box instead of shoving it.
        self.wall_nav = self.wall.inflated(ROBOT_HALF + 0.2)
        self.nav_grid = P.GridPlanner(bounds, GRID_CELL, [self.wall_nav])

        # heterogeneity (the swarm is heterogeneous)
        # priority = index (lower index wins slots); also vary refractory/speed.
        self.refractory_s = REFRACTORY_S + 1.5 * self.index
        self.cruise = CRUISE_SPEED * (1.0 - 0.03 * self.index)

        # runtime state
        self.state = SEARCH
        self.state_t = 0.0
        self.plan_pts = []
        self.last_plan_t = -1e9
        self.last_plan_box = (1e9, 1e9)
        self.nav_pts = []
        self.nav_t = -1e9
        self.nav_goal = None
        self.progress_hist = []          # (time, box_dist_to_goal)
        self.retreat_pt = None
        self.retreat_reached = False
        self.seen_box = SEMI_OMNISCIENT
        self.seen_goal = SEMI_OMNISCIENT
        self.explore_i = 0
        self.explore_wps = self._explore_route()
        self.log_t = 0.0
        self.cap_i = 0
        self.cap_t = -1e9
        self.done_t = None
        if self.index == 0 and CAPTURE_DIR:
            try:
                os.makedirs(CAPTURE_DIR, exist_ok=True)
            except OSError:
                pass

        # visualization overlay (robot 0 only)
        self.viz = None
        self.viz_t = -1e9
        if self.index == 0 and VISUALIZE:
            try:
                import viz
                self.viz = viz.Visualizer(self.robot)
                self._log("visualization overlay enabled")
            except Exception as e:                       # noqa: BLE001
                self._log("visualization unavailable: %s" % e)

        self._log("online: index=%d dt=%dms semi_omniscient=%s standoff=%.2f"
                  % (self.index, self.dt, SEMI_OMNISCIENT, self.standoff))

    # sensing 
    def _box_size(self):
        if self.box_node:
            f = self.box_node.getField("size")
            if f:
                return f.getSFVec3f()
        return [0.6, 0.6, 0.6]

    def _wall_aabb(self):
        if self.wall_node:
            pos = self.wall_node.getPosition()
            f = self.wall_node.getField("size")
            size = f.getSFVec3f() if f else [0.2, 6.0, 0.4]
            R = self.wall_node.getOrientation()
            yaw = math.atan2(R[3], R[0])
            return P.box_world_aabb(pos, size, yaw)
        return P.AABB(-1.0, 5.0, -0.1, 0.1)  # known fallback

    @staticmethod
    def _position(node):
        p = node.getPosition()
        return (p[0], p[1])

    def box_xy(self):
        return self._position(self.box_node) if self.box_node else (0.69, -2.39)

    def goal_xy(self):
        return self._position(self.goal_node) if self.goal_node else (2.68, 2.47)

    def pose(self):
        """(x, y, yaw). Position from GPS if available; yaw from the orientation
        matrix (robot forward is local +x -> world (R[0], R[3]))."""
        if self.gps:
            v = self.gps.getValues()
            x, y = v[0], v[1]
        else:
            x, y = self._position(self.self_node)
        R = self.self_node.getOrientation()
        yaw = math.atan2(R[3], R[0])
        return x, y, yaw

    #  actuation
    def wheels(self, left, right):
        left = P.clamp(left, -MAX_WHEEL, MAX_WHEEL)
        right = P.clamp(right, -MAX_WHEEL, MAX_WHEEL)
        self.fl.setVelocity(left)
        self.bl.setVelocity(left)
        self.fr.setVelocity(right)
        self.br.setVelocity(right)

    def stop(self):
        self.wheels(0.0, 0.0)

    def drive_to(self, tx, ty, x, y, yaw, speed):
        """Proportional heading controller toward (tx, ty). Returns distance."""
        dx, dy = tx - x, ty - y
        dist = math.hypot(dx, dy)
        err = P.wrap_angle(math.atan2(dy, dx) - yaw)
        turn = TURN_GAIN * err
        fwd = 0.0 if abs(err) > FACE_LIMIT else speed * math.cos(err)
        self.wheels(fwd - turn, fwd + turn)
        return dist

    def _peer_positions(self):
        return [self._position(n) for n, _ in self.peers]

    def _repulse(self, x, y, box_scale, peers):
        """Sum of reactive repulsion vectors from the wall, peers and the box, given
        everything a supervisor robot can sense. `box_scale` in [0,1] fades the
        box term to 0 as a robot settles onto its own slot (so it can reach the
        ring), while keeping it strong in transit (so robots orbit AROUND the box
        instead of bulldozing the light box across the arena)."""
        rx = ry = 0.0
        # wall: repel from the nearest point on the wall AABB
        w = self.wall
        cx, cy = P.clamp(x, w.xmin, w.xmax), P.clamp(y, w.ymin, w.ymax)
        dx, dy = x - cx, y - cy
        d = math.hypot(dx, dy)
        if d < 1e-3:                                  # on/inside the wall
            ry += WALL_GAIN if y >= 0.5 * (w.ymin + w.ymax) else -WALL_GAIN
        elif d < WALL_MARGIN:
            f = (WALL_MARGIN - d) / WALL_MARGIN * WALL_GAIN
            rx += dx / d * f
            ry += dy / d * f
        # peers: separate from nearby robots
        for px, py in peers:
            dx, dy = x - px, y - py
            d = math.hypot(dx, dy)
            if 1e-3 < d < PEER_AVOID_RADIUS:
                f = (PEER_AVOID_RADIUS - d) / PEER_AVOID_RADIUS * PEER_GAIN
                rx += dx / d * f
                ry += dy / d * f
        # box: orbit around it so we never shove it from the wrong side
        if box_scale > 1e-3:
            bx, by = self.box_xy()
            dx, dy = x - bx, y - by
            d = math.hypot(dx, dy)
            infl = self.box_radius + BOX_AVOID_MARGIN
            if 1e-3 < d < infl:
                f = (infl - d) / infl * BOX_GAIN * box_scale
                rx += dx / d * f
                ry += dy / d * f
        return rx, ry

    def _set_nav_obstacles(self, route_box):
        """Wall only, or wall + the box (inflated by the robot radius) so a robot
        deliberately PLANS a route around the box rather than shoving through."""
        if route_box:
            bx, by = self.box_xy()
            box_obs = P.box_world_aabb((bx, by), self.box_size, 0.0).inflated(
                ROBOT_HALF + 0.12)
            self.nav_grid.obstacles = [self.wall_nav, box_obs]
        else:
            self.nav_grid.obstacles = [self.wall_nav]

    def _nav_point(self, tx, ty, x, y, now):
        """Intermediate steering target that routes AROUND the current nav
        obstacles when the straight line to (tx, ty) is blocked (A*)."""
        if self.nav_grid.segment_clear((x, y), (tx, ty)):
            return tx, ty
        key = (round(tx, 1), round(ty, 1))
        if (now - self.nav_t > NAV_REPLAN_S or not self.nav_pts
                or self.nav_goal != key):
            self.nav_pts = self.nav_grid.plan_waypoints((x, y), (tx, ty))
            self.nav_t = now
            self.nav_goal = key
        for p in self.nav_pts[1:]:
            if math.hypot(p[0] - x, p[1] - y) > NAV_ADVANCE:
                return p
        return tx, ty

    def steer(self, tx, ty, x, y, yaw, speed, now,
              box_scale=1.0, avoid_peers=True, route_box=False):
        """Drive toward (tx, ty): plan around the wall (and the box, if
        route_box) then blend in reactive wall/peer/box repulsion. `box_scale`
        fades box avoidance near the target so a robot can settle onto its slot."""
        self._set_nav_obstacles(route_box)
        gx, gy = self._nav_point(tx, ty, x, y, now)
        ax, ay = gx - x, gy - y
        na = math.hypot(ax, ay) or 1e-9
        ax, ay = ax / na, ay / na
        peers = self._peer_positions() if avoid_peers else []
        rx, ry = self._repulse(x, y, box_scale, peers)
        self.drive_to(x + ax + rx, y + ay + ry, x, y, yaw, speed)

    #  planning 
    def waypoint(self, box_xy, goal_xy, now):
        """Re-plan (periodically, or after the box moves) from the live box pose
        and return the next waypoint *ahead* of the box: the waypoint following
        the one nearest the box, so already-passed waypoints are never chosen."""
        moved = math.hypot(box_xy[0] - self.last_plan_box[0],
                           box_xy[1] - self.last_plan_box[1])
        if now - self.last_plan_t > REPLAN_S or moved > 0.6 or not self.plan_pts:
            self.plan_pts = self.grid.plan_waypoints(box_xy, goal_xy)
            self.last_plan_t = now
            self.last_plan_box = (box_xy[0], box_xy[1])
        pts = self.plan_pts
        if not pts:
            return goal_xy
        ni = min(range(len(pts)),
                 key=lambda i: (pts[i][0] - box_xy[0]) ** 2
                 + (pts[i][1] - box_xy[1]) ** 2)
        return pts[min(ni + 1, len(pts) - 1)]

    def ring_assignment(self, box_xy, wp, me_xy):
        """Decentralized, communication-free assignment over the full slot ring.

        A slot is USABLE only if pushing from it drives the box within PUSH_CONE
        (45 deg) of the box->waypoint direction (the 45-degree rule at pick
        time). Every robot senses the same ground-truth poses and runs the SAME
        greedy rule (priority = index, nearest free usable slot), so all robots
        agree on who pushes where with no messaging.

        Returns (slots, usable_flags, assign, base_unit) where `assign` maps
        robot_index -> slot_index or None."""
        slots = P.ring_slots(box_xy, self.ring_radius, self.ring_spacing)
        dux, duy = wp[0] - box_xy[0], wp[1] - box_xy[1]
        d = math.hypot(dux, duy) or 1e-9
        base = (dux / d, duy / d)
        usable = []
        for s in slots:
            px, py = P.slot_push_dir(box_xy, s)
            usable.append(P.angle_between(px, py, dux, duy) <= PUSH_CONE)
        actors = [(self.index, me_xy)]
        for n, k in self.peers:
            actors.append((k, self._position(n)))
        # Assign each usable slot to the globally NEAREST free robot (greedy over
        # all robot-slot pairs by distance; ties broken by robot index then slot
        # index for determinism). This is still decentralized and messaging-free
        # because every robot sees the same poses and computes the same result but
        # it stops far-side robots from being sent trekking across the arena.
        pairs = []
        for idx, pos in actors:
            for si, s in enumerate(slots):
                if usable[si]:
                    dd = (s[0] - pos[0]) ** 2 + (s[1] - pos[1]) ** 2
                    pairs.append((dd, idx, si))
        pairs.sort()
        assign = {idx: None for idx, _ in actors}
        taken = set()
        for _dd, idx, si in pairs:
            if assign[idx] is None and si not in taken:
                assign[idx] = si
                taken.add(si)
        return slots, usable, assign, base

    def my_slot(self, box_xy, wp, me_xy):
        """Convenience: this robot's assigned slot xy (or None), and base dir."""
        slots, _usable, assign, base = self.ring_assignment(box_xy, wp, me_xy)
        si = assign.get(self.index)
        return (slots[si] if si is not None else None), base

    # progress / stagnation
    def push_progress_stalled(self, box_xy, goal_xy, now):
        d = math.hypot(goal_xy[0] - box_xy[0], goal_xy[1] - box_xy[1])
        self.progress_hist.append((now, d))
        while self.progress_hist and now - self.progress_hist[0][0] > STALL_WINDOW_S:
            self.progress_hist.pop(0)
        if len(self.progress_hist) < 2:
            return False
        if now - self.progress_hist[0][0] < STALL_WINDOW_S * 0.9:
            return False
        gained = self.progress_hist[0][1] - d      # positive = got closer
        return gained < STALL_MIN_GAIN

    # transitions
    def to(self, state, now, why=""):
        if state != self.state:
            self._log("%s -> %s %s" % (self.state, state, why))
        self.state = state
        self.state_t = now
        if state == REFRACTORY:
            self.retreat_pt = None
            self.retreat_reached = False
        if state in (SEARCH, PUSH):
            self.progress_hist = []

    # search
    def _explore_route(self):
        base = [(-4, -4), (4, -4), (4, 4), (-4, 4), (0, 0)]
        k = self.index % len(base)
        return base[k:] + base[:k]

    def do_search(self, now):
        x, y, yaw = self.pose()
        bx, by = self.box_xy()
        gx, gy = self.goal_xy()

        # search-mode: explore until both block and goal have been seen
        if not (self.seen_box and self.seen_goal):
            if math.hypot(bx - x, by - y) < SENSE_RADIUS:
                self.seen_box = True
            if math.hypot(gx - x, gy - y) < SENSE_RADIUS:
                self.seen_goal = True
            if not (self.seen_box and self.seen_goal):
                wp = self.explore_wps[self.explore_i]
                if math.hypot(wp[0] - x, wp[1] - y) < 0.5:
                    self.explore_i = (self.explore_i + 1) % len(self.explore_wps)
                self.steer(wp[0], wp[1], x, y, yaw, self.cruise, now,
                           box_scale=0.0)
                return
            self._log("world representation built (block + goal located)")

        # transport complete?
        if math.hypot(gx - bx, gy - by) < GOAL_TOL:
            self.to(DONE, now, "(box at goal)")
            return

        # plan my own path, then claim a usable contact slot on the box ring
        wp = self.waypoint((bx, by), (gx, gy), now)
        slot, base = self.my_slot((bx, by), wp, (x, y))

        if slot is None:
            # no usable/free slot: wait behind the pushers (on the push side),
            # fanned out laterally by index so queuers don't stack up and gridlock
            off = (self.index - (NUM_ROBOTS - 1) / 2.0) * 0.6
            qx = bx - base[0] * (self.ring_radius + QUEUE_STANDOFF) - base[1] * off
            qy = by - base[1] * (self.ring_radius + QUEUE_STANDOFF) + base[0] * off
            self.steer(qx, qy, x, y, yaw, self.cruise, now, route_box=True)
            return

        dist_slot = math.hypot(slot[0] - x, slot[1] - y)
        face_box = abs(P.wrap_angle(math.atan2(by - y, bx - x) - yaw))
        if dist_slot < ARRIVE_TOL and face_box < 0.6:
            self.to(PUSH, now, "(at slot, aligned)")
            return

        if now - self.state_t > APPROACH_TIMEOUT_S:
            self.to(REFRACTORY, now, "(approach timeout / stagnation)")
            return

        # while far, PLAN a route around the box to the slot; once close, settle
        # directly with box-avoidance fading to 0. Peer-avoid only in transit.
        box_scale = P.clamp((dist_slot - 0.3) / 0.6, 0.0, 1.0)
        self.steer(slot[0], slot[1], x, y, yaw, self.cruise, now,
                   box_scale=box_scale, avoid_peers=dist_slot > 1.0,
                   route_box=dist_slot > 1.0)

    # push
    def do_push(self, now):
        x, y, yaw = self.pose()
        bx, by = self.box_xy()
        gx, gy = self.goal_xy()

        if math.hypot(gx - bx, gy - by) < GOAL_TOL:
            self.to(DONE, now, "(box at goal)")
            return

        # lost the box (someone else moved it / slipped off) -> re-approach
        if math.hypot(bx - x, by - y) > self.box_half + LOST_CONTACT:
            self.to(SEARCH, now, "(lost contact)")
            return

        wp = self.waypoint((bx, by), (gx, gy), now)
        dux, duy = wp[0] - bx, wp[1] - by          # desired box-travel dir
        pux, puy = bx - x, by - y                  # dir THIS robot can push
        cone = P.angle_between(pux, puy, dux, duy)

        # can't push within 45 deg -> refractory
        if cone > PUSH_CONE:
            self.to(REFRACTORY, now,
                    "(push %.0f deg > %.0f deg off waypoint)"
                    % (math.degrees(cone), PUSH_CONE_DEG))
            return

        # stagnation: box not making progress toward goal
        if self.push_progress_stalled((bx, by), (gx, gy), now):
            self.to(REFRACTORY, now, "(box stalled)")
            return

        # lost my slot to a higher-priority robot -> re-approach 
        slot, _ = self.my_slot((bx, by), wp, (x, y))
        if slot is None:
            self.to(SEARCH, now, "(slot taken, re-queue)")
            return

        # push: drive into the box along the desired direction
        d = math.hypot(dux, duy) or 1e-9
        tx = bx + (dux / d) * 0.15
        ty = by + (duy / d) * 0.15
        self.drive_to(tx, ty, x, y, yaw, PUSH_SPEED)

    # refractory
    def do_refractory(self, now):
        """Stagnation recovery: back straight off the box to disengage, then
        wait out the refractory pause and rejoin. Backing off (rather than
        trekking to a fixed home) reliably un-blocks the box and avoids the
        start-area congestion that a five-robot swarm would otherwise deadlock
        on."""
        x, y, yaw = self.pose()
        bx, by = self.box_xy()
        elapsed = now - self.state_t

        if self.retreat_pt is None:
            dx, dy = x - bx, y - by
            n = math.hypot(dx, dy) or 1e-9
            rx = P.clamp(bx + (dx / n) * RETREAT_DIST, -ARENA_HALF, ARENA_HALF)
            ry = P.clamp(by + (dy / n) * RETREAT_DIST, -ARENA_HALF, ARENA_HALF)
            self.retreat_pt = (rx, ry)

        if not self.retreat_reached:
            if math.hypot(self.retreat_pt[0] - x, self.retreat_pt[1] - y) < 0.4:
                self.retreat_reached = True
                self.stop()
            else:
                self.steer(self.retreat_pt[0], self.retreat_pt[1],
                           x, y, yaw, self.cruise, now)
                if elapsed <= self.refractory_s + 8.0:
                    return

        # backed off -> wait out the pause, then rejoin the effort
        self.stop()
        if elapsed >= self.refractory_s:
            self.to(SEARCH, now, "(refractory complete, rejoining)")

    # done
    def do_done(self, now):
        self.stop()

    # logs
    def _log(self, msg):
        print("[R%d %-11s] %s" % (self.index, self.name.split(" ")[-1], msg),
              flush=True)

    def _log_metrics(self, now):
        # robot 0 reports the global transport metric periodically
        if self.index != 0 or now - self.log_t < 2.0:
            return
        self.log_t = now
        bx, by = self.box_xy()
        gx, gy = self.goal_xy()
        x, y, _ = self.pose()
        wp = self.waypoint((bx, by), (gx, gy), now)
        slots, usable, assign, _ = self.ring_assignment((bx, by), wp, (x, y))
        pushers = sum(1 for si in assign.values() if si is not None)
        print("[metrics t=%6.1fs] box=(%.2f,%.2f) goal_dist=%.2f state=%s "
              "wp=(%.2f,%.2f) usable=%d pushers=%d"
              % (now, bx, by, math.hypot(gx - bx, gy - by), self.state,
                 wp[0], wp[1], sum(usable), pushers), flush=True)

    # optional demo capture
    def _capture(self, now):
        """Robot 0 only: save periodic screenshots and auto-quit. All env-gated,
        so this is inert unless SWARM_CAPTURE_DIR / SWARM_MAX_S are set."""
        if self.index != 0:
            return
        if CAPTURE_DIR and now - self.cap_t >= CAPTURE_EVERY_S:
            self.cap_t = now
            path = os.path.join(CAPTURE_DIR, "frame_%03d.png" % self.cap_i)
            try:
                self.robot.exportImage(path, 100)
                print("[capture] %s t=%.1fs state=%s" % (path, now, self.state),
                      flush=True)
            except Exception as e:                       # noqa: BLE001
                print("[capture] failed: %s" % e, flush=True)
            self.cap_i += 1
        if self.state == DONE and self.done_t is None:
            self.done_t = now
        quit_now = (MAX_SIM_S and now >= MAX_SIM_S) or \
                   (self.done_t is not None and now - self.done_t > 4.0)
        if quit_now:
            print("[capture] quitting at t=%.1fs (%d frames)"
                  % (now, self.cap_i), flush=True)
            self.robot.simulationQuit(0)

    # visualization update
    def _update_viz(self, now):
        """Robot 0 only: redraw the slot ring, this-cycle plan, and each robot's
        current slot pick. Throttled so scene-graph churn stays cheap."""
        if self.viz is None or now - self.viz_t < 0.15:
            return
        self.viz_t = now
        bx, by = self.box_xy()
        gx, gy = self.goal_xy()
        x, y, _ = self.pose()
        wp = self.waypoint((bx, by), (gx, gy), now)
        slots, usable, assign, _ = self.ring_assignment((bx, by), wp, (x, y))
        claimed = {si: idx for idx, si in assign.items() if si is not None}
        # per-robot pick lines: (robot_xy -> its slot_xy)
        pos_by_idx = {self.index: (x, y)}
        for n, k in self.peers:
            pos_by_idx[k] = self._position(n)
        picks = []
        for idx, si in assign.items():
            if si is not None and idx in pos_by_idx:
                picks.append((pos_by_idx[idx], slots[si], idx))
        path = self.grid.plan_waypoints((bx, by), (gx, gy))
        try:
            self.viz.update(slots, usable, claimed, path, picks)
        except Exception as e:                           # noqa: BLE001
            self._log("viz update failed: %s" % e)
            self.viz = None

    # loop
    def run(self):
        handlers = {SEARCH: self.do_search, PUSH: self.do_push,
                    REFRACTORY: self.do_refractory, DONE: self.do_done}
        while self.robot.step(self.dt) != -1:
            now = self.robot.getTime()
            handlers[self.state](now)
            self._log_metrics(now)
            self._update_viz(now)
            self._capture(now)


if __name__ == "__main__":
    Pusher().run()
