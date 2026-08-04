"""planner.py -- decentralized path planning + geometry for the collective-transport swarm.

Every robot imports this module and uses it independently: there is no shared
state and no communication.  Each robot plans its own path for the box, from the
box's current position to the goal, routing around the barrier wall.  The path is
found with grid A* and then "string-pulled" down to a handful of waypoints.

"""

import heapq # for A* priority queue
import math # for trig, hypot, fmod, pi


# --------------------------------------------------------------------- scalars

def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def wrap_angle(a):
    """Wrap radians to (-pi, pi]."""
    a = math.fmod(a, 2.0 * math.pi)
    if a > math.pi:
        a -= 2.0 * math.pi
    elif a <= -math.pi:
        a += 2.0 * math.pi
    return a


def angle_between(ax, ay, bx, by):
    """Smallest unsigned angle (radians) between 2-D vectors a and b."""
    na = math.hypot(ax, ay)
    nb = math.hypot(bx, by)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    c = clamp((ax * bx + ay * by) / (na * nb), -1.0, 1.0)
    return math.acos(c)


# AABB (Axis Aligned Bounding Box)

class AABB:
    """Axis-aligned bounding box in the world XY plane."""

    __slots__ = ("xmin", "xmax", "ymin", "ymax")

    def __init__(self, xmin, xmax, ymin, ymax):
        self.xmin, self.xmax, self.ymin, self.ymax = xmin, xmax, ymin, ymax

    def inflated(self, m):
        return AABB(self.xmin - m, self.xmax + m, self.ymin - m, self.ymax + m)

    def contains(self, x, y):
        return self.xmin <= x <= self.xmax and self.ymin <= y <= self.ymax

    def __repr__(self):
        return "AABB(x[%.2f,%.2f] y[%.2f,%.2f])" % (
            self.xmin, self.xmax, self.ymin, self.ymax)


def box_world_aabb(center, size, yaw):
    """World-space AABB of a box given its center (x, y[, z]), full size (sx, sy[, sz]) and yaw about z.  Correct for axis-aligned and quarter-turn
    rotations, and a safe over-bound for arbitrary yaw."""
    cx, cy = center[0], center[1]
    hx, hy = size[0] / 2.0, size[1] / 2.0
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    ex = hx * c + hy * s          # projected half-extent on world x
    ey = hx * s + hy * c          # projected half-extent on world y
    return AABB(cx - ex, cx + ex, cy - ey, cy + ey)


# push geometry
# this is the big one

def ring_slots(box_xy, radius, spacing):
    """Evenly spaced candidate contact points around the perimeter of the box, on a circle of the given `radius` (= box radius + robot radius), spaced'
    ~`spacing` apart (= robot diameter + a small offset). Returns the list of (x, y) slot positions; a robot standing at a slot pushes the box along the
    slot->box-center direction."""
    circumference = 2.0 * math.pi * radius
    n = max(1, int(math.floor(circumference / max(spacing, 1e-6))))
    return [(box_xy[0] + math.cos(2.0 * math.pi * i / n) * radius,
             box_xy[1] + math.sin(2.0 * math.pi * i / n) * radius)
            for i in range(n)]


def slot_push_dir(box_xy, slot_xy):
    """Unit direction the box would travel if pushed from `slot_xy` (slot -> box center).
    Aka a "push vector" or "push direction".  The robot should be oriented along this direction when pushing.
    """
    dx, dy = box_xy[0] - slot_xy[0], box_xy[1] - slot_xy[1]
    d = math.hypot(dx, dy) or 1e-9
    return dx / d, dy / d


#  grid A* plan

class GridPlanner:
    """A* on a uniform grid.  Obstacles are pre-inflated AABBs (inflation must
    already include the box half-extent + clearance), plus the arena border
    given by `bounds`."""

    def __init__(self, bounds, cell, obstacles):
        self.bounds = bounds
        self.cell = cell
        self.obstacles = list(obstacles)
        self.nx = max(1, int(round((bounds.xmax - bounds.xmin) / cell)))
        self.ny = max(1, int(round((bounds.ymax - bounds.ymin) / cell)))

    # grid <-> world 
    def _cell_center(self, i, j):
        return (self.bounds.xmin + (i + 0.5) * self.cell,
                self.bounds.ymin + (j + 0.5) * self.cell)

    def _to_cell(self, x, y):
        i = int((x - self.bounds.xmin) / self.cell)
        j = int((y - self.bounds.ymin) / self.cell)
        return clamp(i, 0, self.nx - 1), clamp(j, 0, self.ny - 1)

    def _blocked(self, i, j):
        x, y = self._cell_center(i, j)
        if not self.bounds.contains(x, y):
            return True
        for ob in self.obstacles:
            if ob.contains(x, y):
                return True
        return False

    def _nearest_free(self, i, j):
        if not self._blocked(i, j):
            return (i, j)
        for r in range(1, max(self.nx, self.ny)):
            for di in range(-r, r + 1):
                for dj in range(-r, r + 1):
                    if max(abs(di), abs(dj)) != r:
                        continue
                    ni, nj = i + di, j + dj
                    if 0 <= ni < self.nx and 0 <= nj < self.ny \
                            and not self._blocked(ni, nj):
                        return (ni, nj)
        return None

    # search 
    _NBRS = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
             (-1, -1, 1.41421), (-1, 1, 1.41421),
             (1, -1, 1.41421), (1, 1, 1.41421))

    def plan(self, start_xy, goal_xy):
        """Return a list of (x, y) world points from start to goal, or None."""
        s = self._nearest_free(*self._to_cell(*start_xy))
        g = self._nearest_free(*self._to_cell(*goal_xy))
        if s is None or g is None:
            return None

        def h(c):
            return math.hypot(c[0] - g[0], c[1] - g[1])

        came = {}
        gscore = {s: 0.0}
        openh = [(h(s), s)]
        closed = set()
        while openh:
            _, cur = heapq.heappop(openh)
            if cur == g:
                path = [cur]
                while cur in came:
                    cur = came[cur]
                    path.append(cur)
                path.reverse()
                return [self._cell_center(i, j) for (i, j) in path]
            if cur in closed:
                continue
            closed.add(cur)
            ci, cj = cur
            for di, dj, w in self._NBRS:
                ni, nj = ci + di, cj + dj
                if not (0 <= ni < self.nx and 0 <= nj < self.ny):
                    continue
                nc = (ni, nj)
                if nc in closed or self._blocked(ni, nj):
                    continue
                if di != 0 and dj != 0:  # no corner cutting through obstacles
                    if self._blocked(ci + di, cj) or self._blocked(ci, cj + dj):
                        continue
                tentative = gscore[cur] + w
                if tentative < gscore.get(nc, 1e18):
                    came[nc] = cur
                    gscore[nc] = tentative
                    heapq.heappush(openh, (tentative + h(nc), nc))
        return None

    #  smoothing, removing unnecessary waypoints along the A* path.
    def segment_clear(self, a, b):
        """True if the straight segment a->b stays clear of every obstacle."""
        dist = math.hypot(b[0] - a[0], b[1] - a[1])
        steps = max(1, int(dist / (self.cell * 0.5)))
        for k in range(steps + 1):
            t = k / steps
            x = a[0] + (b[0] - a[0]) * t
            y = a[1] + (b[1] - a[1]) * t
            if not self.bounds.contains(x, y):
                return False
            for ob in self.obstacles:
                if ob.contains(x, y):
                    return False
        return True

    def simplify(self, path):
        """Greedy string-pulling: keep only the turn points where straight-line visibility breaks.  Turns the dense A* cell path into a few waypoints."""
        if not path:
            return []
        if len(path) <= 2:
            return list(path)
        out = [path[0]]
        i, n = 0, len(path)
        while i < n - 1:
            j = n - 1
            while j > i + 1 and not self.segment_clear(path[i], path[j]):
                j -= 1
            out.append(path[j])
            i = j
        return out

    def plan_waypoints(self, start_xy, goal_xy):
        """Convenience: A* + string-pull.  Falls back to a straight line."""
        raw = self.plan(start_xy, goal_xy)
        if not raw:
            return [tuple(start_xy), tuple(goal_xy)]
        return self.simplify(raw)


# self-test .. BIT?
if __name__ == "__main__":
    # Reproduces the SwarmRobotics.wbt scenario and prints a plan around the wall.
    bounds = AABB(-4.6, 4.6, -4.6, 4.6)
    wall = box_world_aabb((2.0, 0.0), (0.2, 6.0, 0.4), yaw=-math.pi / 2)
    print("wall world AABB:", wall)
    INFLATE = 0.3 + 0.35
    grid = GridPlanner(bounds, 0.2, [wall.inflated(INFLATE)])
    wps = grid.plan_waypoints((0.69, -2.39), (2.68, 2.47))
    print("waypoints (%d):" % len(wps))
    for p in wps:
        print("   (%.2f, %.2f)" % (p[0], p[1]))
    assert wps and wps[-1][1] > 0, "plan should cross to the goal side"
    # the plan must detour to the LEFT of the wall's left end (x < -1)
    assert min(p[0] for p in wps) < -1.0, "plan should route around the left end"
    print("self-test OK")
