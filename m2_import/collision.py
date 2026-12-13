"""Collision mesh for the M2 header (collisionIndices / Positions / FaceNormals).

Retail static props carry a small closed triangle mesh here that the client
uses for object collision; the render mesh is never used for that. Layout, as
retail ships it:

* indices are uint16, three per triangle, counter-clockwise seen from outside
  (cross(b - a, c - a) points out of the solid);
* one unit face normal per triangle, equal to that cross product;
* only vertices referenced by a triangle are stored;
* the header collision box is the AABB of these vertices and the collision
  sphere radius is the largest distance from the box centre to a vertex.

Two sources: a mesh object the artist named ``M2_Collision*`` (used as is),
or a convex hull generated from the exported render vertices. The hull is
built from the support points of the vertex cloud in a fixed set of
directions, so its size is bounded (about two faces per direction) and it
always touches the render AABB on all six sides.
"""

import math

# A collision object is any mesh whose name starts with this prefix, except
# the editable collision BOX helper ("M2_CollisionBox", flagged
# ``m2_collision_box``), or any mesh carrying the ``m2_collision_mesh`` flag.
COLLISION_PREFIX = "M2_Collision"
COLLISION_PROP = "m2_collision_mesh"

# Retail props mostly use 12-320 collision triangles.
DEFAULT_MAX_TRIANGLES = 256
_EPS = 1e-6


def is_collision_mesh(obj):
    if getattr(obj, "type", None) != "MESH":
        return False
    if obj.get("m2_collision_box"):
        return False
    if obj.get(COLLISION_PROP):
        return True
    name = obj.name or ""
    return name.startswith(COLLISION_PREFIX) and not name.startswith("M2_CollisionBox")


class CollisionMesh:
    """positions: list of (x, y, z); indices: flat list, 3 per triangle;
    normals: one (x, y, z) per triangle."""

    def __init__(self, positions=(), indices=(), normals=None):
        self.positions = [tuple(float(c) for c in p) for p in positions]
        self.indices = [int(i) for i in indices]
        self.normals = ([tuple(float(c) for c in n) for n in normals]
                        if normals is not None else face_normals(self.positions, self.indices))

    def __bool__(self):
        return bool(self.indices)

    @property
    def triangle_count(self):
        return len(self.indices) // 3

    def bounds(self):
        """(min, max, radius) as the header collision box/sphere stores them."""
        return collision_bounds(self.positions)

    def scaled(self, k):
        return CollisionMesh([(p[0] * k, p[1] * k, p[2] * k) for p in self.positions],
                             self.indices, self.normals)


# --------------------------------------------------------------- geometry ---
def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(v):
    n = math.sqrt(_dot(v, v))
    return (v[0] / n, v[1] / n, v[2] / n) if n > 0 else (0.0, 0.0, 1.0)


def face_normals(positions, indices):
    out = []
    for t in range(len(indices) // 3):
        a, b, c = (positions[indices[3 * t + k]] for k in range(3))
        out.append(_norm(_cross(_sub(b, a), _sub(c, a))))
    return out


def collision_bounds(positions):
    if not positions:
        return None
    mn = tuple(min(p[i] for p in positions) for i in range(3))
    mx = tuple(max(p[i] for p in positions) for i in range(3))
    c = tuple((mn[i] + mx[i]) / 2.0 for i in range(3))
    r = max(math.sqrt(_dot(_sub(p, c), _sub(p, c))) for p in positions)
    return mn, mx, r


def compact(positions, indices, weld=1e-4):
    """Weld coincident vertices, drop degenerate triangles and unused vertices."""
    key_to_new = {}
    new_pos = []
    remap = []
    for p in positions:
        k = (round(p[0] / weld), round(p[1] / weld), round(p[2] / weld))
        j = key_to_new.get(k)
        if j is None:
            j = key_to_new[k] = len(new_pos)
            new_pos.append(tuple(p))
        remap.append(j)
    tris = []
    for t in range(len(indices) // 3):
        a, b, c = (remap[indices[3 * t + k]] for k in range(3))
        if a == b or b == c or a == c:
            continue
        pa, pb, pc = new_pos[a], new_pos[b], new_pos[c]
        if _dot(_cross(_sub(pb, pa), _sub(pc, pa)), _cross(_sub(pb, pa), _sub(pc, pa))) < 1e-14:
            continue
        tris.append((a, b, c))
    used = sorted({i for t in tris for i in t})
    pos_map = {old: new for new, old in enumerate(used)}
    return ([new_pos[i] for i in used],
            [pos_map[i] for t in tris for i in t])


# ------------------------------------------------------------ convex hull ---
def convex_hull(points):
    """Incremental 3D convex hull. Returns (positions, indices) with outward
    counter-clockwise triangles, or None for a flat / degenerate cloud."""
    pts = list(dict.fromkeys(tuple(p) for p in points))
    if len(pts) < 4:
        return None
    span = max(max(p[i] for p in pts) - min(p[i] for p in pts) for i in range(3)) or 1.0
    eps = span * 1e-7

    # initial tetrahedron: two extreme points, farthest from their line,
    # farthest from their plane
    i0 = min(range(len(pts)), key=lambda i: pts[i])
    i1 = max(range(len(pts)), key=lambda i: _dot(_sub(pts[i], pts[i0]), _sub(pts[i], pts[i0])))
    d01 = _sub(pts[i1], pts[i0])

    def line_dist(i):
        c = _cross(d01, _sub(pts[i], pts[i0]))
        return _dot(c, c)

    i2 = max(range(len(pts)), key=line_dist)
    nrm = _cross(d01, _sub(pts[i2], pts[i0]))
    i3 = max(range(len(pts)), key=lambda i: abs(_dot(nrm, _sub(pts[i], pts[i0]))))
    if line_dist(i2) <= eps * eps or abs(_dot(nrm, _sub(pts[i3], pts[i0]))) <= eps * math.sqrt(_dot(nrm, nrm)) * span:
        return None

    faces = []          # [a, b, c, normal, offset]

    def add_face(a, b, c, inside):
        n = _norm(_cross(_sub(pts[b], pts[a]), _sub(pts[c], pts[a])))
        if _dot(n, _sub(pts[inside], pts[a])) > 0:
            b, c = c, b
            n = (-n[0], -n[1], -n[2])
        faces.append([a, b, c, n, _dot(n, pts[a])])

    tet = (i0, i1, i2, i3)
    for skip in range(4):
        f = [tet[k] for k in range(4) if k != skip]
        add_face(f[0], f[1], f[2], tet[skip])

    centroid = tuple(sum(pts[i][k] for i in tet) / 4.0 for k in range(3))
    done = set(tet)
    # farthest-first insertion keeps the intermediate hulls well shaped
    order = sorted((i for i in range(len(pts)) if i not in done),
                   key=lambda i: -_dot(_sub(pts[i], centroid), _sub(pts[i], centroid)))
    for pi in order:
        p = pts[pi]
        visible = [f for f in faces if _dot(f[3], p) - f[4] > eps]
        if not visible:
            continue
        edges = {}
        for f in visible:
            for e in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                edges[e] = edges.get(e, 0) + 1
        horizon = [e for e in edges if (e[1], e[0]) not in edges]
        vis_ids = {id(f) for f in visible}
        faces = [f for f in faces if id(f) not in vis_ids]
        for a, b in horizon:
            n = _norm(_cross(_sub(pts[b], pts[a]), _sub(p, pts[a])))
            faces.append([a, b, pi, n, _dot(n, pts[a])])

    used = sorted({i for f in faces for i in f[:3]})
    remap = {old: new for new, old in enumerate(used)}
    return ([pts[i] for i in used], [remap[i] for f in faces for i in f[:3]])


def _directions(n):
    """Six axes, eight box diagonals, then a Fibonacci sphere up to ``n``."""
    dirs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    s = 1 / math.sqrt(3)
    dirs += [(sx * s, sy * s, sz * s) for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)]
    k = max(0, n - len(dirs))
    golden = math.pi * (3 - math.sqrt(5))
    for i in range(k):
        z = 1 - 2 * (i + 0.5) / k
        r = math.sqrt(max(0.0, 1 - z * z))
        dirs.append((r * math.cos(golden * i), r * math.sin(golden * i), z))
    return dirs


def hull_from_points(points, max_triangles=DEFAULT_MAX_TRIANGLES):
    """Convex collision hull of ``points`` with at most ``max_triangles``
    triangles (a hull of k vertices has at most 2k - 4 faces)."""
    pts = [tuple(p) for p in points]
    if len(pts) < 4:
        return None
    n_dirs = max(14, max_triangles // 2 + 2)
    while True:
        support = set()
        for d in _directions(n_dirs):
            support.add(max(pts, key=lambda p: _dot(p, d)))
        hull = convex_hull(support)
        if hull is None:
            return None
        if len(hull[1]) // 3 <= max_triangles or n_dirs <= 14:
            return CollisionMesh(*hull)
        n_dirs = max(14, int(n_dirs * 0.8))


def mesh_from_object(obj, mirror_x=False):
    """CollisionMesh from a Blender mesh object (world space, modifiers applied)."""
    from .from_scene import _evaluated_mesh
    mesh, owner = _evaluated_mesh(obj)
    try:
        mesh.calc_loop_triangles()
        mw = obj.matrix_world
        pos = []
        for v in mesh.vertices:
            co = mw @ v.co
            pos.append((-co.x, co.y, co.z) if mirror_x else (co.x, co.y, co.z))
        flip = (mw.determinant() < 0) != bool(mirror_x)    # keep outward winding
        idx = []
        for tri in mesh.loop_triangles:
            a, b, c = tri.vertices
            idx += (a, c, b) if flip else (a, b, c)
    finally:
        if owner is not None:
            owner.to_mesh_clear()
    pos, idx = compact(pos, idx)
    return CollisionMesh(pos, idx)


def from_scene(objects, model, mirror_x=False, auto=True,
               max_triangles=DEFAULT_MAX_TRIANGLES, log=print):
    """The collision mesh to export: the scene's ``M2_Collision*`` objects
    (joined) if any, else a convex hull of the exported render vertices when
    ``auto`` is on, else None."""
    objs = sorted((o for o in objects if is_collision_mesh(o)), key=lambda o: o.name)
    if objs:
        pos, idx = [], []
        for o in objs:
            m = mesh_from_object(o, mirror_x)
            base = len(pos)
            pos += m.positions
            idx += [base + i for i in m.indices]
        mesh = CollisionMesh(pos, idx)
        log("[M2] collision: %d triangles / %d vertices from %s"
            % (mesh.triangle_count, len(mesh.positions), ", ".join(o.name for o in objs)))
        if mesh.triangle_count > 2000:
            log("[M2] WARNING: collision mesh has %d triangles; retail props use "
                "12-320" % mesh.triangle_count)
        return mesh if mesh else None
    if not auto:
        log("[M2] collision: none (no M2_Collision object, auto-generation off)")
        return None
    mesh = hull_from_points([v.pos for v in model.vertices], max_triangles)
    if mesh:
        log("[M2] collision: convex hull of the render mesh, %d triangles / %d vertices"
            % (mesh.triangle_count, len(mesh.positions)))
    else:
        log("[M2] collision: none (render mesh is flat or empty)")
    return mesh


def validate(mesh):
    """Problems a collision mesh must not have (empty list = fine)."""
    problems = []
    if not mesh:
        return problems
    n = len(mesh.positions)
    if n > 0xFFFF:
        problems.append("%d collision vertices exceed the uint16 index range" % n)
    if len(mesh.indices) % 3:
        problems.append("index count %d is not a multiple of 3" % len(mesh.indices))
    if any(i < 0 or i >= n for i in mesh.indices):
        problems.append("collision index out of range")
    if len(mesh.normals) != mesh.triangle_count:
        problems.append("%d normals for %d triangles" % (len(mesh.normals), mesh.triangle_count))
    return problems
