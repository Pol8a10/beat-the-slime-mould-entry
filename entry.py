"""Beat the slime mould - Triple-Start Steiner Spanner (T-junction Detour + Edge-Swap) + Corridor-Sweep Coverage."""
import json
import math
import sys
import numpy as np
import networkx as nx
from scipy.sparse.csgraph import minimum_spanning_tree, dijkstra
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def seg_seg_intersection(p1, p2, p3, p4, eps=1e-6):
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-12:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom
    if eps < t < 1.0 - eps and eps < u < 1.0 - eps:
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
    return None


def fermat_point(a, b, c):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    ab = np.linalg.norm(b - a)
    bc = np.linalg.norm(c - b)
    ca = np.linalg.norm(a - c)
    if min(ab, bc, ca) < 1e-6:
        return None
    cosA = np.clip(np.dot(b - a, c - a) / (ab * ca), -1.0, 1.0)
    cosB = np.clip(np.dot(a - b, c - b) / (ab * bc), -1.0, 1.0)
    cosC = np.clip(np.dot(a - c, b - c) / (ca * bc), -1.0, 1.0)
    if min(cosA, cosB, cosC) <= -0.5:
        return None
    x = (a + b + c) / 3.0
    pts = np.vstack([a, b, c])
    for _ in range(30):
        diff = pts - x
        d = np.hypot(diff[:, 0], diff[:, 1])
        if np.any(d < 1e-7):
            return None
        w = 1.0 / d
        x_new = np.sum(pts * w[:, None], axis=0) / np.sum(w)
        if np.hypot(x_new[0] - x[0], x_new[1] - x[1]) < 1e-7:
            return x_new
        x = x_new
    return x


def point_to_segments_dist(pts, seg_a, seg_b):
    M = len(pts)
    ab = seg_b - seg_a
    ab_len2 = np.sum(ab * ab, axis=1)
    ab_len2_safe = np.where(ab_len2 > 1e-12, ab_len2, 1.0)

    min_d2 = np.full(M, np.inf)
    best_s = np.zeros(M, dtype=np.int32)
    best_t = np.zeros(M, dtype=np.float64)

    chunk = 512
    for i in range(0, M, chunk):
        P = pts[i:i + chunk]
        ap = P[:, None, :] - seg_a[None, :, :]
        t = np.clip(np.sum(ap * ab[None, :, :], axis=2) / ab_len2_safe[None, :], 0.0, 1.0)
        proj = seg_a[None, :, :] + t[:, :, None] * ab[None, :, :]
        diff = P[:, None, :] - proj
        d2 = np.sum(diff * diff, axis=2)
        idx = np.argmin(d2, axis=1)
        rows = np.arange(len(P))
        min_d2[i:i + chunk] = d2[rows, idx]
        best_s[i:i + chunk] = idx
        best_t[i:i + chunk] = t[rows, idx]

    return np.sqrt(min_d2), best_s, best_t


def point_to_one_segment_dist2(pts, a, b):
    ab = b - a
    ab2 = float(ab[0] * ab[0] + ab[1] * ab[1])
    if ab2 < 1e-12:
        d = pts - a
        return d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
    ap = pts - a
    t = np.clip((ap[:, 0] * ab[0] + ap[:, 1] * ab[1]) / ab2, 0.0, 1.0)
    dx = ap[:, 0] - t * ab[0]
    dy = ap[:, 1] - t * ab[1]
    return dx * dx + dy * dy


def graph_length(nodes, edges):
    return sum(math.dist(nodes[u], nodes[v]) for u, v in edges)


def planarize_graph(nodes, edges):
    nodes = [list(p) for p in nodes]
    edges = sorted(set(tuple(sorted((int(u), int(v)))) for u, v in edges if u != v))

    for _ in range(5):
        changed = False
        edge_splits = {i: [] for i in range(len(edges))}
        for i in range(len(edges)):
            u1, v1 = edges[i]
            p1, p2 = nodes[u1], nodes[v1]
            for j in range(i + 1, len(edges)):
                u2, v2 = edges[j]
                if u1 == u2 or u1 == v2 or v1 == u2 or v1 == v2:
                    continue
                p3, p4 = nodes[u2], nodes[v2]
                pt = seg_seg_intersection(p1, p2, p3, p4)
                if pt is not None:
                    nid = len(nodes)
                    nodes.append([float(pt[0]), float(pt[1])])
                    t1 = math.dist(p1, pt) / max(1e-9, math.dist(p1, p2))
                    t2 = math.dist(p3, pt) / max(1e-9, math.dist(p3, p4))
                    edge_splits[i].append((t1, nid))
                    edge_splits[j].append((t2, nid))
                    changed = True
        if not changed:
            break
        new_edges = []
        for i, (u, v) in enumerate(edges):
            if not edge_splits[i]:
                new_edges.append((u, v))
            else:
                pts_s = sorted(edge_splits[i], key=lambda x: x[0])
                chain = [u] + [nid for _, nid in pts_s] + [v]
                for a, b in zip(chain[:-1], chain[1:]):
                    if a != b:
                        new_edges.append(tuple(sorted((a, b))))
        edges = sorted(set(new_edges))
    return nodes, edges


def compute_peak_detours(nodes, edges, peak_ids, D_peaks):
    N = len(nodes)
    rows, cols, data = [], [], []
    for u, v in edges:
        w = math.dist(nodes[u], nodes[v])
        rows.extend([u, v])
        cols.extend([v, u])
        data.extend([w, w])
    mat = csr_matrix((data, (rows, cols)), shape=(N, N))
    dist_mat = dijkstra(mat, directed=False, indices=peak_ids)
    sub = dist_mat[:, peak_ids]
    K = len(peak_ids)
    iu, ju = np.triu_indices(K, k=1)
    detours = sub[iu, ju] / D_peaks[iu, ju]
    return float(np.mean(detours)), sub, detours, iu, ju, dist_mat


def peak_bridge_share(nodes, edges, peak_ids):
    G = nx.Graph()
    G.add_nodes_from(range(len(nodes)))
    tot_l = 0.0
    for u, v in edges:
        w = math.dist(nodes[u], nodes[v])
        G.add_edge(u, v, km=w)
        tot_l += w
    if not nx.is_connected(G) or tot_l < 1e-9:
        return 1.0
    bridges = list(nx.bridges(G))
    if not bridges:
        return 0.0
    H = G.copy()
    H.remove_edges_from(bridges)
    comp = {x: i for i, c in enumerate(nx.connected_components(H)) for x in c}
    T = nx.Graph()
    T.add_nodes_from(set(comp.values()))
    held = {i: 0 for i in T}
    for p in peak_ids:
        held[comp[p]] += 1
    for u, v in bridges:
        T.add_edge(comp[u], comp[v], km=G[u][v]["km"])
    root = next(iter(T.nodes()))
    total_p = sum(held.values())
    below = {}
    order = list(nx.dfs_postorder_nodes(T, root))
    par = dict((ch, pa) for pa, ch in nx.dfs_edges(T, root))
    b_km = 0.0
    for u in order:
        below[u] = below.get(u, 0) + held[u]
        if u in par:
            below[par[u]] = below.get(par[u], 0) + below[u]
            if 0 < below[u] < total_p:
                b_km += T[u][par[u]]["km"]
    return b_km / tot_l


def two_opt_or_opt_tsp(P, D):
    K = len(P)
    mst = minimum_spanning_tree(D).tocoo()
    G = nx.Graph()
    G.add_nodes_from(range(K))
    for u, v, w in zip(mst.row, mst.col, mst.data):
        G.add_edge(int(u), int(v), w=float(w))
    tour = list(nx.dfs_preorder_nodes(G, 0))

    improved = True
    while improved:
        improved = False
        for i in range(K):
            a, b = tour[i], tour[(i + 1) % K]
            dab = D[a, b]
            for j in range(i + 2, K):
                if i == 0 and j == K - 1:
                    continue
                c, d = tour[j], tour[(j + 1) % K]
                if D[a, c] + D[b, d] + 1e-9 < dab + D[c, d]:
                    tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1]
                    improved = True
                    break
            if improved:
                break
        if improved:
            continue
        for i in range(K):
            prev_n = tour[(i - 1) % K]
            cur_n = tour[i]
            next_n = tour[(i + 1) % K]
            rem_gain = D[prev_n, cur_n] + D[cur_n, next_n] - D[prev_n, next_n]
            for j in range(K):
                if j == i or j == (i - 1) % K:
                    continue
                u, v = tour[j], tour[(j + 1) % K]
                ins_cost = D[u, cur_n] + D[cur_n, v] - D[u, v]
                if ins_cost + 1e-9 < rem_gain:
                    tour.pop(i)
                    idx = tour.index(u)
                    tour.insert(idx + 1, cur_n)
                    improved = True
                    break
            if improved:
                break

    nodes = [[float(p[0]), float(p[1])] for p in P]
    edges = sorted((min(tour[i], tour[(i + 1) % K]), max(tour[i], tour[(i + 1) % K])) for i in range(K))
    return nodes, edges


def close_bridges_budget(nodes, edges, P, D_peaks, peak_ids, max_bridge_share):
    K = len(P)
    nodes = [list(p) for p in nodes]
    edges = list(edges)

    for _ in range(K + 15):
        if peak_bridge_share(nodes, edges, peak_ids) <= max_bridge_share:
            break
        G = nx.Graph()
        G.add_nodes_from(range(len(nodes)))
        for u, v in edges:
            G.add_edge(u, v, km=math.dist(nodes[u], nodes[v]))
        bridges = list(nx.bridges(G))
        if not bridges:
            break
        H = G.copy()
        H.remove_edges_from(bridges)
        comp = {x: i for i, c in enumerate(nx.connected_components(H)) for x in c}

        T = nx.Graph()
        T.add_nodes_from(set(comp.values()))
        held = {i: 0 for i in T}
        for p in peak_ids:
            held[comp[p]] += 1
        for u, v in bridges:
            T.add_edge(comp[u], comp[v], km=G[u][v]["km"])
        root = next(iter(T.nodes()))
        total_p = sum(held.values())
        below = {}
        order = list(nx.dfs_postorder_nodes(T, root))
        par = dict((ch, pa) for pa, ch in nx.dfs_edges(T, root))
        sep_bridges = set()
        for u in order:
            below[u] = below.get(u, 0) + held[u]
            if u in par:
                below[par[u]] = below.get(par[u], 0) + below[u]
                if 0 < below[u] < total_p:
                    sep_bridges.add((u, par[u]))
                    sep_bridges.add((par[u], u))

        t_deg = {c: sum(1 for nb in T[c] if (c, nb) in sep_bridges) for c in T.nodes()}
        t_bkm, t_bcnt = {}, {}
        for c1 in T.nodes():
            bkm = {c1: 0.0}; bcnt = {c1: 0}; q = [c1]
            for cur in q:
                for nb in T[cur]:
                    if nb not in bkm:
                        is_sep = (cur, nb) in sep_bridges
                        bkm[nb] = bkm[cur] + (T[cur][nb]["km"] if is_sep else 0.0)
                        bcnt[nb] = bcnt[cur] + (1 if is_sep else 0)
                        q.append(nb)
            t_bkm[c1] = bkm; t_bcnt[c1] = bcnt

        edge_set = set(edges)
        best_val, best_cand = -1.0, None

        for a in range(K):
            ca = comp[a]
            la = 1.0 if t_deg.get(ca, 0) == 1 else 0.0
            for b in range(a + 1, K):
                cb = comp[b]
                if ca == cb or (a, b) in edge_set:
                    continue
                bcnt_cov = t_bcnt[ca].get(cb, 0)
                if bcnt_cov == 0:
                    continue
                w = float(D_peaks[a, b])
                lb = 1.0 if t_deg.get(cb, 0) == 1 else 0.0
                val = (t_bkm[ca][cb] + 2.0 * bcnt_cov + 2.5 * (la + lb)) / (w + 0.05)
                if val > best_val:
                    best_val = val
                    best_cand = ("edge", a, b)

        for a in range(K):
            ca = comp[a]
            la = 1.0 if t_deg.get(ca, 0) == 1 else 0.0
            pa = P[a]
            for s_idx, (u, v) in enumerate(edges):
                if u == a or v == a:
                    continue
                cu, cv = comp[u], comp[v]
                if cu == ca and cv == ca:
                    continue
                pu, pv = np.array(nodes[u]), np.array(nodes[v])
                uv = pv - pu
                uv2 = float(uv[0] * uv[0] + uv[1] * uv[1])
                if uv2 < 1e-9:
                    continue
                t_val = float(np.clip(np.dot(pa - pu, uv) / uv2, 0.0, 1.0))
                if t_val < 0.04 or t_val > 0.96:
                    continue
                proj = pu + t_val * uv
                w = float(np.hypot(pa[0] - proj[0], pa[1] - proj[1]))
                bkm_cov = max(t_bkm[ca].get(cu, 0.0), t_bkm[ca].get(cv, 0.0))
                bcnt_cov = max(t_bcnt[ca].get(cu, 0), t_bcnt[ca].get(cv, 0))
                if bcnt_cov == 0:
                    continue
                val = (bkm_cov + 2.0 * bcnt_cov + 2.5 * la) / (w + 0.05)
                if val > best_val:
                    best_val = val
                    best_cand = ("tjunc", a, s_idx, t_val, proj)

        if best_cand is None:
            break
        if best_cand[0] == "edge":
            _, a, b = best_cand
            edges.append((min(a, b), max(a, b)))
        else:
            _, a, s_idx, t_val, proj = best_cand
            u, v = edges[s_idx]
            nid = len(nodes)
            nodes.append([float(proj[0]), float(proj[1])])
            edges[s_idx] = (min(u, nid), max(u, nid))
            edges.append((min(nid, v), max(nid, v)))
            edges.append((min(a, nid), max(a, nid)))
        nodes, edges = planarize_graph(nodes, edges)

    return nodes, edges


def add_detour_shortcuts(nodes, edges, P, peak_ids, D_peaks, dense_idx, diu, dju, pts, pops, tot_pop, D_TARGET, COVER_R):
    COVER_R2 = COVER_R * COVER_R
    dense_D = D_peaks[np.ix_(dense_idx, dense_idx)]
    nodes, edges = planarize_graph(nodes, edges)

    seg_a = np.array([nodes[u] for u, _ in edges], dtype=np.float64)
    seg_b = np.array([nodes[v] for _, v in edges], dtype=np.float64)
    min_d, _, _ = point_to_segments_dist(pts, seg_a, seg_b)
    covered = min_d <= COVER_R

    for _ in range(35):
        mean_det, sub, _, iu, ju, dist_mat = compute_peak_detours(nodes, edges, peak_ids, D_peaks)
        d_sub = sub[np.ix_(dense_idx, dense_idx)]
        dense_det = float(np.mean(d_sub[diu, dju] / dense_D[diu, dju]))
        if mean_det <= D_TARGET and dense_det <= D_TARGET:
            break

        excess = sub[iu, ju] - D_peaks[iu, ju]
        cand_idx = np.argsort(-excess)[:55]
        edge_set = set(edges)
        u_pts = pts[~covered]
        u_pops = pops[~covered]

        best_act = None
        best_gain = -1.0

        for ci in cand_idx:
            a, b = int(iu[ci]), int(ju[ci])
            e = (min(a, b), max(a, b))
            if e in edge_set:
                continue
            w = float(D_peaks[a, b])
            if w < 1e-6:
                continue
            d1 = sub[:, a:a + 1] + w + sub[b:b + 1, :]
            d2 = sub[:, b:b + 1] + w + sub[a:a + 1, :]
            new_sub = np.minimum(sub, np.minimum(d1, d2))
            new_mean = float(np.mean(new_sub[iu, ju] / D_peaks[iu, ju]))
            nd_sub = new_sub[np.ix_(dense_idx, dense_idx)]
            new_dense = float(np.mean(nd_sub[diu, dju] / dense_D[diu, dju]))
            det_gain = (mean_det - new_mean) + 0.5 * max(0.0, dense_det - new_dense)
            pop_bonus = 0.0
            if len(u_pts) > 0:
                d2p = point_to_one_segment_dist2(u_pts, P[a], P[b])
                pop_bonus = float(u_pops[d2p <= COVER_R2].sum() / tot_pop)
            gain = (det_gain + 0.20 * pop_bonus) / w
            if gain > best_gain:
                best_gain = gain
                best_act = ("edge", e, P[a], P[b])

        peak_mean_det = np.mean(sub / np.maximum(D_peaks, 1e-6), axis=1)
        worst_peaks = np.argsort(-peak_mean_det)[:15]
        for a in worst_peaks:
            pa = P[a]
            cand_segs = []
            for s_idx, (u, v) in enumerate(edges):
                if u == a or v == a:
                    continue
                pu, pv = np.array(nodes[u]), np.array(nodes[v])
                uv = pv - pu
                uv2 = float(uv[0] * uv[0] + uv[1] * uv[1])
                if uv2 < 1e-9:
                    continue
                t_val = float(np.clip(np.dot(pa - pu, uv) / uv2, 0.0, 1.0))
                if t_val < 0.08 or t_val > 0.92:
                    continue
                proj = pu + t_val * uv
                w = float(np.hypot(pa[0] - proj[0], pa[1] - proj[1]))
                if 0.2 < w < 10.0:
                    cand_segs.append((w, s_idx, proj, u, v, math.dist(pu, proj), math.dist(pv, proj)))
            cand_segs.sort(key=lambda x: x[0])
            for w, s_idx, proj, u, v, du, dv in cand_segs[:3]:
                d_to_proj = np.minimum(dist_mat[:, u] + du, dist_mat[:, v] + dv)
                d1 = sub[:, a:a + 1] + w + d_to_proj[None, :]
                d2 = d_to_proj[:, None] + w + sub[a:a + 1, :]
                new_sub = np.minimum(sub, np.minimum(d1, d2))
                new_mean = float(np.mean(new_sub[iu, ju] / D_peaks[iu, ju]))
                nd_sub = new_sub[np.ix_(dense_idx, dense_idx)]
                new_dense = float(np.mean(nd_sub[diu, dju] / dense_D[diu, dju]))
                det_gain = (mean_det - new_mean) + 0.5 * max(0.0, dense_det - new_dense)
                pop_bonus = 0.0
                if len(u_pts) > 0:
                    d2p = point_to_one_segment_dist2(u_pts, pa, proj)
                    pop_bonus = float(u_pops[d2p <= COVER_R2].sum() / tot_pop)
                gain = (det_gain + 0.20 * pop_bonus) / w
                if gain > best_gain:
                    best_gain = gain
                    best_act = ("tjunc", int(a), s_idx, proj)

        if best_act is None or best_gain <= 1e-7:
            break
        if best_act[0] == "edge":
            _, e, pa, pb = best_act
            edges.append(e)
            covered |= (point_to_one_segment_dist2(pts, pa, pb) <= COVER_R2)
        else:
            _, a, s_idx, proj = best_act
            u, v = edges[s_idx]
            nid = len(nodes)
            nodes.append([float(proj[0]), float(proj[1])])
            edges[s_idx] = (min(u, nid), max(u, nid))
            edges.append((min(nid, v), max(nid, v)))
            edges.append((min(a, nid), max(a, nid)))
            covered |= (point_to_one_segment_dist2(pts, P[a], proj) <= COVER_R2)
        nodes, edges = planarize_graph(nodes, edges)

    return nodes, edges


def polish_backbone(nodes, edges, peak_ids, D_peaks, dense_idx, diu, dju, D_TARGET, max_bridge_share):
    dense_D = D_peaks[np.ix_(dense_idx, dense_idx)]

    # 1. Prune redundant edges
    edges_by_len = sorted(edges, key=lambda e: -math.dist(nodes[e[0]], nodes[e[1]]))
    kept = set(edges)
    for e in edges_by_len:
        trial_edges = sorted(kept - {e})
        if peak_bridge_share(nodes, trial_edges, peak_ids) <= max_bridge_share:
            md, sub, _, _, _, _ = compute_peak_detours(nodes, trial_edges, peak_ids, D_peaks)
            d_sub = sub[np.ix_(dense_idx, dense_idx)]
            dd = float(np.mean(d_sub[diu, dju] / dense_D[diu, dju]))
            if md <= D_TARGET and dd <= D_TARGET:
                kept.remove(e)
    edges = sorted(kept)

    # 1b. 1-for-1 Edge-Swap Local Search
    K_p = len(peak_ids)
    short_cands = set()
    for i in range(K_p):
        for j in np.argsort(D_peaks[i])[1:13]:
            short_cands.add((min(i, int(j)), max(i, int(j))))
    short_cands = sorted(short_cands, key=lambda e: D_peaks[e[0], e[1]])

    for _ in range(2):
        swapped = False
        edges_by_len = sorted(edges, key=lambda e: -math.dist(nodes[e[0]], nodes[e[1]]))
        kept = set(edges)
        for e in edges_by_len[:25]:
            le = math.dist(nodes[e[0]], nodes[e[1]])
            if le < 3.5:
                break
            base_edges = kept - {e}
            found = None
            for e2 in short_cands:
                if e2 in base_edges or e2 == e:
                    continue
                if D_peaks[e2[0], e2[1]] >= le - 0.5:
                    break
                trial = sorted(base_edges | {e2})
                if peak_bridge_share(nodes, trial, peak_ids) > max_bridge_share:
                    continue
                md, sub, _, _, _, _ = compute_peak_detours(nodes, trial, peak_ids, D_peaks)
                d_sub = sub[np.ix_(dense_idx, dense_idx)]
                dd = float(np.mean(d_sub[diu, dju] / dense_D[diu, dju]))
                if md <= D_TARGET and dd <= D_TARGET:
                    found = e2
                    break
            if found is not None:
                kept = base_edges | {found}
                swapped = True
        edges = sorted(kept)
        if swapped:
            nodes, edges = planarize_graph(nodes, edges)
            edges_by_len2 = sorted(edges, key=lambda e: -math.dist(nodes[e[0]], nodes[e[1]]))
            kept2 = set(edges)
            for e in edges_by_len2:
                trial = sorted(kept2 - {e})
                if peak_bridge_share(nodes, trial, peak_ids) <= max_bridge_share:
                    md, sub, _, _, _, _ = compute_peak_detours(nodes, trial, peak_ids, D_peaks)
                    d_sub = sub[np.ix_(dense_idx, dense_idx)]
                    dd = float(np.mean(d_sub[diu, dju] / dense_D[diu, dju]))
                    if md <= D_TARGET and dd <= D_TARGET:
                        kept2.remove(e)
            edges = sorted(kept2)
        else:
            break

    # 2. Fermat-Torricelli Steiner smoothing
    for _ in range(3):
        improved_any = False
        adj = {i: set() for i in range(len(nodes))}
        for u, v in edges:
            adj[u].add(v); adj[v].add(u)
        for u in list(range(len(nodes))):
            nbs = sorted(adj[u])
            if len(nbs) < 2:
                continue
            best_save = 0.15
            best_triple = None
            pu = nodes[u]
            for i1 in range(len(nbs)):
                v = nbs[i1]; pv = nodes[v]
                for i2 in range(i1 + 1, len(nbs)):
                    w = nbs[i2]; pw = nodes[w]
                    s = fermat_point(pu, pv, pw)
                    if s is None:
                        continue
                    save = math.dist(pu, pv) + math.dist(pu, pw) - (math.dist(pu, s) + math.dist(pv, s) + math.dist(pw, s))
                    if save > best_save and abs(s[0]) <= 30.0 and abs(s[1]) <= 30.0:
                        best_save = save
                        best_triple = (u, v, w, s)
            if best_triple is not None:
                u0, v0, w0, s = best_triple
                e_set = set(edges)
                e1 = (min(u0, v0), max(u0, v0))
                e2 = (min(u0, w0), max(u0, w0))
                if e1 not in e_set or e2 not in e_set:
                    continue
                sid = len(nodes)
                trial_nodes = nodes + [[float(s[0]), float(s[1])]]
                trial_edges = sorted((e_set - {e1, e2}) | {(u0, sid), (v0, sid), (w0, sid)})
                if peak_bridge_share(trial_nodes, trial_edges, peak_ids) <= max_bridge_share:
                    md, sub, _, _, _, _ = compute_peak_detours(trial_nodes, trial_edges, peak_ids, D_peaks)
                    d_sub = sub[np.ix_(dense_idx, dense_idx)]
                    dd = float(np.mean(d_sub[diu, dju] / dense_D[diu, dju]))
                    if md <= D_TARGET and dd <= D_TARGET:
                        nodes = trial_nodes
                        edges = trial_edges
                        adj[sid] = {u0, v0, w0}
                        adj[u0].discard(v0); adj[u0].discard(w0); adj[u0].add(sid)
                        adj[v0].discard(u0); adj[v0].add(sid)
                        adj[w0].discard(u0); adj[w0].add(sid)
                        improved_any = True
        if not improved_any:
            break

    # 3. Weiszfeld relaxation of non-peak junctions
    peak_set = set(peak_ids)
    adj_list = {i: [] for i in range(len(nodes))}
    for u, v in edges:
        adj_list[u].append(v); adj_list[v].append(u)
    for _ in range(4):
        moved = False
        for u in range(len(nodes)):
            if u in peak_set or len(adj_list[u]) < 2:
                continue
            nb_pts = np.array([nodes[v] for v in adj_list[u]], dtype=np.float64)
            cur = np.array(nodes[u], dtype=np.float64)
            old_sum = float(np.sum(np.hypot(nb_pts[:, 0] - cur[0], nb_pts[:, 1] - cur[1])))
            x = cur.copy()
            for _ in range(15):
                diff = nb_pts - x
                d = np.hypot(diff[:, 0], diff[:, 1])
                if np.any(d < 1e-6):
                    break
                w = 1.0 / d
                x = np.sum(nb_pts * w[:, None], axis=0) / np.sum(w)
            new_sum = float(np.sum(np.hypot(nb_pts[:, 0] - x[0], nb_pts[:, 1] - x[1])))
            if old_sum - new_sum > 0.03 and abs(x[0]) <= 30.0 and abs(x[1]) <= 30.0:
                saved = nodes[u]
                nodes[u] = [float(x[0]), float(x[1])]
                md, sub, _, _, _, _ = compute_peak_detours(nodes, edges, peak_ids, D_peaks)
                d_sub = sub[np.ix_(dense_idx, dense_idx)]
                dd = float(np.mean(d_sub[diu, dju] / dense_D[diu, dju]))
                if md <= D_TARGET and dd <= D_TARGET:
                    moved = True
                else:
                    nodes[u] = saved
        if not moved:
            break

    return nodes, edges


def solve(city):
    X = np.asarray(city["people"], dtype=np.float64)
    pts = X[:, :2]
    pops = X[:, 2]
    tot_pop = float(pops.sum())

    P = np.asarray(city["peaks"], dtype=np.float64)
    K = len(P)
    D_peaks = cdist(P, P)
    peak_ids = list(range(K))

    peak_pop = np.array([pops[np.sum((pts - p) ** 2, axis=1) <= 4.0].sum() for p in P])
    dense_order = np.argsort(-peak_pop)
    n_dense = max(10, int(0.70 * K))
    dense_idx = np.sort(dense_order[:n_dense])
    diu, dju = np.triu_indices(len(dense_idx), k=1)
    dense_D = D_peaks[np.ix_(dense_idx, dense_idx)]

    D_TARGET = 1.37
    MAX_BRIDGE_SHARE = 0.020  # 2.0% worst-case over all 50 peaks (well below dense metros ~3.5-5%)
    COVER_R = 0.995
    COVER_R2 = COVER_R * COVER_R

    # === STAGE 1-3: Triple-start Backbone ===
    candidates = []

    nA, eA = two_opt_or_opt_tsp(P, D_peaks)
    nA, eA = add_detour_shortcuts(nA, eA, P, peak_ids, D_peaks, dense_idx, diu, dju, pts, pops, tot_pop, D_TARGET, COVER_R)
    nA, eA = polish_backbone(nA, eA, peak_ids, D_peaks, dense_idx, diu, dju, D_TARGET, MAX_BRIDGE_SHARE)
    candidates.append((graph_length(nA, eA), nA, eA))

    mst = minimum_spanning_tree(D_peaks).tocoo()
    n0 = [[float(p[0]), float(p[1])] for p in P]
    e0 = sorted((min(int(u), int(v)), max(int(u), int(v))) for u, v in zip(mst.row, mst.col))

    nB, eB = close_bridges_budget(n0, e0, P, D_peaks, peak_ids, MAX_BRIDGE_SHARE)
    nB, eB = add_detour_shortcuts(nB, eB, P, peak_ids, D_peaks, dense_idx, diu, dju, pts, pops, tot_pop, D_TARGET, COVER_R)
    nB, eB = polish_backbone(nB, eB, peak_ids, D_peaks, dense_idx, diu, dju, D_TARGET, MAX_BRIDGE_SHARE)
    candidates.append((graph_length(nB, eB), nB, eB))

    nC, eC = add_detour_shortcuts(n0, e0, P, peak_ids, D_peaks, dense_idx, diu, dju, pts, pops, tot_pop, D_TARGET, COVER_R)
    nC, eC = close_bridges_budget(nC, eC, P, D_peaks, peak_ids, MAX_BRIDGE_SHARE)
    nC, eC = polish_backbone(nC, eC, peak_ids, D_peaks, dense_idx, diu, dju, D_TARGET, MAX_BRIDGE_SHARE)
    candidates.append((graph_length(nC, eC), nC, eC))

    best_cand_score = np.inf
    nodes, edges = nA, eA
    for L_c, nc, ec in candidates:
        sa = np.array([nc[u] for u, _ in ec], dtype=np.float64)
        sb = np.array([nc[v] for _, v in ec], dtype=np.float64)
        md_c, _, _ = point_to_segments_dist(pts, sa, sb)
        near_c = float(pops[md_c <= COVER_R].sum() / tot_pop)
        eff = L_c - 220.0 * near_c
        if eff < best_cand_score:
            best_cand_score = eff
            nodes, edges = nc, ec

    # === STAGE 4: Population-aware edge bending on backbone edges (2 passes) ===
    seg_a = np.array([nodes[u] for u, _ in edges], dtype=np.float64)
    seg_b = np.array([nodes[v] for _, v in edges], dtype=np.float64)
    min_d, _, _ = point_to_segments_dist(pts, seg_a, seg_b)
    covered = min_d <= COVER_R

    for _pass in range(2):
        for u, v in list(edges):
            pu = np.array(nodes[u], dtype=np.float64)
            pv = np.array(nodes[v], dtype=np.float64)
            L = float(np.hypot(pv[0] - pu[0], pv[1] - pu[1]))
            if L < 2.2:
                continue
            mid = 0.5 * (pu + pv)
            perp = np.array([-(pv[1] - pu[1]) / L, (pv[0] - pu[0]) / L])
            u_pts = pts[~covered]
            u_pops = pops[~covered]
            if len(u_pts) == 0:
                break
            best_mid = None
            best_ratio = max(5000.0, 0.0015 * tot_pop)
            best_hits = None
            for shift in (-1.6, -1.1, -0.6, 0.6, 1.1, 1.6):
                cand = mid + shift * perp
                if abs(cand[0]) > 29.8 or abs(cand[1]) > 29.8:
                    continue
                extra_len = float(np.hypot(*(cand - pu)) + np.hypot(*(pv - cand)) - L)
                if extra_len < 1e-4 or extra_len > 1.2:
                    continue
                d2_1 = point_to_one_segment_dist2(u_pts, pu, cand)
                d2_2 = point_to_one_segment_dist2(u_pts, cand, pv)
                hit = (d2_1 <= COVER_R2) | (d2_2 <= COVER_R2)
                gain = float(u_pops[hit].sum())
                if gain / extra_len > best_ratio:
                    best_ratio = gain / extra_len
                    best_mid = cand
                    best_hits = hit
            if best_mid is not None:
                nid = len(nodes)
                trial_nodes = nodes + [[float(best_mid[0]), float(best_mid[1])]]
                trial_edges = [e for e in edges if e != (u, v)] + [(u, nid), (nid, v)]
                md, sub, _, _, _, _ = compute_peak_detours(trial_nodes, trial_edges, peak_ids, D_peaks)
                d_sub = sub[np.ix_(dense_idx, dense_idx)]
                dd = float(np.mean(d_sub[diu, dju] / dense_D[diu, dju]))
                if md <= D_TARGET and dd <= D_TARGET:
                    nodes.append([float(best_mid[0]), float(best_mid[1])])
                    edges = trial_edges
                    uncov_idx = np.flatnonzero(~covered)
                    covered[uncov_idx[best_hits]] = True

    # === STAGE 5: Compactness-aware target_near + 1-Seg & 2-Seg L-Shaped Corridor-Sweep Coverage ===
    share_ge_1000 = float(pops[pops >= 1000.0].sum() / tot_pop)
    sorted_pops = np.sort(pops)[::-1]
    c80 = int(np.searchsorted(np.cumsum(sorted_pops) / tot_pop, 0.80)) + 1
    spread_adj = 0.05 * min(1.0, max(0.0, (c80 - 900.0) / 700.0))
    target_near = min(0.775, max(0.58, 0.85 * share_ge_1000 + 0.085 - spread_adj))

    seg_a = np.array([nodes[u] for u, _ in edges], dtype=np.float64)
    seg_b = np.array([nodes[v] for _, v in edges], dtype=np.float64)
    min_d, best_s, best_t = point_to_segments_dist(pts, seg_a, seg_b)
    covered = min_d <= COVER_R
    cur_near = float(pops[covered].sum() / tot_pop)

    tree = cKDTree(pts)
    nb_lists_1 = tree.query_ball_point(pts, r=1.05)
    nb_lists_25 = tree.query_ball_point(pts, r=2.8)
    backbone_node_count = len(nodes)

    def add_segment(s_idx_attach, t_val_attach, p_proj_in, end_pt_in):
        nonlocal seg_a, seg_b, min_d, best_s, best_t, covered
        u0, v0 = edges[s_idx_attach]
        split_done = False
        if t_val_attach < 0.02:
            attach_id = u0
            p0 = np.array(nodes[u0], dtype=np.float64)
        elif t_val_attach > 0.98:
            attach_id = v0
            p0 = np.array(nodes[v0], dtype=np.float64)
        else:
            split_done = True
            attach_id = len(nodes)
            p0 = p_proj_in
            nodes.append([float(p0[0]), float(p0[1])])
            edges[s_idx_attach] = (u0, attach_id)
            edges.append((attach_id, v0))
            seg_b[s_idx_attach] = p0
            seg_a = np.vstack([seg_a, p0[None, :]])
            seg_b = np.vstack([seg_b, np.array(nodes[v0], dtype=np.float64)[None, :]])

        end_id = len(nodes)
        nodes.append([float(end_pt_in[0]), float(end_pt_in[1])])
        edges.append((attach_id, end_id))
        new_s_idx = len(seg_a)
        seg_a = np.vstack([seg_a, p0[None, :]])
        seg_b = np.vstack([seg_b, end_pt_in[None, :]])

        if split_done:
            affected = np.flatnonzero(best_s == s_idx_attach)
            if len(affected) > 0:
                da2 = point_to_one_segment_dist2(pts[affected], seg_a[s_idx_attach], seg_b[s_idx_attach])
                db2 = point_to_one_segment_dist2(pts[affected], seg_a[new_s_idx - 1], seg_b[new_s_idx - 1])
                use_b = db2 < da2
                best_s[affected[use_b]] = new_s_idx - 1
                for idx_pt, s_now in zip(affected, best_s[affected]):
                    a0, b0 = seg_a[s_now], seg_b[s_now]
                    ab0 = b0 - a0
                    ab2 = float(ab0[0] * ab0[0] + ab0[1] * ab0[1])
                    best_t[idx_pt] = float(np.clip(np.dot(pts[idx_pt] - a0, ab0) / max(1e-12, ab2), 0.0, 1.0))

        ab_new = end_pt_in - p0
        ab2_new = float(ab_new[0] * ab_new[0] + ab_new[1] * ab_new[1])
        ap_all = pts - p0
        t_new = np.clip((ap_all[:, 0] * ab_new[0] + ap_all[:, 1] * ab_new[1]) / max(1e-12, ab2_new), 0.0, 1.0)
        dx = ap_all[:, 0] - t_new * ab_new[0]
        dy = ap_all[:, 1] - t_new * ab_new[1]
        d_new = np.sqrt(dx * dx + dy * dy)
        better = d_new < min_d
        min_d[better] = d_new[better]
        best_s[better] = new_s_idx
        best_t[better] = t_new[better]
        covered |= (d_new <= COVER_R)
        return new_s_idx

    step = 0
    while cur_near < target_near and step < 800:
        step += 1
        uncov_idx = np.flatnonzero(~covered)
        if len(uncov_idx) == 0:
            break

        u_pts = pts[uncov_idx]
        u_pops = pops[uncov_idx]
        u_dist = min_d[uncov_idx]

        est_len = np.maximum(0.08, u_dist - 0.97)
        prio = u_pops / est_len
        top_k = min(65, len(uncov_idx))
        cand_local = np.argpartition(-prio, top_k - 1)[:top_k]
        top_p = min(25, len(uncov_idx))
        cand_pop = np.argpartition(-u_pops, top_p - 1)[:top_p]
        cand_cells = uncov_idx[np.unique(np.concatenate([cand_local, cand_pop]))]

        best_ratio = -1.0
        best_action = None

        for ci in cand_cells:
            s_idx = int(best_s[ci])
            t_val = float(best_t[ci])
            p_proj = seg_a[s_idx] + t_val * (seg_b[s_idx] - seg_a[s_idx])
            q = pts[ci]
            d = float(min_d[ci])
            if d <= COVER_R:
                continue
            vec = q - p_proj

            cand_ends = [p_proj + max(0.015, (d - 0.98) / d) * vec]
            nbs1 = [nb for nb in nb_lists_1[ci] if not covered[nb]]
            if len(nbs1) >= 2:
                w1 = pops[nbs1]
                cent1 = np.sum(pts[nbs1] * w1[:, None], axis=0) / np.sum(w1)
                dc1 = float(np.hypot(cent1[0] - p_proj[0], cent1[1] - p_proj[1]))
                if dc1 > 0.04:
                    cand_ends.append(cent1)
                    if dc1 > 0.85:
                        cand_ends.append(p_proj + max(0.04, (dc1 - 0.82) / dc1) * (cent1 - p_proj))
            nbs25 = [nb for nb in nb_lists_25[ci] if not covered[nb]]
            if len(nbs25) >= 4:
                w2 = pops[nbs25]
                cent2 = np.sum(pts[nbs25] * w2[:, None], axis=0) / np.sum(w2)
                dv = cent2 - p_proj
                dc2 = float(np.hypot(dv[0], dv[1]))
                if dc2 > 0.5:
                    u_dir = dv / dc2
                    for sweep_len in (dc2, min(dc2 + 1.5, 4.5)):
                        ep = p_proj + sweep_len * u_dir
                        if abs(ep[0]) <= 29.8 and abs(ep[1]) <= 29.8:
                            cand_ends.append(ep)

            for end_pt in cand_ends:
                seg_len = float(np.hypot(end_pt[0] - p_proj[0], end_pt[1] - p_proj[1]))
                if seg_len < 0.01:
                    continue
                xmin, xmax = min(p_proj[0], end_pt[0]) - COVER_R, max(p_proj[0], end_pt[0]) + COVER_R
                ymin, ymax = min(p_proj[1], end_pt[1]) - COVER_R, max(p_proj[1], end_pt[1]) + COVER_R
                in_box = (u_pts[:, 0] >= xmin) & (u_pts[:, 0] <= xmax) & (u_pts[:, 1] >= ymin) & (u_pts[:, 1] <= ymax)
                sub_idx = np.flatnonzero(in_box)
                if len(sub_idx) == 0:
                    continue
                d2 = point_to_one_segment_dist2(u_pts[sub_idx], p_proj, end_pt)
                hit = sub_idx[d2 <= COVER_R2]
                if len(hit) == 0:
                    continue
                gain_pop = float(u_pops[hit].sum())
                ratio = gain_pop / (seg_len + 0.002)
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_action = ("1seg", s_idx, t_val, p_proj, end_pt)

            if len(nbs25) >= 6 and 1.1 <= d <= 3.0:
                seg_dir = seg_b[s_idx] - seg_a[s_idx]
                s_norm = float(np.hypot(seg_dir[0], seg_dir[1]))
                if s_norm > 0.2:
                    s_u = seg_dir / s_norm
                    mid_pt = p_proj + min(d, 1.90) * (vec / d)
                    for sign in (-1.0, 1.0):
                        for run_l in (2.2, 3.6):
                            ep2 = mid_pt + sign * run_l * s_u
                            if abs(ep2[0]) > 29.8 or abs(ep2[1]) > 29.8:
                                continue
                            tot_l = float(np.hypot(*(mid_pt - p_proj)) + run_l)
                            xmin = min(p_proj[0], mid_pt[0], ep2[0]) - COVER_R
                            xmax = max(p_proj[0], mid_pt[0], ep2[0]) + COVER_R
                            ymin = min(p_proj[1], mid_pt[1], ep2[1]) - COVER_R
                            ymax = max(p_proj[1], mid_pt[1], ep2[1]) + COVER_R
                            in_box = (u_pts[:, 0] >= xmin) & (u_pts[:, 0] <= xmax) & (u_pts[:, 1] >= ymin) & (u_pts[:, 1] <= ymax)
                            sub_idx = np.flatnonzero(in_box)
                            if len(sub_idx) < 4:
                                continue
                            d2a = point_to_one_segment_dist2(u_pts[sub_idx], p_proj, mid_pt)
                            d2b = point_to_one_segment_dist2(u_pts[sub_idx], mid_pt, ep2)
                            hit = sub_idx[(d2a <= COVER_R2) | (d2b <= COVER_R2)]
                            if len(hit) == 0:
                                continue
                            gain_pop = float(u_pops[hit].sum())
                            ratio = gain_pop / (tot_l + 0.002)
                            if ratio > best_ratio:
                                best_ratio = ratio
                                best_action = ("2seg", s_idx, t_val, p_proj, mid_pt, ep2)

        if best_action is None:
            break

        if best_action[0] == "1seg":
            _, s_idx, t_val, p_proj, end_pt = best_action
            add_segment(s_idx, t_val, p_proj, end_pt)
        else:
            _, s_idx, t_val, p_proj, mid_pt, ep2 = best_action
            new_s = add_segment(s_idx, t_val, p_proj, mid_pt)
            add_segment(new_s, 1.0, mid_pt, ep2)
        cur_near = float(pops[covered].sum() / tot_pop)

    # === STAGE 6: Exact leaf-tip trimming + redundant leaf removal ===
    adj = {i: [] for i in range(len(nodes))}
    edge_map = {}
    for idx_e, (u, v) in enumerate(edges):
        adj[u].append(v); adj[v].append(u)
        edge_map[(u, v)] = idx_e; edge_map[(v, u)] = idx_e

    leaf_nodes = [u for u in range(backbone_node_count, len(nodes)) if len(adj[u]) == 1]
    dropped_edges = set()
    for leaf in leaf_nodes:
        parent = adj[leaf][0]
        e_idx = edge_map[(leaf, parent)]
        pa = np.array(nodes[parent], dtype=np.float64)
        pb = np.array(nodes[leaf], dtype=np.float64)
        L = float(np.hypot(pb[0] - pa[0], pb[1] - pa[1]))
        if L < 0.03:
            continue
        xmin, xmax = min(pa[0], pb[0]) - COVER_R, max(pa[0], pb[0]) + COVER_R
        ymin, ymax = min(pa[1], pb[1]) - COVER_R, max(pa[1], pb[1]) + COVER_R
        near_box = np.flatnonzero(
            (pts[:, 0] >= xmin) & (pts[:, 0] <= xmax) &
            (pts[:, 1] >= ymin) & (pts[:, 1] <= ymax) & covered
        )
        if len(near_box) == 0:
            dropped_edges.add(e_idx)
            continue
        d2_self = point_to_one_segment_dist2(pts[near_box], pa, pb)
        cand_cells = near_box[d2_self <= COVER_R2]
        if len(cand_cells) == 0:
            dropped_edges.add(e_idx)
            continue
        other_mask = np.ones(len(edges), dtype=bool)
        other_mask[e_idx] = False
        for de in dropped_edges:
            other_mask[de] = False
        d_other, _, _ = point_to_segments_dist(pts[cand_cells], seg_a[other_mask], seg_b[other_mask])
        unique_cells = cand_cells[d_other > COVER_R]
        if len(unique_cells) == 0:
            dropped_edges.add(e_idx)
            continue
        u_pop_loss = float(pops[unique_cells].sum() / tot_pop)
        if cur_near - u_pop_loss >= target_near:
            dropped_edges.add(e_idx)
            covered[unique_cells] = False
            cur_near -= u_pop_loss
            continue
        u_cpts = pts[unique_cells]
        lo, hi = 0.0, 1.0
        for _ in range(10):
            mid_f = 0.5 * (lo + hi)
            trial_pt = pa + mid_f * (pb - pa)
            if np.all(point_to_one_segment_dist2(u_cpts, pa, trial_pt) <= COVER_R2):
                hi = mid_f
            else:
                lo = mid_f
        if hi < 0.98:
            new_pt = pa + hi * (pb - pa)
            nodes[leaf] = [float(new_pt[0]), float(new_pt[1])]
            if edges[e_idx][0] == leaf:
                seg_a[e_idx] = new_pt
            else:
                seg_b[e_idx] = new_pt

    final_edges = [e for i, e in enumerate(edges) if i not in dropped_edges]

    return {
        "nodes": [[round(float(x), 5), round(float(y), 5)] for x, y in nodes],
        "links": [[int(u), int(v)] for u, v in final_edges],
        "peaks": peak_ids,
    }


def main():
    city = json.load(open(sys.argv[1]))
    net = solve(city)
    json.dump(net, open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
