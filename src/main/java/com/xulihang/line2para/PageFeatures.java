package com.xulihang.line2para;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;

/**
 * Port of the reference paragraph feature extraction (simd-paddle-ocr-rs
 * {@code src/paragraph/features.rs} and its submodules).
 *
 * <p>Every line box becomes a node; candidate pairs inside one text direction
 * become the model's edges. The five tensors fed to the ONNX graph are built
 * from these values: {@code node_features} (N x 3), {@code pair_index} (2 x E),
 * {@code geometry} (E x 2 x 12), {@code style} (E x 6) and {@code layout} (E x 7).
 */
final class PageFeatures {

    static final int NODE_INPUT = 3;
    static final int EDGE_INPUT = 26;
    static final int MAX_PAIRS = 1 << 20;

    private PageFeatures() {
    }

    static final class Page {
        final double[][][] quads;
        final boolean[] vertical;
        final int[][] pairs;
        final double[][] nodes;
        final double[][][] geometry;
        final double[][] style;
        final double[][] layout;
        /** Per-line appearance features (10 columns), empty when unused. */
        final double[][] appearance;

        Page(double[][][] quads, boolean[] vertical, int[][] pairs, double[][] nodes,
             double[][][] geometry, double[][] style, double[][] layout, double[][] appearance) {
            this.quads = quads;
            this.vertical = vertical;
            this.pairs = pairs;
            this.nodes = nodes;
            this.geometry = geometry;
            this.style = style;
            this.layout = layout;
            this.appearance = appearance;
        }
    }

    static Page prepare(Line2Para.Image image, double[][][] rawQuads) {
        int n = rawQuads.length;
        double[][][] quads = new double[n][][];
        for (int i = 0; i < n; i++) {
            quads[i] = canonical(rawQuads[i]);
            for (double[] point : quads[i]) {
                for (double value : point) {
                    if (!Double.isFinite(value)) {
                        throw new IllegalArgumentException("paragraph quads must have finite coordinates");
                    }
                }
            }
        }
        boolean[] vertical = directions(quads);
        Measure[] info = new Measure[n];
        for (int i = 0; i < n; i++) {
            info[i] = new Measure(quads[i]);
        }
        int[][] pairs = candidates(quads, vertical, MAX_PAIRS);
        double[][] nodes = new double[n][3];
        if (pairs.length == 0) {
            return new Page(quads, vertical, pairs, nodes,
                    new double[0][][], new double[0][], new double[0][], new double[0][]);
        }

        double[][] appearance = new double[n][];
        for (int i = 0; i < n; i++) {
            appearance[i] = Appearance.line(image, quads[i]);
        }
        for (boolean direction : new boolean[]{false, true}) {
            List<Double> thicknesses = new ArrayList<>();
            for (int i = 0; i < n; i++) {
                if (vertical[i] == direction && info[i].scaleValid()) {
                    thicknesses.add(info[i].shortLen);
                }
            }
            double scale = median(thicknesses, 1.0);
            for (int i = 0; i < n; i++) {
                if (direction == vertical[i] && info[i].valid) {
                    if (info[i].scaleValid()) {
                        nodes[i][0] = Math.log1p(info[i].longLen / scale);
                        nodes[i][1] = info[i].shortLen / info[i].longLen;
                    }
                    nodes[i][2] = appearance[i][2];
                }
            }
        }

        double[][] layouts = LayoutFeatures.pairFeatures(quads, vertical, pairs);
        int edges = pairs.length;
        double[][][] geometry = new double[edges][2][12];
        double[][] style = new double[edges][6];
        double[][] layout = new double[edges][7];
        for (int e = 0; e < edges; e++) {
            int a = pairs[e][0];
            int b = pairs[e][1];
            if (!info[a].valid || !info[b].valid) {
                throw new IllegalArgumentException(
                        "paragraph candidate contains a degenerate quad");
            }
            if (layouts[e][7] != 1.0) {
                throw new IllegalStateException("paragraph candidate has invalid compact layout");
            }
            geometry[e][0] = info[a].geometry(info[b]);
            geometry[e][1] = info[b].geometry(info[a]);
            style[e] = Appearance.pair(appearance[a], appearance[b]);
            System.arraycopy(layouts[e], 0, layout[e], 0, 7);
        }
        return new Page(quads, vertical, pairs, nodes, geometry, style, layout, appearance);
    }

    // ---- shared geometry helpers ----

    static double[][] sub(double[][] q) {
        double[][] out = new double[4][2];
        for (int i = 0; i < 4; i++) {
            double[] a = q[(i + 1) % 4];
            double[] b = q[i];
            out[i][0] = a[0] - b[0];
            out[i][1] = a[1] - b[1];
        }
        return out;
    }

    static double dot(double[] a, double[] b) {
        return a[0] * b[0] + a[1] * b[1];
    }

    static double cross(double[] a, double[] b) {
        return a[0] * b[1] - a[1] * b[0];
    }

    static double twiceArea(double[][] q) {
        double sum = 0.0;
        for (int i = 0; i < 4; i++) {
            sum += cross(q[i], q[(i + 1) % 4]);
        }
        return sum;
    }

    static int longest(double[] lengths) {
        int largest = 0;
        for (int i = 1; i < 4; i++) {
            if (lengths[i] > lengths[largest]) {
                largest = i;
            }
        }
        return largest;
    }

    static double[] bounds(double[][] q) {
        double[] b = {q[0][0], q[0][1], q[0][0], q[0][1]};
        for (int i = 1; i < 4; i++) {
            b[0] = Math.min(b[0], q[i][0]);
            b[1] = Math.min(b[1], q[i][1]);
            b[2] = Math.max(b[2], q[i][0]);
            b[3] = Math.max(b[3], q[i][1]);
        }
        return b;
    }

    static double[][] canonical(double[][] quad) {
        double[][] q = new double[4][2];
        double cx = 0.0;
        double cy = 0.0;
        for (int i = 0; i < 4; i++) {
            q[i][0] = quad[i][0];
            q[i][1] = quad[i][1];
            cx += q[i][0];
            cy += q[i][1];
        }
        cx *= 0.25;
        cy *= 0.25;
        double finalCx = cx;
        double finalCy = cy;
        Arrays.sort(q, (a, b) -> {
            double aa = Math.atan2(a[1] - finalCy, a[0] - finalCx);
            double bb = Math.atan2(b[1] - finalCy, b[0] - finalCx);
            if (Double.isNaN(aa) || Double.isNaN(bb)) {
                return 0;
            }
            return Double.compare(aa, bb);
        });
        int start = 0;
        for (int i = 1; i < 4; i++) {
            if (q[i][1] < q[start][1]
                    || (q[i][1] == q[start][1] && q[i][0] < q[start][0])) {
                start = i;
            }
        }
        double[][] out = new double[4][2];
        for (int i = 0; i < 4; i++) {
            out[i] = q[(start + i) % 4];
        }
        return out;
    }

    static boolean[] directions(double[][][] quads) {
        int n = quads.length;
        boolean[] result = new boolean[n];
        List<Integer> anchors = new ArrayList<>();
        double strongestRatio = -1.0;
        boolean strongestDirection = false;
        for (int i = 0; i < n; i++) {
            double[][] sides = sub(quads[i]);
            double[] lengths = new double[4];
            for (int k = 0; k < 4; k++) {
                lengths[k] = Math.hypot(sides[k][0], sides[k][1]);
            }
            int major = longest(lengths);
            double shortest = Math.min(Math.min(lengths[0], lengths[1]),
                    Math.min(lengths[2], lengths[3]));
            double ratio = shortest > 1e-6 ? lengths[major] / shortest : 0.0;
            boolean vertical = ratio > 0.0
                    && Math.abs(sides[major][1]) > Math.abs(sides[major][0]);
            result[i] = vertical;
            if (ratio >= 1.2) {
                anchors.add(i);
            }
            if (ratio > strongestRatio) {
                strongestRatio = ratio;
                strongestDirection = vertical;
            }
        }
        if (anchors.isEmpty()) {
            Arrays.fill(result, strongestDirection);
            return result;
        }
        boolean allAssignedDirection = true;
        for (int index : anchors) {
            if (result[index] != strongestDirection) {
                allAssignedDirection = false;
                break;
            }
        }
        if (allAssignedDirection) {
            Arrays.fill(result, strongestDirection);
            return result;
        }

        double[][] corners = new double[n][2];
        for (int i = 0; i < n; i++) {
            double[] b = bounds(quads[i]);
            corners[i][0] = b[0];
            corners[i][1] = b[1];
        }
        boolean[] assigned = new boolean[n];
        List<List<Integer>> children = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            children.add(new ArrayList<>());
        }
        for (int index : anchors) {
            assigned[index] = true;
        }
        for (int i = 0; i < n; i++) {
            if (assigned[i]) {
                continue;
            }
            int parent = -1;
            double best = Double.POSITIVE_INFINITY;
            for (int j = 0; j < n; j++) {
                if (j == i) {
                    continue;
                }
                double distance = topLeftDistance(corners, i, j);
                if (distance < best) {
                    best = distance;
                    parent = j;
                }
            }
            children.get(parent).add(i);
        }
        double[] nearestDistance = new double[n];
        int[] nearestParent = new int[n];
        Arrays.fill(nearestDistance, Double.POSITIVE_INFINITY);
        Arrays.fill(nearestParent, Integer.MAX_VALUE);

        for (int index : anchors) {
            update(index, corners, assigned, nearestDistance, nearestParent);
        }
        for (int index : anchors) {
            adopt(index, children, result, assigned, corners, nearestDistance, nearestParent);
        }
        while (true) {
            int next = -1;
            double best = Double.POSITIVE_INFINITY;
            for (int i = 0; i < n; i++) {
                if (!assigned[i] && nearestDistance[i] < best) {
                    best = nearestDistance[i];
                    next = i;
                }
            }
            if (next < 0) {
                break;
            }
            result[next] = result[nearestParent[next]];
            assigned[next] = true;
            update(next, corners, assigned, nearestDistance, nearestParent);
            adopt(next, children, result, assigned, corners, nearestDistance, nearestParent);
        }
        return result;
    }

    private static double topLeftDistance(double[][] corners, int a, int b) {
        double dx = corners[a][0] - corners[b][0];
        double dy = corners[a][1] - corners[b][1];
        return dx * dx + dy * dy;
    }

    private static void update(int source, double[][] corners, boolean[] assigned,
                               double[] nearestDistance, int[] nearestParent) {
        for (int i = 0; i < corners.length; i++) {
            if (assigned[i]) {
                continue;
            }
            double best = nearestDistance[i];
            int parent = nearestParent[i];
            double distance = topLeftDistance(corners, source, i);
            double smaller = Math.min(distance, best);
            boolean tied = Math.abs(distance - best) * 1e12 <= smaller;
            if (distance < best || (tied && source < parent)) {
                nearestDistance[i] = distance;
                nearestParent[i] = source;
            }
        }
    }

    private static void adopt(int source, List<List<Integer>> children, boolean[] result,
                              boolean[] assigned, double[][] corners,
                              double[] nearestDistance, int[] nearestParent) {
        ArrayDeque<Integer> queue = new ArrayDeque<>();
        queue.add(source);
        while (!queue.isEmpty()) {
            int parent = queue.poll();
            for (int i : children.get(parent)) {
                if (!assigned[i]) {
                    result[i] = result[parent];
                    assigned[i] = true;
                    update(i, corners, assigned, nearestDistance, nearestParent);
                    queue.add(i);
                }
            }
        }
    }

    /** Aligned, optionally vertical-frame bounds for the given quads. */
    static double[][] alignedFrame(double[][][] quads, int[] indices, boolean[] valid,
                                   boolean vertical) {
        double ax = 0.0;
        double ay = 0.0;
        for (int k = 0; k < indices.length; k++) {
            if (!valid[k]) {
                continue;
            }
            double[][] oriented = orient(quads[indices[k]], vertical);
            double[][] sides = sub(oriented);
            double[] lengths = new double[4];
            for (int i = 0; i < 4; i++) {
                lengths[i] = Math.hypot(sides[i][0], sides[i][1]);
            }
            int major = longest(lengths);
            double shortest = Math.min(Math.min(lengths[0], lengths[1]),
                    Math.min(lengths[2], lengths[3]));
            double x = sides[major][0];
            double y = sides[major][1];
            if (x < 0.0) {
                x = -x;
                y = -y;
            }
            if (lengths[major] >= 1.2 * shortest && Math.abs(x) >= Math.abs(y)) {
                ax += x;
                ay += y;
            }
        }
        double norm = Math.hypot(ax, ay);
        double c;
        double s;
        if (norm > 1e-6) {
            c = ax / norm;
            s = ay / norm;
        } else {
            c = 1.0;
            s = 0.0;
        }
        double[][] out = new double[indices.length][4];
        for (int k = 0; k < indices.length; k++) {
            double[][] oriented = orient(quads[indices[k]], vertical);
            double[] b = {Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY,
                    Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY};
            for (double[] p : oriented) {
                double rx = p[1] * s + p[0] * c;
                double ry = p[1] * c - p[0] * s;
                b[0] = Math.min(b[0], rx);
                b[1] = Math.min(b[1], ry);
                b[2] = Math.max(b[2], rx);
                b[3] = Math.max(b[3], ry);
            }
            out[k] = b;
        }
        return out;
    }

    private static double[][] orient(double[][] q, boolean vertical) {
        double[][] out = new double[4][2];
        for (int i = 0; i < 4; i++) {
            if (vertical) {
                out[i][0] = q[i][1];
                out[i][1] = q[i][0];
            } else {
                out[i][0] = q[i][0];
                out[i][1] = q[i][1];
            }
        }
        return out;
    }

    // ---- candidate graph ----

    private static final class Neighbor {
        double metric;
        int index;

        Neighbor(double metric, int index) {
            this.metric = metric;
            this.index = index;
        }
    }

    private static void nominate(Neighbor[] best, double metric, int index) {
        for (int pos = 0; pos < best.length; pos++) {
            if (metric < best[pos].metric) {
                for (int k = best.length - 1; k > pos; k--) {
                    best[k] = best[k - 1];
                }
                best[pos] = new Neighbor(metric, index);
                return;
            }
        }
    }

    private static Neighbor[] empty(int size) {
        Neighbor[] result = new Neighbor[size];
        for (int i = 0; i < size; i++) {
            result[i] = new Neighbor(Double.POSITIVE_INFINITY, -1);
        }
        return result;
    }

    static int[][] candidates(double[][][] quads, boolean[] vertical, int maxPairs) {
        List<int[]> pairs = new ArrayList<>();
        for (boolean direction : new boolean[]{false, true}) {
            List<Integer> selectedIndices = new ArrayList<>();
            for (int i = 0; i < quads.length; i++) {
                if (vertical[i] != direction) {
                    continue;
                }
                double[][] q = quads[i];
                if (Math.abs(twiceArea(q)) <= 1e-3) {
                    continue;
                }
                boolean usable = true;
                for (double[] side : sub(q)) {
                    if (dot(side, side) <= 1e-6) {
                        usable = false;
                        break;
                    }
                }
                if (usable) {
                    selectedIndices.add(i);
                }
            }
            if (selectedIndices.size() < 2) {
                continue;
            }
            int count = selectedIndices.size();
            int[] indices = new int[count];
            for (int i = 0; i < count; i++) {
                indices[i] = selectedIndices.get(i);
            }
            boolean[] valid = new boolean[count];
            Arrays.fill(valid, true);
            double[][] bounds = alignedFrame(quads, indices, valid, direction);
            double[][] sizes = new double[count][2];
            double[][] centers = new double[count][2];
            for (int i = 0; i < count; i++) {
                double[] b = bounds[i];
                sizes[i][0] = Math.max(b[2] - b[0], 0.25);
                sizes[i][1] = Math.max(b[3] - b[1], 0.25);
                centers[i][0] = (b[2] + b[0]) * 0.5;
                centers[i][1] = (b[3] + b[1]) * 0.5;
            }
            Integer[] order = new Integer[count];
            for (int i = 0; i < count; i++) {
                order[i] = i;
            }
            Arrays.sort(order, Comparator
                    .comparingDouble((Integer i) -> centers[i][1])
                    .thenComparingDouble(i -> centers[i][0]));
            int[] rank = new int[count];
            for (int position = 0; position < count; position++) {
                rank[order[position]] = position;
            }

            List<int[]> picks = new ArrayList<>();
            int maxPicks = Math.max(maxPairs - pairs.size(), 0) * 2;
            for (int i = 0; i < count; i++) {
                double[] a = bounds[i];
                Neighbor[] nearText = empty(6);
                Neighbor[] nearCenter = empty(5);
                Neighbor[] above = empty(4);
                Neighbor[] below = empty(4);
                Neighbor[] left = empty(2);
                Neighbor[] right = empty(2);
                for (int j = 0; j < count; j++) {
                    if (i == j) {
                        continue;
                    }
                    double[] b = bounds[j];
                    double dx = centers[j][0] - centers[i][0];
                    double dy = centers[j][1] - centers[i][1];
                    double scale = (sizes[i][1] + sizes[j][1]) * 0.5;
                    double xOverlap = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
                    double yOverlap = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
                    double alignGap = Math.min(Math.abs(b[0] - a[0]), Math.abs(b[2] - a[2]));
                    if (Math.abs(dy) < 15.0 * scale || Math.abs(dx) < 15.0 * scale) {
                        nominate(nearText,
                                Math.hypot(Math.max(-xOverlap, 0.0) + 0.18 * Math.abs(dx), dy), j);
                        nominate(nearCenter, Math.hypot(dx, dy), j);
                    }
                    if ((Math.max(xOverlap, 0.0) / Math.min(sizes[i][0], sizes[j][0]) > 0.16
                            || alignGap < 0.9 * scale) && Math.abs(dy) > 0.35 * scale) {
                        double score = (Math.abs(dy) + 0.25 * alignGap) / scale;
                        nominate(dy < 0.0 ? above : below, score, j);
                    }
                    if (Math.max(yOverlap, 0.0) / Math.min(sizes[i][1], sizes[j][1]) > 0.50
                            && Math.abs(dy) < 0.75 * scale) {
                        double score = (Math.abs(xOverlap) + Math.abs(dy)) / scale;
                        if (dx < 0.0) {
                            nominate(left, score, j);
                        }
                        if (dx > 0.0) {
                            nominate(right, score, j);
                        }
                    }
                }
                int[] selected = new int[23];
                int at = 0;
                for (Neighbor[] group : new Neighbor[][]{nearText, nearCenter, above, below,
                        left, right}) {
                    for (Neighbor neighbor : group) {
                        selected[at++] = neighbor.index;
                    }
                }
                Arrays.sort(selected);
                int previous = Integer.MAX_VALUE;
                for (int j : selected) {
                    if (j < 0 || j == previous) {
                        continue;
                    }
                    previous = j;
                    if (picks.size() >= maxPicks) {
                        throw new IllegalArgumentException("paragraph features exceed limits");
                    }
                    picks.add(rank[i] < rank[j]
                            ? new int[]{indices[i], indices[j]}
                            : new int[]{indices[j], indices[i]});
                }
            }
            picks.sort((x, y) -> {
                if (x[0] != y[0]) {
                    return Integer.compare(x[0], y[0]);
                }
                return Integer.compare(x[1], y[1]);
            });
            List<int[]> dedup = new ArrayList<>();
            for (int[] pair : picks) {
                if (dedup.isEmpty()
                        || dedup.get(dedup.size() - 1)[0] != pair[0]
                        || dedup.get(dedup.size() - 1)[1] != pair[1]) {
                    dedup.add(pair);
                }
            }
            if (dedup.size() > Math.max(maxPairs - pairs.size(), 0)) {
                throw new IllegalArgumentException("paragraph features exceed limits");
            }
            pairs.addAll(dedup);
        }
        return pairs.toArray(new int[0][]);
    }

    static double median(List<Double> values, double defaultValue) {
        if (values.isEmpty()) {
            return defaultValue;
        }
        List<Double> sorted = new ArrayList<>(values);
        sorted.sort(Double::compare);
        int lo = (sorted.size() - 1) / 2;
        if (sorted.size() % 2 == 0) {
            return (sorted.get(lo) + sorted.get(lo + 1)) * 0.5;
        }
        return sorted.get(lo);
    }

    static double median(double[] values, double defaultValue) {
        if (values.length == 0) {
            return defaultValue;
        }
        double[] sorted = values.clone();
        Arrays.sort(sorted);
        int lo = (sorted.length - 1) / 2;
        if (sorted.length % 2 == 0) {
            return (sorted[lo] + sorted[lo + 1]) * 0.5;
        }
        return sorted[lo];
    }

    static double lowerMedian(double[] values) {
        double[] sorted = values.clone();
        Arrays.sort(sorted);
        return sorted[(sorted.length - 1) / 2];
    }

    static double[] projection(double[][] q, double[] axis) {
        double lo = Double.POSITIVE_INFINITY;
        double hi = Double.NEGATIVE_INFINITY;
        for (double[] p : q) {
            double value = dot(p, axis);
            lo = Math.min(lo, value);
            hi = Math.max(hi, value);
        }
        return new double[]{lo, hi};
    }

    private static double signedLog(double value) {
        return Math.signum(value) * Math.log1p(Math.abs(value));
    }

    /** Per-line measurements used by node and geometry features. */
    static final class Measure {
        final double[][] q;
        final double[] center;
        final double[] axis;
        final double[] normal;
        final double longLen;
        final double shortLen;
        final double area;
        final double length;
        final double thickness;
        final boolean valid;

        Measure(double[][] quad) {
            q = new double[4][2];
            for (int i = 0; i < 4; i++) {
                q[i][0] = quad[i][0];
                q[i][1] = quad[i][1];
            }
            double[][] sides = sub(q);
            double[] spans = new double[4];
            for (int i = 0; i < 4; i++) {
                spans[i] = Math.hypot(sides[i][0], sides[i][1]);
            }
            int major = longest(spans);
            longLen = spans[major];
            double shortest = Math.min(Math.min(spans[0], spans[1]),
                    Math.min(spans[2], spans[3]));
            shortLen = shortest;
            double ax = sides[major][0] / Math.max(longLen, 1e-12);
            double ay = sides[major][1] / Math.max(longLen, 1e-12);
            if (ax < -1e-10 || (Math.abs(ax) <= 1e-10 && ay < 0.0)) {
                ax = -ax;
                ay = -ay;
            }
            axis = new double[]{ax, ay};
            normal = new double[]{-ay, ax};
            double[] along = projection(q, axis);
            double[] across = projection(q, normal);
            area = Math.abs(twiceArea(q));
            center = new double[]{
                    (q[0][0] + q[1][0] + q[2][0] + q[3][0]) * 0.25,
                    (q[0][1] + q[1][1] + q[2][1] + q[3][1]) * 0.25};
            length = Math.max(along[1] - along[0], 1e-6);
            thickness = Math.max(across[1] - across[0], 1e-6);
            valid = shortLen > 1e-6 && area * 0.5 > 1e-6;
        }

        boolean scaleValid() {
            return shortLen * shortLen > 1e-6 && area > 1e-3;
        }

        double[] geometry(Measure other) {
            double scale = Math.sqrt(thickness * other.thickness);
            double[] delta = {other.center[0] - center[0], other.center[1] - center[1]};
            double[] along = measure(other, axis, scale);
            double[] across = measure(other, normal, scale);
            double angleDot = dot(axis, other.axis);
            return new double[]{
                    signedLog(dot(delta, axis) / scale),
                    signedLog(dot(delta, normal) / scale),
                    along[0], across[0], along[1], across[1], along[2], along[3],
                    Math.log(other.length / length),
                    Math.log(other.thickness / thickness),
                    2.0 * angleDot * angleDot - 1.0,
                    2.0 * angleDot * cross(axis, other.axis)
            };
        }

        private double[] measure(Measure other, double[] direction, double scale) {
            double[] self = projection(q, direction);
            double[] them = projection(other.q, direction);
            double overlap = Math.min(self[1], them[1]) - Math.max(self[0], them[0]);
            return new double[]{
                    signedLog(-overlap / scale),
                    Math.max(overlap, 0.0)
                            / Math.max(Math.min(self[1] - self[0], them[1] - them[0]), 1e-6),
                    signedLog((them[0] - self[0]) / scale),
                    signedLog((them[1] - self[1]) / scale)
            };
        }
    }
}
