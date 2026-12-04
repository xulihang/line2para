package com.xulihang.line2para;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.function.Function;

/**
 * Port of the reference signed partition decoder and geometric reading order
 * ({@code paragraph/decode.rs}). The signed policy joins edges whose logit is
 * at least {@code 1.625}, turns strongly negative edges into exclusions, then
 * orders the resulting groups by row and column.
 */
final class Decoder {

    private static final float SIGNED_THRESHOLD = 1.625f;
    private static final float SIGNED_VETO = -0.5f;
    private static final float SIGNED_SUPPORT = -0.65f;
    private static final double TOLERANCE = 1e-6;

    private Decoder() {
    }

    static List<List<Integer>> decode(PageFeatures.Page page, float[] logits) {
        if (logits.length != page.pairs.length) {
            throw new IllegalArgumentException(
                    "expected one finite paragraph logit per candidate");
        }
        for (float value : logits) {
            if (!Float.isFinite(value)) {
                throw new IllegalArgumentException(
                        "expected one finite paragraph logit per candidate");
            }
        }
        List<List<Integer>> groups = signed(page.quads.length, page.pairs, logits);
        List<List<Integer>> result = new ArrayList<>();
        for (boolean vertical : new boolean[]{false, true}) {
            List<Block> ordered = new ArrayList<>();
            for (List<Integer> group : groups) {
                if (page.vertical[group.get(0)] == vertical) {
                    ordered.add(block(group, page.quads, vertical));
                }
            }
            readingSort(ordered, item -> new double[]{item.y, item.x});
            for (Block item : ordered) {
                result.add(item.group);
            }
        }
        return result;
    }

    private static final class Proposal {
        final int first;
        final int second;
        final double strength;
        final boolean exclude;

        Proposal(int first, int second, double strength, boolean exclude) {
            this.first = first;
            this.second = second;
            this.strength = strength;
            this.exclude = exclude;
        }
    }

    private static List<List<Integer>> signed(int n, int[][] pairs, float[] logits) {
        List<Proposal> proposals = new ArrayList<>();
        for (int e = 0; e < pairs.length; e++) {
            float score = logits[e];
            if (score >= SIGNED_THRESHOLD) {
                proposals.add(new Proposal(pairs[e][0], pairs[e][1],
                        score - SIGNED_THRESHOLD, false));
            } else if (score <= SIGNED_VETO) {
                proposals.add(new Proposal(pairs[e][0], pairs[e][1],
                        SIGNED_VETO - score + SIGNED_SUPPORT, true));
            }
        }
        proposals.sort((a, b) -> Double.compare(b.strength, a.strength));

        int[] component = new int[n];
        List<List<Integer>> members = new ArrayList<>(n);
        List<Set<Integer>> exclusions = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            component[i] = i;
            List<Integer> member = new ArrayList<>();
            member.add(i);
            members.add(member);
            exclusions.add(new HashSet<>());
        }
        for (Proposal proposal : proposals) {
            int a = component[proposal.first];
            int b = component[proposal.second];
            if (a == b) {
                continue;
            }
            if (proposal.exclude) {
                exclusions.get(a).add(b);
                exclusions.get(b).add(a);
                continue;
            }
            if (exclusions.get(a).contains(b)) {
                continue;
            }
            if (members.get(a).size() > members.get(b).size()) {
                int swap = a;
                a = b;
                b = swap;
            }
            List<Integer> absorbed = members.get(a);
            members.set(a, new ArrayList<>());
            for (int node : absorbed) {
                component[node] = b;
            }
            members.get(b).addAll(absorbed);
            Set<Integer> moved = exclusions.get(a);
            exclusions.set(a, new HashSet<>());
            for (int neighbor : moved) {
                exclusions.get(neighbor).remove(a);
                exclusions.get(neighbor).add(b);
                exclusions.get(b).add(neighbor);
            }
        }
        List<List<Integer>> result = new ArrayList<>();
        for (List<Integer> group : members) {
            if (!group.isEmpty()) {
                result.add(group);
            }
        }
        return result;
    }

    static <T> void readingSort(List<T> items, Function<T, double[]> position) {
        for (int i = 1; i < items.size(); i++) {
            double[] value = position.apply(items.get(i));
            int j = i;
            while (j > 0) {
                double[] other = position.apply(items.get(j - 1));
                boolean before = Math.abs(value[0] - other[0]) > TOLERANCE
                        ? value[0] < other[0]
                        : value[1] < other[1];
                if (!before) {
                    break;
                }
                j--;
            }
            T item = items.remove(i);
            items.add(j, item);
        }
    }

    private static final class Box {
        double left = Double.POSITIVE_INFINITY;
        double right = Double.NEGATIVE_INFINITY;
        double top = Double.POSITIVE_INFINITY;
        double bottom = Double.NEGATIVE_INFINITY;

        double centerY() {
            return (top + bottom) * 0.5;
        }

        double centerX() {
            return (left + right) * 0.5;
        }

        boolean overlapsRow(Box other) {
            double overlap = Math.min(bottom, other.bottom) - Math.max(top, other.top);
            double height = Math.min(bottom - top, other.bottom - other.top);
            return overlap >= 0.5 * Math.max(height, TOLERANCE);
        }
    }

    private static final class Block {
        final double y;
        final double x;
        final List<Integer> group;

        Block(double y, double x, List<Integer> group) {
            this.y = y;
            this.x = x;
            this.group = group;
        }
    }

    private static Block block(List<Integer> source, double[][][] quads, boolean vertical) {
        List<Integer> group = new ArrayList<>(source);
        group.sort(Integer::compare);
        int count = group.size();
        double[][][] points = new double[count][4][2];
        for (int k = 0; k < count; k++) {
            double[][] q = quads[group.get(k)];
            for (int i = 0; i < 4; i++) {
                double x = q[i][0];
                double y = q[i][1];
                points[k][i][0] = vertical ? y : x;
                points[k][i][1] = vertical ? -x : y;
            }
        }
        double sumX = 0.0;
        double sumY = 0.0;
        for (double[][] q : points) {
            double[] heading = {0.0, 0.0};
            double longest = -1.0;
            double shortest = Double.POSITIVE_INFINITY;
            for (int i = 0; i < 4; i++) {
                double[] a = q[i];
                double[] b = q[(i + 1) % 4];
                double x = b[0] - a[0];
                double y = b[1] - a[1];
                double length = Math.hypot(x, y);
                shortest = Math.min(shortest, length);
                if (length > longest) {
                    longest = length;
                    heading[0] = x;
                    heading[1] = y;
                }
            }
            if (shortest > TOLERANCE) {
                double x = heading[0];
                double y = heading[1];
                double sign = x < 0.0 || (Math.abs(x) <= TOLERANCE && y < 0.0) ? -1.0 : 1.0;
                sumX += sign * x;
                sumY += sign * y;
            }
        }
        double norm = Math.hypot(sumX, sumY);
        double c;
        double s;
        if (norm > TOLERANCE) {
            c = sumX / norm;
            s = sumY / norm;
        } else {
            c = 1.0;
            s = 0.0;
        }
        Box[] bounds = new Box[count];
        for (int k = 0; k < count; k++) {
            Box box = new Box();
            for (double[] p : points[k]) {
                double x = p[0];
                double y = p[1];
                double rx = y * s + x * c;
                double ry = y * c - x * s;
                box.left = Math.min(box.left, rx);
                box.right = Math.max(box.right, rx);
                box.top = Math.min(box.top, ry);
                box.bottom = Math.max(box.bottom, ry);
            }
            bounds[k] = box;
        }
        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < count; i++) {
            order.add(i);
        }
        readingSort(order, i -> new double[]{bounds[i].centerY(), bounds[i].left});
        List<List<Integer>> rows = new ArrayList<>();
        for (int i : order) {
            List<Integer> placed = null;
            for (List<Integer> row : rows) {
                boolean fits = true;
                for (int j : row) {
                    if (!bounds[i].overlapsRow(bounds[j])) {
                        fits = false;
                        break;
                    }
                }
                if (fits) {
                    placed = row;
                    break;
                }
            }
            if (placed != null) {
                placed.add(i);
            } else {
                List<Integer> row = new ArrayList<>();
                row.add(i);
                rows.add(row);
            }
        }
        List<Integer> lines = new ArrayList<>(count);
        for (List<Integer> row : rows) {
            row.sort((i, j) -> {
                Box a = bounds[i];
                Box b = bounds[j];
                int cmp = Double.compare(a.left, b.left);
                if (cmp != 0) {
                    return cmp;
                }
                cmp = Double.compare(a.top, b.top);
                if (cmp != 0) {
                    return cmp;
                }
                cmp = Double.compare(a.centerY(), b.centerY());
                if (cmp != 0) {
                    return cmp;
                }
                return Double.compare(a.centerX(), b.centerX());
            });
            for (int i : row) {
                lines.add(group.get(i));
            }
        }
        double left = Double.POSITIVE_INFINITY;
        double right = Double.NEGATIVE_INFINITY;
        double top = Double.POSITIVE_INFINITY;
        double bottom = Double.NEGATIVE_INFINITY;
        for (Box box : bounds) {
            left = Math.min(left, box.left);
            right = Math.max(right, box.right);
            top = Math.min(top, box.top);
            bottom = Math.max(bottom, box.bottom);
        }
        double x = (left + right) * 0.5;
        double y = (top + bottom) * 0.5;
        return new Block(y * c + x * s, y * (-s) + x * c, lines);
    }
}
