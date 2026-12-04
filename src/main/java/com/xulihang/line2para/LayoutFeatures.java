package com.xulihang.line2para;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;

/**
 * Port of the reference layout features ({@code paragraph/features/layout.rs}):
 * per-line neighborhood statistics (indent, width rank, gap asymmetry) turned
 * into the seventh through fourteenth edge columns.
 */
final class LayoutFeatures {

    private LayoutFeatures() {
    }

    private static final class Line {
        final double left;
        final double top;
        final double right;
        final double bottom;
        final double width;
        final double height;

        Line(double[] bounds) {
            left = bounds[0];
            top = bounds[1];
            right = bounds[2];
            bottom = bounds[3];
            width = Math.max(right - left, 1e-6);
            height = Math.max(bottom - top, 1e-6);
        }

        Relation relation(Line other) {
            double dx = (other.left + other.right) * 0.5 - (left + right) * 0.5;
            double dy = (other.top + other.bottom) * 0.5 - (top + bottom) * 0.5;
            double scale = (height + other.height) * 0.5;
            double gap = dy >= 0.0 ? other.top - bottom : other.bottom - top;
            double overlap = Math.max(Math.min(right, other.right) - Math.max(left, other.left), 0.0)
                    / Math.min(width, other.width);
            return new Relation(dx, dy, scale, Math.abs(gap), overlap);
        }
    }

    private static final class Relation {
        final double dx;
        final double dy;
        final double scale;
        final double gap;
        final double overlap;

        Relation(double dx, double dy, double scale, double gap, double overlap) {
            this.dx = dx;
            this.dy = dy;
            this.scale = scale;
            this.gap = gap;
            this.overlap = overlap;
        }
    }

    private static final class Context {
        int nearest = -1;
        double indentLeft;
        double indentRight;
        double rank;
        int count;
        double asymmetry;
    }

    private static final class Branch {
        final Context[] context;
        final double center;
        final double spread;

        Branch(Context[] context, double center, double spread) {
            this.context = context;
            this.center = center;
            this.spread = spread;
        }
    }

    static double[][] pairFeatures(double[][][] quads, boolean[] vertical, int[][] pairs) {
        double[][] result = new double[pairs.length][8];
        for (boolean direction : new boolean[]{false, true}) {
            List<Integer> indexList = new ArrayList<>();
            boolean involved = false;
            for (int i = 0; i < quads.length; i++) {
                if (vertical[i] == direction) {
                    indexList.add(i);
                }
            }
            for (int[] pair : pairs) {
                if (vertical[pair[0]] == direction) {
                    involved = true;
                    break;
                }
            }
            if (!involved) {
                continue;
            }
            int count = indexList.size();
            int[] indices = new int[count];
            for (int i = 0; i < count; i++) {
                indices[i] = indexList.get(i);
            }
            boolean[] valid = new boolean[count];
            for (int k = 0; k < count; k++) {
                double[][] q = quads[indices[k]];
                boolean ok = Math.abs(PageFeatures.twiceArea(q)) > 1e-3;
                if (ok) {
                    for (double[] side : PageFeatures.sub(q)) {
                        if (Math.hypot(side[0], side[1]) <= 1e-6) {
                            ok = false;
                            break;
                        }
                    }
                }
                valid[k] = ok;
            }
            double[][] frame = PageFeatures.alignedFrame(quads, indices, valid, direction);
            Line[] lines = new Line[count];
            for (int i = 0; i < count; i++) {
                lines[i] = new Line(frame[i]);
            }
            Branch branch = branch(lines, valid);
            int[] inverse = new int[quads.length];
            for (int i = 0; i < count; i++) {
                inverse[indices[i]] = i;
            }
            for (int e = 0; e < pairs.length; e++) {
                int originalA = pairs[e][0];
                int originalB = pairs[e][1];
                if (vertical[originalA] != direction) {
                    continue;
                }
                int i = inverse[originalA];
                int j = inverse[originalB];
                if (!valid[i] || !valid[j]) {
                    continue;
                }
                Context a = branch.context[i];
                Context b = branch.context[j];
                double gap = lines[i].relation(lines[j]).gap;
                result[e] = new double[]{
                        Math.log1p(Math.abs(gap - branch.center) / branch.spread),
                        a.nearest == j && b.nearest == i ? 1.0 : 0.0,
                        Math.log1p(Math.abs(a.indentLeft - b.indentLeft)),
                        Math.log1p(Math.abs(a.indentRight - b.indentRight)),
                        Math.abs(a.rank - b.rank),
                        (double) Math.min(a.count, b.count) / Math.max(Math.max(a.count, b.count), 1),
                        Math.log1p(Math.abs(a.asymmetry - b.asymmetry)),
                        1.0
                };
            }
        }
        return result;
    }

    private static Branch branch(Line[] lines, boolean[] valid) {
        Context[] context = new Context[lines.length];
        for (int i = 0; i < context.length; i++) {
            context[i] = new Context();
        }
        List<Double> schedule = new ArrayList<>();
        for (int i = 0; i < lines.length; i++) {
            if (!valid[i]) {
                continue;
            }
            Line line = lines[i];
            boolean found = false;
            boolean bestOverlapFlag = false;
            double bestDy = 0.0;
            double bestDx = 0.0;
            int bestJ = -1;
            double bestGap = 0.0;
            for (int j = 0; j < lines.length; j++) {
                if (i == j || !valid[j]) {
                    continue;
                }
                Relation rel = line.relation(lines[j]);
                boolean overlapFlag = rel.overlap <= 0.1;
                double absDy = Math.abs(rel.dy);
                double absDx = Math.abs(rel.dx);
                boolean better;
                if (!found) {
                    better = true;
                } else if (overlapFlag != bestOverlapFlag) {
                    better = !overlapFlag;
                } else if (absDy != bestDy) {
                    better = absDy < bestDy;
                } else if (absDx != bestDx) {
                    better = absDx < bestDx;
                } else if (j != bestJ) {
                    better = j < bestJ;
                } else {
                    better = rel.gap < bestGap;
                }
                if (better) {
                    found = true;
                    bestOverlapFlag = overlapFlag;
                    bestDy = absDy;
                    bestDx = absDx;
                    bestJ = j;
                    bestGap = rel.gap;
                }
            }
            if (found) {
                context[i].nearest = bestJ;
                if (bestGap > 1e-6) {
                    schedule.add(bestGap);
                }
            }
        }

        double[] heights = new double[countValid(valid)];
        int at = 0;
        for (int i = 0; i < lines.length; i++) {
            if (valid[i]) {
                heights[at++] = lines[i].height;
            }
        }
        double typical = PageFeatures.median(heights, 1.0);
        double center;
        double spread;
        if (schedule.isEmpty()) {
            center = typical;
            spread = typical;
        } else {
            double[] gaps = new double[schedule.size()];
            for (int i = 0; i < gaps.length; i++) {
                gaps[i] = schedule.get(i);
            }
            center = PageFeatures.lowerMedian(gaps);
            for (int i = 0; i < gaps.length; i++) {
                gaps[i] = Math.abs(gaps[i] - center);
            }
            spread = PageFeatures.lowerMedian(gaps);
        }
        spread = Math.max(Math.max(spread, 0.25 * typical), 1e-6);

        for (int i = 0; i < lines.length; i++) {
            if (!valid[i]) {
                continue;
            }
            Line line = lines[i];
            List<Double> lefts = new ArrayList<>();
            List<Double> rights = new ArrayList<>();
            lefts.add(line.left);
            rights.add(line.right);
            int narrower = 0;
            int equal = 0;
            double[] sideMin = {Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY};
            double[] sideGap = {center, center};
            for (int j = 0; j < lines.length; j++) {
                if (i == j || !valid[j]) {
                    continue;
                }
                Line other = lines[j];
                Relation rel = line.relation(other);
                if (rel.overlap < 0.15 || Math.abs(rel.dy) > 7.0 * rel.scale) {
                    continue;
                }
                lefts.add(other.left);
                rights.add(other.right);
                if (other.width < line.width) {
                    narrower++;
                }
                if (other.width == line.width) {
                    equal++;
                }
                if (rel.gap / rel.scale <= 1.75
                        && Math.abs(rel.gap - center) / spread <= 2.5) {
                    context[i].count++;
                }
                if (rel.dy != 0.0) {
                    int k = rel.dy > 0.0 ? 1 : 0;
                    if (Math.abs(rel.dy) < sideMin[k]) {
                        sideMin[k] = Math.abs(rel.dy);
                        sideGap[k] = rel.gap;
                    }
                }
            }
            int otherCount = lefts.size() - 1;
            context[i].rank = otherCount > 0
                    ? (narrower + 0.5 * equal) / otherCount
                    : 0.5;
            context[i].indentLeft = (line.left - PageFeatures.lowerMedian(toArray(lefts)))
                    / line.height;
            context[i].indentRight = (line.right - PageFeatures.lowerMedian(toArray(rights)))
                    / line.height;
            context[i].asymmetry = sideGap[1] / line.height - sideGap[0] / line.height;
        }
        return new Branch(context, center, spread);
    }

    private static int countValid(boolean[] valid) {
        int count = 0;
        for (boolean value : valid) {
            if (value) {
                count++;
            }
        }
        return count;
    }

    private static double[] toArray(List<Double> values) {
        double[] out = new double[values.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = values.get(i);
        }
        return out;
    }
}
