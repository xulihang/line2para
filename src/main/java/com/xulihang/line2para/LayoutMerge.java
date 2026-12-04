package com.xulihang.line2para;

import java.util.ArrayList;
import java.util.List;

/**
 * Fallback for pages without speech balloons (coloured CG, captions, narration).
 *
 * <p>When no line has a trusted bubble-interior label, the model tends to
 * fragment one continuous block into many groups. This pass merges adjacent
 * groups in reading order when their gap is small relative to the line
 * thickness and their text colours agree; a wide gap or a colour change starts
 * a new paragraph.
 */
final class LayoutMerge {

    private static final double COLOR_DISTANCE = 0.12;
    private static final double GAP_RATIO = 0.25;
    private static final double MIN_GAP = 1.0;

    private LayoutMerge() {
    }

    static List<List<Integer>> merge(Line2Para.Image image, PageFeatures.Page page,
                                     List<List<Integer>> groups) {
        if (groups.size() < 2) {
            return groups;
        }
        double[] thickness = {1.0, 1.0};
        for (int direction = 0; direction < 2; direction++) {
            boolean vertical = direction == 1;
            List<Double> values = new ArrayList<>();
            for (int i = 0; i < page.quads.length; i++) {
                if (page.vertical[i] == vertical) {
                    double[] bounds = PageFeatures.bounds(page.quads[i]);
                    values.add(vertical ? bounds[2] - bounds[0] : bounds[3] - bounds[1]);
                }
            }
            thickness[direction] = PageFeatures.median(values, 1.0);
        }

        List<Group> merged = new ArrayList<>();
        for (List<Integer> members : groups) {
            Group next = new Group(members, page, image);
            if (!merged.isEmpty()) {
                Group last = merged.get(merged.size() - 1);
                if (last.vertical == next.vertical) {
                    double gap = last.vertical ? last.left - next.right : next.top - last.bottom;
                    double limit = Math.max(MIN_GAP,
                            GAP_RATIO * thickness[next.vertical ? 1 : 0]);
                    if (gap <= limit && colorCompatible(last, next)) {
                        last.absorb(next);
                        continue;
                    }
                }
            }
            merged.add(next);
        }

        List<List<Integer>> result = new ArrayList<>(merged.size());
        for (Group group : merged) {
            result.add(group.members);
        }
        return result;
    }

    private static boolean colorCompatible(Group a, Group b) {
        if (!a.colorValid || !b.colorValid) {
            return true;
        }
        double dr = a.color[0] - b.color[0];
        double dg = a.color[1] - b.color[1];
        double db = a.color[2] - b.color[2];
        return Math.sqrt(dr * dr + dg * dg + db * db) <= COLOR_DISTANCE;
    }

    /**
     * Text colour of one line: take the darkest and brightest 5% of sampled
     * pixels (by luminance), keep the extreme farther from the overall colour,
     * and return it as cyclic HSV. This avoids relying on Otsu's foreground
     * choice on coloured artwork.
     */
    private static double[] textColor(Line2Para.Image image, double[][] quad) {
        double[] bounds = PageFeatures.bounds(quad);
        int x0 = Math.max(0, (int) Math.floor(bounds[0]));
        int y0 = Math.max(0, (int) Math.floor(bounds[1]));
        int x1 = Math.min(image.width, (int) Math.ceil(bounds[2]));
        int y1 = Math.min(image.height, (int) Math.ceil(bounds[3]));
        if (x1 <= x0 || y1 <= y0) {
            return null;
        }
        int stepX = Math.max(1, (x1 - x0) / 24);
        int stepY = Math.max(1, (y1 - y0) / 128);
        int[] histogram = new int[256];
        double[] sumB = new double[256];
        double[] sumG = new double[256];
        double[] sumR = new double[256];
        double totalB = 0;
        double totalG = 0;
        double totalR = 0;
        int total = 0;
        byte[] pixels = image.bgr;
        for (int y = y0; y < y1; y += stepY) {
            int row = y * image.width;
            for (int x = x0; x < x1; x += stepX) {
                int offset = (row + x) * 3;
                int b = pixels[offset] & 0xFF;
                int g = pixels[offset + 1] & 0xFF;
                int r = pixels[offset + 2] & 0xFF;
                int luminance = Appearance.gray(b, g, r);
                histogram[luminance]++;
                sumB[luminance] += b;
                sumG[luminance] += g;
                sumR[luminance] += r;
                totalB += b;
                totalG += g;
                totalR += r;
                total++;
            }
        }
        if (total < 32) {
            return null;
        }
        double meanB = totalB / total;
        double meanG = totalG / total;
        double meanR = totalR / total;
        int target = (int) Math.ceil(total * 0.05);
        double[] low = extremeMean(histogram, sumB, sumG, sumR, target, true);
        double[] high = extremeMean(histogram, sumB, sumG, sumR, target, false);
        double[] chosen;
        if (low == null) {
            chosen = high;
        } else if (high == null) {
            chosen = low;
        } else {
            chosen = distance2(high, meanB, meanG, meanR)
                    >= distance2(low, meanB, meanG, meanR) ? high : low;
        }
        if (chosen == null) {
            return null;
        }
        return Appearance.cyclicHsv(new double[]{
                chosen[0] / 255.0, chosen[1] / 255.0, chosen[2] / 255.0});
    }

    private static double[] extremeMean(int[] histogram, double[] sumB, double[] sumG,
                                        double[] sumR, int target, boolean low) {
        int remaining = target;
        double b = 0;
        double g = 0;
        double r = 0;
        int count = 0;
        int start = low ? 0 : 255;
        int end = low ? 256 : -1;
        int step = low ? 1 : -1;
        for (int i = start; i != end; i += step) {
            int bin = histogram[i];
            if (bin == 0) {
                continue;
            }
            int take = Math.min(bin, remaining);
            b += sumB[i] * (take / (double) bin);
            g += sumG[i] * (take / (double) bin);
            r += sumR[i] * (take / (double) bin);
            count += take;
            remaining -= take;
            if (remaining <= 0) {
                break;
            }
        }
        if (count == 0) {
            return null;
        }
        return new double[]{b / count, g / count, r / count};
    }

    private static double distance2(double[] color, double b, double g, double r) {
        double db = color[0] - b;
        double dg = color[1] - g;
        double dr = color[2] - r;
        return db * db + dg * dg + dr * dr;
    }

    private static final class Group {
        final List<Integer> members;
        final boolean vertical;
        double left = Double.POSITIVE_INFINITY;
        double top = Double.POSITIVE_INFINITY;
        double right = Double.NEGATIVE_INFINITY;
        double bottom = Double.NEGATIVE_INFINITY;
        final double[] color = new double[3];
        boolean colorValid;
        int colorCount;

        Group(List<Integer> members, PageFeatures.Page page, Line2Para.Image image) {
            this.members = new ArrayList<>(members);
            vertical = page.vertical[members.get(0)];
            for (int index : members) {
                double[] bounds = PageFeatures.bounds(page.quads[index]);
                left = Math.min(left, bounds[0]);
                top = Math.min(top, bounds[1]);
                right = Math.max(right, bounds[2]);
                bottom = Math.max(bottom, bounds[3]);
                double[] lineColor = textColor(image, page.quads[index]);
                if (lineColor != null) {
                    color[0] += lineColor[0];
                    color[1] += lineColor[1];
                    color[2] += lineColor[2];
                    colorCount++;
                }
            }
            finishColor();
        }

        void absorb(Group other) {
            members.addAll(other.members);
            left = Math.min(left, other.left);
            top = Math.min(top, other.top);
            right = Math.max(right, other.right);
            bottom = Math.max(bottom, other.bottom);
            for (int k = 0; k < 3; k++) {
                color[k] = color[k] * colorCount + other.color[k] * other.colorCount;
            }
            colorCount += other.colorCount;
            finishColor();
        }

        private void finishColor() {
            colorValid = colorCount > 0;
            if (colorValid) {
                for (int k = 0; k < 3; k++) {
                    color[k] /= colorCount;
                }
            }
        }
    }
}
