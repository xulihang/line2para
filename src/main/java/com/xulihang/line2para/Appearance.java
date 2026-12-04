package com.xulihang.line2para;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Port of the reference appearance features ({@code paragraph/features/appearance.rs}):
 * Otsu foreground/background colors and stroke-width statistics sampled on a
 * bilinearly warped 64x32 window.
 */
final class Appearance {

    private static final int W = 64;
    private static final int H = 32;
    private static final int WINDOWS = 3;
    private static final int WINDOW = W * H;
    private static final int STROKE_SAMPLES = WINDOW * WINDOWS;
    private static final int COLOR_INTERIOR = 32 * 8;
    private static final int COLOR_SAMPLES = COLOR_INTERIOR + 4 * 16;

    /** f32::EPSILON */
    private static final double EPS32 = 1.1920928955078125e-7;
    private static final double[][] COLOR_WEIGHTS = colorWeights();

    private Appearance() {
    }

    private static double[][] colorWeights() {
        double[][] weights = new double[COLOR_SAMPLES][4];
        for (int i = 0; i < COLOR_SAMPLES; i++) {
            double u;
            double v;
            if (i < COLOR_INTERIOR) {
                double x = i % 32;
                double y = i / 32;
                u = (x + (y + 0.5) / 8.0) / 32.0;
                v = (y + (x + 0.5) / 32.0) / 8.0;
            } else {
                int edge = i - COLOR_INTERIOR;
                double t = ((edge % 16) + 0.5) / 16.0;
                switch (edge / 16) {
                    case 0: u = t; v = 0.0; break;
                    case 1: u = 1.0; v = t; break;
                    case 2: u = t; v = 1.0; break;
                    default: u = 0.0; v = t; break;
                }
            }
            weights[i][0] = (1.0 - u) * (1.0 - v);
            weights[i][1] = u * (1.0 - v);
            weights[i][2] = u * v;
            weights[i][3] = (1.0 - u) * v;
        }
        return weights;
    }

    static double[] line(Line2Para.Image image, double[][] quad) {
        double[][] q = new double[4][2];
        for (int i = 0; i < 4; i++) {
            q[i][0] = quad[i][0];
            q[i][1] = quad[i][1];
        }
        double[] output = new double[10];
        double[][] sides = PageFeatures.sub(q);
        double[] lengths = new double[4];
        for (int i = 0; i < 4; i++) {
            lengths[i] = Math.hypot(sides[i][0], sides[i][1]);
        }
        double area = Math.abs(PageFeatures.twiceArea(q));
        if (area <= 1e-6) {
            return output;
        }
        for (double length : lengths) {
            if (length <= 1e-6) {
                return output;
            }
        }
        double length = (lengths[0] + lengths[2]) / 2.0;
        double thickness = (lengths[1] + lengths[3]) / 2.0;
        if (length < thickness) {
            q = rotateLeft(q);
            double swap = length;
            length = thickness;
            thickness = swap;
        }
        colors(image, q, output);
        if (area * 0.5 > 1e-6) {
            stroke(image, q, length, thickness, output);
        }
        return output;
    }

    private static double[][] rotateLeft(double[][] q) {
        return new double[][]{q[1], q[2], q[3], q[0]};
    }

    static double[] pair(double[] a, double[] b) {
        double[] values = {
                difference(a, b, 0),
                difference(a, b, 3),
                Math.abs(Math.log(Math.max(a[6], 1e-6) / Math.max(b[6], 1e-6))),
                Math.min(a[7], b[7]),
                Math.min(a[8], b[8]),
                Math.min(a[9], b[9])
        };
        for (int i = 0; i < 3; i++) {
            if (values[3 + i] <= 0.0) {
                values[i] = 0.0;
            }
        }
        return values;
    }

    private static double difference(double[] a, double[] b, int start) {
        double sum = 0.0;
        for (int i = start; i < start + 3; i++) {
            double d = a[i] - b[i];
            sum += d * d;
        }
        return Math.sqrt(sum) / Math.sqrt(5.0);
    }

    // ---- colors ----

    private static void colors(Line2Para.Image image, double[][] q, double[] output) {
        int[] samplePixel = new int[COLOR_SAMPLES];
        int[] sampleBin = new int[COLOR_SAMPLES];
        Arrays.fill(samplePixel, -1);
        int[] histogram = new int[32];
        for (int k = 0; k < COLOR_SAMPLES; k++) {
            double[] weight = COLOR_WEIGHTS[k];
            double px = weight[0] * q[0][0] + weight[1] * q[1][0]
                    + weight[2] * q[2][0] + weight[3] * q[3][0];
            double py = weight[0] * q[0][1] + weight[1] * q[1][1]
                    + weight[2] * q[2][1] + weight[3] * q[3][1];
            if (visible(image, px, py)) {
                int x = (int) Math.rint(px);
                int y = (int) Math.rint(py);
                x = Math.min(x, image.width - 1);
                y = Math.min(y, image.height - 1);
                int bin = gray(image.channel(x, y, 0), image.channel(x, y, 1),
                        image.channel(x, y, 2)) >> 3;
                histogram[bin]++;
                samplePixel[k] = y * image.width + x;
                sampleBin[k] = bin;
            }
        }
        int count = 0;
        for (int value : histogram) {
            count += value;
        }
        int threshold = otsu(histogram, count);
        long[][] sums = new long[2][3];
        int[] totals = new int[2];
        int[] border = new int[2];
        for (int i = 0; i < COLOR_SAMPLES; i++) {
            if (samplePixel[i] < 0) {
                continue;
            }
            int light = sampleBin[i] > threshold ? 1 : 0;
            totals[light]++;
            if (i >= COLOR_INTERIOR) {
                border[light]++;
            }
            int x = samplePixel[i] % image.width;
            int y = samplePixel[i] / image.width;
            for (int c = 0; c < 3; c++) {
                sums[light][c] += image.channel(x, y, c);
            }
        }
        int[] voters = border[0] == 0 && border[1] == 0 ? totals : border;
        int background = voters[1] >= voters[0] ? 1 : 0;
        int[] tones = {background ^ 1, background};
        for (int region = 0; region < 2; region++) {
            int tone = tones[region];
            if (totals[tone] == 0) {
                continue;
            }
            double[] bgr = new double[3];
            for (int c = 0; c < 3; c++) {
                bgr[c] = (double) sums[tone][c] / (totals[tone] * 255.0);
            }
            double[] hsv = cyclicHsv(bgr);
            System.arraycopy(hsv, 0, output, region * 3, 3);
            output[7 + region] = 1.0;
        }
    }

    private static int gray(int b, int g, int r) {
        return ((3735 * b + 19235 * g + 9798 * r + (1 << 14)) >> 15) & 0xFF;
    }

    private static int otsu(int[] histogram, int n) {
        long total = 0;
        for (int i = 0; i < histogram.length; i++) {
            total += (long) i * histogram[i];
        }
        int bestIndex = 0;
        double bestScore = 0.0;
        long left = 0;
        long weight = 0;
        for (int i = 0; i < histogram.length; i++) {
            left += (long) i * histogram[i];
            weight += histogram[i];
            long delta = left * n - total * weight;
            double score = (double) delta * delta / Math.max(weight * (n - weight), 1);
            if (score > bestScore) {
                bestScore = score;
                bestIndex = i;
            }
        }
        return bestIndex;
    }

    private static double[] cyclicHsv(double[] bgr) {
        double b = bgr[0];
        double g = bgr[1];
        double r = bgr[2];
        double value = Math.max(r, Math.max(g, b));
        double chroma = value - Math.min(r, Math.min(g, b));
        double saturation = chroma / (Math.abs(value) + EPS32);
        double factor = 60.0 / (chroma + EPS32);
        double hue;
        if (value == r) {
            hue = (g - b) * factor;
        } else if (value == g) {
            hue = (b - r) * factor + 120.0;
        } else {
            hue = (r - g) * factor + 240.0;
        }
        if (hue < 0.0) {
            hue += 360.0;
        }
        double radians = Math.toRadians(hue);
        return new double[]{
                saturation * Math.cos(radians),
                saturation * Math.sin(radians),
                value
        };
    }

    private static boolean visible(Line2Para.Image image, double x, double y) {
        return x >= 0.0 && x <= image.width - 1 && y >= 0.0 && y <= image.height - 1;
    }

    // ---- stroke ----

    private static void stroke(Line2Para.Image image, double[][] q, double length,
                               double thickness, double[] output) {
        double fraction = Math.min(2.0 * thickness / Math.max(length, 1e-6), 1.0);
        int[] samples = new int[STROKE_SAMPLES];
        Arrays.fill(samples, -1);
        int[] histogram = new int[256];
        double[] centers = {1.0 / 6.0, 0.5, 5.0 / 6.0};
        for (int patch = 0; patch < WINDOWS; patch++) {
            double center = Math.min(Math.max(centers[patch], fraction * 0.5),
                    1.0 - fraction * 0.5);
            int[] buffer = new int[WINDOW];
            Arrays.fill(buffer, -1);
            sampleStroke(image, q, center, fraction, buffer, histogram);
            System.arraycopy(buffer, 0, samples, patch * WINDOW, WINDOW);
        }
        int count = 0;
        for (int value : histogram) {
            count += value;
        }
        if (count < 32) {
            return;
        }
        int threshold = otsu(histogram, count);
        boolean lightBackground = lightStrokeBackground(samples, threshold);
        List<Integer> widths = new ArrayList<>();
        for (int patch = 0; patch < WINDOWS; patch++) {
            boolean[] foreground = new boolean[WINDOW];
            for (int i = 0; i < WINDOW; i++) {
                int g = samples[patch * WINDOW + i];
                foreground[i] = g >= 0 && ((g > threshold) != lightBackground);
            }
            int[] distance = distances(foreground);
            for (int y = 1; y < H - 1; y++) {
                for (int x = 1; x < W - 1; x++) {
                    int radiusSquared = distance[y * W + x];
                    if (radiusSquared == 0) {
                        continue;
                    }
                    boolean maximum = true;
                    for (int row = y - 1; row <= y + 1 && maximum; row++) {
                        for (int col = x - 1; col <= x + 1; col++) {
                            if (distance[row * W + col] > radiusSquared) {
                                maximum = false;
                                break;
                            }
                        }
                    }
                    if (maximum) {
                        widths.add(radiusSquared);
                    }
                }
            }
        }
        if (widths.isEmpty()) {
            return;
        }
        widths.sort(Integer::compare);
        int lo = (widths.size() - 1) / 2;
        double typical;
        if (widths.size() % 2 == 0) {
            typical = (width(widths.get(lo)) + width(widths.get(lo + 1))) / 2.0;
        } else {
            typical = width(widths.get(lo));
        }
        output[6] = typical / H;
        if (widths.size() >= 8) {
            double mean = 0.0;
            for (int s : widths) {
                mean += width(s);
            }
            mean /= widths.size();
            double variance = 0.0;
            for (int s : widths) {
                double d = width(s) - mean;
                variance += d * d;
            }
            variance /= widths.size();
            double consistency = Math.exp(-Math.sqrt(variance) / Math.max(mean, 1e-6));
            output[9] = output[7] * count / (double) STROKE_SAMPLES
                    * Math.min(thickness / 16.0, 1.0) * consistency;
        }
    }

    private static double width(int radiusSquared) {
        return Math.sqrt(radiusSquared) * 2.0;
    }

    private static void sampleStroke(Line2Para.Image image, double[][] q, double center,
                                     double fraction, int[] samples, int[] histogram) {
        double[] topX = new double[W];
        double[] topY = new double[W];
        double[] bottomX = new double[W];
        double[] bottomY = new double[W];
        for (int x = 0; x < W; x++) {
            double u = center + fraction * ((x + 0.5) / W - 0.5);
            double oneMinus = 1.0 - u;
            topX[x] = oneMinus * q[0][0] + u * q[1][0];
            topY[x] = oneMinus * q[0][1] + u * q[1][1];
            bottomX[x] = oneMinus * q[3][0] + u * q[2][0];
            bottomY[x] = oneMinus * q[3][1] + u * q[2][1];
        }
        for (int y = 0; y < H; y++) {
            double v = (y + 0.5) / H;
            double oneMinus = 1.0 - v;
            for (int x = 0; x < W; x++) {
                double px = oneMinus * topX[x] + v * bottomX[x];
                double py = oneMinus * topY[x] + v * bottomY[x];
                if (visible(image, px, py)) {
                    int g = quantizedGray(image, px, py);
                    histogram[g]++;
                    samples[y * W + x] = g;
                }
            }
        }
    }

    private static int quantizedGray(Line2Para.Image image, double x, double y) {
        int fixedX = (int) Math.rint(x * 32.0);
        int x0 = Math.min(fixedX >> 5, image.width - 1);
        int x1 = Math.min(x0 + 1, image.width - 1);
        int fx = fixedX & 31;
        int fixedY = (int) Math.rint(y * 32.0);
        int y0 = Math.min(fixedY >> 5, image.height - 1);
        int y1 = Math.min(y0 + 1, image.height - 1);
        int fy = fixedY & 31;
        int row0 = y0 * image.width;
        int row1 = y1 * image.width;
        int base00 = (row0 + x0) * 3;
        int base01 = (row0 + x1) * 3;
        int base10 = (row1 + x0) * 3;
        int base11 = (row1 + x1) * 3;
        int w00 = (32 - fx) * (32 - fy);
        int w01 = fx * (32 - fy);
        int w10 = (32 - fx) * fy;
        int w11 = fx * fy;
        byte[] pixels = image.bgr;
        int[] channels = new int[3];
        for (int d = 0; d < 3; d++) {
            int sum = w00 * (pixels[base00 + d] & 0xFF)
                    + w01 * (pixels[base01 + d] & 0xFF)
                    + w10 * (pixels[base10 + d] & 0xFF)
                    + w11 * (pixels[base11 + d] & 0xFF);
            channels[d] = ((sum + 512) >> 10) & 0xFF;
        }
        return gray(channels[0], channels[1], channels[2]);
    }

    private static boolean lightStrokeBackground(int[] samples, int threshold) {
        int[] count = new int[2];
        for (int base = 0; base < STROKE_SAMPLES; base += WINDOW) {
            for (int i = 0; i < W; i++) {
                visit(samples, base + i, threshold, count);
                visit(samples, base + WINDOW - W + i, threshold, count);
            }
            for (int y = 1; y < H - 1; y++) {
                visit(samples, base + y * W, threshold, count);
                visit(samples, base + y * W + W - 1, threshold, count);
            }
        }
        return count[1] >= count[0];
    }

    private static void visit(int[] samples, int index, int threshold, int[] count) {
        int g = samples[index];
        if (g >= 0) {
            count[g > threshold ? 1 : 0]++;
        }
    }

    /** Squared Euclidean distance transform on an ink window padded by one pixel. */
    private static int[] distances(boolean[] window) {
        int[][] horizontal = new int[H + 2][W];
        for (int y = 0; y < H; y++) {
            int[] result = horizontal[y + 1];
            int run = 0;
            for (int x = 0; x < W; x++) {
                run = window[y * W + x] ? run + 1 : 0;
                result[x] = run * run;
            }
            run = 0;
            for (int x = W - 1; x >= 0; x--) {
                run = window[y * W + x] ? run + 1 : 0;
                result[x] = Math.min(result[x], run * run);
            }
        }
        int[] output = new int[WINDOW];
        for (int x = 0; x < W; x++) {
            int start = 1;
            while (start <= H) {
                if (horizontal[start][x] == 0) {
                    start++;
                    continue;
                }
                int stop = start + 1;
                while (horizontal[stop][x] != 0) {
                    stop++;
                }
                if (stop - start <= 2) {
                    for (int y = start; y < stop; y++) {
                        output[(y - 1) * W + x] = 1;
                    }
                } else {
                    transformRun(horizontal, x, start - 1, stop, output);
                }
                start = stop + 1;
            }
        }
        return output;
    }

    private static void transformRun(int[][] horizontal, int x, int before, int after,
                                     int[] output) {
        int[] vertices = new int[H + 2];
        double[] limits = new double[H + 3];
        vertices[0] = before;
        limits[0] = Double.NEGATIVE_INFINITY;
        int k = 0;
        for (int q = before + 1; q <= after; q++) {
            int a = horizontal[q][x] + q * q;
            double s = intersect(horizontal, x, vertices[k], q, a);
            while (s <= limits[k]) {
                k--;
                s = intersect(horizontal, x, vertices[k], q, a);
            }
            k++;
            vertices[k] = q;
            limits[k] = s;
        }
        limits[k + 1] = Double.POSITIVE_INFINITY;
        k = 0;
        for (int q = before + 1; q < after; q++) {
            while (limits[k + 1] < q) {
                k++;
            }
            int p = vertices[k];
            int dy = Math.abs(q - p);
            output[(q - 1) * W + x] = horizontal[p][x] + dy * dy;
        }
    }

    private static double intersect(int[][] horizontal, int x, int p, int q, int a) {
        int b = horizontal[p][x] + p * p;
        return (double) (a - b) / (2 * (q - p));
    }
}
