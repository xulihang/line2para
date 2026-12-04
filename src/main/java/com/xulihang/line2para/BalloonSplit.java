package com.xulihang.line2para;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Splits over-merged model groups at speech-balloon boundaries.
 *
 * <p>The model merges lines by local geometry/appearance and can chain a bubble
 * into an adjacent one. This refinement labels every line with the connected
 * light region (bubble interior) it sits in, then reconnects only the model's
 * merge-strength edges that stay within one label. Edges to another label are
 * dropped, so separate bubbles cannot bridge through a third bubble.
 *
 * <p>Labels are only trusted when the sampled background is dominated by one
 * region and that region is reasonably large; otherwise the line is treated as
 * unknown and the model's decision stands.
 */
final class BalloonSplit {

    private static final double MIN_AREA_RATIO = 0.0005;
    private static final int MIN_AREA_PIXELS = 256;
    private static final double MIN_CONFIDENCE = 0.60;
    private static final int MIN_SAMPLES = 8;
    private static final int SAMPLES_PER_AXIS = 16;

    private BalloonSplit() {
    }

    /**
     * Background (light) component label for each line box, or {@code -1} when
     * the box does not sit confidently inside one sizeable light region.
     */
    static int[] labels(Line2Para.Image image, double[][][] quads) {
        int width = image.width;
        int height = image.height;
        int pixels = width * height;

        byte[] gray = new byte[pixels];
        int[] histogram = new int[256];
        byte[] bgr = image.bgr;
        for (int p = 0, i = 0; p < pixels; p++, i += 3) {
            int value = Appearance.gray(bgr[i] & 0xFF, bgr[i + 1] & 0xFF, bgr[i + 2] & 0xFF);
            gray[p] = (byte) value;
            histogram[value]++;
        }
        int threshold = Appearance.otsu(histogram, pixels);

        int[] components = new int[pixels];
        int[] stackIndex = new int[pixels];
        int[] stackX = new int[pixels];
        int[] areas = new int[256];
        int componentCount = 0;
        for (int start = 0; start < pixels; start++) {
            if (components[start] != 0 || (gray[start] & 0xFF) <= threshold) {
                continue;
            }
            int label = ++componentCount;
            if (label >= areas.length) {
                areas = Arrays.copyOf(areas, areas.length * 2);
            }
            int top = 0;
            stackIndex[top] = start;
            stackX[top] = start % width;
            top++;
            components[start] = label;
            int area = 0;
            while (top > 0) {
                top--;
                int index = stackIndex[top];
                int x = stackX[top];
                area++;
                // 4-connectivity: a thin diagonal gap in a balloon outline should
                // not leak, and it avoids per-pixel division for the coordinates.
                if (x > 0) {
                    int neighbor = index - 1;
                    if (components[neighbor] == 0
                            && (gray[neighbor] & 0xFF) > threshold) {
                        components[neighbor] = label;
                        stackIndex[top] = neighbor;
                        stackX[top] = x - 1;
                        top++;
                    }
                }
                if (x + 1 < width) {
                    int neighbor = index + 1;
                    if (components[neighbor] == 0
                            && (gray[neighbor] & 0xFF) > threshold) {
                        components[neighbor] = label;
                        stackIndex[top] = neighbor;
                        stackX[top] = x + 1;
                        top++;
                    }
                }
                if (index >= width) {
                    int neighbor = index - width;
                    if (components[neighbor] == 0
                            && (gray[neighbor] & 0xFF) > threshold) {
                        components[neighbor] = label;
                        stackIndex[top] = neighbor;
                        stackX[top] = x;
                        top++;
                    }
                }
                if (index + width < pixels) {
                    int neighbor = index + width;
                    if (components[neighbor] == 0
                            && (gray[neighbor] & 0xFF) > threshold) {
                        components[neighbor] = label;
                        stackIndex[top] = neighbor;
                        stackX[top] = x;
                        top++;
                    }
                }
            }
            areas[label] = area;
        }

        int minArea = Math.max(MIN_AREA_PIXELS, (int) (MIN_AREA_RATIO * pixels));
        int[] result = new int[quads.length];
        for (int i = 0; i < quads.length; i++) {
            double[] bounds = PageFeatures.bounds(quads[i]);
            int x0 = Math.max(0, (int) Math.floor(bounds[0]) - 2);
            int y0 = Math.max(0, (int) Math.floor(bounds[1]) - 2);
            int x1 = Math.min(width, (int) Math.ceil(bounds[2]) + 2);
            int y1 = Math.min(height, (int) Math.ceil(bounds[3]) + 2);
            int stepX = Math.max(1, (x1 - x0) / SAMPLES_PER_AXIS);
            int stepY = Math.max(1, (y1 - y0) / SAMPLES_PER_AXIS);
            Map<Integer, Integer> counts = new HashMap<>();
            int total = 0;
            for (int y = y0; y < y1; y += stepY) {
                int row = y * width;
                for (int x = x0; x < x1; x += stepX) {
                    int label = components[row + x];
                    if (label > 0) {
                        counts.merge(label, 1, Integer::sum);
                        total++;
                    }
                }
            }
            if (total < MIN_SAMPLES) {
                result[i] = -1;
                continue;
            }
            int dominant = -1;
            int best = 0;
            for (Map.Entry<Integer, Integer> entry : counts.entrySet()) {
                if (entry.getValue() > best) {
                    best = entry.getValue();
                    dominant = entry.getKey();
                }
            }
            boolean confident = best / (double) total >= MIN_CONFIDENCE;
            result[i] = confident && dominant > 0 && areas[dominant] >= minArea
                    ? dominant : -1;
        }
        return result;
    }

    /**
     * Reconnect each group with the model's merge-strength edges, refusing edges
     * between two different trusted balloon labels. Sub-groups keep the order the
     * decoder already established.
     */
    static List<List<Integer>> split(List<List<Integer>> groups, int[][] pairs,
                                     float[] logits, int[] labels) {
        List<List<Integer>> result = new ArrayList<>(groups.size());
        for (List<Integer> group : groups) {
            if (group.size() < 2) {
                result.add(group);
                continue;
            }
            int size = group.size();
            int[] position = new int[labels.length];
            Arrays.fill(position, -1);
            for (int k = 0; k < size; k++) {
                position[group.get(k)] = k;
            }
            int[] parent = new int[size];
            for (int k = 0; k < size; k++) {
                parent[k] = k;
            }
            for (int e = 0; e < pairs.length; e++) {
                if (logits[e] < Decoder.SIGNED_THRESHOLD) {
                    continue;
                }
                int a = pairs[e][0];
                int b = pairs[e][1];
                if (position[a] < 0 || position[b] < 0) {
                    continue;
                }
                int labelA = labels[a];
                int labelB = labels[b];
                if (labelA >= 0 && labelB >= 0 && labelA != labelB) {
                    continue;
                }
                union(parent, position[a], position[b]);
            }
            if (!hasSplit(parent, size)) {
                result.add(group);
                continue;
            }
            Map<Integer, List<Integer>> components = new LinkedHashMap<>();
            for (int index : group) {
                int root = find(parent, position[index]);
                List<Integer> component = components.get(root);
                if (component == null) {
                    component = new ArrayList<>();
                    components.put(root, component);
                }
                component.add(index);
            }
            result.addAll(components.values());
        }
        return result;
    }

    private static int find(int[] parent, int index) {
        while (parent[index] != index) {
            parent[index] = parent[parent[index]];
            index = parent[index];
        }
        return index;
    }

    private static void union(int[] parent, int a, int b) {
        int rootA = find(parent, a);
        int rootB = find(parent, b);
        if (rootA != rootB) {
            parent[rootA] = rootB;
        }
    }

    private static boolean hasSplit(int[] parent, int size) {
        int root = find(parent, 0);
        for (int i = 1; i < size; i++) {
            if (find(parent, i) != root) {
                return true;
            }
        }
        return false;
    }
}
