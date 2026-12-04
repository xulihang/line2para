package com.xulihang.line2para;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Separates small marginal annotations ("小声", side notes) that sit inside a
 * bubble but are geometrically offset from the main text column.
 *
 * <p>Horizontal groups only. Lines are clustered by horizontal overlap; any
 * cluster smaller than the main column becomes its own paragraph. Within the
 * main column, a bottom line that is clearly shorter and separated by a
 * positive gap is also split out.
 */
final class AnnotationSplit {

    private static final double COLUMN_OVERLAP = 0.30;
    private static final double GAP_RATIO = 0.10;
    private static final double SHORT_RATIO = 0.85;

    private AnnotationSplit() {
    }

    static List<List<Integer>> split(PageFeatures.Page page, List<List<Integer>> groups) {
        List<List<Integer>> result = new ArrayList<>(groups.size());
        for (List<Integer> group : groups) {
            if (group.size() < 2 || page.vertical[group.get(0)]) {
                result.add(group);
                continue;
            }
            List<List<Integer>> columns = columns(page, group);
            int mainIndex = 0;
            for (int i = 1; i < columns.size(); i++) {
                if (columns.get(i).size() > columns.get(mainIndex).size()) {
                    mainIndex = i;
                }
            }
            List<Integer> main = columns.get(mainIndex);
            int tail = shortTail(page, main);
            if (tail >= 0) {
                List<Integer> rest = new ArrayList<>(main);
                int removed = rest.remove(tail);
                result.add(rest);
                List<Integer> note = new ArrayList<>();
                note.add(removed);
                result.add(note);
            } else {
                result.add(main);
            }
            for (int i = 0; i < columns.size(); i++) {
                if (i != mainIndex) {
                    result.add(columns.get(i));
                }
            }
        }
        return result;
    }

    /** Horizontal-overlap connected components, ordered by first occurrence. */
    private static List<List<Integer>> columns(PageFeatures.Page page, List<Integer> group) {
        int n = group.size();
        int[] parent = new int[n];
        for (int i = 0; i < n; i++) {
            parent[i] = i;
        }
        for (int i = 0; i < n; i++) {
            double[] a = PageFeatures.bounds(page.quads[group.get(i)]);
            for (int j = i + 1; j < n; j++) {
                double[] b = PageFeatures.bounds(page.quads[group.get(j)]);
                double overlap = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
                double narrower = Math.min(a[2] - a[0], b[2] - b[0]);
                if (narrower > 1e-6 && overlap / narrower >= COLUMN_OVERLAP) {
                    union(parent, i, j);
                }
            }
        }
        Map<Integer, List<Integer>> byRoot = new LinkedHashMap<>();
        for (int i = 0; i < n; i++) {
            int root = find(parent, i);
            List<Integer> column = byRoot.get(root);
            if (column == null) {
                column = new ArrayList<>();
                byRoot.put(root, column);
            }
            column.add(group.get(i));
        }
        return new ArrayList<>(byRoot.values());
    }

    private static int shortTail(PageFeatures.Page page, List<Integer> column) {
        if (column.size() < 2) {
            return -1;
        }
        int last = 0;
        double maxTop = Double.NEGATIVE_INFINITY;
        double maxHeight = 0.0;
        for (int i = 0; i < column.size(); i++) {
            double[] box = PageFeatures.bounds(page.quads[column.get(i)]);
            maxHeight = Math.max(maxHeight, box[3] - box[1]);
            if (box[1] > maxTop) {
                maxTop = box[1];
                last = i;
            }
        }
        double maxBottomOther = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < column.size(); i++) {
            if (i == last) {
                continue;
            }
            double[] box = PageFeatures.bounds(page.quads[column.get(i)]);
            maxBottomOther = Math.max(maxBottomOther, box[3]);
        }
        double[] box = PageFeatures.bounds(page.quads[column.get(last)]);
        double height = box[3] - box[1];
        double gap = box[1] - maxBottomOther;
        return gap > GAP_RATIO * maxHeight && height < SHORT_RATIO * maxHeight ? last : -1;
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
}
