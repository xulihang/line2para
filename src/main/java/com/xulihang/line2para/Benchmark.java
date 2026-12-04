package com.xulihang.line2para;

import nu.pattern.OpenCV;
import org.opencv.core.Mat;
import org.opencv.imgcodecs.Imgcodecs;

import java.nio.file.Paths;
import java.util.Arrays;
import java.util.List;

/**
 * Warm-up benchmark for model load and per-page grouping.
 *
 * <pre>
 *   java com.xulihang.line2para.Benchmark [model] [image] [itp] [iterations]
 * </pre>
 */
public final class Benchmark {

    public static void main(String[] args) throws Exception {
        OpenCV.loadLocally();
        String modelPath = args.length > 0
                ? args[0] : "line2para_1_2-epoch12-signed-1.625.onnx";
        String imagePath = args.length > 1 ? args[1] : "18_094.jpg";
        String itpPath = args.length > 2 ? args[2] : "Untitled.itp";
        int iterations = args.length > 3 ? Integer.parseInt(args[3]) : 30;

        Mat mat = Imgcodecs.imread(imagePath, Imgcodecs.IMREAD_COLOR);
        if (mat.empty()) {
            throw new IllegalArgumentException("cannot read image: " + imagePath);
        }
        Line2Para.Image image = Line2Para.Image.fromMat(mat);
        mat.release();
        List<int[]> boxes = Demo.readBoxes(Paths.get(itpPath),
                Paths.get(imagePath).getFileName().toString());
        int[][] rects = boxes.toArray(new int[0][]);

        long t0 = System.nanoTime();
        try (Line2Para line2Para = new Line2Para(modelPath)) {
            System.out.printf("model load: %.1f ms%n", (System.nanoTime() - t0) / 1e6);
            System.out.println();
            System.out.println("case               boxes  pairs  feature  infer  decode  balloon  annotation  layout  total  p95");

            bench(line2Para, image, rects, "sample", 20, iterations);
            for (int n : new int[]{100, 300, 600}) {
                int[][] synthetic = synthetic(image.width, image.height, n);
                bench(line2Para, image, synthetic, "grid-" + n, 10, Math.max(20, iterations / 2));
            }
        }
        System.out.printf("%njava %s, processors=%d%n",
                System.getProperty("java.version"), Runtime.getRuntime().availableProcessors());
    }

    private static void bench(Line2Para line2Para, Line2Para.Image image, int[][] rects,
                              String label, int warmup, int iterations) throws Exception {
        for (int i = 0; i < warmup; i++) {
            line2Para.groupDetailed(image, rects);
        }
        double[] feature = new double[iterations];
        double[] inference = new double[iterations];
        double[] decode = new double[iterations];
        double[] balloon = new double[iterations];
        double[] annotation = new double[iterations];
        double[] layout = new double[iterations];
        double[] total = new double[iterations];
        int pairs = 0;
        for (int i = 0; i < iterations; i++) {
            Line2Para.Result result = line2Para.groupDetailed(image, rects);
            feature[i] = result.featureMillis();
            inference[i] = result.inferenceMillis();
            decode[i] = result.decodeMillis();
            balloon[i] = result.balloonMillis();
            annotation[i] = result.annotationMillis();
            layout[i] = result.layoutMillis();
            total[i] = result.totalMillis();
            pairs = result.candidateCount;
        }
        System.out.printf("%-18s %5d %6d %7.2f %6.2f %7.2f %8.2f %10.2f %7.2f %6.2f %6.2f%n",
                label, rects.length, pairs, average(feature), average(inference),
                average(decode), average(balloon), average(annotation), average(layout),
                average(total), percentile(total, 95));
    }

    private static int[][] synthetic(int width, int height, int count) {
        int boxWidth = 24;
        int boxHeight = 30;
        int stepX = 32;
        int stepY = 38;
        int margin = 10;
        int columns = (width - margin - 1) / stepX + 1;
        int[][] rects = new int[count][4];
        for (int i = 0; i < count; i++) {
            int column = i % columns;
            int row = i / columns;
            rects[i][0] = margin + column * stepX;
            rects[i][1] = margin + row * stepY;
            rects[i][2] = boxWidth;
            rects[i][3] = boxHeight;
        }
        return rects;
    }

    private static double average(double[] values) {
        double sum = 0.0;
        for (double value : values) {
            sum += value;
        }
        return sum / values.length;
    }

    private static double percentile(double[] values, int percentile) {
        double[] sorted = values.clone();
        Arrays.sort(sorted);
        int index = (int) Math.ceil(sorted.length * percentile / 100.0) - 1;
        return sorted[Math.max(0, Math.min(index, sorted.length - 1))];
    }

    private Benchmark() {
    }
}
