package com.xulihang.line2para;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import nu.pattern.OpenCV;
import org.opencv.core.Mat;
import org.opencv.core.Point;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgcodecs.Imgcodecs;
import org.opencv.imgproc.Imgproc;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;

/**
 * Runs line2para on an ImageTrans project (.itp) and its source image.
 *
 * <pre>
 *   java com.xulihang.line2para.Demo [model.onnx] [image.jpg] [project.itp]
 * </pre>
 */
public final class Demo {

    public static void main(String[] args) throws Exception {
        String modelPath = args.length > 0
                ? args[0] : "line2para_1_2-epoch12-signed-1.625.onnx";
        String imagePath = args.length > 1 ? args[1] : "18_094.jpg";
        String itpPath = args.length > 2 ? args[2] : "Untitled.itp";
        String outputPath = args.length > 3 ? args[3] : "line2para_result.png";

        OpenCV.loadLocally();

        String imageName = Paths.get(imagePath).getFileName().toString();
        List<int[]> boxes = readBoxes(Paths.get(itpPath), imageName);
        int[][] rects = boxes.toArray(new int[0][]);

        Mat mat = Imgcodecs.imread(imagePath, Imgcodecs.IMREAD_COLOR);
        if (mat.empty()) {
            throw new IllegalArgumentException("cannot read image: " + imagePath);
        }
        Line2Para.Image image = Line2Para.Image.fromMat(mat);

        try (Line2Para line2Para = new Line2Para(modelPath)) {
            if (args.length > 4) {
                for (String option : args[4].split(",")) {
                    if (option.equalsIgnoreCase("raw")) {
                        line2Para.setBalloonSplitEnabled(false);
                    } else if (option.equalsIgnoreCase("nocolor")) {
                        line2Para.setColorStyleEnabled(false);
                    } else if (option.equalsIgnoreCase("nostyle")) {
                        line2Para.setStyleEnabled(false);
                    } else if (option.equalsIgnoreCase("nolayout")) {
                        line2Para.setLayoutMergeEnabled(false);
                    } else if (option.equalsIgnoreCase("noannot")) {
                        line2Para.setAnnotationSplitEnabled(false);
                    }
                }
            }
            Line2Para.Result result = line2Para.groupDetailed(image, rects);
            System.out.printf("image=%dx%d boxes=%d candidates=%d%n",
                    image.width, image.height, rects.length, result.candidateCount);
            System.out.printf("time: feature=%.2fms inference=%.2fms decode=%.2fms "
                            + "balloon=%.2fms annotation=%.2fms layout=%.2fms total=%.2fms%n",
                    result.featureMillis(), result.inferenceMillis(),
                    result.decodeMillis(), result.balloonMillis(),
                    result.annotationMillis(), result.layoutMillis(),
                    result.totalMillis());
            System.out.println("logits=" + formatLogits(result.logits));
            for (int g = 0; g < result.groups.size(); g++) {
                System.out.println("paragraph " + (g + 1) + ": " + result.groups.get(g));
                for (int index : result.groups.get(g)) {
                    int[] box = rects[index];
                    System.out.printf("  %d: x=%d y=%d w=%d h=%d%n",
                            index, box[0], box[1], box[2], box[3]);
                }
            }
            Mat visualization = visualize(mat, rects, result.groups);
            Imgcodecs.imwrite(outputPath, visualization);
            visualization.release();
            System.out.println("visualization: " + outputPath);
        }
        mat.release();
    }

    private static final Scalar[] COLORS = {
            new Scalar(0, 0, 255),      // red
            new Scalar(0, 200, 0),      // green
            new Scalar(255, 0, 0),      // blue
            new Scalar(0, 165, 255),    // orange
            new Scalar(255, 0, 255),    // magenta
            new Scalar(255, 255, 0),    // cyan
            new Scalar(128, 0, 128),    // purple
            new Scalar(0, 128, 255),    // amber
            new Scalar(0, 255, 128),    // spring green
            new Scalar(128, 128, 0),    // teal
    };

    /** Draw each paragraph in one color, scaled 2x for legibility. */
    private static Mat visualize(Mat source, int[][] rects, List<List<Integer>> groups) {
        double scale = 2.0;
        Mat canvas = new Mat();
        Imgproc.resize(source, canvas,
                new Size(source.cols() * scale, source.rows() * scale), 0, 0,
                Imgproc.INTER_LINEAR);
        int[] groupOf = new int[rects.length];
        for (int g = 0; g < groups.size(); g++) {
            for (int index : groups.get(g)) {
                groupOf[index] = g;
            }
        }
        for (int i = 0; i < rects.length; i++) {
            Scalar color = COLORS[groupOf[i] % COLORS.length];
            int x = (int) Math.round(rects[i][0] * scale);
            int y = (int) Math.round(rects[i][1] * scale);
            int w = (int) Math.round(rects[i][2] * scale);
            int h = (int) Math.round(rects[i][3] * scale);
            Imgproc.rectangle(canvas, new Point(x, y), new Point(x + w, y + h),
                    color, 2);
            Imgproc.putText(canvas, "P" + (groupOf[i] + 1), new Point(x, Math.max(y - 6, 14)),
                    Imgproc.FONT_HERSHEY_SIMPLEX, 0.6, color, 2);
        }
        return canvas;
    }

    static List<int[]> readBoxes(Path itp, String imageName) throws Exception {
        JsonObject root = JsonParser.parseString(
                Files.readString(itp, StandardCharsets.UTF_8)).getAsJsonObject();
        JsonObject images = root.getAsJsonObject("images");
        if (!images.has(imageName)) {
            throw new IllegalArgumentException(
                    "project has no entry for " + imageName + ": " + images.keySet());
        }
        JsonArray boxes = images.getAsJsonObject(imageName).getAsJsonArray("boxes");
        List<int[]> result = new ArrayList<>();
        for (int i = 0; i < boxes.size(); i++) {
            JsonObject geometry = boxes.get(i).getAsJsonObject().getAsJsonObject("geometry");
            result.add(new int[]{
                    geometry.get("X").getAsInt(),
                    geometry.get("Y").getAsInt(),
                    geometry.get("width").getAsInt(),
                    geometry.get("height").getAsInt()
            });
        }
        return result;
    }

    private static String formatLogits(float[] logits) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < logits.length; i++) {
            if (i > 0) {
                sb.append(", ");
            }
            sb.append(String.format("%.4f", logits[i]));
        }
        return sb.append(']').toString();
    }

    private Demo() {
    }
}
