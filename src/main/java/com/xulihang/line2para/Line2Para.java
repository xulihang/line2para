package com.xulihang.line2para;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import org.opencv.core.Mat;
import org.opencv.core.Rect;
import org.opencv.imgproc.Imgproc;

import java.nio.FloatBuffer;
import java.nio.LongBuffer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Paragraph grouping for OCR line boxes using the line2para ONNX model.
 *
 * <p>The model is an edge classifier: every line box becomes a node and nearby
 * boxes become candidate pairs. Five tensors ({@code node_features},
 * {@code pair_index}, {@code geometry}, {@code style}, {@code layout}) are fed to
 * ONNX Runtime, and the returned per-pair logits are decoded with the model's
 * signed partition policy (threshold 1.625, veto -0.5, support -0.65) into
 * paragraphs. No OCR text is used — the decision is based on geometry and the
 * pixels inside each line box.
 *
 * <p>Input coordinates are expected in the original image's pixel space, and the
 * image must be the same source raster.
 */
public final class Line2Para implements AutoCloseable {

    private static final String INPUT_NODES = "node_features";
    private static final String INPUT_PAIRS = "pair_index";
    private static final String INPUT_GEOMETRY = "geometry";
    private static final String INPUT_STYLE = "style";
    private static final String INPUT_LAYOUT = "layout";
    private static final String OUTPUT_LOGITS = "logits";

    private final OrtEnvironment env;
    private final OrtSession session;
    private final AtomicBoolean closed = new AtomicBoolean(false);
    private boolean balloonSplit = true;
    private boolean annotationSplit = true;
    private boolean layoutMerge = true;
    private boolean colorStyle = true;
    private boolean styleEnabled = true;

    /** Load the paragraph model from disk. */
    public Line2Para(String modelPath) throws OrtException {
        this(modelPath, null);
    }

    /** Load the paragraph model from memory (Android assets and the like). */
    public Line2Para(byte[] modelBytes) throws OrtException {
        this(null, modelBytes);
    }

    private Line2Para(String modelPath, byte[] modelBytes) throws OrtException {
        env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL);
        session = modelBytes != null
                ? env.createSession(modelBytes, options)
                : env.createSession(modelPath, options);
    }

    /**
     * Group line boxes. {@code rects[i]} is {@code {x, y, width, height}} in
     * source-image pixels; the returned groups contain original indices in
     * reading order.
     */
    public List<List<Integer>> group(Image image, int[][] rects) throws OrtException {
        return groupDetailed(image, rectsToQuads(rects)).groups;
    }

    /**
     * Group arbitrary quadrilaterals. {@code quads[i]} has four {@code {x, y}}
     * points in source-image pixels, in any winding order.
     */
    public List<List<Integer>> group(Image image, double[][][] quads) throws OrtException {
        return groupDetailed(image, quads).groups;
    }

    /** Convenience overload for OpenCV callers. */
    public List<List<Integer>> group(Mat mat, List<Rect> rects) throws OrtException {
        int[][] boxes = new int[rects.size()][4];
        for (int i = 0; i < rects.size(); i++) {
            Rect rect = rects.get(i);
            boxes[i][0] = rect.x;
            boxes[i][1] = rect.y;
            boxes[i][2] = rect.width;
            boxes[i][3] = rect.height;
        }
        return group(Image.fromMat(mat), boxes);
    }

    /** Group and also return the raw edge logits for diagnostics. */
    public Result groupDetailed(Image image, int[][] rects) throws OrtException {
        return groupDetailed(image, rectsToQuads(rects));
    }

    /** Group and also return the raw edge logits for diagnostics. */
    public Result groupDetailed(Image image, double[][][] quads) throws OrtException {
        if (closed.get()) {
            throw new IllegalStateException("Line2Para is closed");
        }
        long t0 = System.nanoTime();
        PageFeatures.Page page = PageFeatures.prepare(image, quads);
        long t1 = System.nanoTime();
        float[] logits = score(page);
        long t2 = System.nanoTime();
        List<List<Integer>> groups = Decoder.decode(page, logits);
        long t3 = System.nanoTime();
        boolean multiLine = hasMultiLineGroup(groups);
        int[] balloonLabels = new int[0];
        long balloonNanos = 0;
        long annotationNanos = 0;
        long layoutNanos = 0;
        boolean labelsComputed = false;
        if (balloonSplit && multiLine) {
            long balloonStart = System.nanoTime();
            balloonLabels = BalloonSplit.labels(image, page.quads);
            groups = BalloonSplit.split(groups, page.pairs, logits, balloonLabels);
            balloonNanos = System.nanoTime() - balloonStart;
            labelsComputed = true;
        }
        if (annotationSplit && hasMultiLineGroup(groups)) {
            long annotationStart = System.nanoTime();
            groups = AnnotationSplit.split(page, groups);
            annotationNanos = System.nanoTime() - annotationStart;
        }
        if (labelsComputed && layoutMerge && trustedFraction(balloonLabels) < 0.25) {
            long layoutStart = System.nanoTime();
            groups = LayoutMerge.merge(image, page, groups);
            layoutNanos = System.nanoTime() - layoutStart;
        }
        return new Result(groups, logits, page.pairs, balloonLabels,
                t1 - t0, t2 - t1, t3 - t2, balloonNanos, annotationNanos, layoutNanos);
    }

    private static double trustedFraction(int[] labels) {
        if (labels.length == 0) {
            return 1.0;
        }
        int trusted = 0;
        for (int label : labels) {
            if (label >= 0) {
                trusted++;
            }
        }
        return trusted / (double) labels.length;
    }

    /**
     * Enable or disable the non-balloon layout fallback (enabled by default).
     * It only runs when no line has a trusted bubble-interior label, and merges
     * adjacent groups with a small gap and matching text colour.
     */
    public void setLayoutMergeEnabled(boolean enabled) {
        this.layoutMerge = enabled;
    }

    public boolean isLayoutMergeEnabled() {
        return layoutMerge;
    }

    /** Enable or disable the marginal-annotation split (enabled by default). */
    public void setAnnotationSplitEnabled(boolean enabled) {
        this.annotationSplit = enabled;
    }

    public boolean isAnnotationSplitEnabled() {
        return annotationSplit;
    }

    private static boolean hasMultiLineGroup(List<List<Integer>> groups) {
        for (List<Integer> group : groups) {
            if (group.size() > 1) {
                return true;
            }
        }
        return false;
    }

    /**
     * Enable or disable the speech-balloon boundary refinement (enabled by
     * default). When disabled, only the ONNX model's signed partition decides
     * the groups.
     */
    public void setBalloonSplitEnabled(boolean enabled) {
        this.balloonSplit = enabled;
    }

    public boolean isBalloonSplitEnabled() {
        return balloonSplit;
    }

    /**
     * Experimental switch for coloured pages. When disabled, the two colour
     * difference columns of the style input are zeroed so background colour
     * changes across the artwork no longer look like evidence for separate
     * bubbles. Enabled by default, matching the reference features.
     */
    public void setColorStyleEnabled(boolean enabled) {
        this.colorStyle = enabled;
    }

    public boolean isColorStyleEnabled() {
        return colorStyle;
    }

    /**
     * Diagnostic switch that zeroes the whole style input. With style disabled
     * the scorer sees geometry and layout only (node brightness remains in the
     * node features). Useful for isolating how much appearance drives a
     * grouping decision.
     */
    public void setStyleEnabled(boolean enabled) {
        this.styleEnabled = enabled;
    }

    public boolean isStyleEnabled() {
        return styleEnabled;
    }

    private float[] score(PageFeatures.Page page) throws OrtException {
        int nodes = page.quads.length;
        int edges = page.pairs.length;
        if (edges == 0) {
            return new float[0];
        }

        float[] nodeFlat = new float[nodes * PageFeatures.NODE_INPUT];
        for (int i = 0; i < nodes; i++) {
            for (int k = 0; k < PageFeatures.NODE_INPUT; k++) {
                nodeFlat[i * PageFeatures.NODE_INPUT + k] = (float) page.nodes[i][k];
            }
        }
        long[] pairFlat = new long[2 * edges];
        for (int e = 0; e < edges; e++) {
            pairFlat[e] = page.pairs[e][0];
            pairFlat[edges + e] = page.pairs[e][1];
        }
        float[] geometryFlat = new float[edges * 2 * 12];
        for (int e = 0; e < edges; e++) {
            for (int d = 0; d < 2; d++) {
                for (int k = 0; k < 12; k++) {
                    geometryFlat[(e * 2 + d) * 12 + k] = (float) page.geometry[e][d][k];
                }
            }
        }
        float[] styleFlat = new float[edges * 6];
        for (int e = 0; e < edges; e++) {
            for (int k = 0; k < 6; k++) {
                float value = (float) page.style[e][k];
                if (!styleEnabled || (!colorStyle && (k == 0 || k == 1))) {
                    value = 0.0f;
                }
                styleFlat[e * 6 + k] = value;
            }
        }
        float[] layoutFlat = new float[edges * 7];
        for (int e = 0; e < edges; e++) {
            for (int k = 0; k < 7; k++) {
                layoutFlat[e * 7 + k] = (float) page.layout[e][k];
            }
        }

        try (OnnxTensor nodeTensor = OnnxTensor.createTensor(
                env, FloatBuffer.wrap(nodeFlat), new long[]{nodes, PageFeatures.NODE_INPUT});
             OnnxTensor pairTensor = OnnxTensor.createTensor(
                     env, LongBuffer.wrap(pairFlat), new long[]{2, edges});
             OnnxTensor geometryTensor = OnnxTensor.createTensor(
                     env, FloatBuffer.wrap(geometryFlat), new long[]{edges, 2, 12});
             OnnxTensor styleTensor = OnnxTensor.createTensor(
                     env, FloatBuffer.wrap(styleFlat), new long[]{edges, 6});
             OnnxTensor layoutTensor = OnnxTensor.createTensor(
                     env, FloatBuffer.wrap(layoutFlat), new long[]{edges, 7})) {
            Map<String, OnnxTensor> feed = new HashMap<>();
            feed.put(INPUT_NODES, nodeTensor);
            feed.put(INPUT_PAIRS, pairTensor);
            feed.put(INPUT_GEOMETRY, geometryTensor);
            feed.put(INPUT_STYLE, styleTensor);
            feed.put(INPUT_LAYOUT, layoutTensor);
            try (OrtSession.Result result = session.run(feed)) {
                return ((float[]) result.get(OUTPUT_LOGITS).orElseThrow().getValue()).clone();
            }
        }
    }

    private static double[][][] rectsToQuads(int[][] rects) {
        double[][][] quads = new double[rects.length][4][2];
        for (int i = 0; i < rects.length; i++) {
            double x = rects[i][0];
            double y = rects[i][1];
            double w = rects[i][2];
            double h = rects[i][3];
            quads[i][0][0] = x;
            quads[i][0][1] = y;
            quads[i][1][0] = x + w;
            quads[i][1][1] = y;
            quads[i][2][0] = x + w;
            quads[i][2][1] = y + h;
            quads[i][3][0] = x;
            quads[i][3][1] = y + h;
        }
        return quads;
    }

    @Override
    public void close() {
        if (!closed.getAndSet(true)) {
            try {
                session.close();
            } catch (OrtException ignored) {
                // Best-effort cleanup.
            }
        }
    }

    /** Grouping result with the raw per-candidate logits. */
    public static final class Result {
        public final List<List<Integer>> groups;
        public final float[] logits;
        public final int[][] pairs;
        /** Trusted bubble-interior label per line, or -1 when unknown. */
        public final int[] balloonLabels;
        public final int candidateCount;
        public final long featureNanos;
        public final long inferenceNanos;
        public final long decodeNanos;
        public final long balloonNanos;
        public final long annotationNanos;
        public final long layoutNanos;

        Result(List<List<Integer>> groups, float[] logits, int[][] pairs, int[] balloonLabels,
               long featureNanos, long inferenceNanos, long decodeNanos, long balloonNanos,
               long annotationNanos, long layoutNanos) {
            this.groups = groups;
            this.logits = logits;
            this.pairs = pairs;
            this.balloonLabels = balloonLabels;
            this.candidateCount = pairs.length;
            this.featureNanos = featureNanos;
            this.inferenceNanos = inferenceNanos;
            this.decodeNanos = decodeNanos;
            this.balloonNanos = balloonNanos;
            this.annotationNanos = annotationNanos;
            this.layoutNanos = layoutNanos;
        }

        public double featureMillis() {
            return featureNanos / 1_000_000.0;
        }

        public double inferenceMillis() {
            return inferenceNanos / 1_000_000.0;
        }

        public double decodeMillis() {
            return decodeNanos / 1_000_000.0;
        }

        public double balloonMillis() {
            return balloonNanos / 1_000_000.0;
        }

        public double annotationMillis() {
            return annotationNanos / 1_000_000.0;
        }

        public double layoutMillis() {
            return layoutNanos / 1_000_000.0;
        }

        public double totalMillis() {
            return (featureNanos + inferenceNanos + decodeNanos + balloonNanos
                    + annotationNanos + layoutNanos) / 1_000_000.0;
        }
    }

    /**
     * Planar 8-bit BGR source image. The array is {@code width * height * 3}
     * bytes in row-major BGR order, matching OpenCV's default color layout.
     */
    public static final class Image {
        public final int width;
        public final int height;
        public final byte[] bgr;

        public Image(int width, int height, byte[] bgr) {
            if (width <= 0 || height <= 0) {
                throw new IllegalArgumentException("image dimensions must be positive");
            }
            if (bgr.length != width * height * 3) {
                throw new IllegalArgumentException("expected width * height * 3 BGR bytes");
            }
            this.width = width;
            this.height = height;
            this.bgr = bgr;
        }

        int channel(int x, int y, int c) {
            return bgr[(y * width + x) * 3 + c] & 0xFF;
        }

        /** Copy an OpenCV Mat into a tightly packed BGR buffer, converting if needed. */
        public static Image fromMat(Mat mat) {
            Mat source = mat;
            Mat converted = null;
            if (mat.channels() == 1) {
                converted = new Mat();
                Imgproc.cvtColor(mat, converted, Imgproc.COLOR_GRAY2BGR);
            } else if (mat.channels() == 4) {
                converted = new Mat();
                Imgproc.cvtColor(mat, converted, Imgproc.COLOR_BGRA2BGR);
            } else if (mat.channels() != 3) {
                throw new IllegalArgumentException("unsupported channel count: " + mat.channels());
            }
            if (converted != null) {
                source = converted;
            }
            byte[] data = new byte[source.rows() * source.cols() * 3];
            source.get(0, 0, data);
            if (converted != null) {
                converted.release();
            }
            return new Image(source.cols(), source.rows(), data);
        }
    }
}
