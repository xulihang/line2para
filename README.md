# line2para

Java library that groups OCR line boxes into paragraphs with the
`line2para_1_2-epoch12-signed-1.625.onnx` model through ONNX Runtime.

The model is the same one used by [Snow Shot](https://github.com/mg-chao/snow-shot);
the feature extraction and signed partition decoder are Java ports of
[simd-paddle-ocr-rs](https://github.com/mg-chao/simd-paddle-ocr-rs)
(`src/paragraph/*`). No OCR text is used: the decision is based on line geometry
and the pixels inside each line box.

## Model contract

| Input | Shape | Contents |
| --- | --- | --- |
| `node_features` | `N x 3` | `log1p(length / branch-median thickness)`, `thickness / length`, foreground value |
| `pair_index` | `2 x E` | row 0 = first line index, row 1 = second line index |
| `geometry` | `E x 2 x 12` | directed pair geometry for `(a,b)` and `(b,a)` |
| `style` | `E x 6` | color/stroke differences of the pair |
| `layout` | `E x 7` | neighborhood layout statistics |

The single output `logits` has one value per candidate pair. Decoding uses the
model's signed policy: merge at `>= 1.625`, exclude at `<= -0.5` with support
`-0.65`.

## Dependencies

- `com.microsoft.onnxruntime:onnxruntime:1.20.0`
- `org.openpnp:opencv:4.9.0-0` (image loading / `Mat` convenience overloads)
- `com.google.code.gson:gson:2.10.1` (only for the demo's `.itp` reader)

## Usage

```java
Line2Para.Image image = Line2Para.Image.fromMat(mat); // 8-bit BGR
int[][] rects = {
    {381, 744, 18, 125},
    {401, 744, 20, 108}
};

try (Line2Para line2Para = new Line2Para(
        "line2para_1_2-epoch12-signed-1.625.onnx")) {
    List<List<Integer>> paragraphs = line2Para.group(image, rects);
    // e.g. [[1, 0]] — original indices, in reading order
}
```

- `group(Image, int[][])` takes `{x, y, width, height}` rects in source pixels.
- `group(Image, double[][][])` takes arbitrary quadrilaterals (four `{x, y}`
  points each, any winding order).
- `group(Mat, List<Rect>)` is the OpenCV convenience overload.
- `groupDetailed(...)` also exposes the per-candidate logits.
- `new Line2Para(byte[])` loads the model from memory, for Android assets.

Line direction (horizontal rows / vertical columns) is detected automatically,
and the returned order follows the reference reading order.

### Speech-balloon refinement

The model occasionally chains a bubble into an adjacent one when they touch.
By default the library labels each line with the connected light region (bubble
interior) it sits in and refuses the model's merge-strength edges between two
different regions. This splits such over-merges while leaving groups whose lines
share one interior untouched. Disable it if you only want the raw model output:

```java
line2Para.setBalloonSplitEnabled(false);
```

`groupDetailed(...)` exposes the per-line labels (`result.balloonLabels`, `-1`
when unknown) and the refinement time (`result.balloonMillis()`).

### Marginal-annotation split

Horizontal groups are also checked for small side notes such as "小声". A line
is split into its own paragraph when it does not overlap the main text column
horizontally, or when it is the bottom line, clearly shorter than the tallest
line, and separated by a positive gap. Disable it with:

```java
line2Para.setAnnotationSplitEnabled(false);
```

`result.annotationMillis()` reports the split time.

### Colour-heavy pages

The style input includes foreground/background colour differences. On a
coloured CG every column can sit on a different background, which the model can
read as evidence for separate bubbles. The two colour-difference columns can be
neutralised without touching the stroke features:

```java
line2Para.setColorStyleEnabled(false);
```

This is off by default (the reference features are kept); enable the neutral
mode for coloured artwork and leave it on for black-and-white bubbles.

For diagnostics, `line2Para.setStyleEnabled(false)` zeroes the whole style input
(geometry and layout only; node brightness remains). It can show how much a
grouping decision depends on appearance.

### Non-balloon text blocks

When no line has a trusted bubble-interior label, the page is treated as a
balloonless text block (caption, narration, coloured CG). In that case adjacent
model groups are merged when their gap is small relative to the line thickness
and their text colours match; a wide gap or a colour change starts a new
paragraph. This fixes model fragmentation on continuous column text while
leaving balloon pages untouched.

```java
line2Para.setLayoutMergeEnabled(false); // disable the fallback
```

`result.layoutMillis()` reports the fallback time.

## Demo

`Demo` reads an ImageTrans project (`.itp`), runs the bundled sample image, and
prints the paragraphs it finds:

```powershell
mvn -q -DskipTests package
mvn -q dependency:build-classpath "-Dmdep.outputFile=target\cp.txt"
$cp = "target\classes;" + (Get-Content target\cp.txt)
java -cp $cp com.xulihang.line2para.Demo `
  line2para_1_2-epoch12-signed-1.625.onnx 18_094.jpg Untitled.itp
```

An optional fifth argument accepts comma-separated flags: `raw` skips the
speech-balloon refinement, `nocolor` neutralises the colour-difference style
columns, `nostyle` zeroes the whole style input, `nolayout` disables the
non-balloon fallback, `noannot` disables the marginal-annotation split
(`raw,nocolor` etc. combine).

Output on the bundled sample starts with:

```
image=707x1100 boxes=17 candidates=72
paragraph 1: [15]
paragraph 2: [7, 10, 12, 8, 13]
...
```
