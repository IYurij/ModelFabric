# ModelFabric

ModelFabric is a local machine learning studio for Windows. Use its browser interface to annotate images, review video events or train a model on a CSV. Vision models export with ONNX Runtime verification. Tabular models export with their preprocessing and a standalone NumPy predictor.

| What should the model tell you? | Project type | Starter model |
| --- | --- | --- |
| “Does this bearing have a crack?” Choose one label for the whole image. | Image classification | ResNet-18 or MobileNetV3 Small |
| “Where are the cracks?” Draw a bounding box around each defect. | Object detection | Faster R-CNN ResNet-50 FPN |
| “Which grade applies to this row?” or “What value should I expect?” | Tabular data | Majority class, logistic or linear regression, dense classifier |

For planned features and their acceptance criteria, see the [ModelFabric Roadmap](ROADMAP.md).

## Start the studio

Install Git, 64-bit Python 3.13, Node.js 22.12 or later with npm, and FFmpeg with ffprobe on your PATH. For a first CPU run, open PowerShell and run the following commands.

```powershell
git clone https://github.com/IYurij/ModelFabric.git
cd ModelFabric
.\Start-ModelFabric.ps1 -CpuOnly
```

Open **http://127.0.0.1:8790**. Use `-Port 8791` for a different port. If the local PowerShell execution policy blocks the script, run `powershell -ExecutionPolicy Bypass -File .\Start-ModelFabric.ps1` for that process.

The launcher creates a virtual environment, installs pinned dependencies and builds the interface. To train on a compatible NVIDIA GPU, launch with `.\Start-ModelFabric.ps1`. For NVIDIA GPUs, the launcher selects the CUDA 12.6 build (including RTX 4060 Ti) or CUDA 13.0 for Blackwell GPUs such as the RTX 50 series. For CUDA 13.0 on Windows, use NVIDIA driver 580.88 or newer. Initial setup and the first pretrained-weight download need an internet connection. Use the same launch command on subsequent runs to reuse the installed dependencies and cached weights.

The bearing examples are generated locally. By default, training uses Torchvision starter weights. Those weights can have terms specific to their training datasets. [Torchvision model and weight documentation](https://docs.pytorch.org/vision/stable/models.html#general-information-on-pre-trained-weights)

## Try annotation

On the workspace page, the **Bearing inspection** example offers two exercises. **Label images** opens a classification project. Choose **Pass** or **Crack** for the whole image. **Draw boxes** opens an object detection project. Drag around the visible crack and adjust the corners. For a clean bearing, select **Confirm this image contains no objects**.

Each example contains 28 annotated references and two practice images. **Annotate images** opens the next unfinished image in the queue. Use **Save & next** (Ctrl+Enter) to save and advance, or **Skip** to leave it for later. The progress count excludes images marked **Exclude from dataset**.

On either practice image, choose **Check my annotation** to compare your draft with the generated reference. A dashed blue outline shows where the crack is. You can move, resize or delete your own boxes and check again before saving.

Open **Browse images** to see up to 48 thumbnails per page. Search by filename and combine the status and class filters. Open a thumbnail to edit it, then use **Save & return** to go back to the same page and selection. The browser tab remembers this grid for each project. **Edit annotation** beneath an evaluation image still opens that particular source image. Completed experiments keep their original data.

## Work with your own dataset

1. Select **New project**. Choose the task, enter your class names, describe the decision and set measurable success criteria. Object detection handles the background class automatically.
2. In **Capture conditions**, import images or video. Save individual frames or extract a series at a chosen interval. Compare two images at a shared zoom and record observations about lighting, angle and feature visibility.
3. In **Annotate images**, label images or draw boxes. Classification accepts a parent folder with one subfolder per class. Detection accepts COCO JSON with images, categories and annotations. COCO boxes use pixel coordinates in [x, y, width, height] format. Define the matching class names first.
4. Group images of the same object or scene together. Frames from a video share its source group. The splitter targets 70/15/15 for training, validation and testing while keeping groups together. Review the actual split sizes and class coverage before training.
5. In **Training**, choose the number of epochs and device. Track loss and validation performance. The best checkpoint is selected by accuracy for classification or mAP for detection. Training continues in a separate process when you close the tab. One compute job runs at a time.
6. In **Evaluate & export**, inspect the confusion matrix or detection overlays. Tune the detector threshold on validation data, then lock settings for the test set. After ONNX Runtime verification, download the ZIP containing PyTorch weights, the ONNX model, class names, preprocessing metadata, metrics and a standalone HTML report.

## Fine-tune a classifier offline

Save the official weights before going offline. In a classification project, open **Training → Training settings**, choose the matching architecture, then select **Starting weights → Import a local weights file…**. Use a 1,000-class Torchvision state dictionary. [ResNet-18 weights](https://download.pytorch.org/models/resnet18-f37072fd.pth) · [MobileNetV3 Small weights](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth)

ModelFabric checks the file and saves a project copy. The selected filename and SHA-256 identify that copy. When you reopen the project, select it again under **Starting weights**. Training reuses its backbone and creates a fresh output layer for your project classes. **Try an image**, validation and ONNX export use the experiment’s best checkpoint. The results and export identify the imported file by name and checksum.

### Reuse and compare classifiers

Select an experiment in **Project experiments** and choose **Start from this run** to initialize a new experiment from its best checkpoint. **Layers to train** lets you update the full network or just the final output layer. The trained output layer is reused when the class names and order match. If they differ, confirm **Use a new output layer for the project classes** before training.

To move a classifier to another installation, import its exported ZIP under **Starting weights** in a classification project. **Try an image** uses the bundled class order and preprocessing immediately, even before labeling data in the destination project.

After two runs on the same dataset snapshot, open **Compare experiments** in Training. Compare accuracy, starting weights and training time. Choose a validation image with differing predictions to see both labels beside the original. Older runs show training time as **Not recorded**.

## Build a custom image classifier

In a classification project, open **Training → Training settings** and select **Custom CNN**. Start with **Copy small CNN template**, or choose **Start empty** and add blocks in order. The template applies a convolution, ReLU and max pooling, then flattens the result and assigns one score per project class. Edit **Filters** to see how the shapes and parameter count change. A final **Dense** block with **Project classes** adapts the output to the project's labels.

**Save project template** keeps an editable copy for your next session. Each training run records its own block definition and revision. Open **Saved architecture** in the validation or test results to inspect that revision. Export the run and import its ZIP in another classification project to use the same network and weights.

The editor supports sequential classifiers with up to 64 blocks, 16 million parameters in total and 4 million output values per layer. The fixed input is a 224 × 224 RGB image.

For a ResNet-18 experiment from scratch, select **ResNet-18 → Starting weights → Random initialization**. Once dependencies are installed, this option and the custom CNN work offline. The training seed controls initialization.

## Train an object detector

In an object detection project, open **Training → Training settings**. Under **Architecture**, choose Faster R-CNN with ResNet-50 FPN (default) or the lighter MobileNetV3 Large FPN. Both use Torchvision COCO weights and the same 640 × 640 input. Under **Starting weights**, choose **Import a local weights file…** to use a compatible PyTorch state dictionary for the selected detector. ModelFabric checks the file before training, saves a project copy and replaces the box predictor so it learns your class names and bounding boxes. Background is handled automatically.

Choose **Random initialization** to train the entire detector, including its backbone, from scratch. This works offline after installation, even with an empty weights cache.

To fine-tune an existing detector, select its experiment and choose **Start from this run**. The new experiment starts from its best weights and confidence threshold. Matching class names in the same order preserve the trained class and box predictor. If you append a class, confirm the replacement predictor before starting training.

Under **Layers to train**, choose **Full network** to fine-tune the detector or **Class and box predictor only** to update just the final class scores and box coordinates. Each experiment keeps its own weights, dataset snapshot and history.

Choose **Starting weights → Import a ModelFabric ZIP…** to restore an exported detector. **Try an image** is available immediately and uses the classes and confidence threshold from the archive. You can then train the imported model on the current project.

Choose **Custom Faster R-CNN** to edit a detector from scratch. Adjust the convolution and pooling blocks, anchor sizes in pixels, ROI pooling size and box head width. The editor checks the feature map dimensions and parameter count. **Save project template** keeps the settings for future runs. Each experiment and its exported ZIP retain the exact architecture revision used for training.

Open **Compare experiments** after training two detectors on the same dataset version. Compare validation mAP, missed objects, false detections and inference time. Select a validation image to see both predictions alongside their annotations. For error counts, ModelFabric applies the higher saved confidence threshold to both runs, since older result files omit boxes below their original threshold.

After training, open **Review results → Try an image** and choose a photo. The overlay shows the predicted classes. Expand **Box coordinates** to see each box's confidence and its left, top, right and bottom edges in pixels on the original photo.

## Analyze a whole video

In **Evaluate & export**, select a trained experiment and open **Analyze a whole video**. Select an existing project video or use **Choose video file**, then **Analyze video**. The worker uses the saved checkpoint, class order and validated confidence threshold. You can close the browser while it runs.

Choose a **Saved analysis** to play the frames at their source timing, step one frame at a time or jump to a time in seconds from the first frame. Playback uses silent frame previews. The classifier shows a label and score for each frame. The detector draws boxes in original-frame coordinates and assigns track IDs within each shot. Tracking uses box overlap and motion. Sharp changes in the image can start a new shot, and prolonged occlusion or crossings can break a track.

**Cancel analysis** keeps the processed portion available for review. Frame timestamps, predictions, track IDs and progress are stored in the local SQLite database. Preview images are streamed to disk under `workspace/video-analyses`. Analysis leaves the training split and model evaluation scores intact.

## Recognize and record events

Open **Events** in a project and choose **New scenario**. Start with **Parcel template**, **School bus template**, or a blank rule. Map each participant role to a project class. Two roles can use the same class. Add action steps in order and use **While** to require states on the same or another participant. Set durations and delays in seconds. Save the scenario.

1. Choose a **Source video** or **Add video**. For a first trial, use **Manual tracks**. Give each physical object a distinct track ID, draw its box on an evidence frame, then mark actions at the playhead and states over intervals. A state applies from its start up to its end. Mark an obscured interval **unknown** to send a possible match for review.
2. Choose **Try timeline marks**. Inspect a candidate or an incomplete sequence. Select a trace step to seek to its source frame. **Observation timeline** lets you compare the marked and computed intervals on the video clock. Change the rule and try again. **Saved trial** reopens the rule, track bindings and evidence from that revision.
3. For automatic observations, first complete **Analyze a whole video** using an object detector. Select its run under **Object tracks**. For a fixed camera, drag a directed line across the monitored lane or configure the maximum motion in pixels and stationary duration. To recognize a visual state, send labeled participant crops from development recordings to a classification project, train the classifier, then select its run, active label, obscured label and confidence threshold in the rule. **Run connected sources** uses these settings. Detector track IDs apply to a particular analysis. Use those IDs when marking its reference events.
4. To collect plate evidence, select the passing vehicle role and its plate class. The detector must recognize both classes. ModelFabric takes up to five plate crops within half a second of the action, associates each with a single vehicle and reads it using a locally installed Windows OCR language. Two agreeing readings and no conflicting reading are required. Unreadable or ambiguous plates stay in the review queue. The reader compares uppercase Latin letters and digits.
5. Use **Play event with context** to inspect the approach and departure. Confirm or reject the candidate and correct the plate if needed. **Download event record** exports a ZIP with the prediction, review, rule revision, model run IDs, source frames, plate crops and links that reopen the evidence in this local workspace.
6. Under **Source recording and evaluation split**, group clips from the same recording and reserve independent recordings as **Held out**. Mark expected intervals and readable plates under **Reference events**, then confirm the reference list is complete, including clips with zero expected events. **Compare this clip** opens misses and false alarms. **Evaluate held-out recordings** uses the most recent connected trial for each clip on the current rule revision. It matches each final action to at most one reference on the same track within your time tolerance and reports precision, recall, mean absolute timing error and correct readings among all readable references. Scores use the original predictions, including uncertain candidates. Known recordings used to fit or select a local checkpoint are excluded.

## Train on tabular data

1. In **New project**, choose **Predict a value from a row**. Pick a UTF-8, comma-separated CSV with unique column names. Review its headers and sample rows, then select **Import CSV**. A malformed record is reported by its source line.
2. Select a class label or numeric target and the numeric input features in the order you want to export them. For regression you can enter the target unit. If several rows describe the same batch, person or recording, select its group column. **Save columns & view split** shows the actual sizes. The split targets 70/15/15 using seed 42 and needs at least three independent rows or groups. Means and standard deviations come from the training rows. A constant feature uses a scale of one.
3. For class labels, try **Majority class** and **Logistic regression** first. The baseline picks the most frequent training label, breaking ties alphabetically. For a numeric target, choose **Linear regression** and inspect the mean absolute error in the target's units. Training runs locally on CPU in a separate process.
4. To explore nonlinear classification, import the [XOR example CSV](public/examples/tabular-xor.csv). Choose `label` as the target, `left` and `right` as inputs and `batch` as the group. Train logistic regression, then select **Dense network** and train the Dense → ReLU → Dense template. In **Results**, select the logistic run under **Compare on the same rows** to see which predictions changed.
5. Compare runs on validation data. Once you have chosen a model, use **Evaluate held-out test** for the final score. **Try a row** accepts raw feature values. **Export pipeline ZIP** includes ordered feature names, normalization, the fitted model and `predict.py`. With NumPy installed, pass one JSON object on standard input. For the XOR example in PowerShell, run `'{"left":1,"right":0}' | python predict.py` from the unpacked directory.

Imported CSV files are stored by content hash under `workspace/tables`. Each run retains its dataset revision, target, feature order and split assignments after later imports.

## Program weights with WSP and iWSP

From **Workspace**, expand **Weight programming examples** and open **One weight and a bias**. Choose **Save programmed model**, enter `5` in **Try a row**, and check that the prediction is `13`. The saved model computes `2x + 3` with zero optimizer steps. For your own CSV, select **Program weights (WSP / iWSP)** under **Training → Algorithm**.

| Example | What to try |
| --- | --- |
| XOR with two layers | Inspect or import the JSON program. Two signed differences, a ReLU and two output scores distinguish equal from unequal inputs. Try all four binary pairs. |
| Directional stripe filters | Save the model and select **Inspect row**. Compare the mean absolute horizontal and vertical edge responses. Disable one response and inspect both score vectors. Ties select the first class. **Evaluate held-out test** includes rotated, noisy images labeled by their original orientation. **Try a stripe image** accepts a local photo. |
| Iris species comparison | Save the supplied petal-length rule. Train logistic regression and the dense network on the same project. Open **Compare all methods on this split** for absolute scores, optimizer steps, time and example errors. Inspect a row and disable **Petal length in cm** to test the rule's dependence on that feature. |

Weight programs operate on raw features in their displayed order. A `Dense` layer holds a weight matrix with one row per input, a bias per output and optional unique output names. A `ReLU` layer replaces negative values with zero. The editor accepts up to 12 layers and 4,096 scalar parameters. A shape error identifies the layer to correct. **Export pipeline ZIP** includes the original program, weight provenance, fitted weights, NumPy predictor and ONNX graph checked against reference scores in ONNX Runtime. The included `ONNX.txt` describes the input and output tensors.

**Local model proposals** connects to an installed Ollama model on `127.0.0.1:11434`. Choose **Find local models**, start a session with a budget of one to three requests, then request a proposal. Inspect its layers and validation score before accepting it. A revision receives the preceding valid program and up to eight validation errors. The session retains failed requests, weight changes and corrected or newly incorrect rows. Select a candidate on validation, accept it, and reopen its experiment for offline inference. The held-out labels stay outside the prompt.

**Compare starting weights** in the saved WSP result launches either programmed or random initialization. Return to the same source experiment to run the other arm with the same epoch count. Both use raw inputs, identical layer shapes, Adam with learning rate 0.03 and the same minibatch order. The original experiment keeps its weights.

In a local CPU check on Iris, logistic regression, the dense network and the programmed rule each classified 23/23 validation and 22/22 held-out rows correctly. The two learned models used 160 optimizer steps each and the rule used zero. After 20 matched fine-tuning steps, the programmed initialization reached 21/23 validation and 22/22 test, and the random initialization reached 11/23 and 5/22. These counts describe one split and seed. The bundled CSV adds English column headers to Fisher's `iris.data`; the four measurements are in centimetres. [Iris dataset, R. A. Fisher (1936), UCI](https://doi.org/10.24432/C56C76) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

On that same Iris split, three proposals from local `inkling-2-mini:latest` scored 8/23, 11/23 and 11/23 on validation. The second proposal corrected 11 rows and introduced 8 new mistakes. Selected on validation, it classified 5/22 held-out rows correctly. Generating and checking all three candidates took about 26 seconds on the test machine. To run this comparison with your installed model, use `.\.venv\Scripts\python tests\wsp_ollama.py <installed-local-model> iris`.

## Storage and metrics

**Train first model** starts a five-pass experiment with automatic device selection and shuffle seed 42. Open **Training settings** to change these values. If the dataset is incomplete, follow the action beside its readiness message.

**Review results** opens that experiment’s saved predictions. The summary names the evaluation set and the number of images. Select a class mix-up, a miss or a false alarm to inspect the relevant photos. After changing a detector’s threshold, run validation to compare the counts on the same images. **Try an image** runs the saved checkpoint on a separate photo before or after export. Trial photos are processed locally and do not enter the dataset or evaluation scores.

SQLite metadata lives in `workspace`, media in `workspace/media` and experiment snapshots, logs and models in `workspace/runs`. Set `MODELFABRIC_DATA` to use another directory. Datasets stay on your computer.

Inference time is the mean for one image after three warm-up calls, excluding disk I/O and preprocessing. Detector mAP uses IoU thresholds from 0.50 to 0.95 in steps of 0.05 with 101 recall points. Threshold-specific counts and error examples use IoU 0.50. A dash indicates insufficient data. All-class precision, recall and F1 goals use macro averages.

Classification ONNX input is a normalized RGB tensor of shape 1×3×224×224. Detection uses 1×3×640×640 RGB with black letterbox padding. See model.json in the bundle for the full contract, class indexing and the inverse coordinate transform.

## Acceptance check

Run `.\.venv\Scripts\python tests\weight_programs.py` for manual weights, XOR, ONNX parity, stripe interventions, proposal revisions and the five Iris runs. It prints timings, validation and held-out counts and example error rows. Run `.\.venv\Scripts\python tests\wsp_ollama.py <installed-local-model>` for three real Ollama proposals and offline replay. With the UI built, Chrome and Python Playwright installed, `python tests\weight_browser.py` checks the interactive workflow in disposable storage.

Run `.\.venv\Scripts\python tests\tabular.py` for CSV validation, group separation, training-only normalization, the ten-row majority baseline, both regressions, XOR and raw-row prediction parity with the extracted pipeline.

Run `.\.venv\Scripts\python tests\event_scenarios.py` on Windows with local OCR available to check the parcel and stop-arm scenarios. The test trains a crop classifier, uses synthetic videos with known detector tracks and checks plate association, review, evidence export and held-out scores.

For the optional browser check, build the UI and run `python tests\event_browser.py <fixture-directory>` with Chrome and Python Playwright installed. Pass the directory printed by the scenario test. The check uses a disposable copy to exercise both templates, drawing, timeline editing, playback and ZIP download.

Run `.\.venv\Scripts\python tests\video_analysis.py` to check variable-rate timestamps, classifier and detector agreement with stills, shot-local tracking, seeking and cancellation in isolated storage.

Run `.\.venv\Scripts\python tests\detector_track.py C:\path\to\fasterrcnn_resnet50_fpn_coco-258fb6c6.pth` with the official Torchvision Faster R-CNN weights. The check imports the file, trains on two project classes, verifies coordinates on a wide photo, then trains a second detector from scratch offline and compares PyTorch and ONNX Runtime on frames with and without detections.

Run `.\.venv\Scripts\python tests\detector_reuse.py` to verify checkpoint reuse and predictor-only updates. Run `.\.venv\Scripts\python tests\detector_models.py` to train and export all three detectors, compare two experiments and restore predictions from the exported ZIP files.

Run `.\.venv\Scripts\python tests\custom_architecture.py` to train on horizontal and vertical stripes, check layer shapes and revisions, and compare a restored ZIP with ONNX Runtime in fresh storage.

Run `.\.venv\Scripts\python tests\reuse_models.py` to check both classifiers, layer updates, checkpoint reuse, class-order validation, ONNX verification and ZIP prediction parity in fresh storage. The first run downloads the two official reference files if needed.

For an observed first-session check, give a new user their own labeled or labelable images and two tasks, without explaining the controls: “Train a model for your images” and “Show me one prediction the model got wrong.” Then ask “How many images was that result based on?” If the model made no observed errors, ask the participant to show how they determined that. Record where the participant needed help; automated acceptance checks cover the software workflow only.

After setup, run `.\.venv\Scripts\python tests\acceptance.py`. The check creates separate synthetic datasets under `.verify`, trains both models and verifies their exported archives. You can inspect the saved reports and models afterwards.

To verify offline classification, run `.\.venv\Scripts\python tests\offline_import.py C:\path\to\resnet18-f37072fd.pth`. This uses the bearing example, an empty pretrained-weight cache and a Python network guard covering the test and its workers. It checks the imported backbone before training, predicts on a separate image and verifies the ONNX export.

## License

ModelFabric is licensed under the [Apache License, Version 2.0](LICENSE). Third-party libraries and pretrained weights are subject to their respective terms.
