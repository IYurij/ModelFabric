# ModelFabric Roadmap

ModelFabric currently supports fine-tuning pretrained models for image classification and object detection. The next milestone is to import external model weights and fine-tune them on a local dataset.

Later milestones introduce custom architectures, classical machine learning on tabular data, and experiments with weight-space programming (WSP and iWSP). Each checkbox pairs one change with a way to verify it. The numbers give a suggested order. The detection and tabular tracks can progress independently where indicated.

## Import and fine-tune pretrained models

Use an official Torchvision ResNet-18 state dictionary downloaded to disk as the first external model. The existing bearing project provides a two-class dataset for the end-to-end check.

- [ ] **01. Record the architecture of each run.** Open a new result and see which architecture produced it. Open an older run and check that its architecture and predictions are still correct.
- [ ] **02. Restore a classifier from its saved architecture and weights.** With the pretrained-weight cache empty and the network disconnected, use **Try an image** and export an existing run.
- [ ] **03. Validate a local ResNet-18 weights file in Training settings.** Accept the reference state dictionary using tensor-only loading. Report a damaged file or an incompatible architecture before training starts.
- [ ] **04. Keep a project-local copy of imported weights.** Show the original filename and checksum. Remove the original file and reopen the project to verify the copy is usable.
- [ ] **05. Fine-tune imported weights with a new output layer.** Start from the 1,000-class ResNet-18 and train on `Pass` and `Crack`. Before the first optimizer step, verify that the backbone matches the imported weights and the output layer has two classes.
- [ ] **06. Verify the offline import workflow.** With dependencies installed and the network disconnected, import the file, train, try a separate image and export a verified ONNX model. Check that the result identifies the source weights.

## Choose and reuse models

- [ ] **07. Add MobileNetV3 Small as a second classifier.** Train it on a small fixture and check its output class count. Run the existing ResNet-18 check alongside it.
- [ ] **08. Add an architecture picker.** Train ResNet-18 and MobileNet on the same project. Verify that each experiment shows the selected architecture in its history.
- [ ] **09. Support external MobileNet weights through export.** Import the matching state dictionary and verify its ONNX predictions. Select a ResNet file for MobileNet and check the compatibility message.
- [ ] **10. Add “Start from this run.”** Start a new experiment from a previous run's best weights. Verify that it gets its own history and that the original run still reproduces its predictions.
- [ ] **11. Check class names and order when reusing weights.** Retain the trained output layer when both match. Reorder or replace a class and verify that the UI explains the change and offers a new output layer.
- [ ] **12. Import a ModelFabric export ZIP.** On a second installation, restore the architecture, classes and preprocessing. Compare the prediction on the same image with the original run.
- [ ] **13. Choose which layers to fine-tune.** Offer output-layer-only and full-network training. Compare parameters before and after one epoch to verify that the selected layers update.
- [ ] **14. Compare two runs on one dataset snapshot.** Show architecture, weight source, validation results and training time side by side. Open an image on which the predictions differ, or show that all predictions agree.

### Object detection track

Start this track after step 09. It can proceed alongside the classifier architecture editor.

- [ ] **D1. Import weights for the supported Faster R-CNN detector.** Accept a compatible detector state dictionary and flag a classifier file before training.
- [ ] **D2. Adapt the detector head to the project's classes.** After a short run, inspect predicted class names and box coordinates on a wide image.
- [ ] **D3. Train the detector and its backbone from random initialization.** With the cache empty and network disconnected, complete a short run and verify ONNX output for a frame with boxes and a frame with no detections.

## Build a custom architecture

- [ ] **15. Add random initialization for ResNet-18.** Start training offline with an empty cache. Check that two CPU runs with the same seed start with identical weights.
- [ ] **16. Add a small CNN for quick experiments.** Complete a CPU run on horizontal and vertical stripes, then open the predictions and inspect any errors.
- [ ] **17. Describe that CNN as a sequence of blocks in JSON.** Build it from its description, load the same weights and compare its outputs with the original implementation.
- [ ] **18. Validate layer shapes before training.** Connect two incompatible layers and check that the message identifies the layer, expected shape and actual shape.
- [ ] **19. Edit a copy of an architecture template.** Change one layer's filter count in the UI, verify the new parameter count and train the copy.
- [ ] **20. Build a CNN from an empty template.** Let the user insert and remove `Conv2D`, `ReLU`, `MaxPool`, `Flatten` and `Dense` blocks. Assemble the stripes classifier and check the shapes before training.
- [ ] **21. Save an architecture revision with each run.** Edit the template, reopen the earlier experiment and reproduce its prediction with the original network.
- [ ] **22. Include custom architectures in export and import.** On a clean installation, restore the CNN from its ZIP and verify agreement between PyTorch and ONNX.

## Add tabular data and classical machine learning

Steps 23–29 can begin after step 14. Step 30 also uses the architecture editor from step 20.

- [ ] **23. Preview a CSV in a tabular project.** Show headers and sample rows before import. Use a malformed fixture to verify that the error identifies the affected row.
- [ ] **24. Choose numeric features and a classification target.** Reopen the project and verify the saved choices. Check that the target column is excluded from model inputs.
- [ ] **25. Split and normalize tabular data.** Keep related rows in the same split when a group column is selected. Change a test value and verify that training means and scales stay identical.
- [ ] **26. Add a majority-class baseline.** Predict the most frequent training class. Verify the reported correct count by hand on a ten-row fixture.
- [ ] **27. Train logistic regression and add “Try a row.”** Beat the majority baseline on a linearly separable fixture and return a class for a newly entered row.
- [ ] **28. Export a tabular classifier.** Preserve feature order and normalization. Feed the same raw row to the UI and the exported pipeline and compare predictions.
- [ ] **29. Add a numeric target, linear regression and mean absolute error.** Fit `y = 2x + 3`, check predictions on new rows and verify the reported error in the target's units.
- [ ] **30. Use Dense and ReLU blocks on tabular inputs.** Build a network for XOR and compare it with logistic regression. Show the rows where the extra layer changes the outcome.

## Program weights with WSP and iWSP

Start with models whose expected behavior can be checked by hand. Weight-space programming (WSP) constructs or edits weights programmatically. For interpretable WSP (iWSP), connect a named feature to a computation and test how it affects an individual prediction. [Weight-space programming](https://arxiv.org/abs/2611.25476) · [Interpretable weight-space programming](https://arxiv.org/abs/2611.18114)

- [ ] **31. Set one layer's weights by hand.** Enter a weight of 2 and a bias of 3. Verify predictions for new inputs and confirm that the run used zero optimizer steps.
- [ ] **32. Import a declarative weight specification for several layers.** Solve all four XOR cases without training. Change one tensor to an incompatible shape and check that the error names its layer.
- [ ] **33. Save a programmed model as a WSP experiment.** Compare it with a trained network, reopen it and verify its ONNX export. Show how its weights were obtained.
- [ ] **34. Program an image classifier with directional filters.** Verify its responses on horizontal and vertical stripes. Use a separate set of rotated and noisy images to find where the rule breaks down.
- [ ] **35. Inspect a named feature on one example.** For a stripe image, display both directional filter responses alongside the predicted class.
- [ ] **36. Disable one feature for a single prediction.** Show the original and modified outputs together. Reopen the saved model and reproduce the original output.
- [ ] **37. Validate structured proposals before connecting an agent.** Use a fixed proposal to build a model. Reject an unknown operation, an invalid shape or a parameter count above the limit before execution.
- [ ] **38. Connect a local LLM for one proposal.** Let the user inspect and accept the proposed features and weights, then run a prediction using the supported operations.
- [ ] **39. Give the agent one revision using validation errors.** Keep both versions. Show which weights changed and which validation errors appeared or disappeared. Keep test labels out of the agent's inputs.
- [ ] **40. Add a bounded revision loop.** With a three-candidate budget, record at most three candidates. Disconnect the LLM and reproduce the selected model's predictions.
- [ ] **41. Compare classical ML, a trained network and WSP/iWSP on real data.** Use the same split and report each method's budget, quality, time and example errors. For iWSP, check a claimed explanation by disabling its named feature.
- [ ] **42. Fine-tune from WSP initialization.** Compare programmed and random starting weights with the same architecture, data and training budget. Record the outcome even when neither shows a measurable advantage.

## Verification

Use the check beside each task to decide when it is complete. Repeat the clean Windows acceptance run when a new workflow reaches export: external weights (06), custom architectures (22), tabular models (28–30) and agent-generated models (40–41). Include the existing classification and detection checks in each of those runs. Select candidates using validation data and reserve the held-out test set for the final comparison.
