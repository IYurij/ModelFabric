# ModelFabric Roadmap

ModelFabric currently supports fine-tuning pretrained models for image classification and object detection. The next milestone is to import external model weights and fine-tune them on a local dataset.

Later milestones include [whole-video analysis](#analyze-a-whole-video), a [visual event scenario builder](#event-scenario-builder), custom architectures, classical machine learning on tabular data, and experiments with weight-space programming (WSP and iWSP). Each checkbox pairs one change with a way to verify it. The numbers give a suggested order. Independent tracks can progress where indicated.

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

## Analyze a whole video

Today, importing a video lets you inspect it and extract stills for an image dataset. This track starts with an existing trained model and a local video file. It can begin before D1. The first deliverable is a result you can play back and inspect from beginning to end.

- [ ] **V1. Decode a clip in presentation order.** Read frames and their source timestamps with FFmpeg. Check a variable-frame-rate fixture with numbered frames against its known timestamps, including the last frame.
- [ ] **V2. Run an image classifier over the clip.** Save the source, model run, timestamp and prediction for each analyzed frame. On a clip that changes from horizontal to vertical stripes, verify that predictions match the same model on the corresponding stills.
- [ ] **V3. Run an object detector over the clip.** Save boxes in original-frame coordinates. Verify alignment on a wide clip with a moving object and an empty interval.
- [ ] **V4. Play and seek through the analysis.** Show predictions at the corresponding video time. Seek backwards across a scene change and check that a box from the later scene disappears.
- [ ] **V5. Track objects within a shot.** Give each tracked object an ID. On a fixture with two objects of the same class, follow the same one across frames and reset the tracks at a camera cut.
- [ ] **V6. Save and reopen a video analysis.** Stream frames through a background job with progress and cancellation. Close the tab during a run, reopen the result and seek to the same tracks. Cancel a second run and verify that its status and timeline show how far it got.

## Recognize and record events

### Event scenario builder

Let a user open a video, name the participants, describe what happens to them and try the rule on the timeline without writing code. A state lasts for an interval (a parcel is stationary). An action happens at a time (the parcel crosses an exit line). Use hand-marked observations for the first working version so a user can test a scenario before training a detector.

- [ ] **S1. Create a scenario and name its object roles.** In the editor, add a role such as “parcel” and map it to a project class such as “box”. Save and reopen the draft. A second role may use the same class under a different name.
- [ ] **S2. Define and mark a state.** Name a state for a role and mark its interval on one object's track in a clip. Seek to the middle and end of the interval to check when it applies. Leave an obscured interval unknown.
- [ ] **S3. Define and mark an action.** Name an action for a role, mark its instant on the track and jump back to that frame. Two parcels crossing the same line must have separate observations.
- [ ] **S4. Arrange steps with Then.** Add, remove and reorder action cards. Mark “parcel enters” followed by “parcel exits” and get one match. Reverse the cards and rerun on the same marks to get zero matches.
- [ ] **S5. Keep the same participant across steps.** Bind a role to one track for the duration of a match. A clip where parcel A enters and parcel B exits must leave A's sequence incomplete.
- [ ] **S6. Add a While condition.** Allow an action to require an active state on the same or a different role. Count a parcel crossing while an indicator is green. Move the crossing past the green interval to get no match, or into an unknown interval to get a review candidate.
- [ ] **S7. Add time limits.** Set a minimum state duration and a maximum delay between steps, in seconds. For a two-second stop followed by an exit within ten seconds, test at each boundary and just outside it using video timestamps.
- [ ] **S8. Try a draft on a video.** Show matching intervals and a step-by-step trace with times and highlighted participants. For a near miss, seek to the last satisfied step and see which condition failed or lacked evidence. Edit one condition and rerun on the same observations.
- [ ] **S9. Connect the builder to video analysis.** After V5, let users choose an observation source for each state or action, such as a state classifier on a track or a directional line crossing. Run a parcel scenario on a second clip without hand marks. Flag any condition that has no configured source before running it.
- [ ] **S10. Compare the scenario with reference events.** Mark expected intervals independently on a test clip. Open one missed reference and one false match directly from the comparison and inspect the corresponding traces.
- [ ] **S11. Save the scenario that produced a result.** Store its revision with the video analysis, participating track IDs and evidence times. Change the draft, rerun it and reopen the earlier trace with its original rule.

### Worked scenario: school bus stop arm

Use the same editor to build a second scenario with two roles: a school bus stops, its stop arm extends, and a car passes while the bus is stopped and the arm is out. Record the passing vehicle and the evidence for the sequence. Attach a plate reading when one is available. E1–E2 can supply fixtures for S1–S8; E3–E5 supply observation sources for S9. Plate recognition is an optional output for this scenario.

- [ ] **E1. Annotate a reference event on a timeline.** Mark the bus, the car, the interval when the bus is stopped, the interval when its arm is extended and the instant the car passes. Reopen the annotations and jump to each marked time. This step can start alongside V1.
- [ ] **E2. Compose an event from annotated observations.** Apply a saved rule to the E1 timeline. With the same actors and observations, move the pass from inside the active interval to just after retraction. Only the first timeline should produce a candidate.
- [ ] **E3. Estimate when a tracked bus is stopped.** After V5, use a configurable motion tolerance and minimum duration for the fixed camera. Compare the resulting interval with annotations on a clip of a bus moving, stopping and leaving.
- [ ] **E4. Recognize the stop-arm state on the bus.** Label bus crops as retracted, extended or obscured and train a first state classifier. Compare its timeline with a labeled clip that includes an occlusion. An obscured arm should yield an unknown state.
- [ ] **E5. Detect a vehicle passing the stopped bus.** For the fixed view, mark a crossing line by the bus and its monitored direction. Record which track crossed and when. Check one passing car, one that stops short and one moving in the opposite direction.
- [ ] **E6. Assemble candidates from the detected observations.** Feed E3–E5 into the rule from E2. On a clip with two cars, produce one candidate for the car that passes while the bus is stopped and its arm is extended. Verify that repeated frames create a single event and an uncertain arm state is flagged for review.
- [ ] **E7. Find a plate crop for the passing vehicle.** Detect plates on frames around the pass and associate each crop with its vehicle track. In a two-car fixture, the crop attached to the event must belong to the passing car.
- [ ] **E8. Read the plate locally.** Run OCR on crops from the same track. Compare with known plate text on a clear clip. If crops are unreadable or readings conflict, keep the event and mark the plate for review.
- [ ] **E9. Review and record the outcome.** Open the source clip with lead-in and follow-through, the event timeline and the plate crop. Confirm or reject a candidate and correct a reading. Reopen it and verify that the original prediction and the reviewed result are both available.
- [ ] **E10. Export an event record.** Include the source video ID, times, bus and vehicle track IDs, model and rule versions, evidence frames, plate result and review status. Check that each exported timestamp opens the matching source frame and that re-export preserves the event ID.
- [ ] **E11. Evaluate complete events on held-out recordings.** Keep clips from the same source recording in one split. Match predictions to references once per passing vehicle within a declared time tolerance. Report event precision and recall, timing error, and plate exact matches on readable references. Include a missed event, a false alarm and a correctly detected pass with an unreadable plate.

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

For video, check saved playback at V6. On clean Windows, use the same editor to build and replay a parcel scenario and the school bus scenario. At S10–S11 check the event counts and saved rule revisions. At E10–E11 verify the exported bus event against a paired negative clip in which the same car passes after the arm retracts.
