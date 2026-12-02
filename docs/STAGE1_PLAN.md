
# Part 4: Final Plan

## 1.1 Pipeline Breakdown

### Stage 1: Receive camera input
* **Purpose:** Takes in a video input feed from the front camera of an iPad.
* **Input:** Receives raw camera input from a video stream (rate of 5-10 Hz, resolution determined by chosen model).
* **Output:** Produces a frame by frame output of images.
* **Method:** Python script on iPad (Pythonista).
* **Parameters to Tune:** Frame rate, image resolution.
* **How you will check it works:** A video is able to be turned into a series of images in real time.

### Stage 2: Face detection + pose/landmarks
* **Purpose:** Find face region, coarse head pose, and facial landmarks to locate eyes robustly.
* **Input:** RGB frame (from Stage 1).
* **Output:** Face bounding box, facial landmarks (eye corners, iris center candidate), optional 3D head pose (yaw/pitch/roll).
* **Method / libraries:** MediaPipe Face Mesh (lightweight, real-time), BlazeFace / RetinaFace, or dlib/face alignment for offline training. For head pose: solvePnP with 2D landmarks & canonical 3D face model (OpenCV).
* **Parameters to tune:** Detector confidence threshold, landmark smoothing window, pose model points.

### Stage 3: Classification
* **Purpose:** To detect what area the user's eyes are looking at.
* **Input:** The processed camera output from stage 2.
* **Output:** Viewing direction of the user's gaze.
* **Method:** Use transfer learning with a trained machine learning model (MobileNetV2) to classify a user's gaze direction from an image.
* **Parameters to Tune:** Total output dimensions (number of viewing directions), model architecture, learning rate, weight decay, crop resolution, batch size.
* **How you will check it works:** Run a real time gaze capture model. If the model can accurately detect where a user's gaze is pointing, the stage is considered successful.

### Stage 4: Math
* **Purpose:** To convert the user's viewing direction to a viewing area.
* **Input:** The relative direction the user is looking.
* **Output:** The area on or off the screen that the user is looking at.
* **Method:** Use trigonometry to calculate the general area the user is looking at on the screen using the known position of the tablet's camera relative to the screen, the CV estimated position of the user's eyes relative to the camera, and the CV estimated viewing direction.
* **Parameters to Tune:** How large the area around the calculated viewing area center is considered to be within the user's viewing area.
* **How you will check it works:** This stage will be considered successful if running the pipeline up to this stage in real time can accurately detect what area the user is looking at when they move both their eyes and their head relative to the camera.

### Stage 5: Decision
* **Purpose:** To determine whether or not the user's eye movement should trigger a page turn.
* **Input:** The relative area the user's eyes are focused on.
* **Output:** A page turn command; whether to flip forwards one page, backwards one page, or not to flip at all.
* **Method:** Increment a counter each time the user's eyes are detected looking in the relative area of either of the flip buttons; if the counter surpasses a threshold value determined by testing (which would correspond to the user looking at the area for a certain amount of time), flip the page in that direction and reset the counter. If the user looks away from the area, decrement that area's counter by a larger amount (this protects against small glitches in the CV model's output while still not flipping the page because of a couple rapid glances).
* **Parameters to Tune:** The page turning counter threshold values (and thus the duration of time the user must look at the button to trigger a page turn), the decrement values, the viewing area which counts as the page turn area.
* **How you will check it works:** This Stage will be considered successful if the page accurately turns when the user looks at the page turn button for the chosen amount of time corresponding to a page turn.

## 1.2 Baseline
* Use hysteresis edge detection and RANSAC on an image of an eye to find the pupil (defined as the circle within the circle that is the iris) and calculate the viewing direction by choosing the direction with the closest edge to the iris.
* Can calculate viewing direction as function of distance between the pupil and the left and right edges of the eye.
* For example, when looking to the right, the iris will be roughly closest to the lines defining the left part of their eye than to any other part of their eye.
* Use OpenCV libraries for simplicity of use.

## 1.3 Data Protocol
* **Preprocessing:** Images from GazeCapture dataset are already labelled with viewing directions and divided into training and testing sets. We will use transfer learning with ResNet on the final few layers with our dataset to produce a model that can take an input image of a person with their face anywhere in the frame and can output their eye positions and their viewing directions relative to those prepositions.
* **Handling coverage gaps from the proposal:** We will write a script to randomly occlude parts of the training images to simulate occlusion by an instrument.

## 1.4 Validation Protocol
### Test 1: Preliminary Test
* **Metrics:** True positives, true negatives, false positives, false negatives
* **Success Threshold:** 90% accuracy (`(true positives + true negatives) / (total positives + total negatives)`)
* **Failure-case Test Set:** False positives. If the user looks in the page-turning area but for under the specified amount of time, considered a failure.

### Test 2: Full Test
* **Metrics:** True positives, true negatives, false positives, and false negatives
* **Success Threshold:** 90% accuracy (`(true positives + true negatives) / (total positives + total negatives)`)
* **Failure-case Test Set:** False positives. If the user looks in the page-turning area but for under the specified amount of time, considered a failure.

## 1.5 Milestones
* **Milestone 1: Finish baseline model**
  * **Target date:** Nov. 13
  * **How you will know that it is complete:** Classical baseline can attempt to track gaze
* **Milestone 2: PF3 Assignment**
  * **Target date:** Nov. 13
  * **How you will know that it is complete:** Completed the Google Form for the assignment found in Moodle
* **Milestone 3: Train and test ML model**
  * **Target date:** Nov. 20
  * **How you will know that it is complete:** Model has been trained and can accurately predict viewing direction
* **Milestone 4: Create Python script with the pipeline**
  * **Target date:** Nov. 27
  * **How you will know that it is complete:** Full pipeline can be used to turn pages on a music viewing app
* **Milestone 5: Final Report**
  * **Target date:** Dec. 1
  * **How you will know that it is complete:** Report is finished
