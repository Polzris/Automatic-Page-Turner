# The AI's Critique

## 1. Progress against milestones
Milestone 1 (Finish baseline model) and Milestone 2 (PF3 assignment) are marked complete for the target date of November 13. Future milestones for training the machine learning model and creating the Python pipeline are pending.

## 2. Results and validation
No quantitative accuracy metrics or baseline comparison results are reported; only a qualitative demonstration is provided. Neither of the failure-case tests nor the preliminary test has been executed yet because the full pipeline is missing.

## 3. Consistency with the plan
While the team claims "No Changes Necessary", their baseline implementation deviated from the final plan. Instead of the planned classical hysteresis edge detection and RANSAC, they implemented a MediaPipe face mesh approach, introducing machine learning dependencies earlier than specified.

## 4. Technical concerns
The baseline is not a true classical approach since it relies on MediaPipe's pre-trained face mesh, resulting in an inconsistent baseline. Furthermore, requiring individual parameter tuning per person undermines the proposal's objective of broad robustness.

## 5. Risks to completion
The compressed schedule poses a major risk. With ML model training and the full Python pipeline still incomplete, successfully integrating the software with an iPad and conducting performance testing before the final report deadline is tightly bottlenecked.

## 6. Recommendations
1. Train and evaluate the MobileNetV2 classification model immediately to catch performance gaps.
2. Assemble the full Python pipeline to enable end-to-end integration and testing.
3. Execute the formal validation protocol (Test 1 and failure cases) to collect quantitative accuracy and false-positive metrics.

---

# Our Response

## Points we accept
* The AI accurately gauges our current progress.
* The AI correctly pointed out that while we claimed that no changes were needed to our plan, we did have to discard our original idea of using hysteresis thresholding as a classical method for determining the viewing direction due to the complexity of detecting the eye within an image using only classical methods.
* However, our statement about no changes being necessary was meant to apply more to the timeline than to the project itself; as it stands, we are still on track.

## Points we reject
* Our baseline method did deviate from the proposal and is not truly classical, since MediaPipe uses machine learning to learn the facial landmarks that are used in our approach. However, upon trying to implement a purely classical approach, we found that it was extremely difficult to isolate the eyes from the face. Using the face mesh provided an intermediary between a deep learning approach and our baseline, since we still used calculations to figure out viewing direction.
* The AI claims that the baseline model's requirement of individual tuning violates our plans for broad robustness; however, the baseline requiring tuning is not reflective of the robustness of the final ML pipeline, so this objection is invalid.
* The AI claims that our schedule timeline is far too short; however, as we already have the data, we are only doing transfer learning, and writing and implementing the Python scripts on the tablet will be straightforward (especially with the help of AI), we feel that our timeline is sufficient.

## What the AI missed
* Implementing our pipeline on the iPad only requires downloading a free app (like Juno) and copying the python script there.
