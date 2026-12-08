
# Machine Learning Fundamentals

This assignment introduces the core concepts of machine learning, including learning from data, model behavior, generalization, and the formulation of machine-learning problems. It emphasizes conceptual understanding, critical reasoning, and the ability to apply fundamental machine-learning concepts to practical scenarios.

## Assignment Information

| Field | Description |
| --- | --- |
| **Topic** | Machine Learning Fundamentals |
| **Category** | Conceptual |
| **Difficulty** | Beginner to Advanced |
| **Question Count** | 14 |

## Instructor

- **Name:** Amirhossein Heydari
- **Email:** [amirhosseinheydari78@gmail.com](mailto:amirhosseinheydari78@gmail.com)
- **GitHub:** [mr-pylin](https://github.com/mr-pylin)

## Learning Objectives

After completing this assignment, you should be able to:

- Explain what machine learning is and distinguish it from traditional programming.
- Identify situations in which machine learning is an appropriate approach.
- Distinguish a model from a learning algorithm and understand their relationship during training.
- Explain the roles of features, labels, predictions, parameters, and hyperparameters.
- Differentiate training from inference and understand the optimization process.
- Explain learning, generalization, interpolation, extrapolation, and model capacity.
- Recognize the role of inductive bias in machine-learning algorithms and architectures.
- Formulate a basic problem as a machine-learning task.
- Interpret basic training and evaluation behavior.
- Critically assess machine-learning claims and reported results.

## Prerequisites

- Basic programming concepts.
- Familiarity with data, variables, and functions.
- Basic mathematical literacy. A detailed understanding of linear algebra, calculus, and probability is not required for this assignment.

## Instructions

1. Answer all questions in your own words.
2. Provide examples where they help clarify an explanation.
3. Support your reasoning rather than relying only on memorized definitions.
4. When a question asks you to compare concepts, explicitly state the key differences. Use tables when appropriate.
5. Include mathematical expressions where requested and explain the meaning of the symbols.
6. Keep the question identifiers (for example, `ML-C-001`) when preparing your answers.
7. If you are unsure about a question, explain your reasoning and state any assumptions you make.

## Table of Contents

- [Machine Learning Fundamentals](#machine-learning-fundamentals)
  - [Assignment Information](#assignment-information)
  - [Instructor](#instructor)
  - [Learning Objectives](#learning-objectives)
  - [Prerequisites](#prerequisites)
  - [Instructions](#instructions)
  - [Table of Contents](#table-of-contents)
  - [Section 1: Foundations](#section-1-foundations)
    - [Q1. What Is Machine Learning?](#q1-what-is-machine-learning)
    - [Q2. Machine Learning vs. Traditional Programming](#q2-machine-learning-vs-traditional-programming)
    - [Q3. When Is Machine Learning Appropriate?](#q3-when-is-machine-learning-appropriate)
  - [Section 2: Models and Learning](#section-2-models-and-learning)
    - [Q4. Model vs. Learning Algorithm](#q4-model-vs-learning-algorithm)
    - [Q5. Features, Labels, and Predictions](#q5-features-labels-and-predictions)
    - [Q6. Parameters vs. Hyperparameters](#q6-parameters-vs-hyperparameters)
    - [Q7. Training vs. Inference](#q7-training-vs-inference)
    - [Q8. What Does It Mean for a Model to Learn?](#q8-what-does-it-mean-for-a-model-to-learn)
  - [Section 3: Generalization and Model Behavior](#section-3-generalization-and-model-behavior)
    - [Q9. Generalization](#q9-generalization)
    - [Q10. Interpolation vs. Extrapolation](#q10-interpolation-vs-extrapolation)
    - [Q11. Model Capacity](#q11-model-capacity)
    - [Q12. Inductive Bias](#q12-inductive-bias)
  - [Section 4: Putting the Concepts Together](#section-4-putting-the-concepts-together)
    - [Q13. Formulating a Machine-Learning Problem](#q13-formulating-a-machine-learning-problem)
    - [Q14. Critical Evaluation of a Machine-Learning Claim](#q14-critical-evaluation-of-a-machine-learning-claim)
  - [References and Further Reading](#references-and-further-reading)
  - [Submission Guidelines](#submission-guidelines)

---

## Section 1: Foundations

### Q1. What Is Machine Learning?

**ID:** `ML-C-001`  
**Difficulty:** Beginner

Explain what machine learning is and how it differs from systems that rely entirely on explicitly programmed rules.

Your explanation should address the following points:

1. What does it mean for a system to learn from data?
2. What role does experience (data) play in improving a system's performance?
3. How can a machine-learning system use patterns found in previous observations to make predictions about new, unseen observations?
4. Why is learning from data useful when explicitly programming every possible rule or situation is impractical?

**Further consideration:**

Consider an email spam filter. Explain why manually writing rules for every possible spam email may be difficult and how a machine-learning approach could address this limitation.

<details>
<summary>Related solution</summary>

[View the solution](../../solutions/conceptual/01_machine_learning_fundamentals.md#q1-what-is-machine-learning)

</details>

### Q2. Machine Learning vs. Traditional Programming

**ID:** `ML-C-002`  
**Difficulty:** Beginner

Compare traditional rule-based programming with machine learning.

1. What are the inputs and outputs in each approach?
2. In traditional programming, who provides the rules? In machine learning, how are the rules or patterns obtained?
3. What role does training data play in machine learning?
4. Give one example where traditional programming is a natural choice and another where machine learning may be more appropriate.

**Tasks:**

**A. Complete the following comparison table:**

| Aspect | Traditional Programming | Machine Learning |
| --- | --- | --- |
| Inputs during development | | |
| Rules or patterns | | |
| Role of the programmer | | |
| Role of data | | |
| Expected output | | |

**B. Illustrate the general workflow of each approach using simple diagrams.**

You may use the following representations as a starting point:

- Traditional programming: Input + Rules → Output
- Machine learning: Training Data + Learning Algorithm → Trained Model

Also explain how a trained model uses new input data during inference.

<details>
<summary>Related solution</summary>

[View the solution](../../solutions/conceptual/01_machine_learning_fundamentals.md#q2-machine-learning-vs-traditional-programming)

</details>

### Q3. When Is Machine Learning Appropriate?

**ID:** `ML-C-003`  
**Difficulty:** Beginner

Machine learning is not the best solution to every problem. Its suitability depends on the nature of the task, the availability of data, and the requirements of the application.

1. Describe at least three characteristics of a problem that make machine learning a reasonable approach.
2. Give an example of a problem that is better solved using explicitly written rules. Explain why.
3. Why are the availability, quality, and representativeness of data important when deciding whether to use machine learning?
4. Can a problem be suitable for machine learning in principle but impractical because of insufficient or poor-quality data? Explain.

**Further consideration:**

Consider the following applications:

- Calculating the total price of items in a shopping cart, including tax.
- Recognizing handwritten digits from images.
- Detecting fraudulent financial transactions.
- Checking whether a given integer is even or odd.

For each application:

- Decide whether traditional programming or machine learning is the more natural approach.
- Justify your choice.
- Mention any circumstances under which the alternative approach might still be useful.

<details>
<summary>Related solution</summary>

[View the solution](../../solutions/conceptual/01_machine_learning_fundamentals.md#q3-when-is-machine-learning-appropriate)

</details>

---

## Section 2: Models and Learning

### Q4. Model vs. Learning Algorithm

**ID:** `ML-C-004`  
**Difficulty:** Beginner

A machine-learning system involves both a model and a learning algorithm. Although these concepts are closely related, they do not represent the same thing.

1. What is a machine-learning model?
2. What is a learning algorithm?
3. How are the two related during training?
4. Can the same model family be trained using different learning algorithms? Explain with an example.

**Further consideration:**

Consider a simple linear regression model:

$$
\hat{y} = wx + b
$$

where:

- $x$ is the input feature.
- $\hat{y}$ is the predicted output.
- $w$ is the weight.
- $b$ is the bias.

Answer the following:

1. Which part represents the model?
2. What does the learning algorithm determine during training?
3. Would using gradient descent or a closed-form least-squares solution change the model family? Explain.

<details>
<summary>Related solution</summary>

[View the solution](../../solutions/conceptual/01_machine_learning_fundamentals.md#q4-model-vs-learning-algorithm)

</details>

### Q5. Features, Labels, and Predictions

**ID:** `ML-C-005`  
**Difficulty:** Beginner

Consider a dataset used to predict house prices. Each example contains the following information:

| House Area (m²) | Number of Rooms | Age (Years) | Sale Price |
| ---: | ---: | ---: | ---: |
| 80 | 2 | 10 | 180,000 |
| 120 | 3 | 5 | 260,000 |
| 150 | 4 | 2 | 340,000 |
| 95 | 3 | 15 | 210,000 |

Assume that the task is to predict the sale price of a house.

1. Identify the features and the label.
2. What does a prediction represent in this task?
3. Explain the difference between a sample and a feature.
4. How would you represent a single sample using a feature vector?
5. Would the sale price be a feature or a label if the task were to predict the number of rooms instead? Explain.

**Further consideration:**

Suppose the dataset also contains a feature called `Property ID`, which uniquely identifies each house.

- Would this feature necessarily be useful for predicting house prices?
- Could using it introduce problems during training or evaluation?
- Explain why the usefulness of a feature depends on the task and the relationship between that feature and the target.

<details>
<summary>Related solution</summary>

[View the solution](../../solutions/conceptual/01_machine_learning_fundamentals.md#q5-features-labels-and-predictions)

</details>

### Q6. Parameters vs. Hyperparameters

**ID:** `ML-C-006`  
**Difficulty:** Beginner

Machine-learning models have parameters that are learned during training and hyperparameters that influence the learning process or model configuration.

1. What are model parameters?
2. What are hyperparameters?
3. How are model parameters obtained?
4. How are hyperparameters typically selected?
5. Give at least three examples of model parameters and three examples of hyperparameters.
6. Is the learning rate a parameter or a hyperparameter? Justify your answer.

**Further consideration:**

Consider the linear regression model:

$$
\hat{y} = wx + b
$$

Suppose the model is trained using gradient descent:

$$
w_{t+1} = w_t - \eta \frac{\partial L}{\partial w}
$$

$$
b_{t+1} = b_t - \eta \frac{\partial L}{\partial b}
$$

where $\eta$ represents the learning rate and $L$ is the loss function.

Answer the following:

1. Identify the model parameters.
2. Which quantities are updated during training?
3. What role does the learning rate play?
4. Why is the learning rate considered a hyperparameter rather than a model parameter?

**Task: Complete the comparison table.**

| Aspect | Parameters | Hyperparameters |
| --- | --- | --- |
| Purpose | | |
| How they are obtained | | |
| When they are determined | | |
| Examples | | |

<details>
<summary>Related solution</summary>

[View the solution](../../solutions/conceptual/01_machine_learning_fundamentals.md#q6-parameters-vs-hyperparameters)

</details>

### Q7. Training vs. Inference

**ID:** `ML-C-007`  
**Difficulty:** Beginner

Training and inference are two distinct stages in the lifecycle of a machine-learning model.

1. What happens during training?
2. What happens during inference?
3. Are model parameters normally updated during inference?
4. What is the role of the training dataset during each stage?
5. Why is inference generally performed using a trained model rather than repeatedly learning from the same input?

**Further consideration:**

Consider an image classification system trained to distinguish between cats and dogs.

Describe the complete workflow, from preparing the training dataset to classifying a previously unseen image.

Your explanation should identify:

- The data used during training.
- The role of the learning algorithm.
- What happens to the model parameters during training.
- How a new image is provided to the trained model.
- What the model produces as its prediction.

**Task: Complete the comparison table.**

| Aspect | Training | Inference |
| --- | --- | --- |
| Main objective | | |
| Input data | | |
| Parameter updates | | |
| Learning algorithm | | |
| Expected output | | |

<details>
<summary>Related solution</summary>

[View the solution](../../solutions/conceptual/01_machine_learning_fundamentals.md#q7-training-vs-inference)

</details>

### Q8. What Does It Mean for a Model to Learn?

**ID:** `ML-C-008`  
**Difficulty:** Intermediate

Suppose a model is trained on a dataset and its training loss decreases over time.

1. Does a decreasing training loss necessarily mean that the model is learning useful patterns? Explain.
2. What does the optimization process change during training?
3. Why should performance on data not used for parameter updates also be considered?
4. Describe a situation in which a model performs very well on its training data but poorly on new data.
5. What is the relationship between minimizing the training objective and achieving good generalization?

**Further consideration:**

Consider the following hypothetical training results:

| Epoch | Training Loss | Validation Loss |
| ---: | ---: | ---: |
| 1 | 0.90 | 0.95 |
| 5 | 0.55 | 0.62 |
| 10 | 0.30 | 0.38 |
| 20 | 0.12 | 0.25 |
| 30 | 0.05 | 0.40 |
| 40 | 0.02 | 0.65 |

Answer the following:

1. What trend do you observe in the training loss?
2. What happens to the validation loss after epoch 20?
3. At approximately which epoch does the model achieve its lowest validation loss?
4. What might explain the difference between the training and validation loss after that point?
5. Would selecting the model from epoch 40 necessarily be a good decision? Explain.

You may use a line chart to visualize the training and validation loss curves.

<details>
<summary>Related solution</summary>

[View the solution](../../solutions/conceptual/01_machine_learning_fundamentals.md#q8-what-does-it-mean-for-a-model-to-learn)

</details>

---

## Section 3: Generalization and Model Behavior

### Q9. Generalization

**ID:** `ML-C-009`  
**Difficulty:** Intermediate

Generalization is a fundamental requirement for a useful machine-learning model.

1. What is generalization in machine learning?
2. Why is performance on the training dataset not sufficient to evaluate a model?
3. What is the purpose of using training, validation, and test datasets?
4. Explain the difference between memorizing training examples and learning patterns that generalize.
5. Can a model achieve low training error but high test error? What does this indicate?

**Task: Complete the comparison table.**

| Dataset | Main Purpose | Used for Parameter Updates? | Typical Use |
| --- | --- | --- | --- |
| Training | | | |
| Validation | | | |
| Test | | | |

**Further consideration:**

Suppose a dataset contains 10,000 labeled images.

A developer divides the dataset into:

- 7,000 training images.
- 1,500 validation images.
- 1,500 test images.

Answer the following:

1. What is the purpose of each subset?
2. Why should the test dataset generally not be used to repeatedly select hyperparameters?
3. What could happen if information from the test dataset influences model development?
4. Why is it important that the test dataset represents the type of data the model will encounter in practice?

<details>
<summary>Related solution</summary>

[View the solution](../../solutions/conceptual/01_machine_learning_fundamentals.md#q9-generalization)

</details>

### Q10. Interpolation vs. Extrapolation

**ID:** `ML-C-010`  
**Difficulty:** Intermediate

Interpolation and extrapolation describe two different situations in which a model makes predictions relative to the range of observations available during training.

Consider a model trained to predict house prices using house areas ranging from 50 to 200 square meters.

1. Would predicting the price of a 120-square-meter house be interpolation or extrapolation?
2. Would predicting the price of a 300-square-meter house be interpolation or extrapolation?
3. Why can extrapolation be more challenging than interpolation?
4. Does good interpolation performance guarantee reliable extrapolation? Explain.
5. How might the assumptions made by a model affect its extrapolation behavior?

**Task: Complete the comparison table.**

| Aspect | Interpolation | Extrapolation |
| --- | --- | --- |
| Prediction range | | |
| Relationship to training observations | | |
| Typical difficulty | | |
| Main source of uncertainty | | |

**Further consideration:**

Suppose a linear regression model learns the following relationship:

$$
\hat{y} = 2x + 10
$$

The model was trained using input values between 0 and 100.

1. Calculate the predicted output for $x = 50$.
2. Calculate the predicted output for $x = 150$.
3. Identify which prediction is interpolation and which is extrapolation.
4. Does the fact that the model produces a numerical prediction for $x = 150$ mean that the prediction is reliable? Explain.

<details>
<summary>Related solution</summary>

[View the solution](../../solutions/conceptual/01_machine_learning_fundamentals.md#q10-interpolation-vs-extrapolation)

</details>

### Q11. Model Capacity

**ID:** `ML-C-011`  
**Difficulty:** Intermediate

Model capacity describes a model's ability to represent different relationships between inputs and outputs.

1. What does it mean for a model to have low or high capacity?
2. How can model capacity affect the model's ability to fit training data?
3. Explain how insufficient and excessive model capacity can contribute to underfitting and overfitting, respectively.
4. Does increasing model capacity always improve generalization? Why or why not?
5. What is the relationship between model capacity, training error, and generalization performance?

**Task: Complete the comparison table.**

| Aspect | Low-Capacity Model | High-Capacity Model |
| --- | --- | --- |
| Ability to represent complex patterns | | |
| Ability to fit training data | | |
| Risk of underfitting | | |
| Risk of overfitting | | |
| Generalization behavior | | |

**Further consideration:**

Consider three models trained on the same dataset:

| Model | Training Error | Test Error |
| --- | ---: | ---: |
| Model A | 0.35 | 0.38 |
| Model B | 0.05 | 0.10 |
| Model C | 0.01 | 0.42 |

Answer the following:

1. Which model appears to underfit the data?
2. Which model appears to overfit the data?
3. Which model provides the best generalization performance?
4. Does the model with the lowest training error necessarily provide the best predictions on unseen data?
5. What techniques could potentially improve the generalization performance of Model C?

<details>
<summary>Related solution</summary>

[View the solution](../../solutions/conceptual/01_machine_learning_fundamentals.md#q11-model-capacity)

</details>

### Q12. Inductive Bias

**ID:** `ML-C-012`  
**Difficulty:** Advanced

Inductive bias refers to the assumptions or preferences that a learning algorithm uses to generalize beyond its training data.

1. Why does a learning algorithm need assumptions or preferences to make predictions beyond its training data?
2. How can the architecture of a model introduce inductive bias?
3. Describe at least two examples of inductive bias in machine-learning models.
4. Can an inductive bias help or hurt performance? Explain when each outcome might occur.
5. How might the suitability of an inductive bias depend on the characteristics of the task and dataset?

**Further consideration: Convolutional Neural Networks**

Convolutional neural networks (CNNs) are widely used for image-related tasks.

Answer the following:

1. What assumptions about image structure are encouraged by convolutional layers?
2. How do local connectivity and parameter sharing contribute to these assumptions?
3. What is translation equivariance, and how is it related to convolution?
4. Why might these properties be beneficial for image classification?
5. Can the same assumptions become limiting for certain tasks? Provide an example or explain a possible situation.

**Task: Compare inductive biases in different architectures.**

Complete the following table:

| Architecture | Example of Inductive Bias | Potential Benefit |
| --- | --- | --- |
| Convolutional Neural Network (CNN) | | |
| Recurrent Neural Network (RNN) | | |
| Transformer | | |

Your examples should describe assumptions encouraged by the architecture, rather than simply listing architectural components.

<details>
<summary>Related solution</summary>

[View the solution](../../solutions/conceptual/01_machine_learning_fundamentals.md#q12-inductive-bias)

</details>

---

## Section 4: Putting the Concepts Together

### Q13. Formulating a Machine-Learning Problem

**ID:** `ML-C-013`  
**Difficulty:** Intermediate

Suppose you are asked to develop a system that classifies images of cats and dogs.

Describe how you would formulate this as a supervised machine-learning problem.

Your answer should address the following aspects:

**A. Problem Definition**

1. What is the input data?
2. What is the target label?
3. Is this a classification or regression task? Explain.
4. Is this a binary or multiclass classification problem?

**B. Data Representation**

1. How could an image be represented numerically?
2. What would the dimensions of a color image tensor typically represent?
3. How would you encode the target labels for the two classes?

**C. Model and Learning**

1. What should the model produce as its output?
2. What role does the learning algorithm play?
3. What training objective or loss function could be used?
4. What does minimizing the loss function mean in this context?

**D. Dataset Organization and Evaluation**

1. What are the roles of the training, validation, and test datasets?
2. Which dataset should be used for parameter updates?
3. Which dataset should be used to select hyperparameters?
4. How would you evaluate the final model?
5. Why might accuracy alone be insufficient for evaluating the classifier?

**Further consideration:**

Suppose the dataset contains 9,000 cat images and only 1,000 dog images.

1. How might this class imbalance affect the model?
2. Could a model achieve high accuracy while performing poorly on one of the classes?
3. Which additional evaluation metrics could help reveal this problem?

You may use a diagram to illustrate the complete machine-learning workflow, from image collection and preprocessing to model training, validation, and final evaluation.

<details>
<summary>Related solution</summary>

[View the solution](../../solutions/conceptual/01_machine_learning_fundamentals.md#q13-formulating-a-machine-learning-problem)

</details>

### Q14. Critical Evaluation of a Machine-Learning Claim

**ID:** `ML-C-014`  
**Difficulty:** Advanced

A developer makes the following claim:

> "My neural network achieves 99% accuracy on the training dataset, so it is a highly reliable model and will perform well on real-world data."

Critically evaluate this claim.

Your analysis should address the following points:

1. What information is missing before the claim can be properly assessed?
2. Why is training accuracy alone insufficient evidence of generalization?
3. What additional experiments or evaluations would you request?
4. How might class imbalance affect the interpretation of the reported accuracy?
5. How could data leakage produce misleadingly high performance?
6. How might a distribution shift between training data and real-world data affect the model's performance?

**Further consideration:**

Consider the following hypothetical evaluation results:

| Evaluation Metric | Training Set | Validation Set | Test Set |
| --- | ---: | ---: | ---: |
| Accuracy | 99% | 94% | 93% |
| Precision | 99% | 93% | 92% |
| Recall | 99% | 88% | 86% |
| F1-score | 99% | 90% | 89% |

Answer the following:

1. What can you infer from the difference between training and test performance?
2. Does the reported test accuracy support the developer's claim? Why or why not?
3. What does the difference between precision and recall suggest?
4. Why should the class distribution and confusion matrix also be examined?
5. Would these results be sufficient to conclude that the model is reliable in a real-world deployment? Explain what additional evidence might be required.

**Task: Write a revised conclusion.**

Rewrite the developer's original claim as a scientifically defensible statement. Your conclusion should distinguish between what the reported results demonstrate and what remains uncertain.

<details>
<summary>Related solution</summary>

[View the solution](../../solutions/conceptual/01_machine_learning_fundamentals.md#q14-critical-evaluation-of-a-machine-learning-claim)

</details>

---

## References and Further Reading

- [PyTorch Workshop](https://github.com/mr-pylin/pytorch-workshop)
- [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course)
- [An Introduction to Statistical Learning](https://www.statlearning.com/)

## Submission Guidelines

If this assignment is being submitted for assessment:

- Submit your answers in Markdown or PDF format, as instructed by the course or instructor.
- Preserve the original question identifiers (for example, `ML-C-001`).
- Include your name and submission date.
- Make sure your explanations are your own and cite any external sources you use.
- Include tables, diagrams, and mathematical expressions where they help communicate your reasoning.
