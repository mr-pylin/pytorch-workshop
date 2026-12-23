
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

## Table of Contents

- [Machine Learning Fundamentals](#machine-learning-fundamentals)
  - [Assignment Information](#assignment-information)
  - [Instructor](#instructor)
  - [Learning Objectives](#learning-objectives)
  - [Prerequisites](#prerequisites)
  - [Table of Contents](#table-of-contents)
  - [Section 1: Foundations](#section-1-foundations)
    - [Q1. What Is Machine Learning?](#q1-what-is-machine-learning)
    - [Q2. Machine Learning vs. Traditional Programming](#q2-machine-learning-vs-traditional-programming)
    - [Q3. When Is Machine Learning Appropriate?](#q3-when-is-machine-learning-appropriate)
  - [Section 2: Models and Learning](#section-2-models-and-learning)
  - [Section 2: Models and Learning](#section-2-models-and-learning-1)
    - [Q4. Model vs. Learning Algorithm](#q4-model-vs-learning-algorithm)
    - [Q5. Features, Labels, and Predictions](#q5-features-labels-and-predictions)
    - [Q6. Parameters vs. Hyperparameters](#q6-parameters-vs-hyperparameters)
    - [Q7. Training vs. Inference](#q7-training-vs-inference)
    - [Q8. What Does It Mean for a Model to Learn?](#q8-what-does-it-mean-for-a-model-to-learn)
  - [Section 3: Generalization and Model Behavior](#section-3-generalization-and-model-behavior)
  - [Section 3: Generalization and Model Behavior](#section-3-generalization-and-model-behavior-1)
    - [Q9. Generalization](#q9-generalization)
    - [Q10. Interpolation vs. Extrapolation](#q10-interpolation-vs-extrapolation)
    - [Q11. Model Capacity](#q11-model-capacity)
    - [Q12. Inductive Bias](#q12-inductive-bias)
  - [Section 4: Putting the Concepts Together](#section-4-putting-the-concepts-together)
  - [Section 4: Putting the Concepts Together](#section-4-putting-the-concepts-together-1)
    - [Q13. Formulating a Machine-Learning Problem](#q13-formulating-a-machine-learning-problem)
    - [Q14. Critical Evaluation of a Machine-Learning Claim](#q14-critical-evaluation-of-a-machine-learning-claim)
  - [References and Further Reading](#references-and-further-reading)

---

## Section 1: Foundations

### Q1. What Is Machine Learning?

**ID:** `C-01-01`  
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
<summary>Show solution</summary>

Machine learning (ML) is a subfield of artificial intelligence (AI) that focuses on developing algorithms and models that learn patterns or relationships from data and use them to make predictions or decisions.

Instead of explicitly programming every rule required to solve a problem, we provide a learning algorithm with data from which it can obtain a model that captures relevant patterns.

**Further consideration: Email spam filter**

Manually writing rules for every possible spam email is difficult because spam varies widely in content, wording, formatting, and intent, and spammers continually change their tactics. Enumerating every characteristic of spam would be impractical and would quickly become outdated.

A machine-learning approach addresses this limitation by training a model on examples of spam and legitimate emails. The model learns patterns associated with each category from the data and uses those patterns to classify previously unseen emails, rather than relying on manually specified rules.

**1. What does it mean for a system to learn from data?**

Learning from data means using observations to identify patterns or relationships that can help a system perform a particular task.

For example, a house-price prediction model may learn that larger houses tend to have higher prices, while other factors, such as location and age, also influence the predicted price.

The model represents these learned relationships through its parameters or internal structure.

**2. What role does experience (data) play in improving performance?**

Data provides the experience from which a machine-learning algorithm can learn.

During training, the learning algorithm uses available examples to adjust the model so that its predictions better satisfy a chosen objective.

More relevant and representative data can help a model learn more reliable patterns. However, simply increasing the amount of data does not guarantee better performance. Data quality, diversity, labeling accuracy, and the suitability of the learning algorithm also matter.

**3. How can a model make predictions about unseen observations?**

A trained model applies the patterns learned from its training data to new inputs.

For example, after learning from images of cats and dogs, an image classifier can receive a new image and predict whether it contains a cat or a dog.

The model does not need to have encountered that exact image during training. Its ability to make useful predictions on unseen examples is related to **generalization**.

**4. Why is learning from data useful when explicitly programming every rule is impractical?**

Some problems involve complex patterns that are difficult to describe using manually written rules.

For example, recognizing handwritten digits requires handling differences in handwriting styles, sizes, orientations, and shapes. Writing explicit rules for every possible handwritten digit would be impractical.

Machine learning provides an alternative: the system learns useful patterns from representative examples instead of relying entirely on manually specified rules.

</details>

### Q2. Machine Learning vs. Traditional Programming

**ID:** `C-01-02`  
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
<summary>Show solution</summary>

Traditional programming and machine learning differ primarily in how the rules or relationships used to produce outputs are obtained.

In traditional programming, a programmer explicitly defines the rules. In machine learning, a learning algorithm uses data to obtain a model that captures patterns relevant to the task.

**A. Comparison**

| Aspect | Traditional Programming | Machine Learning |
| --- | --- | --- |
| Inputs during development | Input data and explicitly defined rules | Training data and a learning algorithm |
| Rules or patterns | Explicitly written by the programmer | Learned from data |
| Role of the programmer | Defines the logic and rules | Selects the model, learning algorithm, data, and training configuration |
| Role of data | Processed according to predefined rules | Used to learn model parameters or structure |
| Expected output | Result produced by executing the programmed rules | A trained model that can produce predictions |

**B. General workflows**

Traditional programming:

```text
Input Data + Explicitly Programmed Rules
                  |
                  v
                Output
```

Machine learning:

```text
Training Data + Learning Algorithm
                  |
                  v
             Trained Model
                  |
                  v
        New Input Data (Inference)
                  |
                  v
              Prediction
```

In machine learning, the learning algorithm uses training data to obtain a model. After training, the model can process new input data and produce predictions.

**Examples**

- **Traditional programming - Tax calculation:** Given an income amount and predefined tax rules, a program calculates the applicable tax. The rules are explicitly specified and do not generally need to be learned from examples.
- **Machine learning - Image classification:** Given labeled images of cats and dogs, a model learns visual patterns that help distinguish between the two categories.

The distinction is not absolute. Real-world systems often combine both approaches. For example, a fraud-detection system might use a machine-learning model to estimate the probability of fraud and explicitly programmed rules to enforce business constraints.

</details>

### Q3. When Is Machine Learning Appropriate?

**ID:** `C-01-03`  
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
<summary>Show solution</summary>

Machine learning is particularly useful when a problem involves patterns or relationships that are difficult to describe explicitly and sufficient representative data is available.

**1. Characteristics that make machine learning appropriate**

Several characteristics can indicate that machine learning is a reasonable approach:

1. **Complex relationships:** The relationship between inputs and outputs is difficult to represent using manually written rules.
2. **Availability of data:** A sufficient amount of relevant data is available for training and evaluation.
3. **Variability:** The problem involves many different patterns or situations that are difficult to enumerate explicitly.
4. **Potential for learning:** Useful patterns can be extracted from historical observations.
5. **Measurable performance:** The system's predictions or decisions can be evaluated using an appropriate performance measure.

These characteristics do not guarantee that machine learning is the best solution. Computational cost, interpretability, reliability, and simpler alternatives must also be considered.

**2. Example of a problem better solved using explicit rules**

Consider checking whether an integer is even or odd.

The rule is straightforward:

$$
\text{Even}(n) \iff n \bmod 2 = 0
$$

There is no need to train a model because the relationship is deterministic and can be expressed using a simple mathematical rule.

Using machine learning for this problem would introduce unnecessary complexity and potentially produce incorrect results.

**3. Importance of data availability, quality, and representativeness**

- **Availability:** A learning algorithm needs data to identify patterns. Insufficient data may prevent the model from learning useful relationships.
- **Quality:** Incorrect labels, missing values, measurement errors, and noise can negatively affect training.
- **Representativeness:** Training data should adequately reflect the situations the model will encounter after deployment.

For example, a facial-recognition model trained exclusively on images captured under bright lighting may perform poorly in dark environments.

**4. Can a problem be suitable in principle but impractical because of insufficient data?**

Yes.

Image classification is a suitable machine-learning task, but suppose only a few poorly labeled images are available. A model trained on such data may fail to learn reliable visual patterns.

Possible approaches include:

- Collecting more representative data.
- Using transfer learning from a pretrained model.
- Applying appropriate data augmentation.
- Simplifying the task or using an alternative method.

The suitability of a problem for machine learning and the practical feasibility of training a reliable model are separate considerations.

**Further consideration: Application examples**

| Application | More Natural Approach | Explanation |
| --- | --- | --- |
| Calculating the total shopping-cart price, including tax | Traditional programming | The calculation follows explicit mathematical and business rules. |
| Recognizing handwritten digits | Machine learning | Handwriting varies considerably, making explicit rules difficult to define. |
| Detecting fraudulent financial transactions | Machine learning, potentially combined with rules | Fraudulent behavior can involve complex and changing patterns. |
| Checking whether an integer is even or odd | Traditional programming | A simple deterministic rule solves the problem exactly. |

An alternative approach may still be useful in some circumstances:

- **Shopping-cart total:** If prices, discounts, or tax rules change frequently, or if the calculation must be audited for exactness, explicitly programmed rules remain the right choice. Machine learning would add unnecessary complexity and could introduce errors where exact results are required.
- **Handwritten digits:** If the domain is highly constrained (for example, a fixed form with a known, uniform digit style), a rule-based or template-matching method may be sufficient. Machine learning is still usually preferable when handwriting variation is large.
- **Fraud detection:** Explicit rules are useful for known prohibited patterns, regulatory constraints, and cases requiring interpretability. A hybrid system can combine learned predictions with rules for known cases.
- **Even/odd:** Traditional programming is exact and complete. A learned model would be pointless here; the only conceivable use of machine learning would be as an educational exercise.

---

## Section 2: Models and Learning

</details>

---

## Section 2: Models and Learning

### Q4. Model vs. Learning Algorithm

**ID:** `C-01-04`  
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
<summary>Show solution</summary>

A **model** defines a mathematical or computational structure that maps inputs to outputs. A **learning algorithm** is the procedure used to obtain or adjust the model using data.

These concepts are related but represent different parts of a machine-learning system.

**1. What is a machine-learning model?**

A model represents the relationship between input variables and predicted outputs.

For example, a simple linear regression model can be written as:

$$
\hat{y} = wx + b
$$

where:

- $x$ is the input feature.
- $\hat{y}$ is the predicted output.
- $w$ is the weight.
- $b$ is the bias.

The model structure specifies how the input is transformed into a prediction.

**2. What is a learning algorithm?**

A learning algorithm is the procedure used to determine the model's parameters or otherwise fit the model to training data.

For example, gradient descent adjusts the parameters of a model using the gradient of a loss function.

**3. How are they related during training?**

The model defines the function used to produce predictions. The learning algorithm uses training data and an optimization objective to adjust the model.

A simplified training process is:

```text
Training Data
     |
     v
   Model
     |
     v
 Predictions
     |
     v
 Loss Calculation
     |
     v
 Learning Algorithm
     |
     v
 Parameter Updates
     |
     +------> Repeat
```

The process continues until a stopping criterion is reached, such as a specified number of epochs or convergence of the optimization procedure.

**4. Can the same model family be trained using different learning algorithms?**

Yes.

Consider linear regression:

$$
\hat{y} = wx + b
$$

The same linear model can be fitted using different optimization methods.

For example:

- **Closed-form least squares:** Computes the optimal parameters directly under the assumptions of the ordinary least-squares problem.
- **Gradient descent:** Iteratively updates parameters in the direction that reduces the loss.

Both approaches can obtain parameters for the same linear regression model family.

The model family does not necessarily change simply because the optimization algorithm changes.

**Further consideration**

For:

$$
\hat{y} = wx + b
$$

1. **Which part represents the model?**

   The model is the function:

   $$
   f(x;w,b) = wx+b
   $$

   Its structure is linear, and its behavior depends on the parameters $w$ and $b$.

2. **What does the learning algorithm determine?**

   It determines suitable values for $w$ and $b$ using training data and an optimization procedure.

3. **Would using gradient descent or closed-form least squares change the model family?**

   No. Both methods can fit the same linear regression model family. They differ in how the parameters are obtained, not in the model's mathematical structure.

</details>

### Q5. Features, Labels, and Predictions

**ID:** `C-01-05`  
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
<summary>Show solution</summary>

Consider the house-price dataset:

| House Area (m²) | Number of Rooms | Age (Years) | Sale Price |
| ---: | ---: | ---: | ---: |
| 80 | 2 | 10 | 180,000 |
| 120 | 3 | 5 | 260,000 |
| 150 | 4 | 2 | 340,000 |
| 95 | 3 | 15 | 210,000 |

Assume that the objective is to predict the sale price.

**1. Identify the features and label**

The features are:

- House area.
- Number of rooms.
- House age.

The label is:

- Sale price.

The features are the input variables used by the model to make a prediction. The label is the target value that the model is trained to predict.

**2. What does a prediction represent?**

A prediction is the model's estimated sale price for a house based on its input features.

For example, a model might receive:

$$
\mathbf{x} =
\begin{bmatrix}
120\\
3\\
5
\end{bmatrix}
$$

and produce:

$$
\hat{y} = 270{,}000
$$

This means that the model estimates the house price to be 270,000 in the dataset's currency units.

**3. Difference between a sample and a feature**

- A **sample** is one observation or example in a dataset.
- A **feature** is one attribute or variable describing a sample.

For example, the first row is a sample, while house area is one of its features.

If a dataset contains $N$ houses and $D$ input features, its feature matrix can be represented as:

$$
X \in \mathbb{R}^{N \times D}
$$

where:

- $N$ is the number of samples.
- $D$ is the number of features.

For the provided dataset:

$$
X \in \mathbb{R}^{4 \times 3}
$$

and the target vector is:

$$
\mathbf{y} \in \mathbb{R}^{4}
$$

**4. Representing a single sample using a feature vector**

The second house can be represented as:

$$
\mathbf{x}_2 =
\begin{bmatrix}
120\\
3\\
5
\end{bmatrix}
$$

Its corresponding label is:

$$
y_2 = 260{,}000
$$

**5. Would sale price be a feature or a label if the task were to predict the number of rooms?**

It would be a feature, assuming it is available at prediction time.

The target would instead be the number of rooms.

This demonstrates that whether a variable is a feature or a label depends on the prediction task.

**Further consideration: Property ID**

A property ID uniquely identifies a house but does not necessarily contain meaningful information about its price.

- **Usefulness:** It may have no meaningful relationship with the target. However, if IDs encode location, time, or another relevant property, they could indirectly contain information.
- **Potential problems:** An ID may allow the model to memorize examples or exploit accidental correlations in the dataset.
- **Task dependence:** A variable's usefulness depends on whether it provides relevant information about the target and whether that information will be available and reliable during inference.

A particularly important issue is data leakage. If an identifier indirectly reveals information that would not be available in a real prediction scenario, using it may produce misleading evaluation results.

</details>

### Q6. Parameters vs. Hyperparameters

**ID:** `C-01-06`  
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
<summary>Show solution</summary>

Model parameters are values learned from training data, whereas hyperparameters are configuration choices that influence the model or its learning process.

**1. What are model parameters?**

Parameters are internal values that determine the model's behavior.

For example, in linear regression:

$$
\hat{y} = wx+b
$$

the weight $w$ and bias $b$ are model parameters.

**2. What are hyperparameters?**

Hyperparameters are configuration choices that control aspects of model architecture, training, or optimization.

Examples include:

- Learning rate.
- Batch size.
- Number of hidden layers.
- Number of neurons per layer.
- Weight decay coefficient.

**3. How are model parameters obtained?**

They are generally obtained by fitting the model to training data through an optimization or learning procedure.

For example, gradient descent updates parameters using:

$$
w_{t+1} =
w_t-\eta\frac{\partial L}{\partial w}
$$

$$
b_{t+1} =
b_t-\eta\frac{\partial L}{\partial b}
$$

**4. How are hyperparameters selected?**

Hyperparameters are typically selected by the developer or through a model-selection procedure.

Common approaches include:

- Manual experimentation.
- Grid search.
- Random search.
- Bayesian optimization.

Hyperparameter selection should generally use validation data rather than repeatedly evaluating against the final test set.

**5. Examples**

| Model Parameters | Hyperparameters |
| --- | --- |
| Weights | Learning rate |
| Biases | Batch size |
| Learned embedding values | Number of layers |
| Convolutional filter weights | Weight decay coefficient |

Some architectural choices, such as the number of layers, determine the model structure rather than the values learned during training.

**6. Is the learning rate a parameter or hyperparameter?**

The learning rate is a hyperparameter.

It controls the size of the parameter updates during optimization. It is not normally learned as an ordinary parameter of the model.

**Further consideration**

Given:

$$
\hat{y} = wx+b
$$

and:

$$
w_{t+1}=w_t-\eta\frac{\partial L}{\partial w}
$$

$$
b_{t+1}=b_t-\eta\frac{\partial L}{\partial b}
$$

1. **Model parameters:** $w$ and $b$.
2. **Quantities updated during training:** The model parameters $w$ and $b$.
3. **Role of the learning rate:** $\eta$ controls the step size used to update the parameters.
4. **Why it is a hyperparameter:** It controls the optimization procedure and is usually selected before or during model selection, rather than being an ordinary parameter learned directly from the training objective.

A learning-rate scheduler can change $\eta$ during training according to a predefined or adaptive schedule. It remains a training hyperparameter or optimization setting.

**Comparison table**

| Aspect | Parameters | Hyperparameters |
| --- | --- | --- |
| Purpose | Determine the model's learned behavior | Configure the model or learning process |
| How they are obtained | Learned from training data | Selected or configured by the developer or a search procedure |
| When they are determined | Updated during training | Usually selected before training or adjusted according to a schedule |
| Examples | Weights and biases | Learning rate, batch size, number of layers |

</details>

### Q7. Training vs. Inference

**ID:** `C-01-07`  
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
<summary>Show solution</summary>

Training and inference are two distinct stages in the use of a machine-learning model.

**1. What happens during training?**

During training, the model processes training examples, produces predictions, and calculates a loss that measures the discrepancy between predictions and target values.

A learning algorithm uses this loss to adjust the model parameters.

A typical supervised training iteration involves:

1. Forward pass.
2. Loss calculation.
3. Backward pass or gradient calculation.
4. Parameter update.

These steps are repeated over multiple batches and epochs.

**2. What happens during inference?**

During inference, a trained model receives new input data and produces predictions.

For example, a trained image classifier receives an image and outputs class scores or probabilities.

Inference generally does not involve calculating gradients or updating the model parameters.

**3. Are model parameters normally updated during inference?**

No.

In ordinary inference, the trained parameters remain fixed. The model uses the learned values to generate predictions.

Some specialized systems perform online learning or test-time adaptation, but these are exceptions to the standard inference workflow.

**4. Role of the training dataset**

During training, the training dataset provides examples used to fit the model.

During inference, the model normally does not require the original training dataset. It only needs the new input and the trained model.

**5. Why use a trained model during inference?**

The purpose of training is to learn patterns from data. Once a suitable model has been obtained, it can use those learned patterns to make predictions without repeating the training process for every new input.

**Further consideration: Cat and dog classification**

A typical workflow is:

1. **Dataset preparation:** Collect labeled images of cats and dogs.
2. **Preprocessing:** Resize images, convert them into tensors, and apply appropriate normalization.
3. **Model selection:** Choose a suitable architecture, such as a CNN.
4. **Training:** Feed batches of images into the model, calculate the loss, and update model parameters using an optimizer.
5. **Validation:** Evaluate the model on validation data to monitor generalization and select hyperparameters.
6. **Inference:** Provide a previously unseen image to the trained model.
7. **Prediction:** The model produces scores or probabilities for the cat and dog classes.

For example, the model might produce:

$$
\mathbf{z} =
\begin{bmatrix}
2.1\\
0.4
\end{bmatrix}
$$

where the two values are logits corresponding to the cat and dog classes.

Applying softmax produces class probabilities:

$$
P(y_i \mid \mathbf{x}) =
\frac{e^{z_i}}{\sum_j e^{z_j}}
$$

The predicted class is the one with the highest probability.

**Comparison table**

| Aspect | Training | Inference |
| --- | --- | --- |
| Main objective | Learn model parameters | Produce predictions using learned parameters |
| Input data | Training examples | New input examples |
| Parameter updates | Yes, in ordinary training | No, in ordinary inference |
| Learning algorithm | Used to optimize the model | Not normally involved |
| Expected output | A trained model and training information | Predictions, scores, or probabilities |

</details>

### Q8. What Does It Mean for a Model to Learn?

**ID:** `C-01-08`  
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
<summary>Show solution</summary>

A model learns when the training process adjusts its internal parameters or structure so that it captures useful patterns in the training data.

However, a reduction in training loss alone does not demonstrate that the model has learned patterns that generalize to unseen data.

**1. Does decreasing training loss necessarily mean useful learning?**

No.

A decreasing training loss indicates that the model is becoming better at minimizing the objective on the training data.

However, the model may simply be memorizing training examples or exploiting patterns that do not generalize.

For example, a model might learn accidental correlations between image backgrounds and class labels rather than meaningful visual characteristics of the objects.

**2. What does optimization change during training?**

Optimization changes the model parameters to reduce the chosen loss function.

For a model with parameters $\theta$, a gradient-based update can be written as:

$$
\theta_{t+1} =
\theta_t-\eta\nabla_\theta L(\theta_t)
$$

where:

- $\theta_t$ represents the parameters at iteration $t$.
- $\eta$ is the learning rate.
- $L$ is the loss function.
- $\nabla_\theta L$ is the gradient of the loss with respect to the parameters.

The gradient indicates the direction of steepest local increase in the loss. Moving in the negative gradient direction can reduce the loss for a sufficiently small step.

**3. Why evaluate data not used for parameter updates?**

Training performance measures how well the model fits the examples used for optimization.

Evaluating separate data provides evidence about how well the model handles examples it has not directly used for parameter updates.

Validation data is commonly used during model development, while test data is reserved for final evaluation.

**4. Example of good training performance but poor performance on new data**

Suppose a neural network is trained to classify cats and dogs.

It achieves 99% training accuracy but only 65% test accuracy.

This difference may indicate overfitting. The model has fitted the training examples well but has not learned patterns that generalize effectively to unseen images.

**5. Relationship between minimizing training loss and generalization**

Minimizing training loss is an important part of training, but it does not guarantee low error on unseen data.

Generalization depends on several factors, including:

- Model capacity.
- Amount and quality of training data.
- Model architecture and inductive bias.
- Regularization.
- Optimization procedure.
- Similarity between training and deployment distributions.

The objective is not simply to minimize training loss as much as possible, but to obtain a model that performs well on relevant unseen data.

**Further consideration: Training and validation loss**

Given:

| Epoch | Training Loss | Validation Loss |
| ---: | ---: | ---: |
| 1 | 0.90 | 0.95 |
| 5 | 0.55 | 0.62 |
| 10 | 0.30 | 0.38 |
| 20 | 0.12 | 0.25 |
| 30 | 0.05 | 0.40 |
| 40 | 0.02 | 0.65 |

**1. What trend do you observe in training loss?**

Training loss decreases continuously, from 0.90 to 0.02.

This indicates that the model increasingly fits the training data.

**2. What happens to validation loss after epoch 20?**

Validation loss increases after epoch 20, even though training loss continues to decrease.

This suggests that the model's performance on unseen validation examples is deteriorating.

**3. At approximately which epoch does the model achieve its lowest validation loss?**

The lowest validation loss is 0.25 at epoch 20.

**4. What might explain the difference after epoch 20?**

The increasing gap between training and validation loss suggests overfitting.

The model continues to fit the training data more closely, but its ability to generalize to validation data becomes worse.

**5. Would selecting the model from epoch 40 necessarily be a good decision?**

No.

Epoch 40 has the lowest training loss but the highest validation loss among the reported epochs.

Based on validation performance, epoch 20 would be the more reasonable checkpoint to select.

This is an example of **early stopping**, where training is stopped when validation performance stops improving.

**Loss visualization**

The following trends should appear in a line chart:

- Training loss decreases throughout training.
- Validation loss decreases until epoch 20.
- Validation loss increases after epoch 20.

The minimum validation loss provides a reasonable model-selection point, assuming the validation set is representative and the evaluation procedure is sound.

---

## Section 3: Generalization and Model Behavior

</details>

---

## Section 3: Generalization and Model Behavior

### Q9. Generalization

**ID:** `C-01-09`  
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
<summary>Show solution</summary>

Generalization is the ability of a trained model to perform well on previously unseen examples drawn from the target data distribution.

A model should not merely memorize its training examples. It should learn patterns that remain useful when it encounters new observations.

**1. What is generalization?**

Generalization refers to a model's ability to apply what it learned during training to unseen data.

For example, a handwritten-digit classifier should correctly recognize digits written by people whose handwriting styles were not included in the training dataset.

**2. Why is training performance insufficient?**

The model's parameters are optimized using training data. Therefore, good training performance only demonstrates that the model fits those examples well.

It does not establish that the model will perform similarly on new observations.

A model might memorize training examples or exploit accidental correlations that do not hold outside the training dataset.

**3. Roles of training, validation, and test datasets**

- **Training set:** Used to fit model parameters.
- **Validation set:** Used during development for model selection, hyperparameter tuning, and decisions such as early stopping.
- **Test set:** Used for final evaluation after the development decisions have been completed.

**4. Memorization vs. generalization**

- **Memorization:** The model learns specific training examples without necessarily learning the underlying patterns that apply to new data.
- **Generalization:** The model learns useful relationships that can be applied to previously unseen examples.

A model that memorizes the training dataset may achieve excellent training performance but perform poorly on new observations.

**5. Low training error but high test error**

Yes.

This behavior is commonly associated with overfitting.

The model fits the training data well but fails to generalize to the test data.

**Comparison table**

| Dataset | Main Purpose | Used for Parameter Updates? | Typical Use |
| --- | --- | --- | --- |
| Training | Fit the model | Yes | Learning model parameters |
| Validation | Guide model development | No, in standard training | Hyperparameter selection and early stopping |
| Test | Estimate final performance | No | Final model evaluation |

**Further consideration: Dataset organization**

Given:

- 7,000 training images.
- 1,500 validation images.
- 1,500 test images.

**1. Purpose of each subset**

- Training images are used to learn the model parameters.
- Validation images are used to compare model configurations and guide development decisions.
- Test images are used to estimate the final performance of the selected model.

**2. Why should test data not repeatedly be used for hyperparameter selection?**

Repeatedly selecting configurations based on test performance introduces information from the test set into the development process.

Even if the model parameters are not directly updated using test examples, repeated decisions based on test results can indirectly overfit the development process to the test set.

Consequently, the reported test performance may become optimistically biased.

**3. What happens if test information influences development?**

The test set no longer provides a fully independent estimate of the final model's performance.

A separate, untouched evaluation dataset may be needed to obtain a more reliable estimate.

**4. Why should test data represent real-world data?**

The objective of evaluation is to estimate how the model will perform after deployment.

If the test set differs significantly from the deployment distribution, its performance may not accurately reflect real-world behavior.

For example, a model trained and tested exclusively on daylight images may perform poorly when deployed in nighttime conditions.

A representative test set is important, although distribution shifts can still occur after deployment.

</details>

### Q10. Interpolation vs. Extrapolation

**ID:** `C-01-10`  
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
<summary>Show solution</summary>

Interpolation and extrapolation describe predictions made inside or outside the range of observations available during training.

**1. Predicting a house price for an area of 120 m²**

This is interpolation because 120 m² is within the training range of 50-200 m².

**2. Predicting a house price for an area of 300 m²**

This is extrapolation because 300 m² is outside the training range.

**3. Why can extrapolation be more challenging?**

Interpolation uses inputs within the range covered by training observations.

Extrapolation requires the model to extend its learned relationship beyond the observed range.

The relationship learned from training data may not remain valid outside that range.

For example, house prices may not increase linearly with area for very large properties.

**4. Does good interpolation guarantee reliable extrapolation?**

No.

A model may accurately approximate the relationship within the training range but produce unreliable predictions outside it.

Good interpolation performance does not establish that the model has learned the correct relationship for all possible inputs.

**5. How do model assumptions affect extrapolation?**

The model's mathematical structure influences how it extends learned relationships beyond the training range.

For example, a linear regression model assumes a linear relationship:

$$
\hat{y}=wx+b
$$

It will continue that linear relationship for inputs outside the training range, even if the actual relationship becomes nonlinear.

**Comparison table**

| Aspect | Interpolation | Extrapolation |
| --- | --- | --- |
| Prediction range | Within the observed training range | Outside the observed training range |
| Relationship to training observations | Between or within observed values | Beyond observed values |
| Typical difficulty | Often easier | Often more challenging |
| Main source of uncertainty | Imperfect estimation and data noise | Unverified assumptions about behavior beyond observed data |

**Further consideration: Numerical example**

Given:

$$
\hat{y}=2x+10
$$

with training inputs between 0 and 100.

**1. Prediction for $x=50$**

$$
\hat{y}=2(50)+10
$$

$$
\boxed{\hat{y}=110}
$$

**2. Prediction for $x=150$**

$$
\hat{y}=2(150)+10
$$

$$
\boxed{\hat{y}=310}
$$

**3. Identify interpolation and extrapolation**

| Input | Prediction | Type |
| ---: | ---: | --- |
| 50 | 110 | Interpolation |
| 150 | 310 | Extrapolation |

The input 50 is inside the training range, while 150 is outside it.

**4. Is the prediction for $x=150$ necessarily reliable?**

No.

The model can calculate a numerical output for any input, but producing an output does not establish its reliability.

The learned linear relationship may not hold beyond the training range.

</details>

### Q11. Model Capacity

**ID:** `C-01-11`  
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
<summary>Show solution</summary>

Model capacity refers to the ability of a model to represent different functions or relationships between inputs and outputs.

A model with higher capacity can generally represent a wider range of complex relationships than a model with lower capacity.

**1. Low vs. high model capacity**

- **Low-capacity model:** Has limited flexibility and may be unable to represent complex patterns.
- **High-capacity model:** Has greater flexibility and can represent more complex relationships.

For example, a linear regression model has a relatively restricted functional form, while a deep neural network can represent much more complex nonlinear relationships.

**2. How does capacity affect fitting training data?**

A model with insufficient capacity may fail to capture important patterns in the training dataset.

A model with high capacity may fit the training data very closely, including noise or accidental patterns.

**3. Relationship with underfitting and overfitting**

- **Underfitting:** The model is too limited to capture important relationships. It generally exhibits poor training performance and poor generalization.
- **Overfitting:** The model fits training data very closely but performs poorly on unseen data.

Insufficient capacity can contribute to underfitting, while excessive effective capacity relative to the available data and regularization can contribute to overfitting.

**4. Does increasing capacity always improve generalization?**

No.

Increasing capacity can improve performance when the original model is underfitting.

However, once the model has sufficient capacity, further increases may allow it to fit noise or irrelevant details in the training data.

Generalization depends on more than model capacity alone. Data quantity and quality, regularization, architecture, optimization, and the relationship between training and deployment data also matter.

**5. Relationship between capacity, training error, and generalization**

Increasing model capacity often makes it possible to reduce training error.

However, a lower training error does not necessarily correspond to lower test error.

The goal is to select a model that captures relevant patterns while maintaining good performance on unseen data.

**Comparison table**

| Aspect | Low-Capacity Model | High-Capacity Model |
| --- | --- | --- |
| Ability to represent complex patterns | Limited | Greater |
| Ability to fit training data | May be insufficient | Can be very high |
| Risk of underfitting | Generally higher | Generally lower |
| Risk of overfitting | Often lower | Can be higher |
| Generalization behavior | May fail to capture relevant patterns | Can generalize well or overfit, depending on the data and training procedure |

**Further consideration: Model comparison**

Given:

| Model | Training Error | Test Error |
| --- | ---: | ---: |
| Model A | 0.35 | 0.38 |
| Model B | 0.05 | 0.10 |
| Model C | 0.01 | 0.42 |

**1. Which model appears to underfit?**

Model A.

Its training error is relatively high, suggesting that it may not capture the underlying patterns sufficiently.

**2. Which model appears to overfit?**

Model C.

It has extremely low training error but much higher test error.

The large difference suggests that it fits the training data very closely without generalizing effectively.

**3. Which model provides the best generalization performance?**

Model B.

It has the lowest test error:

$$
E_{\text{test}}=0.10
$$

**4. Does the lowest training error guarantee the best predictions on unseen data?**

No.

Model C has the lowest training error, but its test error is 0.42, which is substantially worse than Model B's test error.

This illustrates why evaluation on unseen data is necessary.

**5. Techniques that could improve Model C's generalization**

Possible techniques include:

- **Regularization:** Penalize overly complex parameter configurations, for example through L1 or L2 regularization.
- **Data augmentation:** Increase training-data diversity using transformations that preserve the target label.
- **Early stopping:** Stop training when validation performance stops improving.
- **Reducing model capacity:** Use a simpler architecture if the current model is unnecessarily complex.
- **Increasing training data:** Collect additional representative examples.
- **Dropout:** Randomly deactivate units during training to discourage certain forms of co-adaptation.

The appropriate technique depends on the actual cause of overfitting.

</details>

### Q12. Inductive Bias

**ID:** `C-01-12`  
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
<summary>Show solution</summary>

Inductive bias refers to the assumptions or preferences that a learning algorithm uses to generalize beyond its training data.

These assumptions help determine which solutions are preferred when multiple models or functions can explain the observed training examples.

**1. Why does a learning algorithm need assumptions?**

A finite training dataset cannot describe every possible input and its corresponding output.

Many different functions may fit the same training observations but behave differently on unseen examples.

Without assumptions or preferences, the learning algorithm has insufficient information to determine which of these possible relationships is most appropriate.

Inductive bias provides a basis for choosing among possible solutions.

**2. How can model architecture introduce inductive bias?**

An architecture determines how information is represented and processed.

For example, CNNs use local connectivity and parameter sharing. These design choices encourage the model to learn local spatial patterns that can occur at different image locations.

Similarly, recurrent neural networks introduce a sequential processing structure that encourages the modeling of temporal dependencies.

**3. Examples of inductive bias**

Examples include:

- **CNNs:** Encourage local spatial feature extraction and translation equivariance through convolution.
- **RNNs:** Use recurrent connections to process sequences while maintaining a hidden state.
- **Transformers:** Use attention mechanisms to model relationships between sequence elements without relying on recurrence.
- **Linear regression:** Assumes a linear relationship between the input features and the predicted output.

These assumptions influence which relationships are easier for a model to represent and learn.

**4. Can inductive bias help or hurt performance?**

Yes.

An appropriate inductive bias can improve learning efficiency and generalization.

For example, the local structure of CNNs is useful for many image-processing tasks because nearby pixels often contain related information.

However, an unsuitable inductive bias can restrict the model or encourage assumptions that do not match the task.

For example, a model that assumes a linear relationship may perform poorly when the actual relationship is strongly nonlinear.

**5. How does suitability depend on the task and dataset?**

The usefulness of an inductive bias depends on whether its assumptions are consistent with the underlying structure of the data.

A CNN's spatial assumptions are often useful for images. However, if spatial arrangement is irrelevant to a particular task, those assumptions may not provide the same benefit.

**Further consideration: Convolutional Neural Networks**

**1. What assumptions about image structure are encouraged by convolutional layers?**

Convolutional layers encourage the model to learn local spatial patterns, such as edges, textures, and shapes.

They also encourage similar features to be detected at different spatial locations.

**2. How do local connectivity and parameter sharing contribute?**

- **Local connectivity:** Each convolutional filter processes a local region of the input rather than connecting independently to every spatial position.
- **Parameter sharing:** The same filter weights are applied across different spatial locations.

These properties allow the model to detect similar local patterns throughout an image while using fewer parameters than an equivalent fully connected operation over the same input.

**3. What is translation equivariance?**

Translation equivariance means that translating an input causes a corresponding translation in the output feature representation, under the assumptions of the convolution operation and ignoring boundary effects.

If a feature appears at a different location in the input, the corresponding feature activation can appear at the shifted location in the output.

This property follows from applying shared convolutional filters across spatial positions.

Translation equivariance is different from translation invariance.

- **Equivariance:** The output changes in a corresponding way when the input is translated.
- **Invariance:** The output remains unchanged when the input is translated.

Convolution itself is generally translation-equivariant, not inherently translation-invariant. Pooling, global aggregation, and other architectural choices can contribute to approximate or task-specific invariance.

**4. Why are these properties beneficial for image classification?**

Objects can appear at different locations in an image.

A CNN can detect similar local features at different positions because its filters are shared spatially.

Local connectivity also allows the network to build increasingly complex representations from local patterns.

These properties make CNNs effective for many image-related tasks.

**5. Can these assumptions become limiting?**

Yes.

For some tasks, the exact spatial position of a feature is important.

For example, in certain medical-image applications, the location of a particular structure may be essential for diagnosis.

An architecture or pooling strategy that removes too much spatial information could make the task more difficult.

**Comparison table**

| Architecture | Example of Inductive Bias | Potential Benefit |
| --- | --- | --- |
| Convolutional Neural Network (CNN) | Local connectivity and spatial parameter sharing | Efficiently learns local spatial patterns and reuses them across image locations |
| Recurrent Neural Network (RNN) | Sequential processing with a recurrent hidden state | Models dependencies across sequence elements |
| Transformer | Attention-based interactions between sequence elements | Models relationships between distant elements without requiring recurrent processing |

A transformer does not inherently assume that nearby sequence elements must be more strongly related than distant ones. Positional information is generally required to represent sequence order.

---

## Section 4: Putting the Concepts Together

</details>

---

## Section 4: Putting the Concepts Together

### Q13. Formulating a Machine-Learning Problem

**ID:** `C-01-13`  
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
<summary>Show solution</summary>

The task of classifying images of cats and dogs can be formulated as a supervised binary classification problem.

**A. Problem Definition**

**1. What is the input data?**

The input data consists of images containing cats or dogs.

Each image is represented numerically, typically as a tensor containing pixel values.

**2. What is the target label?**

The target label identifies the class of each image.

For example:

- `0`: Cat.
- `1`: Dog.

The numerical encoding is arbitrary as long as it is used consistently.

**3. Classification or regression?**

This is a classification problem because the objective is to assign each input image to one of a finite number of categories.

It is not a regression problem because the target is a class label rather than a continuous numerical quantity.

**4. Binary or multiclass classification?**

It is binary classification because there are exactly two possible classes: cats and dogs.

**B. Data Representation**

**1. How can an image be represented numerically?**

A digital image can be represented as a collection of pixel values.

For a color image, each pixel typically contains red, green, and blue channel values.

These values are often represented as integers in the range 0-255 or normalized floating-point values.

**2. What do the dimensions of a color image tensor represent?**

A color image is commonly represented using three dimensions:

$$
C \times H \times W
$$

where:

- $C$: Number of channels.
- $H$: Image height.
- $W$: Image width.

For a standard RGB image:

$$
C=3
$$

For example, an RGB image with height 224 and width 224 has the shape:

$$
3 \times 224 \times 224
$$

A batch of images is commonly represented in PyTorch as:

$$
N \times C \times H \times W
$$

where $N$ is the batch size.

**3. How would you encode the target labels?**

One possible encoding is:

$$
\text{Cat}=0,\qquad \text{Dog}=1
$$

The labels can be represented as integer class indices.

**C. Model and Learning**

**1. What should the model produce?**

A model can produce two logits, one for each class:

$$
\mathbf{z} =
\begin{bmatrix}
z_{\text{cat}}\\
z_{\text{dog}}
\end{bmatrix}
$$

The logits can be converted into class probabilities using softmax:

$$
P(y=i\mid\mathbf{x}) =
\frac{e^{z_i}}{e^{z_{\text{cat}}}+e^{z_{\text{dog}}}}
$$

The predicted class is the one with the highest probability.

**2. What role does the learning algorithm play?**

The learning algorithm adjusts the model parameters using training examples and a loss function.

For example, gradient-based optimization can update the weights of a CNN to reduce classification loss.

**3. What training objective or loss function could be used?**

Cross-entropy loss is a common choice for classification.

For a single example with two classes:

$$
L = -\sum_{i=1}^{2} y_i \log(p_i)
$$

where:

- $y_i$ is the target indicator for class $i$.
- $p_i$ is the predicted probability for class $i$.

For a batch of $N$ examples, the mean cross-entropy loss is:

$$
L_{\text{mean}} =
-\frac{1}{N}
\sum_{n=1}^{N}
\sum_{i=1}^{2}
y_{n,i}\log(p_{n,i})
$$

In PyTorch, a model that outputs two logits can be trained using `torch.nn.CrossEntropyLoss`. The target labels are integer class indices, and the loss function internally applies the appropriate log-softmax operation.

**4. What does minimizing the loss mean?**

Minimizing cross-entropy encourages the model to assign higher probabilities to the correct classes.

For example, if an image contains a cat, the objective encourages the model to increase the predicted probability of the cat class.

**D. Dataset Organization and Evaluation**

**1. Roles of training, validation, and test datasets**

- Training: Used to learn model parameters.
- Validation: Used to guide model selection and hyperparameter tuning.
- Test: Used to estimate final performance on unseen data.

**2. Which dataset is used for parameter updates?**

The training dataset.

**3. Which dataset is used to select hyperparameters?**

The validation dataset.

**4. How would you evaluate the final model?**

Possible evaluation metrics include:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.

The appropriate metrics depend on the application and the relative importance of different types of classification errors.

**5. Why might accuracy alone be insufficient?**

Accuracy measures the proportion of correct predictions:

$$
\text{Accuracy} =
\frac{TP+TN}{TP+TN+FP+FN}
$$

where:

- $TP$: True positives.
- $TN$: True negatives.
- $FP$: False positives.
- $FN$: False negatives.

If the dataset is imbalanced, a model may achieve high accuracy by predicting the majority class frequently while performing poorly on the minority class.

Precision, recall, F1-score, and the confusion matrix provide additional information about classification behavior.

**Further consideration: Class imbalance**

Suppose the dataset contains:

- 9,000 cat images.
- 1,000 dog images.

**1. How might class imbalance affect the model?**

The model may become biased toward predicting the majority class.

For example, a classifier that predicts every image as a cat would achieve:

$$
\text{Accuracy}=\frac{9000}{10000}=90\%
$$

Despite its high accuracy, the classifier would fail to recognize every dog image.

**2. Could a model achieve high accuracy while performing poorly on one class?**

Yes.

The previous example demonstrates this. The classifier achieves 90% accuracy but has zero recall for the dog class.

**3. Which additional metrics could reveal this problem?**

Useful metrics include:

- **Precision:** Measures how many predicted positive examples are actually positive.
- **Recall:** Measures how many actual positive examples are correctly identified.
- **F1-score:** Combines precision and recall using their harmonic mean.
- **Confusion matrix:** Shows the number of correct and incorrect predictions for each class.
- **Balanced accuracy:** Computes the average recall across classes.

For a binary classification problem:

$$
\text{Precision}=\frac{TP}{TP+FP}
$$

$$
\text{Recall}=\frac{TP}{TP+FN}
$$

$$
F_1=2\cdot
\frac{\text{Precision}\cdot\text{Recall}}
{\text{Precision}+\text{Recall}}
$$

</details>

### Q14. Critical Evaluation of a Machine-Learning Claim

**ID:** `C-01-14`  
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
<summary>Show solution</summary>

The developer's claim is:

> "My neural network achieves 99% accuracy on the training dataset, so it is a highly reliable model and will perform well on real-world data."

This conclusion is not justified by the reported evidence.

A training accuracy of 99% indicates that the model correctly classifies most training examples. However, it does not establish that the model will perform similarly on unseen data or after deployment.

**1. What information is missing?**

Several important details are missing:

- Validation and test performance.
- Dataset size and class distribution.
- Data collection and labeling procedures.
- Whether the training and test datasets are independent.
- Whether data leakage occurred.
- Evaluation metrics beyond accuracy.
- Whether the evaluation data represents the deployment environment.
- Model architecture and training configuration.
- Comparison with appropriate baselines.
- Variability across different training runs or data splits.

Without this information, the reliability of the model cannot be established.

**2. Why is training accuracy insufficient?**

Training accuracy measures performance on examples used to fit the model.

A high training accuracy may indicate that the model has learned useful patterns, but it may also indicate memorization or overfitting.

A model must be evaluated on appropriately separated, unseen data to obtain evidence about generalization.

**3. Additional experiments and evaluations**

The developer should perform the following:

1. Evaluate the model on a validation dataset during development.
2. Evaluate the selected model on an independent test dataset.
3. Report precision, recall, F1-score, and a confusion matrix.
4. Compare performance against simple and relevant baseline models.
5. Examine performance separately for different classes and important subgroups.
6. Check for data leakage and duplicated or near-duplicated examples across dataset splits.
7. Evaluate the model on data collected under conditions similar to deployment.
8. Repeat training with different random seeds or data splits to assess variability.

For a high-stakes application, additional evaluation of calibration, robustness, failure modes, and operational performance may also be necessary.

**4. How can class imbalance affect accuracy?**

Suppose 95% of the dataset belongs to one class.

A model that always predicts that majority class achieves 95% accuracy without correctly identifying any minority-class examples.

Therefore, accuracy alone can be misleading.

The class distribution should be examined alongside class-specific precision, recall, F1-score, and the confusion matrix.

**5. How can data leakage produce misleadingly high performance?**

Data leakage occurs when information that should not be available during training or model selection influences the learning process.

Examples include:

- Duplicated or near-duplicated samples appearing in both training and test sets.
- Using target information as an input feature.
- Performing preprocessing using information from the full dataset when it should be fitted only on the training data.
- Including information that would not be available at prediction time.

Leakage can make evaluation results appear much better than the model's actual performance on independent data.

**6. How can distribution shift affect real-world performance?**

Distribution shift occurs when the data encountered after deployment differs from the data used during training.

For example, an image classifier trained using high-resolution daylight images may perform poorly on low-resolution images captured at night.

Even a model with strong test performance may fail if the test data does not represent the deployment environment.

**Further consideration: Evaluation results**

Given:

| Evaluation Metric | Training Set | Validation Set | Test Set |
| --- | ---: | ---: | ---: |
| Accuracy | 99% | 94% | 93% |
| Precision | 99% | 93% | 92% |
| Recall | 99% | 88% | 86% |
| F1-score | 99% | 90% | 89% |

**1. What can be inferred from the difference between training and test performance?**

The model performs better on the training set than on the validation and test sets.

The difference suggests some degree of overfitting or a difference between the training and evaluation data distributions.

The results do not establish the exact cause, but they indicate that training performance overestimates performance on unseen examples.

**2. Does the test accuracy support the developer's claim?**

The 93% test accuracy provides evidence that the model performs reasonably well on the evaluated test dataset.

However, it does not by itself establish that the model is highly reliable in real-world deployment.

Reliability depends on the application, the cost of different errors, the representativeness of the test set, and other evaluation results.

**3. What does the difference between precision and recall suggest?**

Test precision is 92%, while test recall is 86%.

This indicates that the model's precision is higher than its recall for the positive class under the reported metric convention.

In other words, among the examples predicted as positive, a relatively high proportion are correct. However, the model misses a larger proportion of actual positive examples.

The practical importance of this difference depends on which class is defined as positive and the consequences of false positives and false negatives.

**4. Why examine class distribution and the confusion matrix?**

The confusion matrix provides a breakdown of true positives, true negatives, false positives, and false negatives.

It can reveal whether the model performs poorly on a particular class, even when overall accuracy appears high.

Class distribution is also important because an imbalanced dataset can make accuracy misleading.

**5. Are these results sufficient to establish real-world reliability?**

No.

They provide useful evidence of performance on the evaluated datasets, but additional information is needed.

For example:

- The test set should be independent and representative of deployment data.
- Class-specific performance should be examined.
- The model should be evaluated under realistic operating conditions.
- Data leakage should be ruled out.
- Variability across repeated experiments should be assessed.
- The consequences of false positives and false negatives should be considered.
- Distribution shifts and failure cases should be investigated.

**Task: Revised conclusion**

A scientifically defensible conclusion would be:

> The neural network achieved 99% accuracy on the training dataset and 93% accuracy on the test dataset. These results indicate that the model performs well on the evaluated data, although the difference between training and test performance suggests some degree of overfitting or distributional differences. The reported precision, recall, and F1-score provide additional evidence about its classification performance. However, further investigation of class distribution, data leakage, evaluation-set representativeness, and performance under real-world conditions is necessary before concluding that the model is reliable for deployment.

The key distinction is between demonstrating good performance on a particular evaluation dataset and establishing reliable performance in the intended deployment environment.

</details>

---

## References and Further Reading

- [PyTorch Workshop](https://github.com/mr-pylin/pytorch-workshop)
- [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course)
- [An Introduction to Statistical Learning](https://www.statlearning.com/)
