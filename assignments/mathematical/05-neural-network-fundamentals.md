# Neural Network Fundamentals

This assignment covers the mathematical foundations of neural networks: the per-neuron computation, the per-layer matrix form, the multi-layer forward pass, parameter counting, the algebraic necessity of nonlinearity, the geometric limits of single-neuron classifiers, and the gradients of neuron outputs. It is a **mathematical** assessment: questions emphasize hand computation, derivation, and verification. Every answer involves working with concrete numbers, matrix shapes, and algebraic manipulations rather than explaining concepts.

## Assignment Information

| Field | Description |
| --- | --- |
| **Topic** | Neural Network Fundamentals |
| **Category** | Mathematical |
| **Difficulty** | Beginner to Advanced |
| **Question Count** | 13 |

## Instructor

- **Name:** Amirhossein Heydari
- **Email:** [amirhosseinheydari78@gmail.com](mailto:amirhosseinheydari78@gmail.com)
- **GitHub:** [mr-pylin](https://github.com/mr-pylin)

## Learning Objectives

After completing this assignment, you should be able to:

- Compute the output of a single artificial neuron with different activation functions.
- Compute the pre-activation and post-activation values for a neuron given concrete weights and inputs.
- Determine the geometric decision boundary of a single-neuron classifier.
- Perform a forward pass through a fully connected layer in matrix form.
- Perform a forward pass through an entire MLP step by step.
- Compute the parameter count of a layer and of an MLP.
- Verify that stacking linear layers without activations collapses to a single linear layer.
- Show that XOR is not linearly separable.
- Construct a hidden layer that solves XOR.
- Compute the gradient of a neuron output with respect to its inputs and parameters.
- Reason about depth and width trade-offs in terms of parameter counts.

## Prerequisites

- Linear algebra: vectors, matrices, matrix multiplication, transposes.
- Calculus: chain rule, piecewise derivatives.
- Familiarity with the sigmoid, tanh, ReLU, and GELU functions.

## Table of Contents

- [Neural Network Fundamentals](#neural-network-fundamentals)
  - [Assignment Information](#assignment-information)
  - [Instructor](#instructor)
  - [Learning Objectives](#learning-objectives)
  - [Prerequisites](#prerequisites)
  - [Table of Contents](#table-of-contents)
  - [Section 1: The Artificial Neuron](#section-1-the-artificial-neuron)
    - [Q1. Single Neuron Forward Computation](#q1-single-neuron-forward-computation)
    - [Q2. Activations and Their Values](#q2-activations-and-their-values)
    - [Q3. Decision Boundary of a Linear Neuron](#q3-decision-boundary-of-a-linear-neuron)
  - [Section 2: Layers](#section-2-layers)
    - [Q4. Layer Forward Pass](#q4-layer-forward-pass)
    - [Q5. Parameter Count of a Layer](#q5-parameter-count-of-a-layer)
    - [Q6. Batch Forward Pass](#q6-batch-forward-pass)
  - [Section 3: Networks](#section-3-networks)
    - [Q7. MLP Forward Pass Step-by-Step](#q7-mlp-forward-pass-step-by-step)
    - [Q8. Parameter Count of an MLP](#q8-parameter-count-of-an-mlp)
    - [Q9. Depth vs Width with Equal Parameters](#q9-depth-vs-width-with-equal-parameters)
  - [Section 4: Expressive Power](#section-4-expressive-power)
    - [Q10. Linear Layer Composition Collapse](#q10-linear-layer-composition-collapse)
    - [Q11. XOR: Linear Separability Check](#q11-xor-linear-separability-check)
    - [Q12. XOR: Constructing the Hidden Layer](#q12-xor-constructing-the-hidden-layer)
  - [Section 5: Gradients](#section-5-gradients)
    - [Q13. Gradient of a Neuron Output](#q13-gradient-of-a-neuron-output)
  - [References and Further Reading](#references-and-further-reading)

---

## Section 1: The Artificial Neuron

### Q1. Single Neuron Forward Computation

**ID:** `M-05-01`  
**Difficulty:** Beginner

A neuron computes $z = \mathbf{w}^\top \mathbf{x} + b$ followed by an activation $a = f(z)$. Given

$$
\mathbf{x} = (2, -1, 3)^\top, \quad \mathbf{w} = (0.5, -1.5, 2)^\top, \quad b = 0.2
$$

and $f = \text{ReLU}$:

1. Compute the pre-activation $z$ term by term.
2. Apply ReLU to obtain $a$.
3. Now suppose $f$ is the sigmoid $\sigma$. Compute $\sigma(z)$ exactly and then numerically.
4. Now suppose $f$ is $\tanh$. Compute $\tanh(z)$ numerically.
5. Now suppose $f$ is the identity. What is $a$?
6. Which of these four activations produces the largest output for this input, and which produces the smallest? Explain.

**Further consideration:**

Fix $\mathbf{x} = (1, 1, 1)^\top$ and $b = 0$. Find all weight vectors $\mathbf{w} = (w_1, w_2, w_3)$ such that the ReLU activation produces $a = 0$. Describe the set geometrically.

<details>
<summary>Solution</summary>

**1. Pre-activation**

$$
z = w_1 x_1 + w_2 x_2 + w_3 x_3 + b
$$
$$
= 0.5 \cdot 2 + (-1.5) \cdot (-1) + 2 \cdot 3 + 0.2 = 1 + 1.5 + 6 + 0.2 = 8.7.
$$

**2. ReLU**

$$
a = \text{ReLU}(8.7) = 8.7
$$
since $8.7 > 0$.

**3. Sigmoid**

$$
\sigma(z) = \frac{1}{1 + e^{-z}} = \frac{1}{1 + e^{-8.7}}.
$$

$e^{-8.7} \approx 0.0001665858$. So:
$$
\sigma(8.7)=\frac{1}{1+e^{-8.7}}
\approx \frac{1}{1+0.0001665858}
\approx 0.99983344.
$$

**4. Tanh**

Using the identity $\tanh(z) = 2\sigma(2z) - 1$, with $2z = 17.4$:
$$
\sigma(17.4) = \frac{1}{1 + e^{-17.4}} \approx \frac{1}{1 + 2.7 \times 10^{-8}} \approx 1.0000000.
$$

$\tanh(8.7) = 2\sigma(17.4) - 1 \approx 2(1.0000000) - 1 = 1.0000000$ (to within numerical precision).

More precisely, using $\tanh(8.7) = \frac{e^{8.7} - e^{-8.7}}{e^{8.7} + e^{-8.7}}$:

- $e^{8.7} \approx 6002.9$.
- $e^{-8.7} \approx 0.000166$.
- $\tanh(8.7) \approx \frac{6002.9 - 0.000166}{6002.9 + 0.000166} \approx 0.99999994$.

**5. Identity**

$$
a = z = 8.7.
$$

**6. Comparison**

- **Identity:** $a = 8.7$ (largest).
- **ReLU:** $a = 8.7$ (tied with identity).
- **Tanh:** $a \approx 1.0$ (saturated).
- **Sigmoid:** $a \approx 0.9998$ (saturated).

The identity and ReLU outputs are the largest because they do not bound the output. Sigmoid and tanh bound the output (to $(0, 1)$ and $(-1, 1)$), so they saturate at this value of $z$. The sigmoid output is slightly smaller than tanh because the sigmoid approaches $1$ asymptotically from below, while tanh approaches $1$ from below at a faster rate.

**Further consideration: when ReLU produces zero**

For $\mathbf{x} = (1, 1, 1)^\top$, $b = 0$, we need $\mathbf{w}^\top \mathbf{x} = w_1 + w_2 + w_3 \le 0$.

The set is the half-space:
$$
\{(w_1, w_2, w_3) : w_1 + w_2 + w_3 \le 0\}.
$$

Geometrically, this is a half-space bounded by the plane $w_1 + w_2 + w_3 = 0$, with the normal vector $(1, 1, 1)$. On the boundary plane, ReLU outputs exactly zero. On the "negative" side (where the sum is $< 0$), ReLU also outputs zero. Only on the "positive" side does ReLU output the positive pre-activation value.

</details>

---

### Q2. Activations and Their Values

**ID:** `M-05-02`  
**Difficulty:** Beginner

For the pre-activation value $z = -2$:

1. Compute $\text{ReLU}(z)$.
2. Compute $\sigma(z)$ numerically (using $e \approx 2.7183$).
3. Compute $\tanh(z)$ numerically (using the identity $\tanh(z) = 2\sigma(2z) - 1$ and your computation from part 2).
4. Compute $\text{LeakyReLU}(z)$ for $\alpha = 0.01$.
5. Compute $\text{GELU}(z) = z \Phi(z)$ numerically, using $\Phi(-2) \approx 0.0228$.
6. Compare the five outputs. Which activations produce nonzero gradients at $z = -2$? (Recall the derivative behavior from prior calculus knowledge.)

**Further consideration:**

Using the identity $\tanh(z) = 2\sigma(2z) - 1$, verify your computation of $\tanh(-2)$ in part 3. Then compute $\tanh(-2)$ again by directly computing $\frac{e^{-2} - e^{2}}{e^{-2} + e^{2}}$. Do the two values agree?

<details>
<summary>Solution</summary>

**1. ReLU**

$$
\text{ReLU}(-2) = 0.
$$

**2. Sigmoid**

$$
\sigma(-2) = \frac{1}{1 + e^{2}} = \frac{1}{1 + 7.3891} = \frac{1}{8.3891} \approx 0.1192.
$$

**3. Tanh via identity**

Using $\tanh(z) = 2\sigma(2z) - 1$ with $z = -2$:

- $2z = -4$.
- $\sigma(-4) = 1/(1 + e^4) = 1/(1 + 54.598) \approx 1/55.598 \approx 0.01799$.

$$
\tanh(-2) = 2(0.01799) - 1 \approx 0.03598 - 1 = -0.96402.
$$

**4. Leaky ReLU ($\alpha = 0.01$)**

$$
\text{LeakyReLU}(-2) = 0.01 \cdot (-2) = -0.02.
$$

**5. GELU**

$$
\text{GELU}(-2) = -2 \cdot \Phi(-2) = -2 \cdot 0.0228 = -0.0456.
$$

**6. Comparison and gradients**

| Activation | Value at $z=-2$ | Nonzero derivative at $z=-2$? |
| --- | ---: | --- |
| ReLU | $0$ | No (derivative $= 0$) |
| Sigmoid | $\approx 0.1192$ | Yes ($\sigma'(-2) = \sigma(1-\sigma) \approx 0.1050$) |
| Tanh | $\approx -0.9640$ | Yes ($\tanh'(-2) = 1 - \tanh^2 \approx 0.0707$) |
| LeakyReLU | $-0.02$ | Yes (derivative $= 0.01$) |
| GELU | $\approx -0.0456$ | Yes (derivative $\approx -0.0852$) |

For GELU, the derivative is
$$
\frac{d}{dz}\operatorname{GELU}(z)=\Phi(z)+z\phi(z),
$$
so at $z=-2$,
$$
\operatorname{GELU}'(-2)
\approx 0.02275+(-2)(0.05399)
\approx -0.08523.
$$
Only ReLU produces a zero gradient at $z = -2$ - this is the "dead neuron" case. The other activations all produce nonzero gradients, allowing learning to continue.

**Further consideration: direct tanh computation**

$$
\tanh(-2) = \frac{e^{-2} - e^{2}}{e^{-2} + e^{2}}.
$$

- $e^{-2} \approx 0.13534$.
- $e^{2} \approx 7.3891$.
- Numerator: $0.13534 - 7.3891 = -7.25376$.
- Denominator: $0.13534 + 7.3891 = 7.52444$.

$$
\tanh(-2) = \frac{-7.25376}{7.52444} \approx -0.96403.
$$

This matches the value computed via $\sigma$. $\checkmark$

</details>

---

### Q3. Decision Boundary of a Linear Neuron

**ID:** `M-05-03`  
**Difficulty:** Intermediate

Consider a single neuron with weights $\mathbf{w} = (2, -3)^\top$ and bias $b = 1$, output $\hat{y} = \text{sign}(\mathbf{w}^\top \mathbf{x} + b)$.

1. Write the decision boundary equation $\mathbf{w}^\top \mathbf{x} + b = 0$ and solve for $x_2$ in terms of $x_1$.
2. Evaluate the pre-activation at the points $(0, 0)$, $(1, 0)$, $(0, 1)$, $(1, 1)$, $(2, 2)$, and classify each as positive or negative.
3. Sketch the decision boundary and indicate which side is positive.
4. Compute the perpendicular distance from the origin to the decision boundary, using the formula $d = |b| / \|\mathbf{w}\|_2$.
5. Compute the distance from the point $(1, 1)$ to the boundary.
6. Now suppose $b$ is changed to $-2$. Describe how the decision boundary changes (shift direction and magnitude).

**Further consideration:**

Consider the point $\mathbf{p} = (0, 0)$. Find the nearest point $\mathbf{p}^*$ on the decision boundary $2x_1 - 3x_2 + 1 = 0$ to $\mathbf{p}$. Verify by computing that the vector $\mathbf{p}^* - \mathbf{p}$ is perpendicular to the boundary.

<details>
<summary>Solution</summary>

**1. Boundary equation**

$$
2x_1 - 3x_2 + 1 = 0 \quad \Rightarrow \quad x_2 = \frac{2x_1 + 1}{3}.
$$

**2. Evaluate points**

- $(0, 0)$: $2(0) - 3(0) + 1 = 1 > 0$ → positive.
- $(1, 0)$: $2(1) - 3(0) + 1 = 3 > 0$ → positive.
- $(0, 1)$: $2(0) - 3(1) + 1 = -2 < 0$ → negative.
- $(1, 1)$: $2(1) - 3(1) + 1 = 0$ → on boundary (neither positive nor negative).
- $(2, 2)$: $2(2) - 3(2) + 1 = -1 < 0$ → negative.

**3. Sketch description**

The boundary is the line $x_2 = \dfrac{2x_1 + 1}{3}$, passing through
$(-0.5, 0)$ and $(1, 1)$. It has slope $2/3$ (going up-right). Points above
the line satisfy $2x_1 - 3x_2 + 1 < 0$ (negative), points below satisfy
$> 0$ (positive).

<p align="center">
    <img src="../../assets/images/original/assignments/mathematics/05-neural-networks-fundamentals/q5/fig1-decision-boundary.png"
         alt="decision boundary of linear neuron" width="60%">
    <br>
    <em>Figure 1: Decision boundary 2x₁ - 3x₂ + 1 = 0, shaded half-planes,
    the five evaluation points, and the normal vector w = (2, -3).</em>
</p>

**4. Distance from origin**

$$
\|\mathbf{w}\|_2 = \sqrt{13} \approx 3.6056, \qquad
d = \frac{|b|}{\|\mathbf{w}\|_2} = \frac{1}{\sqrt{13}} \approx 0.2774.
$$

**5. Distance from $(1, 1)$**

The signed distance is

$$
d_{\text{signed}}
= \frac{\mathbf{w}^\top \mathbf{p} + b}{\|\mathbf{w}\|_2}
= \frac{2(1) - 3(1) + 1}{\sqrt{13}} = 0,
$$

so $(1, 1)$ lies **exactly on the boundary** (distance $0$).

<p align="center">
    <img src="../../assets/images/original/assignments/mathematics/05-neural-networks-fundamentals/q5/fig2-distances.png"
         alt="perpendicular distances to the boundary" width="60%">
    <br>
    <em>Figure 2: Perpendicular distance from the origin (d = 1/√13 ≈ 0.2774)
    and the point (1, 1) lying on the boundary (d = 0).</em>
</p>

**6. Changing $b$ to $-2$**

New boundary: $2x_1 - 3x_2 - 2 = 0 \Rightarrow x_2 = (2x_1 - 2)/3$.

The boundary shifts by $|b_{\text{new}} - b_{\text{old}}| / \|\mathbf{w}\|_2 = |{-2} - 1| / \sqrt{13} = 3/\sqrt{13} \approx 0.832$ in the direction of $+\mathbf{w}/\|\mathbf{w}\|_2$. Indeed, the closest point to the origin changes from
$$
\mathbf{p}_{\text{old}}^*=-\frac{1}{13}(2,-3)=\left(-\frac{2}{13},\frac{3}{13}\right)
$$
to
$$
\mathbf{p}_{\text{new}}^*=-\frac{-2}{13}(2,-3)=\left(\frac{4}{13},-\frac{6}{13}\right),
$$
so
$$
\mathbf{p}_{\text{new}}^*-\mathbf{p}_{\text{old}}^*
=\left(\frac{6}{13},-\frac{9}{13}\right)
=\frac{3}{13}(2,-3)
=\frac{3}{\sqrt{13}}\frac{\mathbf{w}}{\|\mathbf{w}\|_2}.
$$
Equivalently, the boundary moves **toward** the old positive side by about $0.832$ units.

<p align="center">
    <img src="../../assets/images/original/assignments/mathematics/05-neural-networks-fundamentals/q5/fig3-bias_shift.png"
         alt="bias shift when b changes from 1 to -2" width="60%">
    <br>
    <em>Figure 3: Boundary shift when b : 1 → -2 — a translation of 3/√13 ≈ 0.832
    in the +w/‖w‖ direction.</em>
</p>

**Further consideration: nearest point on boundary to origin**

The boundary is $2x_1 - 3x_2 + 1 = 0$. The nearest point to the origin along the perpendicular direction is:
$$
\mathbf{p}^* = -\frac{b}{\|\mathbf{w}\|^2}\mathbf{w} = -\frac{1}{13}(2, -3) = \left(-\frac{2}{13}, \frac{3}{13}\right).
$$

Check on boundary: $2(-2/13) - 3(3/13) + 1 = -4/13 - 9/13 + 13/13 = 0$. $\checkmark$

Vector $\mathbf{p}^* - \mathbf{0} = (-2/13, 3/13)$. This is a scalar multiple of $\mathbf{w} = (2, -3)$ - indeed $\mathbf{p}^* - \mathbf{0} = -\frac{1}{13}\mathbf{w}$, which is perpendicular to the boundary (since $\mathbf{w}$ is the boundary's normal).

<p align="center">
    <img src="../../assets/images/original/assignments/mathematics/05-neural-networks-fundamentals/q5/fig4-nearest_point.png"
         alt="nearest point on the boundary to the origin" width="60%">
    <br>
    <em>Figure 4: Nearest point p* = (-2/13, 3/13) on the boundary to the origin;
    the right-angle marker confirms p* - 0 ⊥ boundary.</em>
</p>

</details>

---

## Section 2: Layers

### Q4. Layer Forward Pass

**ID:** `M-05-04`  
**Difficulty:** Intermediate

A fully connected layer with $D_{\text{in}} = 3$ and $D_{\text{out}} = 3$ has

$$
W = \begin{pmatrix} 1 & 2 & -1 \\ 0 & 1 & 1 \\ 2 & 0 & 1 \end{pmatrix}, \quad
\mathbf{b} = (0.5, -0.5, 0)^\top
$$

and ReLU activation.

1. Compute $\mathbf{z} = W\mathbf{x} + \mathbf{b}$ for $\mathbf{x} = (1, -1, 2)^\top$, showing each output component.
2. Compute $\mathbf{a} = \text{ReLU}(\mathbf{z})$.
3. Verify the shape of each intermediate: $\mathbf{x}$, $W\mathbf{x}$, $\mathbf{z}$, $\mathbf{a}$.
4. Now compute the same layer's output using the alternative interpretation: $\mathbf{z} = x_1 \mathbf{w}_1^{\text{col}} + x_2 \mathbf{w}_2^{\text{col}} + x_3 \mathbf{w}_3^{\text{col}} + \mathbf{b}$, where $\mathbf{w}_j^{\text{col}}$ is the $j$-th column of $W$. Verify that the result matches.
5. For the same layer, compute $\mathbf{z}$ for $\mathbf{x}' = (2, 0, 1)^\top$.
6. Is the output of this layer a linear function of $\mathbf{x}$? Explain in one sentence.

**Further consideration:**

Now suppose the activation is the identity. Compute $\mathbf{a}$ for the same $\mathbf{x}$. Then compute $\mathbf{a}$ for $\mathbf{x} + \mathbf{x}'$ using linearity. Compare with the sum $\mathbf{a}(\mathbf{x}) + \mathbf{a}(\mathbf{x}')$. Does the identity activation preserve additivity?

<details>
<summary>Solution</summary>

**1. Compute $\mathbf{z}$**

$\mathbf{x} = (1, -1, 2)^\top$.

Row-by-row:

- $z_1 = 1 \cdot 1 + 2 \cdot (-1) + (-1) \cdot 2 + 0.5 = 1 - 2 - 2 + 0.5 = -2.5$.
- $z_2 = 0 \cdot 1 + 1 \cdot (-1) + 1 \cdot 2 + (-0.5) = 0 - 1 + 2 - 0.5 = 0.5$.
- $z_3 = 2 \cdot 1 + 0 \cdot (-1) + 1 \cdot 2 + 0 = 2 + 0 + 2 + 0 = 4$.

$$
\mathbf{z} = (-2.5, 0.5, 4)^\top.
$$

**2. ReLU**

$$
\mathbf{a} = (\text{ReLU}(-2.5), \text{ReLU}(0.5), \text{ReLU}(4))^\top = (0, 0.5, 4)^\top.
$$

**3. Shapes**

- $\mathbf{x}$: $(3,)$.
- $W$: $(3, 3)$.
- $W\mathbf{x}$: $(3,)$.
- $\mathbf{z}$: $(3,)$.
- $\mathbf{a}$: $(3,)$.

All match.

**4. Column interpretation**

Columns of $W$: $\mathbf{w}_1^{\text{col}} = (1, 0, 2)^\top$, $\mathbf{w}_2^{\text{col}} = (2, 1, 0)^\top$, $\mathbf{w}_3^{\text{col}} = (-1, 1, 1)^\top$.

$$
\mathbf{z} = 1 \cdot (1, 0, 2)^\top + (-1) \cdot (2, 1, 0)^\top + 2 \cdot (-1, 1, 1)^\top + (0.5, -0.5, 0)^\top.
$$

- First component: $1 - 2 - 2 + 0.5 = -2.5$. ✓
- Second component: $0 - 1 + 2 - 0.5 = 0.5$. ✓
- Third component: $2 - 0 + 2 + 0 = 4$. ✓

Matches the row interpretation. $\checkmark$

**5. Compute $\mathbf{z}$ for $\mathbf{x}' = (2, 0, 1)^\top$**

- $z_1' = 1 \cdot 2 + 2 \cdot 0 + (-1) \cdot 1 + 0.5 = 2 - 1 + 0.5 = 1.5$.
- $z_2' = 0 \cdot 2 + 1 \cdot 0 + 1 \cdot 1 + (-0.5) = 0 + 1 - 0.5 = 0.5$.
- $z_3' = 2 \cdot 2 + 0 \cdot 0 + 1 \cdot 1 + 0 = 4 + 1 = 5$.

$$
\mathbf{z}' = (1.5, 0.5, 5)^\top.
$$

**6. Is the output linear?**

Without activation, $\mathbf{z} = W\mathbf{x} + \mathbf{b}$ is an **affine** function of $\mathbf{x}$. With ReLU, $\mathbf{a} = \text{ReLU}(W\mathbf{x} + \mathbf{b})$ is **nonlinear** in $\mathbf{x}$. So the pre-activation is linear; the post-activation is not.

**Further consideration: identity activation and additivity**

With identity activation, $\mathbf{a}(\mathbf{x}) = W\mathbf{x} + \mathbf{b}$.

- $\mathbf{a}(\mathbf{x}) = (-2.5, 0.5, 4)^\top$.
- $\mathbf{a}(\mathbf{x}') = (1.5, 0.5, 5)^\top$ (same as $\mathbf{z}'$).

Sum: $(-1, 1, 9)^\top$.

$\mathbf{x} + \mathbf{x}' = (3, -1, 3)^\top$. Then:

- $z_1 = 1 \cdot 3 + 2 \cdot (-1) + (-1) \cdot 3 + 0.5 = 3 - 2 - 3 + 0.5 = -1.5$.
- $z_2 = 0 \cdot 3 + 1 \cdot (-1) + 1 \cdot 3 - 0.5 = 0 - 1 + 3 - 0.5 = 1.5$.
- $z_3 = 2 \cdot 3 + 0 \cdot (-1) + 1 \cdot 3 + 0 = 6 + 3 = 9$.

So $\mathbf{a}(\mathbf{x} + \mathbf{x}') = (-1.5, 1.5, 9)$.

Sum: $(-2.5 + 1.5, 0.5 + 0.5, 4 + 5) = (-1, 1, 9)$.

Difference: $(-1.5 - (-1), 1.5 - 1, 9 - 9) = (-0.5, 0.5, 0) = -\mathbf{b}$. $\checkmark$

Right - $\mathbf{a}(\mathbf{x}) + \mathbf{a}(\mathbf{x}') = W\mathbf{x} + \mathbf{b} + W\mathbf{x}' + \mathbf{b} = W(\mathbf{x} + \mathbf{x}') + 2\mathbf{b}$, while $\mathbf{a}(\mathbf{x} + \mathbf{x}') = W(\mathbf{x} + \mathbf{x}') + \mathbf{b}$. These differ by $\mathbf{b}$.

So the affine map is **additive only up to the bias**. Specifically, $\mathbf{a}(\mathbf{x} + \mathbf{x}') = \mathbf{a}(\mathbf{x}) + \mathbf{a}(\mathbf{x}') - \mathbf{b}$. The identity activation preserves linearity up to the bias term.

</details>

---

### Q5. Parameter Count of a Layer

**ID:** `M-05-05`  
**Difficulty:** Beginner

A fully connected layer mapping $D_{\text{in}} \to D_{\text{out}}$ has $D_{\text{out}} D_{\text{in}} + D_{\text{out}}$ parameters (weights + biases).

1. Compute the parameter count for $D_{\text{in}} = 3$, $D_{\text{out}} = 3$.
2. Compute for $D_{\text{in}} = 128$, $D_{\text{out}} = 64$.
3. Compute for $D_{\text{in}} = 784$, $D_{\text{out}} = 256$.
4. Write the general formula and verify it for parts 1-3.
5. If the layer had no biases, what would the formula be? Recompute parts 1-3 under this assumption.
6. A network has two such layers stacked: $784 \to 256 \to 10$. Compute the total parameter count (with biases).

**Further consideration:**

Now suppose you are choosing between two layers with the same $D_{\text{out}} = 128$ but different $D_{\text{in}}$: one with $D_{\text{in}} = 64$, another with $D_{\text{in}} = 256$. Compute the parameter count for both and discuss how the input dimension affects the parameter budget.

<details>
<summary>Solution</summary>

**1. $3 \to 3$**

$$
3 \cdot 3 + 3 = 9 + 3 = 12.
$$

**2. $128 \to 64$**

$$
64 \cdot 128 + 64 = 8192 + 64 = 8256.
$$

**3. $784 \to 256$**

$$
256 \cdot 784 + 256 = 200704 + 256 = 200960.
$$

**4. General formula**

$$
P(D_{\text{in}}, D_{\text{out}}) = D_{\text{out}}(D_{\text{in}} + 1) = D_{\text{out}} D_{\text{in}} + D_{\text{out}}.
$$

Verified for all three parts above. $\checkmark$

**5. Without biases**

Formula: $P = D_{\text{out}} D_{\text{in}}$.

- $3 \to 3$: $9$.
- $128 \to 64$: $8192$.
- $784 \to 256$: $200704$.

**6. Two-layer MLP $784 \to 256 \to 10$**

- Layer 1 ($784 \to 256$): $200960$.
- Layer 2 ($256 \to 10$): $10 \cdot 256 + 10 = 2560 + 10 = 2570$.

Total: $200960 + 2570 = 203530$.

**Further consideration: $D_{\text{out}} = 128$ with different $D_{\text{in}}$**

- $D_{\text{in}} = 64$: $128 \cdot 64 + 128 = 8192 + 128 = 8320$.
- $D_{\text{in}} = 256$: $128 \cdot 256 + 128 = 32768 + 128 = 32896$.

The parameter count scales linearly with $D_{\text{in}}$. With $D_{\text{out}}$ fixed, increasing the input dimension grows parameters linearly. This is why input-facing layers (e.g., the first layer of an image network) can be parameter-heavy even at modest widths.

</details>

---

### Q6. Batch Forward Pass

**ID:** `M-05-06`  
**Difficulty:** Intermediate

A layer with $D_{\text{in}} = 4$ and $D_{\text{out}} = 3$ is applied to a batch of $B = 2$ examples.

$$
W = \begin{pmatrix} 1 & 2 & 0 & -1 \\ 0 & 1 & 1 & 0 \\ 2 & 0 & -1 & 1 \end{pmatrix}, \quad
\mathbf{b} = (0.5, 0, -0.5)^\top, \quad
X = \begin{pmatrix} 1 & 0 & 1 & 0 \\ 1 & 1 & -1 & 0 \end{pmatrix}
$$

1. Write the shape of $X$, $W$, $\mathbf{b}$, and the expected output $Z$.
2. Compute $Z = XW^\top + \mathbf{1}\mathbf{b}^\top$, showing each row of $Z$ explicitly.
3. Verify that row 1 of $Z$ equals the single-example computation for $\mathbf{x}_1 = (1, 0, 1, 0)^\top$.
4. Verify that row 2 of $Z$ equals the single-example computation for $\mathbf{x}_2 = (1, 1, -1, 0)^\top$.
5. Apply ReLU to $Z$ to obtain $A$.
6. Explain why the batch forward pass produces the same result as processing each example individually (mathematically, not conceptually).

**Further consideration:**

For the same layer, suppose you add a third example $\mathbf{x}_3 = (0, 0, 0, 1)^\top$. Extend $X$ to a $3 \times 4$ matrix and recompute $Z$. Verify that the first two rows are unchanged (up to numerics).

<details>
<summary>Solution</summary>

**1. Shapes**

- $X$: $(2, 4)$ ($B = 2$, $D_{\text{in}} = 4$).
- $W$: $(3, 4)$ ($D_{\text{out}} = 3$, $D_{\text{in}} = 4$).
- $\mathbf{b}$: $(3,)$.
- $Z$: $(2, 3)$.

**2. Compute $Z = XW^\top + \mathbf{1}\mathbf{b}^\top$**

Row 1 of $X$: $\mathbf{x}_1 = (1, 0, 1, 0)^\top$.

- $W\mathbf{x}_1$:
  - $z_{11} = 1 \cdot 1 + 2 \cdot 0 + 0 \cdot 1 + (-1) \cdot 0 = 1$.
  - $z_{12} = 0 \cdot 1 + 1 \cdot 0 + 1 \cdot 1 + 0 \cdot 0 = 1$.
  - $z_{13} = 2 \cdot 1 + 0 \cdot 0 + (-1) \cdot 1 + 1 \cdot 0 = 1$.
- Add $\mathbf{b} = (0.5, 0, -0.5)$: $Z_1 = (1.5, 1, 0.5)$.

Row 2 of $X$: $\mathbf{x}_2 = (1, 1, -1, 0)^\top$.

- $W\mathbf{x}_2$:
  - $z_{21} = 1 + 2 - 0 + 0 = 3$.
  - $z_{22} = 0 + 1 - 1 + 0 = 0$.
  - $z_{23} = 2 + 0 + 1 + 0 = 3$.
- Add $\mathbf{b}$: $Z_2 = (3.5, 0, 2.5)$.

$$
Z = \begin{pmatrix} 1.5 & 1 & 0.5 \\ 3.5 & 0 & 2.5 \end{pmatrix}.
$$

**3. Verify row 1** matches single-example computation:

$\mathbf{x}_1 = (1, 0, 1, 0)$, $W\mathbf{x}_1 = (1, 1, 1)$, $+ \mathbf{b} = (1.5, 1, 0.5)$. ✓

**4. Verify row 2** matches single-example computation:

$\mathbf{x}_2 = (1, 1, -1, 0)$, $W\mathbf{x}_2 = (3, 0, 3)$, $+ \mathbf{b} = (3.5, 0, 2.5)$. ✓

**5. ReLU**

$$
A = \text{ReLU}(Z) = \begin{pmatrix} 1.5 & 1 & 0.5 \\ 3.5 & 0 & 2.5 \end{pmatrix}
$$

(all entries non-negative here).

**6. Why batch equals per-example**

The matrix product $XW^\top$ has entries $(XW^\top)_{bi} = \sum_j X_{bj} W_{ij} = \mathbf{w}_i \cdot \mathbf{x}_b$, which is exactly the pre-activation for example $b$ and output $i$. The bias broadcast $\mathbf{1}\mathbf{b}^\top$ adds $\mathbf{b}$ to every row. So the batched computation is a compact notation for $B$ independent single-example computations, not a mixing operation. Row $b$ of $Z$ depends only on row $b$ of $X$.

**Further consideration: adding a third example**

$\mathbf{x}_3 = (0, 0, 0, 1)^\top$.

$W\mathbf{x}_3$:

- $z_{31} = -1$.
- $z_{32} = 0$.
- $z_{33} = 1$.

$Z_3 = (-1 + 0.5, 0 + 0, 1 - 0.5) = (-0.5, 0, 0.5)$.

New $Z = \begin{pmatrix} 1.5 & 1 & 0.5 \\ 3.5 & 0 & 2.5 \\ -0.5 & 0 & 0.5 \end{pmatrix}$.

The first two rows are unchanged. ✓

</details>

---

## Section 3: Networks

### Q7. MLP Forward Pass Step-by-Step

**ID:** `M-05-07`  
**Difficulty:** Intermediate

A two-hidden-layer MLP has:

- Input dimension $2$.
- Hidden layer 1: $2 \to 3$, ReLU.
- Hidden layer 2: $3 \to 2$, ReLU.
- Output layer: $2 \to 1$, linear.

Parameters:

$$
W^{(1)} = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 1 & -1 \end{pmatrix}, \quad
\mathbf{b}^{(1)} = (0, 1, -1)^\top
$$
$$
W^{(2)} = \begin{pmatrix} 1 & -1 & 2 \\ -1 & 1 & 0 \end{pmatrix}, \quad
\mathbf{b}^{(2)} = (0, 1)^\top
$$
$$
W^{(3)} = \begin{pmatrix} 1 & -1 \end{pmatrix}, \quad
b^{(3)} = 0.5
$$

For $\mathbf{x} = (1, 1)^\top$:

1. Compute $\mathbf{z}^{(1)} = W^{(1)} \mathbf{x} + \mathbf{b}^{(1)}$.
2. Compute $\mathbf{h}^{(1)} = \text{ReLU}(\mathbf{z}^{(1)})$.
3. Compute $\mathbf{z}^{(2)} = W^{(2)} \mathbf{h}^{(1)} + \mathbf{b}^{(2)}$.
4. Compute $\mathbf{h}^{(2)} = \text{ReLU}(\mathbf{z}^{(2)})$.
5. Compute $y = W^{(3)} \mathbf{h}^{(2)} + b^{(3)}$.
6. Verify the shapes at each step.
7. How many nonlinear operations did the network apply along the path from input to output? Explain why this matters.

**Further consideration:**

Repeat the entire forward pass for $\mathbf{x}' = (0, 1)^\top$. Then compute the network output for $\mathbf{x} + \mathbf{x}' = (1, 2)^\top$ in one pass. Is $y(\mathbf{x} + \mathbf{x}')$ equal to $y(\mathbf{x}) + y(\mathbf{x}')$? Explain why or why not.

<details>
<summary>Solution</summary>

Given $\mathbf{x} = (1, 1)^\top$.

**1. $\mathbf{z}^{(1)}$**

$$
\mathbf{z}^{(1)} = W^{(1)} \mathbf{x} + \mathbf{b}^{(1)}.
$$

- Component 1: $1 \cdot 1 + 0 \cdot 1 + 0 = 1$.
- Component 2: $0 \cdot 1 + 1 \cdot 1 + 1 = 2$.
- Component 3: $1 \cdot 1 + (-1) \cdot 1 + (-1) = -1$.

$$
\mathbf{z}^{(1)} = (1, 2, -1)^\top.
$$

**2. $\mathbf{h}^{(1)}$**

$$
\mathbf{h}^{(1)} = (\text{ReLU}(1), \text{ReLU}(2), \text{ReLU}(-1))^\top = (1, 2, 0)^\top.
$$

**3. $\mathbf{z}^{(2)}$**

$$
\mathbf{z}^{(2)} = W^{(2)} \mathbf{h}^{(1)} + \mathbf{b}^{(2)}.
$$

- Component 1: $1 \cdot 1 + (-1) \cdot 2 + 2 \cdot 0 + 0 = 1 - 2 + 0 = -1$.
- Component 2: $(-1) \cdot 1 + 1 \cdot 2 + 0 \cdot 0 + 1 = -1 + 2 + 0 + 1 = 2$.

$$
\mathbf{z}^{(2)} = (-1, 2)^\top.
$$

**4. $\mathbf{h}^{(2)}$**

$$
\mathbf{h}^{(2)} = (\text{ReLU}(-1), \text{ReLU}(2))^\top = (0, 2)^\top.
$$

**5. $y$**

$$
y = W^{(3)} \mathbf{h}^{(2)} + b^{(3)} = 1 \cdot 0 + (-1) \cdot 2 + 0.5 = -2 + 0.5 = -1.5.
$$

**6. Shapes**

- $\mathbf{x}$: $(2,)$.
- $W^{(1)}$: $(3, 2)$, $\mathbf{z}^{(1)}$: $(3,)$, $\mathbf{h}^{(1)}$: $(3,)$.
- $W^{(2)}$: $(2, 3)$, $\mathbf{z}^{(2)}$: $(2,)$, $\mathbf{h}^{(2)}$: $(2,)$.
- $W^{(3)}$: $(1, 2)$, $y$: scalar.

**7. Nonlinear operations**

Two ReLU nonlinearities, one in each hidden layer. Without them, the three-layer network would collapse to a single affine function (Q10). The nonlinearities are what give the network its expressive power.

**Further consideration: $\mathbf{x}' = (0, 1)$**

$\mathbf{z}^{(1)} = W^{(1)}(0, 1)^\top + (0, 1, -1)^\top$:

- Comp 1: $0 \cdot 0 + 0 \cdot 1 + 0 = 0$.
- Comp 2: $0 \cdot 0 + 1 \cdot 1 + 1 = 2$.
- Comp 3: $1 \cdot 0 + (-1) \cdot 1 + (-1) = -2$.

$\mathbf{z}^{(1)} = (0, 2, -2)$, $\mathbf{h}^{(1)} = (0, 2, 0)$.

$\mathbf{z}^{(2)} = W^{(2)}(0, 2, 0)^\top + (0, 1)^\top$:

- Comp 1: $1 \cdot 0 + (-1) \cdot 2 + 2 \cdot 0 + 0 = -2$.
- Comp 2: $-1 \cdot 0 + 1 \cdot 2 + 0 \cdot 0 + 1 = 3$.

$\mathbf{z}^{(2)} = (-2, 3)$, $\mathbf{h}^{(2)} = (0, 3)$.

$y' = 1 \cdot 0 - 1 \cdot 3 + 0.5 = -2.5$.

**Now $\mathbf{x} + \mathbf{x}' = (1, 2)$**

$\mathbf{z}^{(1)}$:

- Comp 1: $1 \cdot 1 + 0 \cdot 2 + 0 = 1$.
- Comp 2: $0 \cdot 1 + 1 \cdot 2 + 1 = 3$.
- Comp 3: $1 \cdot 1 + (-1) \cdot 2 + (-1) = -2$.

$\mathbf{h}^{(1)} = (1, 3, 0)$.

$\mathbf{z}^{(2)}$:

- Comp 1: $1 \cdot 1 + (-1) \cdot 3 + 2 \cdot 0 + 0 = -2$.
- Comp 2: $-1 \cdot 1 + 1 \cdot 3 + 0 \cdot 0 + 1 = 3$.

$\mathbf{h}^{(2)} = (0, 3)$.

$y'' = -3 + 0.5 = -2.5$.

So $y(\mathbf{x} + \mathbf{x}') = -2.5$, while $y(\mathbf{x}) + y(\mathbf{x}') = -1.5 + (-2.5) = -4.0$.

These differ - the network is **not additive**. The nonlinear ReLU activations break additivity. If the network were linear, $y(\mathbf{x} + \mathbf{x}') = y(\mathbf{x}) + y(\mathbf{x}') - b_{\text{total}}$ (up to bias). The ReLU's nonlinear behavior prevents this.

</details>

---

### Q8. Parameter Count of an MLP

**ID:** `M-05-08`  
**Difficulty:** Intermediate

An MLP has the following architecture: input $784 \to$ hidden $256 \to$ hidden $128 \to$ output $10$, with biases.

1. Compute the parameter count of each layer using $D_{\text{out}}(D_{\text{in}} + 1)$.
2. Compute the total parameter count.
3. Which layer has the most parameters? Express this layer's parameter count as a percentage of the total.
4. Now remove all biases from the network. Recompute the total parameter count.
5. Compare the two totals. How much of the network's parameters were biases?
6. Suppose the hidden dimensions were both changed to $512$ instead of $256$ and $128$. Recompute the total parameter count.

**Further consideration:**

An alternative architecture has one hidden layer of width $W_{\text{wide}}$ instead of two hidden layers of widths $256$ and $128$. Solve for $W_{\text{wide}}$ such that the total parameter count matches the original two-hidden-layer network (with biases). Is the resulting $W_{\text{wide}}$ larger or smaller than $256 + 128$?

<details>
<summary>Solution</summary>

**1. Parameter count per layer**

- Layer 1 ($784 \to 256$): $256 \cdot 784 + 256 = 200704 + 256 = 200960$.
- Layer 2 ($256 \to 128$): $128 \cdot 256 + 128 = 32768 + 128 = 32896$.
- Layer 3 ($128 \to 10$): $10 \cdot 128 + 10 = 1280 + 10 = 1290$.

**2. Total**

$$
200960 + 32896 + 1290 = 235146.
$$

**3. Layer with most parameters**

Layer 1 ($784 \to 256$) has $200960$ parameters, which is about $85.5\%$ of the total.

$$
\frac{200960}{235146} \approx 0.8546.
$$

**4. Without biases**

- Layer 1: $256 \cdot 784 = 200704$.
- Layer 2: $128 \cdot 256 = 32768$.
- Layer 3: $10 \cdot 128 = 1280$.

Total: $200704 + 32768 + 1280 = 234752$.

**5. Bias parameters**

$235146 - 234752 = 394$.

This equals $256 + 128 + 10 = 394$ - exactly the number of biases. So biases account for about $0.17\%$ of the total parameter count.

**6. Hidden layers of $512$ each**

$784 \to 512 \to 512 \to 10$:

- Layer 1: $512 \cdot 784 + 512 = 401408 + 512 = 401920$.
- Layer 2: $512 \cdot 512 + 512 = 262144 + 512 = 262656$.
- Layer 3: $10 \cdot 512 + 10 = 5120 + 10 = 5130$.

Total: $401920 + 262656 + 5130 = 669706$.

**Further consideration: matching with one wide layer**

Single wide layer: $784 \to W_{\text{wide}} \to 10$.

$$
P_{\text{wide}} = W_{\text{wide}} \cdot 784 + W_{\text{wide}} + 10 \cdot W_{\text{wide}} + 10 = W_{\text{wide}}(784 + 1 + 10) + 10 = 795 \cdot W_{\text{wide}} + 10.
$$

Set equal to $235146$:
$$
795 \cdot W_{\text{wide}} = 235136 \quad \Rightarrow \quad W_{\text{wide}} = \frac{235136}{795} \approx 295.8.
$$

So $W_{\text{wide}} \approx 296$ matches the parameter count. This is **smaller than** $256 + 128 = 384$ (the sum of hidden widths in the two-layer version) because depth saves parameters: the second layer's weight matrix is $128 \times 256$ (bottleneck), while a wide layer's matrix would be $W_{\text{wide}} \times 784$ (much larger per unit of width). The deep version gets more layers for the same parameter budget.

</details>

---

### Q9. Depth vs Width with Equal Parameters

**ID:** `M-05-09`  
**Difficulty:** Intermediate

Consider two architectures for a classification task with input dimension $784$ and output dimension $10$:

- **Wide:** one hidden layer of width $1024$.
- **Deep:** three hidden layers of width $256$ each.

Both with biases.

1. Compute the parameter count of the **Wide** architecture.
2. Compute the parameter count of the **Deep** architecture.
3. What is the ratio of Wide's parameter count to Deep's?
4. Now modify the Deep architecture to have widths $512, 512, 512$ and recompute the parameter count.
5. Which of the three architectures has the most parameters?
6. In one or two sentences, describe how the parameter cost grows with depth versus width when the hidden widths are fixed.

**Further consideration:**

Find the width $w$ of a single-hidden-layer architecture ($784 \to w \to 10$) that has the same parameter count as the Deep architecture ($784 \to 256 \to 256 \to 256 \to 10$). Solve the resulting linear equation in $w$.

<details>
<summary>Solution</summary>

**1. Wide ($784 \to 1024 \to 10$)**

- Layer 1: $1024 \cdot 784 + 1024 = 802816 + 1024 = 803840$.
- Layer 2: $10 \cdot 1024 + 10 = 10240 + 10 = 10250$.

Total: $803840 + 10250 = 814090$.

**2. Deep ($784 \to 256 \to 256 \to 256 \to 10$)**

- Layer 1: $256 \cdot 784 + 256 = 200704 + 256 = 200960$.
- Layer 2: $256 \cdot 256 + 256 = 65536 + 256 = 65792$.
- Layer 3: $256 \cdot 256 + 256 = 65792$.
- Layer 4: $10 \cdot 256 + 10 = 2560 + 10 = 2570$.

Total: $200960 + 65792 + 65792 + 2570 = 335114$.

**3. Ratio**

$$
\frac{814090}{335114} \approx 2.43.
$$

Wide has about $2.43\times$ more parameters than Deep.

**4. Deep with widths $512$**

$784 \to 512 \to 512 \to 512 \to 10$:

- Layer 1: $512 \cdot 784 + 512 = 401920$.
- Layer 2: $512 \cdot 512 + 512 = 262656$.
- Layer 3: $262656$.
- Layer 4: $10 \cdot 512 + 10 = 5130$.

Total: $401920 + 262656 + 262656 + 5130 = 932362$.

**5. Most parameters**

Deep with widths $512$ has the most: $932362$. Wide ($1024$) is in the middle: $814090$. Deep with widths $256$ is the smallest: $335114$.

**6. Growth**

With hidden widths fixed, adding depth adds one new weight matrix per layer, so the parameter cost grows roughly linearly in the number of layers. For a single hidden layer, the parameter count grows linearly with the hidden width, as in $P(w)=795w+10$ above. For multiple hidden layers whose widths are scaled together, hidden-to-hidden matrices of size $w\times w$ make the parameter count grow quadratically with $w$. Thus width is generally more parameter-hungry than adding a few narrow layers, though depth introduces its own training challenges.

**Further consideration: single wide layer matching Deep ($256$)**

$P(w) = 784 w + w + 10 w + 10 = 795 w + 10 = 335114 \Rightarrow 795 w = 335104 \Rightarrow w \approx 421.5$.

So a single hidden layer of width $\approx 422$ matches the parameter count of the three-hidden-layer network. The deep network effectively uses width $256$ three times - a total of $768$ "width-units" if naively added - but in a much more parameter-efficient arrangement, because each layer is narrower. The single-layer version needs $422$ units in one shot to match. Both have similar parameter counts but differ in depth.

</details>

---

## Section 4: Expressive Power

### Q10. Linear Layer Composition Collapse

**ID:** `M-05-10`  
**Difficulty:** Intermediate

Consider a two-layer network with **no nonlinearity**:

$$
\mathbf{h} = W^{(1)} \mathbf{x} + \mathbf{b}^{(1)}, \qquad \mathbf{y} = W^{(2)} \mathbf{h} + \mathbf{b}^{(2)}
$$

with

$$
W^{(1)} = \begin{pmatrix} 2 & 1 \\ 1 & -1 \end{pmatrix}, \quad \mathbf{b}^{(1)} = (1, 2)^\top, \quad
W^{(2)} = \begin{pmatrix} 1 & -1 \end{pmatrix}, \quad \mathbf{b}^{(2)} = 3
$$

1. Express $\mathbf{y}$ as a single affine function $W\mathbf{x} + \mathbf{b}$ of $\mathbf{x}$. Compute $W$ and $\mathbf{b}$ explicitly.
2. Compute $\mathbf{y}$ for $\mathbf{x} = (1, 1)^\top$ using the two-stage computation.
3. Compute $\mathbf{y}$ for the same $\mathbf{x}$ using the collapsed representation $W\mathbf{x} + \mathbf{b}$.
4. Verify the two results match.
5. In one sentence, explain why a $10$-layer network without nonlinearities has the same expressive power as a $1$-layer network.
6. Now add a ReLU between the two layers. Redo part (1): can you still collapse the network into a single affine function? Explain why or why not, without computing the composition explicitly.

**Further consideration:**

Consider a three-layer linear network: $\mathbf{y} = W^{(3)}(W^{(2)}(W^{(1)}\mathbf{x} + \mathbf{b}^{(1)}) + \mathbf{b}^{(2)}) + \mathbf{b}^{(3)}$. Expand this symbolically and write the collapsed form $W\mathbf{x} + \mathbf{b}$, expressing $W$ and $\mathbf{b}$ in terms of the individual layer weights and biases.

<details>
<summary>Solution</summary>

**1. Collapse**

$$
\mathbf{y} = W^{(2)}(W^{(1)}\mathbf{x} + \mathbf{b}^{(1)}) + \mathbf{b}^{(2)} = (W^{(2)} W^{(1)})\mathbf{x} + (W^{(2)}\mathbf{b}^{(1)} + \mathbf{b}^{(2)}).
$$

Compute $W = W^{(2)} W^{(1)}$:

$$
W^{(2)} W^{(1)} = \begin{pmatrix} 1 & -1 \end{pmatrix} \begin{pmatrix} 2 & 1 \\ 1 & -1 \end{pmatrix} = (1 \cdot 2 - 1 \cdot 1, \; 1 \cdot 1 - 1 \cdot (-1)) = (1, 2).
$$

Compute $\mathbf{b} = W^{(2)} \mathbf{b}^{(1)} + \mathbf{b}^{(2)}$:

$$
W^{(2)} \mathbf{b}^{(1)} = (1, -1)(1, 2)^\top = 1 - 2 = -1.
$$
$$
\mathbf{b} = -1 + 3 = 2.
$$

So the collapsed function is:
$$
\mathbf{y} = (1, 2)\mathbf{x} + 2 = x_1 + 2x_2 + 2.
$$

**2. Two-stage for $\mathbf{x} = (1, 1)$**

- $\mathbf{h} = W^{(1)}\mathbf{x} + \mathbf{b}^{(1)}$:
  - Comp 1: $2 \cdot 1 + 1 \cdot 1 + 1 = 4$.
  - Comp 2: $1 \cdot 1 + (-1) \cdot 1 + 2 = 2$.
- $\mathbf{h} = (4, 2)$.
- $y = W^{(2)} \mathbf{h} + \mathbf{b}^{(2)} = 1 \cdot 4 + (-1) \cdot 2 + 3 = 4 - 2 + 3 = 5$.

**3. Collapsed for same $\mathbf{x}$**

$$
y = 1 \cdot 1 + 2 \cdot 1 + 2 = 5. \quad \checkmark
$$

**4. Match**

Both give $5$. ✓

**5. Why depth without nonlinearity is useless**

Without nonlinearity, each layer applies an affine transformation, and the composition of affine functions is again affine. So the $10$-layer network is mathematically equivalent to a $1$-layer network with the combined weight matrix and bias - no additional expressiveness.

**6. With ReLU**

With $\mathbf{h} = \text{ReLU}(W^{(1)}\mathbf{x} + \mathbf{b}^{(1)})$, the composition is:
$$
\mathbf{y} = W^{(2)} \text{ReLU}(W^{(1)}\mathbf{x} + \mathbf{b}^{(1)}) + \mathbf{b}^{(2)}.
$$

This is **not** an affine function of $\mathbf{x}$ - the ReLU introduces a nonlinear threshold. The network cannot be collapsed into a single linear map, and adding more such layers accumulates expressive power (each layer adds a piecewise-linear breakpoint).

**Further consideration: three-layer expansion**

$$
\mathbf{y} = W^{(3)}(W^{(2)}(W^{(1)}\mathbf{x} + \mathbf{b}^{(1)}) + \mathbf{b}^{(2)}) + \mathbf{b}^{(3)}.
$$

Expand step by step:
$$
= W^{(3)}(W^{(2)}W^{(1)}\mathbf{x} + W^{(2)}\mathbf{b}^{(1)} + \mathbf{b}^{(2)}) + \mathbf{b}^{(3)}
$$
$$
= W^{(3)}W^{(2)}W^{(1)}\mathbf{x} + W^{(3)}W^{(2)}\mathbf{b}^{(1)} + W^{(3)}\mathbf{b}^{(2)} + \mathbf{b}^{(3)}.
$$

So:
$$
W = W^{(3)}W^{(2)}W^{(1)}, \quad \mathbf{b} = W^{(3)}W^{(2)}\mathbf{b}^{(1)} + W^{(3)}\mathbf{b}^{(2)} + \mathbf{b}^{(3)}.
$$

The collapsed $W$ is the product of all weight matrices (right-to-left), and $\mathbf{b}$ is the sum of contributions from each bias, each propagated through the remaining downstream weights.

</details>

---

### Q11. XOR: Linear Separability Check

**ID:** `M-05-11`  
**Difficulty:** Intermediate

The XOR function over $\{0, 1\}^2$ is defined by:

| $x_1$ | $x_2$ | XOR |
| ---: | ---: | ---: |
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

We want a single perceptron with weights $w_1, w_2$ and bias $b$ such that $\text{sign}(w_1 x_1 + w_2 x_2 + b)$ matches XOR (with $+1$ for true and $-1$ for false, or an equivalent convention).

1. Write the four inequalities that any such linear classifier must satisfy. (Assume the classifier outputs $+1$ for class "1" and $-1$ for class "0".)
2. From the $(0, 0)$ and $(0, 1)$ points, derive a constraint on $w_2$ and $b$.
3. From the $(0, 0)$ and $(1, 0)$ points, derive a constraint on $w_1$ and $b$.
4. From the $(1, 1)$ and $(0, 1)$ points, derive a constraint on $w_1$.
5. Show that the constraints from parts 3 and 4 are contradictory. Conclude that no linear classifier can solve XOR.
6. State in one sentence what this result implies geometrically.

**Further consideration:**

Suppose we allow a **nonlinear feature map** $\phi(x_1, x_2) = (x_1, x_2, x_1 x_2)$ before the linear classifier. Show that XOR *is* linearly separable in this lifted feature space by finding an explicit weight vector $(w_1, w_2, w_3)$ and bias $b$.

<details>
<summary>Solution</summary>

**1. Four inequalities**

Assume the classifier outputs $+1$ for class "1" and $-1$ for class "0":

- $(0, 0) \to -1$: $w_1 \cdot 0 + w_2 \cdot 0 + b < 0 \Rightarrow b < 0$.
- $(0, 1) \to +1$: $w_2 + b > 0$.
- $(1, 0) \to +1$: $w_1 + b > 0$.
- $(1, 1) \to -1$: $w_1 + w_2 + b < 0$.

**2. From $(0, 0)$ and $(0, 1)$**

$b < 0$ and $w_2 + b > 0 \Rightarrow w_2 > -b > 0$.

So $w_2 > 0$.

**3. From $(0, 0)$ and $(1, 0)$**

$b < 0$ and $w_1 + b > 0 \Rightarrow w_1 > -b > 0$.

So $w_1 > 0$.

**4. From $(1, 1)$ and $(0, 1)$**

$w_1 + w_2 + b < 0$ and $w_2 + b > 0$.

Subtracting the second from the first: $w_1 < 0$.

**5. Contradiction**

Part 3 gives $w_1 > 0$; part 4 gives $w_1 < 0$. Contradiction. No $(w_1, w_2, b)$ satisfies all four inequalities simultaneously.

**6. Geometric meaning**

No single straight line separates the two XOR classes in $\mathbb{R}^2$. The points $(0, 1)$ and $(1, 0)$ are "diagonal" from $(0, 0)$ and $(1, 1)$, and cannot be isolated by a single hyperplane in the original input space.

**Further consideration: lifted feature space**

Use $\phi(x_1, x_2) = (x_1, x_2, x_1 x_2)$ with weights $(w_1, w_2, w_3)$ and bias $b$.

Try $w_1 = 1$, $w_2 = 1$, $w_3 = -2$, $b = -0.5$:

- $(0, 0)$: $0 + 0 + 0 - 0.5 = -0.5 < 0$. → $-1$.
- $(0, 1)$: $0 + 1 + 0 - 0.5 = 0.5 > 0$. → $+1$.
- $(1, 0)$: $1 + 0 + 0 - 0.5 = 0.5 > 0$. → $+1$.
- $(1, 1)$: $1 + 1 - 2 - 0.5 = -0.5 < 0$. → $-1$.

XOR is reproduced. ✓

The nonlinear feature map $x_1 x_2$ lifts XOR into a space where it *is* linearly separable - this is the key insight that motivates hidden layers with nonlinearities.

</details>

---

### Q12. XOR: Constructing the Hidden Layer

**ID:** `M-05-12`  
**Difficulty:** Intermediate

Construct an MLP with one hidden layer of two ReLU units that computes XOR exactly on the inputs $\{(0,0), (0,1), (1,0), (1,1)\}$.

Consider the network:

- Hidden layer: $h_1 = \text{ReLU}(x_1 + x_2)$, $h_2 = \text{ReLU}(x_1 + x_2 - 1)$.
- Output: $y = h_1 - 2 h_2$.

1. Compute $h_1$ and $h_2$ for each of the four inputs.
2. Compute $y$ for each input.
3. Verify that $y$ matches XOR on all four inputs.
4. Verify the shapes: how many parameters does this network have (weights + biases)?
5. Can a single-hidden-layer network with **one** hidden ReLU unit solve XOR? Explain why or why not.
6. What is the minimum number of hidden units a single-hidden-layer ReLU network needs to solve XOR? Justify.

**Further consideration:**

Now consider a *different* two-unit construction using $\tanh$ instead of ReLU. Can you find weights for $h_1 = \tanh(w_1 x_1 + w_2 x_2 + b_1)$ and $h_2 = \tanh(w_3 x_1 + w_4 x_2 + b_2)$ such that a linear combination of $h_1, h_2$ computes XOR exactly on the four inputs? (You do not need an exact solution; show the setup and argue whether it exists.)

<details>
<summary>Solution</summary>

**1. Compute $h_1, h_2$**

$h_1 = \text{ReLU}(x_1 + x_2)$, $h_2 = \text{ReLU}(x_1 + x_2 - 1)$.

| $(x_1, x_2)$ | $x_1 + x_2$ | $h_1$ | $x_1 + x_2 - 1$ | $h_2$ |
| --- | ---: | ---: | ---: | ---: |
| $(0, 0)$ | $0$ | $0$ | $-1$ | $0$ |
| $(0, 1)$ | $1$ | $1$ | $0$ | $0$ |
| $(1, 0)$ | $1$ | $1$ | $0$ | $0$ |
| $(1, 1)$ | $2$ | $2$ | $1$ | $1$ |

**2. Compute $y = h_1 - 2 h_2$**

| $(x_1, x_2)$ | $h_1$ | $h_2$ | $y$ |
| --- | ---: | ---: | ---: |
| $(0, 0)$ | $0$ | $0$ | $0$ |
| $(0, 1)$ | $1$ | $0$ | $1$ |
| $(1, 0)$ | $1$ | $0$ | $1$ |
| $(1, 1)$ | $2$ | $1$ | $0$ |

**3. Verify XOR**

$y$ matches XOR on all four inputs. ✓

**4. Parameters**

- $h_1$: weights $(1, 1)$, bias $0$ → $2 + 1 = 3$ parameters.
- $h_2$: weights $(1, 1)$, bias $-1$ → $2 + 1 = 3$ parameters.
- Output: weights $(1, -2)$, bias $0$ → $2 + 1 = 3$ parameters.

Total: $3 + 3 + 3 = 9$ parameters.

**5. One hidden unit?**

A single ReLU hidden unit $h_1 = \text{ReLU}(w_1 x_1 + w_2 x_2 + b_1)$ followed by an output $y = u h_1 + v$. With one ReLU, the function $y(x_1, x_2)$ is piecewise linear with **two pieces** (separated by the line $w_1 x_1 + w_2 x_2 + b_1 = 0$). XOR requires four distinct outputs with two linear partitions along each axis - its structure is not piecewise linear with only two pieces. So a single hidden unit cannot solve XOR.

**6. Minimum hidden units**

Two ReLU hidden units suffice, as demonstrated above. In fact, for two-dimensional inputs, the minimum hidden layer width to solve XOR (as a piecewise-linear classification) is $2$. Each ReLU contributes one linear "cut", and XOR requires at least two cuts to isolate the diagonal. (A more careful argument via counting "regions" of piecewise linearity gives the same answer.)

**Further consideration: tanh construction**

Can two tanh units compute XOR? The setup:

$h_1 = \tanh(w_1 x_1 + w_2 x_2 + b_1)$, $h_2 = \tanh(w_3 x_1 + w_4 x_2 + b_2)$, $y = u_1 h_1 + u_2 h_2 + v$.

Try $h_1 = \tanh(x_1 + x_2 - 0.5)$, $h_2 = \tanh(x_1 + x_2 - 1.5)$ with $u_1 = 1$, $u_2 = -1$, $v = 0$.

- $(0, 0)$: $h_1 = \tanh(-0.5) \approx -0.4621$, $h_2 = \tanh(-1.5) \approx -0.9051$. $y \approx -0.4621 + 0.9051 = 0.4430$.
- $(0, 1)$: $h_1 = \tanh(0.5) \approx 0.4621$, $h_2 = \tanh(-0.5) \approx -0.4621$. $y \approx 0.4621 + 0.4621 = 0.9242$.
- $(1, 0)$: $h_1 = \tanh(0.5) \approx 0.4621$, $h_2 \approx -0.4621$. $y \approx 0.9242$.
- $(1, 1)$: $h_1 = \tanh(1.5) \approx 0.9051$, $h_2 = \tanh(0.5) \approx 0.4621$. $y \approx 0.9051 - 0.4621 = 0.4430$.

Outputs: $(0.443, 0.924, 0.924, 0.443)$. This does not reproduce XOR as exact numeric values $0$ and $1$; the outputs for $(0,0)$ and $(1,1)$ are $0.443$, not $0$. However, with a threshold at $0.5$, it does classify the four points correctly:
$$
(0,0),(1,1)\mapsto 0,\qquad (0,1),(1,0)\mapsto 1.
$$
So this particular construction separates XOR but does not realize the exact $0/1$ function. More generally, tanh networks with at least two hidden units can represent XOR; the tanh form is smoother but harder to tune to exact values, whereas the ReLU form gives clean piecewise-linear outputs.

</details>

---

## Section 5: Gradients

### Q13. Gradient of a Neuron Output

**ID:** `M-05-13`  
**Difficulty:** Advanced

A single neuron computes $z = w_1 x_1 + w_2 x_2 + b$ and $a = \text{ReLU}(z)$. Given $x_1 = 2$, $x_2 = 3$, $w_1 = 1$, $w_2 = 1$, $b = -1$:

1. Compute $z$ and $a$.
2. Compute $\partial a/\partial z$ (the ReLU derivative).
3. Compute $\partial a/\partial w_1$, $\partial a/\partial w_2$, and $\partial a/\partial b$ using the chain rule.
4. Compute $\partial a/\partial x_1$ and $\partial a/\partial x_2$.
5. Now change $b$ to $-10$. Recompute $z$, $a$, and all five gradients from parts 3-4.
6. Interpret the difference between the two cases in terms of the ReLU's gradient behavior.

**Further consideration:**

Now consider the same neuron with a **sigmoid** activation instead of ReLU. Compute the five gradients (with respect to $w_1, w_2, b, x_1, x_2$) for both $z = 4$ and $z = -4$. Compare the magnitudes of the gradients across the two cases. Which activation mitigates the vanishing-gradient problem for large positive $z$, and why?

<details>
<summary>Solution</summary>

**1. Compute $z$ and $a$**

$z = w_1 x_1 + w_2 x_2 + b = 1 \cdot 2 + 1 \cdot 3 + (-1) = 2 + 3 - 1 = 4$.

$a = \text{ReLU}(4) = 4$.

**2. ReLU derivative**

$$
\frac{\partial a}{\partial z} = \mathbb{1}[z > 0] = \mathbb{1}[4 > 0] = 1.
$$

**3. Gradients with respect to parameters**

By the chain rule:
$$
\frac{\partial a}{\partial w_1} = \frac{\partial a}{\partial z} \cdot \frac{\partial z}{\partial w_1} = 1 \cdot x_1 = 2.
$$
$$
\frac{\partial a}{\partial w_2} = 1 \cdot x_2 = 3.
$$
$$
\frac{\partial a}{\partial b} = 1 \cdot 1 = 1.
$$

**4. Gradients with respect to inputs**

$$
\frac{\partial a}{\partial x_1} = 1 \cdot w_1 = 1.
$$
$$
\frac{\partial a}{\partial x_2} = 1 \cdot w_2 = 1.
$$

**5. Change $b$ to $-10$**

$z = 2 + 3 - 10 = -5$. $a = \text{ReLU}(-5) = 0$.

ReLU derivative: $\mathbb{1}[-5 > 0] = 0$.

All five gradients are zero:
$$
\frac{\partial a}{\partial w_1} = \frac{\partial a}{\partial w_2} = \frac{\partial a}{\partial b} = \frac{\partial a}{\partial x_1} = \frac{\partial a}{\partial x_2} = 0.
$$

**6. Interpretation**

In case 1, the pre-activation is positive, ReLU is active, and all gradients are nonzero - the neuron learns from this example. In case 2, the pre-activation is negative, ReLU is inactive, and all gradients are zero - the neuron is "dead" for this example and receives no learning signal. This is the **dying ReLU** phenomenon: if a ReLU unit gets stuck in the negative region for all inputs, it stops learning entirely.

**Further consideration: sigmoid at $z = 4$ and $z = -4$**

$w_1 = 1$, $w_2 = 1$, $x_1 = 2$, $x_2 = 3$, $b$ chosen so that $z = \pm 4$.

**Case $z = 4$:** $\sigma(4) = 1/(1 + e^{-4}) \approx 1/(1 + 0.0183) \approx 0.9820$. Derivative: $\sigma'(4) = \sigma(4)(1 - \sigma(4)) \approx 0.9820 \cdot 0.0180 \approx 0.0177$.

Gradients:
$$
\partial a/\partial w_1 = 0.0177 \cdot 2 \approx 0.0354, \quad \partial a/\partial w_2 = 0.0177 \cdot 3 \approx 0.0531.
$$
$$
\partial a/\partial b = 0.0177, \quad \partial a/\partial x_1 = 0.0177 \cdot 1 = 0.0177, \quad \partial a/\partial x_2 = 0.0177.
$$

**Case $z = -4$:** $\sigma(-4) = 1/(1 + e^4) \approx 0.017986$. Derivative:
$$
\sigma'(-4)=\sigma(-4)(1-\sigma(-4))
\approx 0.017986(0.982014)
\approx 0.017663.
$$
The five gradients are therefore
$$
\frac{\partial a}{\partial w_1}
= \sigma'(-4)x_1
\approx 0.017663\cdot 2
\approx 0.035325,
$$
$$
\frac{\partial a}{\partial w_2}
= \sigma'(-4)x_2
\approx 0.017663\cdot 3
\approx 0.052988,
$$
$$
\frac{\partial a}{\partial b}
= \sigma'(-4)
\approx 0.017663,
$$
$$
\frac{\partial a}{\partial x_1}
= \sigma'(-4)w_1
\approx 0.017663,
\qquad
\frac{\partial a}{\partial x_2}
= \sigma'(-4)w_2
\approx 0.017663.
$$
These have the same magnitudes as the corresponding gradients at $z=4$, because
$$
\sigma'(z)=\sigma'(-z)
$$
and the weights and inputs are unchanged.

Both cases have small gradients, but they are **nonzero** - the neuron can still learn. Unlike ReLU, which gives exactly zero for $z < 0$, sigmoid gives small but nonzero gradients. However, for $|z| \gg 4$ (e.g., $z = 10$), the sigmoid derivative becomes exponentially small and effectively vanishes. So sigmoid suffers from vanishing gradients at extreme activations but does not produce exactly zero gradients.

**Conclusion:** ReLU gives clean zero-or-one gradients (no vanishing in the active region, but potentially "dead" neurons); sigmoid gives small-but-nonzero gradients (never exactly dead, but prone to vanishing for saturated activations). The ReLU's behavior is often preferable for deep networks because it preserves gradient magnitude in the active region.

</details>

---

## References and Further Reading

1. **Deep Learning** - Ian Goodfellow, Yoshua Bengio, and Aaron Courville:  
   <https://www.deeplearningbook.org/>

2. **Neural Networks and Deep Learning** - Michael Nielsen:  
   <http://neuralnetworksanddeeplearning.com/>

3. **Pattern Recognition and Machine Learning** - Christopher Bishop:  
   <https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/>

4. **The Matrix Calculus You Need For Deep Learning** - Terence Parr and Jeremy Howard:  
   <https://explained.ai/matrix-calculus/>

5. **Mathematics for Machine Learning** - Marc Peter Deisenroth, A. Aldo Faisal, and Cheng Soon Ong:  
   <https://mml-book.github.io/>
