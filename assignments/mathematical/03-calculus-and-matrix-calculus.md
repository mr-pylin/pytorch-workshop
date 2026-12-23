# Calculus and Matrix Calculus

This assignment covers the calculus and matrix-calculus foundations that underlie backpropagation, optimization, and every parameter update in deep learning. It is a **mathematical** assessment: questions emphasize hand computation, derivation, and verification. Scalar derivatives, partial derivatives, gradients, Jacobians, Hessians, matrix-calculus identities, the chain rule in matrix form, derivatives of common deep-learning operations (activations, softmax, MSE, cross-entropy), and Taylor approximation are all treated as tools that appear directly in neural-network training.

## Assignment Information

| Field | Description |
| --- | --- |
| **Topic** | Calculus and Matrix Calculus |
| **Category** | Mathematical |
| **Difficulty** | Beginner to Advanced |
| **Question Count** | 15 |

## Instructor

- **Name:** Amirhossein Heydari
- **Email:** [amirhosseinheydari78@gmail.com](mailto:amirhosseinheydari78@gmail.com)
- **GitHub:** [mr-pylin](https://github.com/mr-pylin)

## Learning Objectives

After completing this assignment, you should be able to:

- Differentiate scalar functions and apply the chain rule through multi-level compositions.
- Compute partial derivatives, gradients, and gradients of common loss functions.
- Compute the Jacobian of vector-valued functions, including the softmax.
- Compute the Hessian of scalar functions and interpret its eigenvalues.
- Derive the gradients of common activation functions and losses (sigmoid, tanh, ReLU, GELU, MSE, cross-entropy).
- Derive and apply matrix-calculus identities.
- Derive the backpropagation formulas for a linear layer.
- Write first-order and second-order Taylor approximations.
- Connect Taylor approximation to gradient descent and Newton's method.

## Prerequisites

- Familiarity with derivatives, partial derivatives, and the chain rule.
- Familiarity with vectors, matrices, transposes, and matrix multiplication (see `01_linear_algebra_foundations.md`).
- Basic linear algebra: eigenvalues, positive definiteness, inverses.
- Familiarity with common functions: exponentials, logarithms, trigonometric functions, and the standard normal CDF.

## Table of Contents

- [Calculus and Matrix Calculus](#calculus-and-matrix-calculus)
  - [Assignment Information](#assignment-information)
  - [Instructor](#instructor)
  - [Learning Objectives](#learning-objectives)
  - [Prerequisites](#prerequisites)
  - [Table of Contents](#table-of-contents)
  - [Section 1: Scalar Differentiation and Chain Rule](#section-1-scalar-differentiation-and-chain-rule)
    - [Q1. Basic Derivatives and Chain Rule](#q1-basic-derivatives-and-chain-rule)
    - [Q2. Multi-Level Chain Rule](#q2-multi-level-chain-rule)
  - [Section 2: Partial Derivatives and Gradients](#section-2-partial-derivatives-and-gradients)
    - [Q3. Partial Derivatives and Gradient](#q3-partial-derivatives-and-gradient)
    - [Q4. Gradients of Common Loss Functions](#q4-gradients-of-common-loss-functions)
  - [Section 3: Jacobians and Vector-Valued Functions](#section-3-jacobians-and-vector-valued-functions)
    - [Q5. The Jacobian Matrix](#q5-the-jacobian-matrix)
    - [Q6. The Softmax Jacobian](#q6-the-softmax-jacobian)
  - [Section 4: Hessians and Second-Order Information](#section-4-hessians-and-second-order-information)
    - [Q7. The Hessian of a Scalar Function](#q7-the-hessian-of-a-scalar-function)
    - [Q8. Hessians of Quadratic Forms and Convexity](#q8-hessians-of-quadratic-forms-and-convexity)
  - [Section 5: Deep Learning Derivatives](#section-5-deep-learning-derivatives)
    - [Q9. Derivatives of Activation Functions](#q9-derivatives-of-activation-functions)
    - [Q10. Gradient of Softmax + Cross-Entropy](#q10-gradient-of-softmax--cross-entropy)
    - [Q11. Gradient of Mean Squared Error with Respect to Layer Parameters](#q11-gradient-of-mean-squared-error-with-respect-to-layer-parameters)
  - [Section 6: Matrix Calculus Identities](#section-6-matrix-calculus-identities)
    - [Q12. Basic Matrix-Calculus Identities](#q12-basic-matrix-calculus-identities)
    - [Q13. Backpropagation Through a Linear Layer](#q13-backpropagation-through-a-linear-layer)
- [\\frac{\\partial L}{\\partial \\mathbf{b}}](#fracpartial-lpartial-mathbfb)
- [\\sum\_{b=1}^{B} \\bar{Z}\_{b,:}^{\\top}](#sum_b1b-barz_btop)
  - [Section 7: Taylor Approximation and Optimization](#section-7-taylor-approximation-and-optimization)
    - [Q14. Taylor Approximation of a Scalar Function](#q14-taylor-approximation-of-a-scalar-function)
    - [Q15. Taylor Approximation of a Loss and Connection to Optimization](#q15-taylor-approximation-of-a-loss-and-connection-to-optimization)
  - [References and Further Reading](#references-and-further-reading)

---

## Section 1: Scalar Differentiation and Chain Rule

### Q1. Basic Derivatives and Chain Rule

**ID:** `M-03-01`  
**Difficulty:** Beginner

Compute each derivative by showing the rule used.

1. $\dfrac{d}{dx}\left(3x^4 - 2x^2 + 5x - 7\right)$.
2. $\dfrac{d}{dx}\, e^{2x+1}$.
3. $\dfrac{d}{dx}\, \ln(3x^2 + 1)$.
4. $\dfrac{d}{dx}\, \sin(x^2)$.
5. $\dfrac{d}{dx}\,(2x+1)^3$.
6. $\dfrac{d}{dx}\dfrac{x^2+1}{x-1}$ (use the quotient rule).
7. Compute $\dfrac{d}{dx}\,\ln\sigma(x)$, where $\sigma(x) = \dfrac{1}{1 + e^{-x}}$, and simplify to show it equals $1 - \sigma(x)$.

**Further consideration:**

Compute the second derivative $\dfrac{d^2}{dx^2}\ln\sigma(x)$ and express it in terms of $\sigma(x)$ alone.

<details>
<summary>Show Solution</summary>

**1. Polynomial**

Using the power rule $\frac{d}{dx}x^n = nx^{n-1}$:
$$
\frac{d}{dx}\left(3x^4 - 2x^2 + 5x - 7\right) = 12x^3 - 4x + 5.
$$

**2. Exponential**

Using the chain rule with $u = 2x + 1$, $\frac{du}{dx} = 2$:
$$
\frac{d}{dx} e^{2x+1} = e^{2x+1} \cdot 2 = 2e^{2x+1}.
$$

**3. Logarithm**

Using the chain rule with $u = 3x^2 + 1$, $\frac{du}{dx} = 6x$:
$$
\frac{d}{dx}\ln(3x^2 + 1) = \frac{1}{3x^2 + 1} \cdot 6x = \frac{6x}{3x^2 + 1}.
$$

**4. Sine**

Using the chain rule with $u = x^2$, $\frac{du}{dx} = 2x$:
$$
\frac{d}{dx}\sin(x^2) = \cos(x^2) \cdot 2x = 2x\cos(x^2).
$$

**5. Power of a linear function**

Using the chain rule with $u = 2x + 1$, $\frac{du}{dx} = 2$:
$$
\frac{d}{dx}(2x + 1)^3 = 3(2x + 1)^2 \cdot 2 = 6(2x + 1)^2.
$$

**6. Quotient rule**

Using $\frac{d}{dx}\left(\frac{u}{v}\right) = \frac{u'v - uv'}{v^2}$ with $u = x^2 + 1$, $v = x - 1$:

- $u' = 2x$, $v' = 1$.
- $u'v - uv' = 2x(x - 1) - (x^2 + 1) \cdot 1 = 2x^2 - 2x - x^2 - 1 = x^2 - 2x - 1$.

So:
$$
\frac{d}{dx}\frac{x^2 + 1}{x - 1} = \frac{x^2 - 2x - 1}{(x - 1)^2}.
$$

**7. Derivative of $\ln\sigma(x)$**

Let $u = \sigma(x)$, so $f(x) = \ln u$. Then
$$
\frac{df}{dx} = \frac{1}{u} \cdot \frac{du}{dx}.
$$

We need $\sigma'(x)$. Let $\sigma(x) = (1 + e^{-x})^{-1}$. Then
$$
\sigma'(x) = -(1 + e^{-x})^{-2} \cdot (-e^{-x}) = \frac{e^{-x}}{(1 + e^{-x})^2}.
$$

Rewriting in terms of $\sigma$:
$$
\frac{e^{-x}}{(1 + e^{-x})^2} = \frac{1}{1 + e^{-x}} \cdot \frac{e^{-x}}{1 + e^{-x}} = \sigma(x) \cdot (1 - \sigma(x)).
$$

Therefore:
$$
\frac{df}{dx} = \frac{1}{\sigma(x)} \cdot \sigma(x)(1 - \sigma(x)) = 1 - \sigma(x). \quad \checkmark
$$

**Further consideration: second derivative**

Let $g(x) = 1 - \sigma(x)$. Then
$$
g'(x) = -\sigma'(x) = -\sigma(x)(1 - \sigma(x)).
$$

So
$$
\frac{d^2}{dx^2}\ln\sigma(x) = -\sigma(x)(1 - \sigma(x)).
$$

</details>

### Q2. Multi-Level Chain Rule

**ID:** `M-03-02`  
**Difficulty:** Intermediate

Let $f(x) = \log\!\left(\cos(e^{2x})\right)$.

1. Identify the sequence of elementary functions involved. Write $f$ as a composition $g_k(g_{k-1}(\cdots g_1(x)))$.
2. Compute the derivative of each elementary layer.
3. Apply the chain rule to compute $f'(x)$.
4. Simplify the final expression.
5. Evaluate $f'(0)$.

**Further consideration:**

Let $h(x) = \dfrac{1}{1 + e^{-(\sin x)^2}}$. Compute $h'(x)$ by applying the chain rule through all composed functions. Express your final answer in terms of $\sin x$, $\cos x$, and $h(x)$ where possible.

<details>
<summary>Show Solution</summary>

**1. Composition**

$$
f(x) = \log\!\left(\cos(e^{2x})\right) = g_3(g_2(g_1(x)))
$$
with $g_1(x) = e^{2x}$, $g_2(u) = \cos u$, $g_3(v) = \log v$.

**2. Derivatives of each layer**

- $g_1'(x) = 2e^{2x}$.
- $g_2'(u) = -\sin u$.
- $g_3'(v) = 1/v$.

**3. Apply the chain rule**

$$
f'(x) = g_3'(g_2(g_1(x))) \cdot g_2'(g_1(x)) \cdot g_1'(x).
$$

At each layer:

- $g_1(x) = e^{2x}$.
- $g_2(g_1(x)) = \cos(e^{2x})$.
- $g_3'(g_2(g_1(x))) = \frac{1}{\cos(e^{2x})}$.
- $g_2'(g_1(x)) = -\sin(e^{2x})$.
- $g_1'(x) = 2e^{2x}$.

So:
$$
f'(x) = \frac{1}{\cos(e^{2x})} \cdot (-\sin(e^{2x})) \cdot 2e^{2x}.
$$

**4. Simplify**

$$
f'(x) = -\frac{2e^{2x}\sin(e^{2x})}{\cos(e^{2x})} = -2e^{2x}\tan(e^{2x}).
$$

**5. Evaluate at $x = 0$**

At $x = 0$: $e^{2x} = 1$, $\tan(e^{2x}) = \tan(1)$.
$$
f'(0) = -2 \cdot 1 \cdot \tan(1) = -2\tan(1) \approx -2 \cdot 1.5574 = -3.1148.
$$

**Further consideration: $h(x) = \frac{1}{1 + e^{-(\sin x)^2}}$**

Break down as $h(x) = \sigma(u(x))$ where $\sigma$ is the sigmoid and $u(x) = (\sin x)^2$.

By the chain rule:
$$
h'(x) = \sigma'(u(x)) \cdot u'(x).
$$

- $\sigma'(u) = \sigma(u)(1 - \sigma(u)) = h(x)(1 - h(x))$.
- $u'(x) = \frac{d}{dx}(\sin x)^2 = 2\sin x \cos x = \sin(2x)$.

So:
$$
h'(x) = h(x)(1 - h(x)) \cdot 2\sin x \cos x = 2 h(x)(1 - h(x)) \sin x \cos x.
$$

Using $\sin(2x) = 2\sin x \cos x$:
$$
h'(x) = h(x)(1 - h(x)) \sin(2x).
$$

</details>

---

## Section 2: Partial Derivatives and Gradients

### Q3. Partial Derivatives and Gradient

**ID:** `M-03-03`  
**Difficulty:** Beginner

Let $f(x, y, z) = x^2 y + 3yz^2 - xz + 5$.

1. Compute $\partial f/\partial x$.
2. Compute $\partial f/\partial y$.
3. Compute $\partial f/\partial z$.
4. Write the gradient $\nabla f(x, y, z)$ as a vector.
5. Evaluate $\nabla f$ at the point $(x, y, z) = (1, 2, -1)$.
6. Compute the directional derivative of $f$ at $(1, 2, -1)$ in the direction of $\mathbf{u} = \frac{1}{\sqrt{3}}(1, 1, 1)$, using the formula $D_{\mathbf{u}} f = \nabla f \cdot \mathbf{u}$.

**Further consideration:**

The gradient $\nabla f$ points in the direction of steepest ascent. Verify this by computing the directional derivative in the direction of $\nabla f$ itself: show that $D_{\nabla f / \|\nabla f\|} f = \|\nabla f\|$.

<details>
<summary>Show Solution</summary>

Given $f(x, y, z) = x^2 y + 3yz^2 - xz + 5$.

**1. $\partial f/\partial x$** (treat $y, z$ as constants):
$$
\frac{\partial f}{\partial x} = 2xy - z.
$$

**2. $\partial f/\partial y$** (treat $x, z$ as constants):
$$
\frac{\partial f}{\partial y} = x^2 + 3z^2.
$$

**3. $\partial f/\partial z$** (treat $x, y$ as constants):
$$
\frac{\partial f}{\partial z} = 6yz - x.
$$

**4. Gradient**

$$
\nabla f(x, y, z) = \left(2xy - z, \; x^2 + 3z^2, \; 6yz - x\right).
$$

**5. Evaluate at $(1, 2, -1)$**

- $\partial f/\partial x = 2 \cdot 1 \cdot 2 - (-1) = 4 + 1 = 5$.
- $\partial f/\partial y = 1^2 + 3 \cdot (-1)^2 = 1 + 3 = 4$.
- $\partial f/\partial z = 6 \cdot 2 \cdot (-1) - 1 = -12 - 1 = -13$.

$$
\nabla f(1, 2, -1) = (5, 4, -13).
$$

**6. Directional derivative at $(1, 2, -1)$ in direction $\mathbf{u} = \frac{1}{\sqrt{3}}(1, 1, 1)$**

$$
D_\mathbf{u} f = \nabla f \cdot \mathbf{u} = (5, 4, -13) \cdot \frac{1}{\sqrt{3}}(1, 1, 1) = \frac{5 + 4 - 13}{\sqrt{3}} = \frac{-4}{\sqrt{3}} \approx -2.309.
$$

The negative sign indicates that the function decreases in this direction.

**Further consideration: gradient direction**

The unit vector in the direction of $\nabla f$ is $\mathbf{u}^* = \nabla f / \|\nabla f\|$. Then
$$
D_{\mathbf{u}^*} f = \nabla f \cdot \frac{\nabla f}{\|\nabla f\|} = \frac{\|\nabla f\|^2}{\|\nabla f\|} = \|\nabla f\|.
$$

So the directional derivative in the direction of the gradient equals the magnitude of the gradient. This is the maximal possible directional derivative over all unit directions (Cauchy-Schwarz inequality), confirming that the gradient points in the direction of steepest ascent.

For this example: $\|\nabla f\| = \sqrt{5^2 + 4^2 + 13^2} = \sqrt{25 + 16 + 169} = \sqrt{210} \approx 14.49$.

</details>

### Q4. Gradients of Common Loss Functions

**ID:** `M-03-04`  
**Difficulty:** Intermediate

**Part A. Scalar MSE.** Given $L(w) = \frac{1}{2}(wx - y)^2$ for scalars $w, x, y$:

1. Compute $dL/dw$.
2. Evaluate $dL/dw$ for $x = 2$, $y = 3$, $w = 1$.

**Part B. Vector MSE.** Given $L(\mathbf{w}) = \frac{1}{2}(\mathbf{w}^\top \mathbf{x} - y)^2$ for vectors $\mathbf{w}, \mathbf{x} \in \mathbb{R}^{d}$ and scalars $y$:

1. Compute $\nabla_\mathbf{w} L$.
2. Evaluate $\nabla_\mathbf{w} L$ for $\mathbf{w} = (1, -1)$, $\mathbf{x} = (2, 3)$, $y = 4$.

**Part C. Logistic loss.** Given $L(z) = -y \log\sigma(z) - (1 - y)\log(1 - \sigma(z))$ where $y \in \{0, 1\}$ and $\sigma(z) = 1/(1 + e^{-z})$:

1. Compute $dL/dz$.
2. Simplify to show that $dL/dz = \sigma(z) - y$.
3. Evaluate $dL/dz$ for $z = 0.5$ and $y = 1$.

**Further consideration:**

Compute the second derivative $d^2L/dz^2$ of the logistic loss, and show that it equals $\sigma(z)(1 - \sigma(z))$. What does the positivity of this second derivative imply about the convexity of $L$ in $z$?

<details>
<summary>Show Solution</summary>

**Part A. $L(w) = \frac{1}{2}(wx - y)^2$**

**Part A.1.** $dL/dw$

Let $u = wx - y$. Then $L = \frac{1}{2}u^2$, $\frac{dL}{du} = u$, $\frac{du}{dw} = x$.
$$
\frac{dL}{dw} = u \cdot x = x(wx - y).
$$

**Part A.2.** Evaluate at $x = 2$, $y = 3$, $w = 1$

$$
\frac{dL}{dw} = 2(2 \cdot 1 - 3) = 2(-1) = -2.
$$

**Part B. $L(\mathbf{w}) = \frac{1}{2}(\mathbf{w}^\top \mathbf{x} - y)^2$**

**Part B.1.** $\nabla_\mathbf{w} L$

Let $u = \mathbf{w}^\top \mathbf{x} - y$. Then $\nabla_\mathbf{w} u = \mathbf{x}$. So
$$
\nabla_\mathbf{w} L = u \cdot \mathbf{x} = (\mathbf{w}^\top \mathbf{x} - y)\mathbf{x}.
$$

**Part B.2.** Evaluate at $\mathbf{w} = (1, -1)$, $\mathbf{x} = (2, 3)$, $y = 4$

- $\mathbf{w}^\top \mathbf{x} = 1 \cdot 2 + (-1) \cdot 3 = 2 - 3 = -1$.
- $u = -1 - 4 = -5$.

$$
\nabla_\mathbf{w} L = -5 \cdot (2, 3)^\top = (-10, -15)^\top.
$$

**Part C. Logistic loss $L(z) = -y\log\sigma(z) - (1 - y)\log(1 - \sigma(z))$**

**Part C.1.** $dL/dz$

By the chain rule:
$$
\frac{dL}{dz} = -y \cdot \frac{1}{\sigma(z)} \cdot \sigma'(z) - (1 - y) \cdot \frac{1}{1 - \sigma(z)} \cdot (-\sigma'(z)).
$$

Using $\sigma'(z) = \sigma(z)(1 - \sigma(z))$:
$$
\frac{dL}{dz} = -y \cdot \frac{\sigma(z)(1 - \sigma(z))}{\sigma(z)} + (1 - y) \cdot \frac{\sigma(z)(1 - \sigma(z))}{1 - \sigma(z)}.
$$
$$
= -y(1 - \sigma(z)) + (1 - y)\sigma(z).
$$

**Part C.2.** Simplify

$$
\frac{dL}{dz} = -y + y\sigma(z) + \sigma(z) - y\sigma(z) = -y + \sigma(z) = \sigma(z) - y. \quad \checkmark
$$

**Part C.3.** Evaluate at $z = 0.5$, $y = 1$

$$
\sigma(0.5) = \frac{1}{1 + e^{-0.5}} \approx \frac{1}{1 + 0.6065} \approx 0.6225.
$$
$$
\frac{dL}{dz} = 0.6225 - 1 = -0.3775.
$$

**Further consideration: second derivative**

From $dL/dz = \sigma(z) - y$, differentiate with respect to $z$:
$$
\frac{d^2 L}{dz^2} = \sigma'(z) = \sigma(z)(1 - \sigma(z)).
$$

This is always non-negative (since $\sigma(z) \in (0, 1)$), and strictly positive for all finite $z$. Therefore $L$ is strictly convex in $z$. The logistic loss is a convex function of the logit, which is why training with this loss (for a linear layer) is a convex optimization problem.

</details>

---

## Section 3: Jacobians and Vector-Valued Functions

### Q5. The Jacobian Matrix

**ID:** `M-03-05`  
**Difficulty:** Intermediate

Let $f: \mathbb{R}^2 \to \mathbb{R}^2$ be defined by

$$
f_1(x, y) = x^2 + y, \quad f_2(x, y) = xy - y^2.
$$

1. Write the definition of the Jacobian matrix $J_f(x, y)$.
2. Compute all four partial derivatives.
3. Write $J_f(x, y)$ explicitly as a $2 \times 2$ matrix.
4. Evaluate $J_f$ at $(x, y) = (1, 2)$.
5. Compute the determinant of the Jacobian at $(1, 2)$.
6. Interpret the sign of the determinant: does the transformation locally preserve or reverse orientation?

**Further consideration:**

The chain rule for vector-valued compositions states that $J_{g \circ f}(\mathbf{x}) = J_g(f(\mathbf{x})) \cdot J_f(\mathbf{x})$ (matrix product). Given $g(u, v) = (u + v, u - v)$, compute $J_g$, and verify the chain rule identity at $\mathbf{x} = (1, 2)$ for the composition $g \circ f$.

<details>
<summary>Show Solution</summary>

$f_1(x, y) = x^2 + y$, $f_2(x, y) = xy - y^2$.

**1. Definition**

The Jacobian matrix $J_f(\mathbf{x})$ has entries:
$$
(J_f)_{ij} = \frac{\partial f_i}{\partial x_j}.
$$

For $f: \mathbb{R}^2 \to \mathbb{R}^2$, $J_f$ is $2 \times 2$:
$$
J_f(x, y) = \begin{pmatrix} \frac{\partial f_1}{\partial x} & \frac{\partial f_1}{\partial y} \\ \frac{\partial f_2}{\partial x} & \frac{\partial f_2}{\partial y} \end{pmatrix}.
$$

**2. Partial derivatives**

- $\frac{\partial f_1}{\partial x} = 2x$.
- $\frac{\partial f_1}{\partial y} = 1$.
- $\frac{\partial f_2}{\partial x} = y$.
- $\frac{\partial f_2}{\partial y} = x - 2y$.

**3. Jacobian**

$$
J_f(x, y) = \begin{pmatrix} 2x & 1 \\ y & x - 2y \end{pmatrix}.
$$

**4. Evaluate at $(1, 2)$**

$$
J_f(1, 2) = \begin{pmatrix} 2 & 1 \\ 2 & 1 - 4 \end{pmatrix} = \begin{pmatrix} 2 & 1 \\ 2 & -3 \end{pmatrix}.
$$

**5. Determinant**

$$
\det J_f(1, 2) = 2 \cdot (-3) - 1 \cdot 2 = -6 - 2 = -8.
$$

**6. Sign of the determinant**

The determinant is negative. The Jacobian determinant represents the local volume scaling factor of the transformation; a negative sign indicates that the transformation locally **reverses orientation**. Positive would indicate orientation-preserving.

**Further consideration: chain rule for $g \circ f$**

$g(u, v) = (u + v, u - v)$, so:
$$
J_g(u, v) = \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}
$$
(independent of $u, v$).

At $\mathbf{x} = (1, 2)$: $f(\mathbf{x}) = (1^2 + 2, 1 \cdot 2 - 2^2) = (3, 2 - 4) = (3, -2)$.

So
$$
J_g(f(1, 2)) = J_g(3, -2) = \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}.
$$

Chain rule identity: $J_{g \circ f}(1, 2) = J_g(f(1, 2)) \cdot J_f(1, 2)$:
$$
= \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix} \begin{pmatrix} 2 & 1 \\ 2 & -3 \end{pmatrix} = \begin{pmatrix} 2 + 2 & 1 - 3 \\ 2 - 2 & 1 + 3 \end{pmatrix} = \begin{pmatrix} 4 & -2 \\ 0 & 4 \end{pmatrix}.
$$

**Direct verification.** Compute $g(f(x, y))$:

- $u = f_1(x,y) = x^2 + y$.
- $v = f_2(x,y) = xy - y^2$.
- $g_1 = u + v = x^2 + y + xy - y^2$.
- $g_2 = u - v = x^2 + y - xy + y^2$.

Jacobian of this composition:

- $\partial g_1/\partial x = 2x + y$.
- $\partial g_1/\partial y = 1 + x - 2y$.
- $\partial g_2/\partial x = 2x - y$.
- $\partial g_2/\partial y = 1 - x + 2y$.

At $(1, 2)$:

- $(2 \cdot 1 + 2, \; 1 + 1 - 4) = (4, -2)$.
- $(2 \cdot 1 - 2, \; 1 - 1 + 4) = (0, 4)$.

So
$$
J_{g\circ f}(1,2) = \begin{pmatrix} 4 & -2 \\ 0 & 4 \end{pmatrix}. \quad \checkmark
$$

Matches the product.

</details>

### Q6. The Softmax Jacobian

**ID:** `M-03-06`  
**Difficulty:** Advanced

The softmax function $\boldsymbol{\sigma}: \mathbb{R}^K \to \mathbb{R}^K$ is defined by

$$
\sigma_i(\mathbf{z}) = \frac{e^{z_i}}{\sum_{k=1}^{K} e^{z_k}}.
$$

1. Compute $\partial \sigma_i / \partial z_j$ for the cases $i = j$ and $i \ne j$.
2. Show that $\partial \sigma_i / \partial z_j = \sigma_i (\delta_{ij} - \sigma_j)$, where $\delta_{ij} = 1$ if $i = j$ and $0$ otherwise.
3. Write the Jacobian $J_\sigma(\mathbf{z})$ as a matrix, using the notation $\boldsymbol{\sigma}$ for the vector of softmax outputs.
4. For $\mathbf{z} = (1, 2, 3)$, compute $\boldsymbol{\sigma}(\mathbf{z})$ numerically (three decimal places).
5. Compute the full $3 \times 3$ Jacobian $J_\sigma$ at $\mathbf{z} = (1, 2, 3)$, showing all nine entries.
6. Verify that each row of the Jacobian sums to zero. What does this imply about softmax outputs?

**Further consideration:**

Show that the Jacobian $J_\sigma(\mathbf{z})$ is positive semi-definite and has at least one zero eigenvalue (with eigenvector $\mathbf{1}$). Explain briefly why this implies the softmax is invariant to additive shifts $\mathbf{z} \to \mathbf{z} + c\mathbf{1}$.

<details>
<summary>Show Solution</summary>

**1. Partial derivatives of softmax**

Softmax: $\sigma_i(\mathbf{z}) = e^{z_i} / \sum_{k} e^{z_k}$.

Case $i = j$:
$$
\frac{\partial \sigma_i}{\partial z_i} = \frac{e^{z_i} \cdot \sum_k e^{z_k} - e^{z_i} \cdot e^{z_i}}{(\sum_k e^{z_k})^2} = \frac{e^{z_i}}{\sum_k e^{z_k}} \cdot \left(1 - \frac{e^{z_i}}{\sum_k e^{z_k}}\right) = \sigma_i (1 - \sigma_i).
$$

Case $i \ne j$:
$$
\frac{\partial \sigma_i}{\partial z_j} = \frac{0 \cdot \sum_k e^{z_k} - e^{z_i} \cdot e^{z_j}}{(\sum_k e^{z_k})^2} = -\frac{e^{z_i}}{\sum_k e^{z_k}} \cdot \frac{e^{z_j}}{\sum_k e^{z_k}} = -\sigma_i \sigma_j.
$$

**2. Unified formula**

Using the Kronecker delta $\delta_{ij} = 1$ if $i = j$, else $0$:
$$
\frac{\partial \sigma_i}{\partial z_j} = \sigma_i(\delta_{ij} - \sigma_j). \quad \checkmark
$$

Check:

- $i = j$: $\sigma_i(1 - \sigma_i)$. $\checkmark$
- $i \ne j$: $\sigma_i(0 - \sigma_j) = -\sigma_i \sigma_j$. $\checkmark$

**3. Jacobian in matrix form**

Let $\boldsymbol{\sigma} = (\sigma_1, \ldots, \sigma_K)^\top$. Then
$$
J_\sigma(\mathbf{z}) = \text{diag}(\boldsymbol{\sigma}) - \boldsymbol{\sigma} \boldsymbol{\sigma}^\top.
$$

Where $\text{diag}(\boldsymbol{\sigma})$ is the diagonal matrix with $\sigma_i$ on the diagonal and $\boldsymbol{\sigma}\boldsymbol{\sigma}^\top$ is the outer product ($K \times K$ matrix with entries $\sigma_i \sigma_j$).

**4. Softmax for $\mathbf{z} = (1, 2, 3)$**

$e^1 \approx 2.7183$, $e^2 \approx 7.3891$, $e^3 \approx 20.0855$.
Sum $Z \approx 30.1929$.

$$
\boldsymbol{\sigma} = \left(\frac{2.7183}{30.1929}, \frac{7.3891}{30.1929}, \frac{20.0855}{30.1929}\right) \approx (0.0900, 0.2447, 0.6652).
$$

**5. Jacobian at $\mathbf{z} = (1, 2, 3)$**

Diagonal entries: $\sigma_i(1 - \sigma_i)$.

- $J_{11} = 0.0900 \cdot 0.9100 \approx 0.0819$.
- $J_{22} = 0.2447 \cdot 0.7553 \approx 0.1848$.
- $J_{33} = 0.6652 \cdot 0.3348 \approx 0.2227$.

Off-diagonal entries: $-\sigma_i \sigma_j$.

- $J_{12} = J_{21} = -0.0900 \cdot 0.2447 \approx -0.0220$.
- $J_{13} = J_{31} = -0.0900 \cdot 0.6652 \approx -0.0599$.
- $J_{23} = J_{32} = -0.2447 \cdot 0.6652 \approx -0.1628$.

Full Jacobian:
$$
J_\sigma \approx \begin{pmatrix} 0.0819 & -0.0220 & -0.0599 \\ -0.0220 & 0.1848 & -0.1628 \\ -0.0599 & -0.1628 & 0.2227 \end{pmatrix}.
$$

**6. Row sums**

Row 1: $0.0819 - 0.0220 - 0.0599 = 0.0000$. $\checkmark$
Row 2: $-0.0220 + 0.1848 - 0.1628 = 0.0000$. $\checkmark$
Row 3: $-0.0599 - 0.1628 + 0.2227 = 0.0000$. $\checkmark$

Each row sums to zero. This implies that if all logits are shifted by the same constant $c$, the softmax outputs do not change to first order - consistent with the invariance of softmax to additive shifts.

**Further consideration: PSD and the eigenvalue zero**

$J_\sigma = \text{diag}(\boldsymbol{\sigma}) - \boldsymbol{\sigma}\boldsymbol{\sigma}^\top$. For any vector $\mathbf{v}$:
$$
\mathbf{v}^\top J_\sigma \mathbf{v} = \sum_i \sigma_i v_i^2 - \left(\sum_i \sigma_i v_i\right)^2.
$$

By weighted Cauchy-Schwarz (or Jensen's inequality on $v^2$ with weights $\sigma_i$):
$$
\left(\sum_i \sigma_i v_i\right)^2 \le \sum_i \sigma_i v_i^2.
$$

So $\mathbf{v}^\top J_\sigma \mathbf{v} \ge 0$ - $J_\sigma$ is PSD.

Consider $\mathbf{v} = \mathbf{1}$: $\sum_i \sigma_i \cdot 1^2 = \sum_i \sigma_i = 1$; $\left(\sum_i \sigma_i \cdot 1\right)^2 = 1$. So $\mathbf{1}^\top J_\sigma \mathbf{1} = 1 - 1 = 0$. Thus $\mathbf{1}$ is an eigenvector with eigenvalue $0$.

This connects to softmax invariance: $J_\sigma \cdot \mathbf{1} = 0$ means that a shift $\mathbf{z} \to \mathbf{z} + c\mathbf{1}$ produces zero first-order change in the softmax output. The gradient with respect to any additive direction is zero.

</details>

---

## Section 4: Hessians and Second-Order Information

### Q7. The Hessian of a Scalar Function

**ID:** `M-03-07`  
**Difficulty:** Intermediate

Let $f(x, y) = x^2 y + xy^2$.

1. Compute the gradient $\nabla f(x, y)$.
2. Compute the four second partial derivatives $\partial^2 f/\partial x^2$, $\partial^2 f/\partial x \partial y$, $\partial^2 f/\partial y \partial x$, $\partial^2 f/\partial y^2$.
3. Verify that the mixed partials are equal.
4. Write the Hessian $H_f(x, y)$ as a $2 \times 2$ matrix.
5. Evaluate the Hessian at $(1, 2)$.
6. Compute the eigenvalues of the Hessian at $(1, 2)$.
7. Based on the eigenvalues, describe the local second-order geometry at $(1, 2)$. Check whether $(1, 2)$ is a critical point; if it is not, explain why the usual Hessian classification of critical points does not apply there.

**Further consideration:**
Find all critical points of $f(x, y) = x^2 y + xy^2$ (where $\nabla f = \mathbf{0}$). Classify each critical point using the Hessian where possible, and if the Hessian is inconclusive, use a direct argument. Show that the only critical point is a saddle point; there is no local minimum.

<details>
<summary>Show Solution</summary>

$f(x, y) = x^2 y + xy^2$.

**1. Gradient**

$$
\frac{\partial f}{\partial x} = 2xy + y^2, \quad \frac{\partial f}{\partial y} = x^2 + 2xy.
$$
$$
\nabla f = (2xy + y^2, \; x^2 + 2xy).
$$

**2. Second partial derivatives**

- $\partial^2 f/\partial x^2 = 2y$.
- $\partial^2 f/\partial x \partial y = 2x + 2y$.
- $\partial^2 f/\partial y \partial x = 2x + 2y$.
- $\partial^2 f/\partial y^2 = 2x$.

**3. Verify equality of mixed partials**

$\partial^2 f/\partial x \partial y = 2x + 2y = \partial^2 f/\partial y \partial x$. $\checkmark$ This is expected for smooth functions (Clairaut's theorem).

**4. Hessian**

$$
H_f(x, y) = \begin{pmatrix} 2y & 2x + 2y \\ 2x + 2y & 2x \end{pmatrix}.
$$

**5. At $(1, 2)$**

$$
H_f(1, 2) = \begin{pmatrix} 4 & 2 + 4 \\ 2 + 4 & 2 \end{pmatrix} = \begin{pmatrix} 4 & 6 \\ 6 & 2 \end{pmatrix}.
$$

**6. Eigenvalues at $(1, 2)$**

Characteristic polynomial:
$$
\det(H - \lambda I) = (4 - \lambda)(2 - \lambda) - 36 = \lambda^2 - 6\lambda + 8 - 36 = \lambda^2 - 6\lambda - 28.
$$

Roots:
$$
\lambda = \frac{6 \pm \sqrt{36 + 112}}{2} = \frac{6 \pm \sqrt{148}}{2} = 3 \pm \sqrt{37}.
$$

So $\lambda_1 = 3 + \sqrt{37} \approx 9.055$, $\lambda_2 = 3 - \sqrt{37} \approx -3.055$.

**7. Classification**

The gradient at $(1, 2)$ is
$$
\nabla f(1, 2) = (2 \cdot 1 \cdot 2 + 2^2,\; 1^2 + 2 \cdot 1 \cdot 2) = (8, 5),
$$
which is **not zero**. Therefore $(1, 2)$ is not a critical point, so the usual Hessian classification of critical points (local minimum, local maximum, or saddle point) does not apply at $(1, 2)$. The Hessian eigenvalues $\lambda_1 = 3+\sqrt{37}>0$ and $\lambda_2=3-\sqrt{37}<0$ are indefinite, so the local second-order geometry at $(1,2)$ is saddle-like, but this is not a classification of a critical point.

**Further consideration: critical points**

Set $\nabla f = (2xy + y^2, x^2 + 2xy) = (0, 0)$.

From the second equation, $x(x + 2y) = 0$, so $x = 0$ or $x = -2y$.

Case $x = 0$: the first equation becomes $y^2 = 0$, so $y = 0$. This gives $(0, 0)$.

Case $x = -2y$: the first equation becomes
$$
2(-2y)y + y^2 = -4y^2 + y^2 = -3y^2 = 0,
$$
so $y = 0$, giving $x = 0$ again. Thus the only critical point is $(0, 0)$.

At $(0, 0)$,
$$
H_f(0, 0) =
\begin{pmatrix}
0 & 0\\
0 & 0
\end{pmatrix}.
$$
The Hessian is identically zero, so the second-order test is inconclusive. Along $y=x$,
$$
f(t,t)=2t^3,
$$
which is positive for $t>0$ and negative for $t<0$. Along $y=-x$,
$$
f(t,-t)=0.
$$
Thus $f$ takes both positive and negative values arbitrarily close to $(0,0)$, so $(0,0)$ is a **saddle point**. There is no local minimum among the critical points.

</details>

### Q8. Hessians of Quadratic Forms and Convexity

**ID:** `M-03-08`  
**Difficulty:** Advanced

Let $f(\mathbf{x}) = \tfrac{1}{2}\mathbf{x}^\top A \mathbf{x} + \mathbf{b}^\top \mathbf{x} + c$ for a symmetric positive definite matrix $A \in \mathbb{R}^{n \times n}$, vector $\mathbf{b} \in \mathbb{R}^n$, and scalar $c$.

1. Compute the gradient $\nabla f(\mathbf{x})$.
2. Compute the Hessian $H_f(\mathbf{x})$.
3. Show that $f$ is strictly convex.
4. Find the unique global minimizer $\mathbf{x}^*$.
5. For $A = \begin{pmatrix} 2 & 1 \\ 1 & 3 \end{pmatrix}$, $\mathbf{b} = (1, 2)^\top$, $c = 0$, compute $\mathbf{x}^*$.
6. Verify that $\nabla f(\mathbf{x}^*) = \mathbf{0}$ by direct substitution.

**Further consideration:**

Show that if $A$ is only positive semi-definite (not strictly positive definite), then $f$ is convex but may not have a unique minimizer. Give an explicit example with $A = \begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}$ and $\mathbf{b} = (1, 1)^\top$, and describe the solution set.

<details>
<summary>Show Solution</summary>

$f(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top A \mathbf{x} + \mathbf{b}^\top \mathbf{x} + c$, $A$ symmetric.

**1. Gradient**

Using the identity $\nabla_\mathbf{x}(\mathbf{x}^\top A \mathbf{x}) = (A + A^\top)\mathbf{x} = 2A\mathbf{x}$ for symmetric $A$, and $\nabla_\mathbf{x}(\mathbf{b}^\top \mathbf{x}) = \mathbf{b}$:
$$
\nabla f(\mathbf{x}) = A\mathbf{x} + \mathbf{b}.
$$

**2. Hessian**

Differentiating $\nabla f$ with respect to $\mathbf{x}$: $\partial(A\mathbf{x})/\partial\mathbf{x} = A$, $\partial \mathbf{b}/\partial \mathbf{x} = 0$.
$$
H_f(\mathbf{x}) = A.
$$
The Hessian is constant, independent of $\mathbf{x}$.

**3. Convexity**

Since $A \succ 0$ (positive definite), the Hessian is positive definite at all $\mathbf{x}$. Therefore $f$ is strictly convex.

**4. Unique global minimizer**

Setting $\nabla f(\mathbf{x}^*) = \mathbf{0}$:
$$
A\mathbf{x}^* + \mathbf{b} = 0 \quad \Rightarrow \quad \mathbf{x}^* = -A^{-1}\mathbf{b}.
$$

Since $A$ is positive definite, it is invertible, and $\mathbf{x}^*$ exists and is unique.

**5. For $A = \begin{pmatrix} 2 & 1 \\ 1 & 3 \end{pmatrix}$, $\mathbf{b} = (1, 2)^\top$, $c = 0$**

First check positive definiteness. $\det(A) = 2 \cdot 3 - 1 \cdot 1 = 5 > 0$ and $A_{11} = 2 > 0$, so $A \succ 0$ (Sylvester's criterion).

Inverse:
$$
A^{-1} = \frac{1}{5}\begin{pmatrix} 3 & -1 \\ -1 & 2 \end{pmatrix}.
$$
$$
\mathbf{x}^* = -A^{-1}\mathbf{b} = -\frac{1}{5}\begin{pmatrix} 3 & -1 \\ -1 & 2 \end{pmatrix} \begin{pmatrix} 1 \\ 2 \end{pmatrix} = -\frac{1}{5}\begin{pmatrix} 3 - 2 \\ -1 + 4 \end{pmatrix} = -\frac{1}{5}\begin{pmatrix} 1 \\ 3 \end{pmatrix} = \begin{pmatrix} -0.2 \\ -0.6 \end{pmatrix}.
$$

**6. Verify $\nabla f(\mathbf{x}^*) = \mathbf{0}$**

$$
A\mathbf{x}^* = \begin{pmatrix} 2 & 1 \\ 1 & 3 \end{pmatrix} \begin{pmatrix} -0.2 \\ -0.6 \end{pmatrix} = \begin{pmatrix} -0.4 - 0.6 \\ -0.2 - 1.8 \end{pmatrix} = \begin{pmatrix} -1 \\ -2 \end{pmatrix}.
$$
$$
A\mathbf{x}^* + \mathbf{b} = \begin{pmatrix} -1 \\ -2 \end{pmatrix} + \begin{pmatrix} 1 \\ 2 \end{pmatrix} = \begin{pmatrix} 0 \\ 0 \end{pmatrix}. \quad \checkmark
$$

**Further consideration: PSD example**

If $A = \begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}$, then $\det(A) = 0$, so $A$ is only PSD (not strictly PD). Eigenvalues: $0$ and $2$. The minimizer equation $A\mathbf{x} + \mathbf{b} = 0$ becomes:
$$
\begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}\begin{pmatrix} x_1 \\ x_2 \end{pmatrix} + \begin{pmatrix} 1 \\ 1 \end{pmatrix} = 0.
$$
$$
\Rightarrow x_1 + x_2 + 1 = 0 \quad \text{and} \quad x_1 + x_2 + 1 = 0.
$$

These are the same equation. Solution set: $\{(x_1, x_2) : x_1 + x_2 = -1\}$ - a line in $\mathbb{R}^2$. Every point on this line has $f(\mathbf{x})$ equal to the minimum value. So the minimizer is **not unique** - the PSD condition means the loss has a flat (zero-curvature) direction, giving infinitely many minimizers.

</details>

---

## Section 5: Deep Learning Derivatives

### Q9. Derivatives of Activation Functions

**ID:** `M-03-09`  
**Difficulty:** Intermediate

Compute the derivative of each activation function with respect to its input $z$, showing each step.

1. **Sigmoid:** $\sigma(z) = \dfrac{1}{1 + e^{-z}}$. Show that $\sigma'(z) = \sigma(z)(1 - \sigma(z))$.
2. **Tanh:** $\tanh(z) = \dfrac{e^z - e^{-z}}{e^z + e^{-z}}$. Show that $\tanh'(z) = 1 - \tanh^2(z)$.
3. **ReLU:** $\text{ReLU}(z) = \max(0, z)$. Give the derivative as a piecewise function.
4. **Leaky ReLU:** $\text{LeakyReLU}(z) = \max(\alpha z, z)$ for $\alpha > 0$ small. Give the derivative as a piecewise function.
5. **GELU:** $\text{GELU}(z) = z \Phi(z)$, where $\Phi$ is the standard normal CDF and $\phi(z) = \frac{1}{\sqrt{2\pi}}e^{-z^2/2}$ is the standard normal PDF. Compute $\text{GELU}'(z)$.
6. Evaluate $\sigma'(z)$ at $z = 0$ and $z = 3$. Compare the magnitudes.

**Further consideration:**

Using the sigmoid derivative $\sigma'(z) = \sigma(z)(1-\sigma(z))$, show algebraically that $\sigma'(z)$ is maximized at $z = 0$ with value $\sigma'(0) = 0.25$. Then show that $\sigma'(z) \to 0$ as $|z| \to \infty$.

<details>
<summary>Show Solution</summary>

**1. Sigmoid**

$\sigma(z) = (1 + e^{-z})^{-1}$.

$$
\sigma'(z) = -(1 + e^{-z})^{-2} \cdot (-e^{-z}) = \frac{e^{-z}}{(1 + e^{-z})^2}.
$$

Rewrite as:
$$
\sigma'(z) = \frac{1}{1 + e^{-z}} \cdot \frac{e^{-z}}{1 + e^{-z}} = \sigma(z) \cdot \frac{e^{-z}}{1 + e^{-z}}.
$$

But $\frac{e^{-z}}{1 + e^{-z}} = \frac{(1 + e^{-z}) - 1}{1 + e^{-z}} = 1 - \frac{1}{1 + e^{-z}} = 1 - \sigma(z)$.

Therefore:
$$
\sigma'(z) = \sigma(z)(1 - \sigma(z)). \quad \checkmark
$$

**2. Tanh**

$\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$.

Let $u = e^z - e^{-z}$, $v = e^z + e^{-z}$ (so $\tanh = u/v$).

- $u' = e^z + e^{-z} = v$.
- $v' = e^z - e^{-z} = u$.

By the quotient rule:
$$
\tanh'(z) = \frac{u'v - uv'}{v^2} = \frac{v^2 - u^2}{v^2} = 1 - \frac{u^2}{v^2} = 1 - \tanh^2(z). \quad \checkmark
$$

**3. ReLU**

$$
\frac{d}{dz}\text{ReLU}(z) = \begin{cases} 1 & z > 0 \\ 0 & z < 0 \\ \text{undefined} & z = 0 \end{cases}
$$

At $z = 0$ the derivative is undefined; in practice, a subgradient (e.g., 0 or 1) is used.

**4. Leaky ReLU**

$\text{LeakyReLU}(z) = \max(\alpha z, z) = \begin{cases} z & z > 0 \\ \alpha z & z < 0 \end{cases}$

$$
\frac{d}{dz}\text{LeakyReLU}(z) = \begin{cases} 1 & z > 0 \\ \alpha & z < 0 \end{cases}
$$

**5. GELU**

$\text{GELU}(z) = z\Phi(z)$.

Product rule:
$$
\frac{d}{dz}(z\Phi(z)) = \Phi(z) + z\Phi'(z) = \Phi(z) + z \phi(z)
$$
where $\phi(z) = \Phi'(z) = \frac{1}{\sqrt{2\pi}}e^{-z^2/2}$ is the standard normal PDF.

**6. $\sigma'(z)$ at $z = 0$ and $z = 3$**

- At $z = 0$: $\sigma(0) = 0.5$, so $\sigma'(0) = 0.5 \cdot 0.5 = 0.25$.
- At $z = 3$: $\sigma(3) \approx 0.9526$, so $\sigma'(3) \approx 0.9526 \cdot 0.0474 \approx 0.0451$.

The derivative at $z = 0$ is about $5.5\times$ larger than at $z = 3$. This illustrates the sigmoid's saturation: for large positive $z$, the derivative is much smaller, leading to vanishing gradients.

**Further consideration: maximum of $\sigma'$**

$\sigma'(z) = \sigma(z)(1 - \sigma(z))$. Let $\sigma = u$, so the expression is $u(1-u) = u - u^2$. Differentiate with respect to $u$: $1 - 2u$. Setting to zero: $u = 1/2$, i.e., $\sigma = 0.5$, which happens at $z = 0$. The maximum value is $0.5 \cdot 0.5 = 0.25$.

As $|z| \to \infty$: $\sigma(z) \to 0$ (for $z \to -\infty$) or $1$ (for $z \to +\infty$), so $\sigma'(z) \to 0$ in both cases. The derivative decays exponentially for large $|z|$.

</details>

### Q10. Gradient of Softmax + Cross-Entropy

**ID:** `M-03-10`  
**Difficulty:** Advanced

Let $\mathbf{p} = \text{softmax}(\mathbf{z})$ where $\mathbf{z} \in \mathbb{R}^K$ are logits, and let the cross-entropy loss be

$$
L = -\sum_{k=1}^{K} y_k \log p_k
$$

where $\mathbf{y}$ is a one-hot or probability target with $\sum_k y_k = 1$.

1. Compute $\partial L/\partial p_k$.
2. Using the softmax Jacobian from Q6, apply the chain rule to write $\partial L/\partial z_j$ as a sum.
3. Simplify the sum and show that $\partial L/\partial z_j = p_j - y_j$.
4. Write the gradient $\nabla_\mathbf{z} L$ in vector form.
5. For $\mathbf{z} = (1, 2, 3)$ and $\mathbf{y} = (0, 0, 1)$, compute $\mathbf{p}$ numerically and then compute $\nabla_\mathbf{z} L$.
6. For the same $\mathbf{z}$ and $\mathbf{y}$, compute the loss $L$ numerically.

**Further consideration:**

Now consider a *temperature-scaled* softmax: $\mathbf{p} = \text{softmax}(\mathbf{z}/\tau)$ for a scalar $\tau > 0$. Compute $\partial L/\partial \mathbf{z}$ for this temperature-scaled version. What happens as $\tau \to \infty$? As $\tau \to 0$? Interpret these limits.

<details>
<summary>Show Solution</summary>

**1. $\partial L/\partial p_k$**

$$
L = -\sum_{k} y_k \log p_k \quad \Rightarrow \quad \frac{\partial L}{\partial p_k} = -\frac{y_k}{p_k}.
$$

**2. Chain rule**

$$
\frac{\partial L}{\partial z_j} = \sum_k \frac{\partial L}{\partial p_k} \cdot \frac{\partial p_k}{\partial z_j} = \sum_k \left(-\frac{y_k}{p_k}\right) p_k(\delta_{kj} - p_j).
$$

**3. Simplify**

$$
= -\sum_k y_k (\delta_{kj} - p_j) = -\sum_k y_k \delta_{kj} + \sum_k y_k p_j = -y_j + p_j \sum_k y_k.
$$

Since $\sum_k y_k = 1$:
$$
\frac{\partial L}{\partial z_j} = p_j - y_j. \quad \checkmark
$$

**4. Gradient**

$$
\nabla_\mathbf{z} L = \mathbf{p} - \mathbf{y}.
$$

**5. For $\mathbf{z} = (1, 2, 3)$, $\mathbf{y} = (0, 0, 1)$**

From Q6: $\mathbf{p} \approx (0.0900, 0.2447, 0.6652)$.

$$
\nabla_\mathbf{z} L = (0.0900 - 0, \; 0.2447 - 0, \; 0.6652 - 1) = (0.0900, 0.2447, -0.3348).
$$

**6. Loss**

$$
L = -\sum_k y_k \log p_k = -(0 \cdot \log 0.0900 + 0 \cdot \log 0.2447 + 1 \cdot \log 0.6652) = -\log(0.6652) \approx 0.4076.
$$

**Further consideration: temperature scaling**

With $\mathbf{p} = \text{softmax}(\mathbf{z}/\tau)$, the gradient with respect to $\mathbf{z}$ is:
$$
\nabla_\mathbf{z} L = \frac{1}{\tau}(\mathbf{p} - \mathbf{y}).
$$

Derivation: let $\mathbf{s} = \mathbf{z}/\tau$, so $\mathbf{p} = \text{softmax}(\mathbf{s})$. Then by the chain rule:
$$
\nabla_\mathbf{z} L = \frac{\partial \mathbf{s}}{\partial \mathbf{z}}^\top \nabla_\mathbf{s} L = \frac{1}{\tau} (\mathbf{p} - \mathbf{y}).
$$

- $\tau \to \infty$: $\mathbf{z}/\tau \to \mathbf{0}$, so $\mathbf{p} \to \mathbf{1}/K$ (uniform). The gradient shrinks toward $(\mathbf{1}/K - \mathbf{y})/\tau \to \mathbf{0}$. The softmax becomes nearly uniform, and the loss becomes insensitive to individual logits.
- $\tau \to 0$: the softmax becomes nearly one-hot (sharp), and the gradient is scaled by $1/\tau$ - potentially huge. Learning becomes unstable.

These limits show that temperature controls the "sharpness" of softmax: high temperature → uniform, low temperature → peaked.

</details>

### Q11. Gradient of Mean Squared Error with Respect to Layer Parameters

**ID:** `M-03-11`  
**Difficulty:** Advanced

Consider a linear layer followed by MSE loss:

$$
\mathbf{z} = W\mathbf{x} + \mathbf{b}, \qquad L = \tfrac{1}{2}\|\mathbf{z} - \mathbf{y}\|_2^2
$$

where $\mathbf{x} \in \mathbb{R}^{d_{\text{in}}}$, $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, $\mathbf{b} \in \mathbb{R}^{d_{\text{out}}}$, $\mathbf{y} \in \mathbb{R}^{d_{\text{out}}}$.

1. Write $L$ explicitly as a sum over components.
2. Compute $\partial L/\partial z_i$.
3. Write $\nabla_\mathbf{z} L$ in vector form.
4. Compute $\partial L/\partial W_{ij}$ using the chain rule.
5. Show that $\partial L/\partial W = (\mathbf{z} - \mathbf{y})\mathbf{x}^\top$ in matrix form.
6. Compute $\partial L/\partial \mathbf{b}$.
7. Compute $\partial L/\partial \mathbf{x} = W^\top(\mathbf{z} - \mathbf{y})$.
8. Evaluate all three gradients for $W = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}$, $\mathbf{x} = (1, -1)$, $\mathbf{b} = (0, 0)$, $\mathbf{y} = (1, 1)$.

**Further consideration:**

Now add an activation function: $\mathbf{h} = \text{ReLU}(\mathbf{z})$ and $L = \frac{1}{2}\|\mathbf{h} - \mathbf{y}\|^2$. Compute $\partial L/\partial W$, $\partial L/\partial \mathbf{b}$, and $\partial L/\partial \mathbf{x}$ for the same parameter values. How does the ReLU derivative (a mask) modify the gradient computation?

<details>
<summary>Show Solution</summary>

**1. Explicit form**

$$
L = \frac{1}{2}\sum_{i=1}^{d_{\text{out}}}(z_i - y_i)^2, \quad z_i = \sum_{j=1}^{d_{\text{in}}}W_{ij}x_j + b_i.
$$

**2. $\partial L/\partial z_i$**

$$
\frac{\partial L}{\partial z_i} = (z_i - y_i).
$$

**3. Vector form**

$$
\nabla_\mathbf{z} L = \mathbf{z} - \mathbf{y}.
$$

**4. $\partial L/\partial W_{ij}$**

By the chain rule:
$$
\frac{\partial L}{\partial W_{ij}} = \sum_k \frac{\partial L}{\partial z_k} \frac{\partial z_k}{\partial W_{ij}}.
$$

Only $z_i$ depends on $W_{ij}$: $\partial z_k/\partial W_{ij} = x_j$ if $k = i$, else $0$. So:
$$
\frac{\partial L}{\partial W_{ij}} = (z_i - y_i) \cdot x_j.
$$

**5. Matrix form**

$$
\frac{\partial L}{\partial W} = (\mathbf{z} - \mathbf{y})\mathbf{x}^\top.
$$

Check shape: $(\mathbf{z} - \mathbf{y}) \in \mathbb{R}^{d_{\text{out}}}$, $\mathbf{x} \in \mathbb{R}^{d_{\text{in}}}$, so the outer product has shape $d_{\text{out}} \times d_{\text{in}}$ = shape of $W$. $\checkmark$

**6. $\partial L/\partial \mathbf{b}$**

$$
\frac{\partial L}{\partial b_i} = \frac{\partial L}{\partial z_i} \cdot \frac{\partial z_i}{\partial b_i} = (z_i - y_i) \cdot 1 = z_i - y_i.
$$
$$
\frac{\partial L}{\partial \mathbf{b}} = \mathbf{z} - \mathbf{y}.
$$

**7. $\partial L/\partial \mathbf{x}$**

$$
\frac{\partial L}{\partial x_j} = \sum_i \frac{\partial L}{\partial z_i} \frac{\partial z_i}{\partial x_j} = \sum_i (z_i - y_i) W_{ij}.
$$

Vector form: $\partial L/\partial \mathbf{x} = W^\top(\mathbf{z} - \mathbf{y})$. $\checkmark$

**8. Evaluate for $W = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}$, $\mathbf{x} = (1, -1)$, $\mathbf{b} = (0, 0)$, $\mathbf{y} = (1, 1)$**

Forward pass:
$$
\mathbf{z} = W\mathbf{x} + \mathbf{b} = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}\begin{pmatrix} 1 \\ -1 \end{pmatrix} + 0 = \begin{pmatrix} 1 - 2 \\ 3 - 4 \end{pmatrix} = \begin{pmatrix} -1 \\ -1 \end{pmatrix}.
$$

$$
\mathbf{z} - \mathbf{y} = \begin{pmatrix} -1 - 1 \\ -1 - 1 \end{pmatrix} = \begin{pmatrix} -2 \\ -2 \end{pmatrix}.
$$

**$\partial L/\partial W$:**
$$
\frac{\partial L}{\partial W} = (\mathbf{z} - \mathbf{y})\mathbf{x}^\top = \begin{pmatrix} -2 \\ -2 \end{pmatrix}(1, -1) = \begin{pmatrix} -2 & 2 \\ -2 & 2 \end{pmatrix}.
$$

**$\partial L/\partial \mathbf{b}$:**
$$
\frac{\partial L}{\partial \mathbf{b}} = (-2, -2).
$$

**$\partial L/\partial \mathbf{x}$:**
$$
\frac{\partial L}{\partial \mathbf{x}} = W^\top(\mathbf{z} - \mathbf{y}) = \begin{pmatrix} 1 & 3 \\ 2 & 4 \end{pmatrix}\begin{pmatrix} -2 \\ -2 \end{pmatrix} = \begin{pmatrix} -2 - 6 \\ -4 - 8 \end{pmatrix} = \begin{pmatrix} -8 \\ -12 \end{pmatrix}.
$$

**Further consideration: with ReLU**

$\mathbf{h} = \text{ReLU}(\mathbf{z})$. For $\mathbf{z} = (-1, -1)$, $\mathbf{h} = (0, 0)$.

$L = \frac{1}{2}\|\mathbf{h} - \mathbf{y}\|^2 = \frac{1}{2}\|(0, 0) - (1, 1)\|^2 = \frac{1}{2} \cdot 2 = 1$.

$\partial L/\partial \mathbf{h} = \mathbf{h} - \mathbf{y} = (-1, -1)$.

$\partial \mathbf{h}/\partial \mathbf{z} = \text{diag}(\mathbb{1}[\mathbf{z} > 0]) = \text{diag}(0, 0)$ - both ReLU units are inactive.

$\nabla_\mathbf{z} L = \partial \mathbf{h}/\partial \mathbf{z} \cdot \nabla_\mathbf{h} L = (0, 0)$.

Therefore $\partial L/\partial W = (0, 0)^\top \mathbf{x}^\top = \mathbf{0}$ (shape $2 \times 2$), $\partial L/\partial \mathbf{b} = \mathbf{0}$, $\partial L/\partial \mathbf{x} = W^\top \mathbf{0} = \mathbf{0}$.

**Interpretation:** the ReLU units are inactive for this input, so the gradient signal is blocked. No learning happens for this example - the "dying ReLU" phenomenon in action. In a real training loop, this could cause the weights to remain stuck if the unit never activates for any input.

</details>

---

## Section 6: Matrix Calculus Identities

### Q12. Basic Matrix-Calculus Identities

**ID:** `M-03-12`  
**Difficulty:** Intermediate

Derive or verify each of the following identities. For matrix derivatives, use the convention that $\partial f/\partial X$ has the same shape as $X$.

1. $\nabla_\mathbf{x}(\mathbf{a}^\top \mathbf{x}) = \mathbf{a}$.
2. $\nabla_\mathbf{x}(\mathbf{x}^\top A \mathbf{x}) = (A + A^\top)\mathbf{x}$; if $A$ is symmetric, this equals $2A\mathbf{x}$.
3. $\nabla_\mathbf{x}(\mathbf{a}^\top A \mathbf{x}) = A^\top \mathbf{a}$.
4. $\nabla_\mathbf{x}(\|\mathbf{x}\|_2^2) = 2\mathbf{x}$.
5. $\partial\,\text{tr}(AB)/\partial A = B^\top$.
6. $\partial\,\text{tr}(A^\top B)/\partial A = B$.

For each identity, either verify it by expanding component-wise or by direct differentiation.

**Further consideration:**

Verify identity (2) for $A = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}$ and $\mathbf{x} = (1, 1)^\top$ by computing $\mathbf{x}^\top A \mathbf{x}$ as a scalar function of $(x_1, x_2)$, then differentiating with respect to $x_1$ and $x_2$ directly.

<details>
<summary>Show Solution</summary>

**1. $\nabla_\mathbf{x}(\mathbf{a}^\top \mathbf{x}) = \mathbf{a}$**

$\mathbf{a}^\top \mathbf{x} = \sum_i a_i x_i$. Then $\partial(\mathbf{a}^\top \mathbf{x})/\partial x_i = a_i$, so the gradient is $\mathbf{a}$. $\checkmark$

**2. $\nabla_\mathbf{x}(\mathbf{x}^\top A \mathbf{x}) = (A + A^\top)\mathbf{x}$**

$\mathbf{x}^\top A \mathbf{x} = \sum_{i,j} A_{ij} x_i x_j$. Differentiate with respect to $x_k$:
$$
\frac{\partial}{\partial x_k}\sum_{i,j} A_{ij} x_i x_j = \sum_j A_{kj} x_j + \sum_i A_{ik} x_i.
$$

The first sum is the $k$-th component of $A\mathbf{x}$; the second is the $k$-th component of $A^\top \mathbf{x}$. So:
$$
\frac{\partial}{\partial x_k} = (A\mathbf{x})_k + (A^\top \mathbf{x})_k.
$$

The full gradient is $(A + A^\top)\mathbf{x}$. If $A$ is symmetric, $A^\top = A$, so the gradient is $2A\mathbf{x}$. $\checkmark$

**3. $\nabla_\mathbf{x}(\mathbf{a}^\top A \mathbf{x}) = A^\top \mathbf{a}$**

$\mathbf{a}^\top A \mathbf{x} = \sum_{i,j} a_i A_{ij} x_j$. Differentiate with respect to $x_k$:
$$
\frac{\partial}{\partial x_k} = \sum_i a_i A_{ik} = (A^\top \mathbf{a})_k.
$$

So the gradient is $A^\top \mathbf{a}$. $\checkmark$

**4. $\nabla_\mathbf{x}(\|\mathbf{x}\|^2) = 2\mathbf{x}$**

$\|\mathbf{x}\|^2 = \sum_i x_i^2$. Differentiate: $\partial/\partial x_k = 2x_k$. Gradient: $2\mathbf{x}$. $\checkmark$

**5. $\partial\,\text{tr}(AB)/\partial A = B^\top$**

$\text{tr}(AB) = \sum_{i,j} A_{ij} B_{ji}$. Differentiate with respect to $A_{ij}$: $\partial/\partial A_{ij} = B_{ji}$.

The matrix gradient is the matrix with entries $\partial \text{tr}(AB)/\partial A_{ij} = B_{ji}$, i.e., $B^\top$. $\checkmark$

**6. $\partial\,\text{tr}(A^\top B)/\partial A = B$**

$\text{tr}(A^\top B) = \sum_{i,j} A_{ij} B_{ij}$. Differentiate with respect to $A_{ij}$: $\partial/\partial A_{ij} = B_{ij}$. So the gradient is $B$. $\checkmark$

**Further consideration: identity (2) direct verification**

$A = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}$, $\mathbf{x} = (x_1, x_2)$.

$$
\mathbf{x}^\top A \mathbf{x} = (x_1, x_2)\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}\begin{pmatrix} x_1 \\ x_2 \end{pmatrix}.
$$

First, $A\mathbf{x} = (x_1 + 2x_2, 3x_1 + 4x_2)^\top$. Then:
$$
\mathbf{x}^\top A \mathbf{x} = x_1(x_1 + 2x_2) + x_2(3x_1 + 4x_2) = x_1^2 + 2x_1 x_2 + 3x_1 x_2 + 4x_2^2 = x_1^2 + 5x_1 x_2 + 4x_2^2.
$$

Partials:
$$
\partial/\partial x_1 = 2x_1 + 5x_2, \quad \partial/\partial x_2 = 5x_1 + 8x_2.
$$

At $(x_1, x_2) = (1, 1)$: $(2 + 5, 5 + 8) = (7, 13)$.

Using identity (2): $(A + A^\top)\mathbf{x} = \begin{pmatrix} 2 & 5 \\ 5 & 8 \end{pmatrix}\begin{pmatrix} 1 \\ 1 \end{pmatrix} = \begin{pmatrix} 7 \\ 13 \end{pmatrix}$. $\checkmark$

</details>

### Q13. Backpropagation Through a Linear Layer

**ID:** `M-03-13`  
**Difficulty:** Advanced

**Part A. Single example.** Consider a linear layer $\mathbf{z} = W\mathbf{x} + \mathbf{b}$ with $W \in \mathbb{R}^{3 \times 4}$ and $\mathbf{x} \in \mathbb{R}^4$. Suppose the upstream gradient $\bar{\mathbf{z}} = \partial L/\partial \mathbf{z} \in \mathbb{R}^3$ is known.

1. Derive $\partial L/\partial W$ in terms of $\bar{\mathbf{z}}$ and $\mathbf{x}$.
2. Derive $\partial L/\partial \mathbf{b}$.
3. Derive $\partial L/\partial \mathbf{x}$.
4. Verify the shapes of all three gradients.
5. Explain, in one sentence each, why $\partial L/\partial \mathbf{x}$ uses $W^\top$ rather than $W$.

**Part B. Batch of $B$ examples.** The layer computes $Z = XW^\top + \mathbf{1}\mathbf{b}^\top$ with $X \in \mathbb{R}^{B \times 4}$ and $Z \in \mathbb{R}^{B \times 3}$, and the upstream gradient is $\bar{Z} = \partial L/\partial Z \in \mathbb{R}^{B \times 3}$.

1. Derive $\partial L/\partial W$ for the batch case.
2. Derive $\partial L/\partial \mathbf{b}$.
3. Derive $\partial L/\partial X$.
4. Verify that the batch gradient reduces to the single-example gradient when $B = 1$.

**Further consideration:**

Evaluate the batch gradients for $B = 2$, $W = \begin{pmatrix} 1 & 2 & 0 & 1 \\ 0 & 1 & 1 & 0 \\ 1 & 0 & 0 & 1 \end{pmatrix}$, $X = \begin{pmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \end{pmatrix}$, $\mathbf{b} = (0, 0, 0)$, $\bar{Z} = \begin{pmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \end{pmatrix}$.

<details>
<summary>Show Solution</summary>

**Part A. Single example**

**Part A.1.** $\partial L/\partial W$

From Q11:
$$
\frac{\partial L}{\partial W} = \bar{\mathbf{z}}\mathbf{x}^\top
$$
where $\bar{\mathbf{z}} = \partial L/\partial \mathbf{z}$.

Shape: $\bar{\mathbf{z}} \in \mathbb{R}^3$, $\mathbf{x} \in \mathbb{R}^4$, so the outer product is $3 \times 4$ = shape of $W$. $\checkmark$

**Part A.2.** $\partial L/\partial \mathbf{b}$

$$
\frac{\partial L}{\partial \mathbf{b}} = \bar{\mathbf{z}}
$$

Shape: $\mathbb{R}^3$ = shape of $\mathbf{b}$. $\checkmark$

**Part A.3.** $\partial L/\partial \mathbf{x}$

$$
\frac{\partial L}{\partial \mathbf{x}} = W^\top \bar{\mathbf{z}}
$$

Shape: $W^\top \in \mathbb{R}^{4 \times 3}$, $\bar{\mathbf{z}} \in \mathbb{R}^3$, so the product is $\mathbb{R}^4$ = shape of $\mathbf{x}$. $\checkmark$

**Part A.4.** Shapes

- $\partial L/\partial W$: $3 \times 4$.
- $\partial L/\partial \mathbf{b}$: $3$.
- $\partial L/\partial \mathbf{x}$: $4$.

All match their respective parameter/input shapes.

**Part A.5.** Why $W^\top$ for $\partial L/\partial \mathbf{x}$

The gradient with respect to $\mathbf{x}$ must have the same shape as $\mathbf{x}$ (4-dim). To "pull back" a 3-dim gradient $\bar{\mathbf{z}}$ through a linear map from $\mathbb{R}^4 \to \mathbb{R}^3$, we need the transpose $W^\top: \mathbb{R}^3 \to \mathbb{R}^4$. The transpose maps gradients in the *output* space back to gradients in the *input* space.

**Part B. Batch of $B$ examples**

**Part B.1.** Batch case: $\partial L/\partial W$

$Z = XW^\top + \mathbf{1}\mathbf{b}^\top$, $X \in \mathbb{R}^{B \times 4}$, $Z \in \mathbb{R}^{B \times 3}$, $\bar{Z} \in \mathbb{R}^{B \times 3}$.

The gradient accumulates over the batch:
$$
\frac{\partial L}{\partial W} = \bar{Z}^\top X.
$$

Check shape: $\bar{Z}^\top$ is $3 \times B$, times $X$ ($B \times 4$) gives $3 \times 4$ = shape of $W$. $\checkmark$

Derivation: $Z_{bi} = \sum_j W_{ij} X_{bj} + b_i$. Then $\partial Z_{bi}/\partial W_{ij} = X_{bj}$. Apply chain rule:
$$
\frac{\partial L}{\partial W_{ij}} = \sum_b \bar{Z}_{bi} X_{bj} = (\bar{Z}^\top X)_{ij}.
$$

**Part B.2.** Batch case: $\partial L/\partial \mathbf{b}$

Each example contributes the corresponding row of $\bar{Z}$ to the bias gradient. With $\bar{Z} \in \mathbb{R}^{B \times 3}$,
$$
\frac{\partial L}{\partial \mathbf{b}}
=
\sum_{b=1}^{B} \bar{Z}_{b,:}^{\top}
=
\bar{Z}^\top \mathbf{1}_B
\in \mathbb{R}^3,
$$
where $\bar{Z}_{b,:}$ denotes row $b$ of $\bar{Z}$. Equivalently, $\mathbf{1}_B^\top \bar{Z}$ is the corresponding $1 \times 3$ row vector, whose transpose is $\bar{Z}^\top \mathbf{1}_B$. This has shape $3$, matching $\mathbf{b}$. $\checkmark$

**Part B.3.** Batch case: $\partial L/\partial X$

$$
\frac{\partial L}{\partial X} = \bar{Z} W.
$$

Check shape: $\bar{Z}$ ($B \times 3$), $W$ ($3 \times 4$), product is $B \times 4$ = shape of $X$. $\checkmark$

Derivation: $Z_{bi} = \sum_j W_{ij} X_{bj} + b_i$. $\partial Z_{bi}/\partial X_{bj} = W_{ij}$. Chain rule:
$$
\frac{\partial L}{\partial X_{bj}} = \sum_i \bar{Z}_{bi} W_{ij} = (\bar{Z} W)_{bj}.
$$

**Part B.4.** Reduces to single-example case when $B = 1$

With $B = 1$:

- $\partial L/\partial W = \bar{Z}^\top X$: $\bar{Z}^\top \in \mathbb{R}^{3 \times 1}$, $X \in \mathbb{R}^{1 \times 4}$, product is $3 \times 4 = \bar{\mathbf{z}} \mathbf{x}^\top$ with $\bar{\mathbf{z}}$ a column and $\mathbf{x}^\top$ a row. $\checkmark$
- $\partial L/\partial \mathbf{b} = \bar{Z}^\top \mathbf{1} = \bar{Z}^\top$ = $\bar{\mathbf{z}}$. $\checkmark$
- $\partial L/\partial X = \bar{Z}W$: $\bar{Z} \in \mathbb{R}^{1 \times 3}$, $W \in \mathbb{R}^{3 \times 4}$, product is $1 \times 4$ = row = $\bar{\mathbf{z}}^\top W = (W^\top \bar{\mathbf{z}})^\top = \mathbf{x}^\top$ gradient. $\checkmark$

**Further consideration: numerical batch gradients**

$W = \begin{pmatrix} 1 & 2 & 0 & 1 \\ 0 & 1 & 1 & 0 \\ 1 & 0 & 0 & 1 \end{pmatrix}$ ($3 \times 4$), $X = \begin{pmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \end{pmatrix}$ ($2 \times 4$), $\mathbf{b} = \mathbf{0}$, $\bar{Z} = \begin{pmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \end{pmatrix}$ ($2 \times 3$).

**Forward:** $Z = XW^\top$:

- $X_1 W^\top = (1, 0, 1, 0) \cdot W^\top$. $W^\top$ rows: $(1, 0, 1)$, $(2, 1, 0)$, $(0, 1, 0)$, $(1, 0, 1)$. So $X_1 W^\top = (1 \cdot 1 + 0 \cdot 2 + 1 \cdot 0 + 0 \cdot 1, \; 1 \cdot 0 + 0 \cdot 1 + 1 \cdot 1 + 0 \cdot 0, \; 1 \cdot 1 + 0 \cdot 0 + 1 \cdot 0 + 0 \cdot 1) = (1, 1, 1)$.
- $X_2 W^\top = (0, 1, 0, 1) \cdot W^\top = (0 + 2 + 0 + 1, \; 0 + 1 + 0 + 0, \; 0 + 0 + 0 + 1) = (3, 1, 1)$.

So $Z = \begin{pmatrix} 1 & 1 & 1 \\ 3 & 1 & 1 \end{pmatrix}$.

**$\partial L/\partial W = \bar{Z}^\top X$:**
$$
\bar{Z}^\top = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 0 & 0 \end{pmatrix} \quad (3 \times 2)
$$
$$
\bar{Z}^\top X = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 0 & 0 \end{pmatrix} \begin{pmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \end{pmatrix} = \begin{pmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \\ 0 & 0 & 0 & 0 \end{pmatrix}.
$$

**$\partial L/\partial \mathbf{b} = \bar{Z}^\top \mathbf{1}_B$:**
$$
= \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 0 & 0 \end{pmatrix} \begin{pmatrix} 1 \\ 1 \end{pmatrix} = \begin{pmatrix} 1 \\ 1 \\ 0 \end{pmatrix}.
$$

**$\partial L/\partial X = \bar{Z}W$:**
$$
\bar{Z} W = \begin{pmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \end{pmatrix} \begin{pmatrix} 1 & 2 & 0 & 1 \\ 0 & 1 & 1 & 0 \\ 1 & 0 & 0 & 1 \end{pmatrix} = \begin{pmatrix} 1 & 2 & 0 & 1 \\ 0 & 1 & 1 & 0 \end{pmatrix}.
$$

</details>

---

## Section 7: Taylor Approximation and Optimization

### Q14. Taylor Approximation of a Scalar Function

**ID:** `M-03-14`  
**Difficulty:** Intermediate

Consider $f(x) = e^x$.

1. Write the first-, second-, and third-order Taylor approximations of $f$ around $x_0 = 0$. Show the formulas and the derivatives at $x_0$.
2. Evaluate each approximation at $x = 1$.
3. Compute the true value $e \approx 2.71828$.
4. Compute the absolute error of each approximation.
5. Write the multivariate second-order Taylor approximation of a scalar function $f(\mathbf{x})$ around $\mathbf{x}_0$, including the gradient and Hessian.
6. Apply the multivariate formula to $f(x, y) = x^2 + xy + y^2$ around $(0, 0)$.

**Further consideration:**

Consider the function $f(x) = \log(1 + x)$ around $x_0 = 0$. Write the first three terms of its Taylor series. Use your result to approximate $\log(1.1)$ and compare with the true value $\log(1.1) \approx 0.09531$.

<details>
<summary>Show Solution</summary>

**1. Taylor approximations around $x_0 = 0$**

$f(x) = e^x$, derivatives: $f^{(n)}(x) = e^x$, so $f^{(n)}(0) = 1$ for all $n$.

- First order: $f(x) \approx f(0) + f'(0) x = 1 + x$.
- Second order: $f(x) \approx 1 + x + \frac{1}{2}x^2$.
- Third order: $f(x) \approx 1 + x + \frac{1}{2}x^2 + \frac{1}{6}x^3$.

**2. At $x = 1$**

- First order: $1 + 1 = 2$.
- Second order: $1 + 1 + 0.5 = 2.5$.
- Third order: $1 + 1 + 0.5 + 0.1667 = 2.6667$.

**3. True value**

$e^1 \approx 2.71828$.

**4. Absolute errors**

- First order: $|2 - 2.71828| \approx 0.718$.
- Second order: $|2.5 - 2.71828| \approx 0.218$.
- Third order: $|2.6667 - 2.71828| \approx 0.0516$.

Errors decrease rapidly with order, consistent with the Taylor series convergence.

**5. Multivariate second-order Taylor**

$$
f(\mathbf{x}) \approx f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)^\top(\mathbf{x} - \mathbf{x}_0) + \frac{1}{2}(\mathbf{x} - \mathbf{x}_0)^\top H_f(\mathbf{x}_0)(\mathbf{x} - \mathbf{x}_0)
$$
where $H_f(\mathbf{x}_0)$ is the Hessian of $f$ at $\mathbf{x}_0$.

**6. Apply to $f(x, y) = x^2 + xy + y^2$ around $(0, 0)$**

$f(0, 0) = 0$. $\nabla f = (2x + y, x + 2y)$, at $(0, 0)$: $(0, 0)$. Hessian:
$$
H_f = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}, \quad H_f(0, 0) = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}.
$$

Second-order approximation around $(0, 0)$:
$$
f(x, y) \approx 0 + 0 + \frac{1}{2}(x, y)\begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}\begin{pmatrix} x \\ y \end{pmatrix} = \frac{1}{2}(2x^2 + 2xy + 2y^2) = x^2 + xy + y^2.
$$

This is exact - the function is itself a quadratic, so the second-order Taylor approximation is the function itself.

**Further consideration: $f(x) = \log(1 + x)$**

Derivatives:

- $f(0) = 0$.
- $f'(x) = 1/(1+x)$, $f'(0) = 1$.
- $f''(x) = -1/(1+x)^2$, $f''(0) = -1$.
- $f'''(x) = 2/(1+x)^3$, $f'''(0) = 2$.

Taylor series around $0$:
$$
f(x) \approx x - \frac{x^2}{2} + \frac{x^3}{3} - \frac{x^4}{4} + \cdots
$$

At $x = 0.1$ (three terms):
$$
f(0.1) \approx 0.1 - 0.005 + 0.000333 = 0.095333.
$$

True: $\log(1.1) \approx 0.09531$. Very close.

</details>

### Q15. Taylor Approximation of a Loss and Connection to Optimization

**ID:** `M-03-15`  
**Difficulty:** Advanced

Let $L(\boldsymbol{\theta})$ be a twice-differentiable loss function.

1. Write the second-order Taylor approximation of $L$ around $\boldsymbol{\theta}_0$.
2. Minimize the quadratic approximation with respect to $\boldsymbol{\theta}$ to derive the Newton step $\boldsymbol{\theta}^* = \boldsymbol{\theta}_0 - H^{-1}\nabla L(\boldsymbol{\theta}_0)$.
3. Approximate $H \approx \frac{1}{\eta}I$ (a multiple of the identity) and show that the resulting update reduces to gradient descent: $\boldsymbol{\theta}^* = \boldsymbol{\theta}_0 - \eta \nabla L(\boldsymbol{\theta}_0)$.
4. For $L(w) = (w - 2)^2 + 1$ with $w_0 = 0$, compute $\nabla L(w_0)$ and $H$, then compute the Newton step.
5. Starting from $w_0 = 0$, run two steps of gradient descent with $\eta = 0.1$ on the same loss, and compare to the Newton step.
6. In one sentence each, explain when Newton's method is preferred over gradient descent and when it is impractical.

**Further consideration:**

Consider $L(w) = \log\!\left(1 + e^{-w}\right) + \frac{1}{2}w^2$, a combination of logistic loss and L2 regularization. Compute the gradient and Hessian at $w_0 = 1$, and compute the Newton step. Then evaluate whether Newton's method converges in one step for this (non-quadratic) loss. Explain why or why not.

<details>
<summary>Show Solution</summary>

**1. Second-order Taylor**

$$
L(\boldsymbol{\theta}) \approx L(\boldsymbol{\theta}_0) + \nabla L(\boldsymbol{\theta}_0)^\top(\boldsymbol{\theta} - \boldsymbol{\theta}_0) + \frac{1}{2}(\boldsymbol{\theta} - \boldsymbol{\theta}_0)^\top H(\boldsymbol{\theta}_0)(\boldsymbol{\theta} - \boldsymbol{\theta}_0).
$$

**2. Newton step**

Minimize the quadratic with respect to $\boldsymbol{\theta}$:
$$
\nabla L(\boldsymbol{\theta}_0) + H(\boldsymbol{\theta}_0)(\boldsymbol{\theta} - \boldsymbol{\theta}_0) = 0.
$$
$$
\boldsymbol{\theta} - \boldsymbol{\theta}_0 = -H(\boldsymbol{\theta}_0)^{-1}\nabla L(\boldsymbol{\theta}_0).
$$
$$
\boldsymbol{\theta}^* = \boldsymbol{\theta}_0 - H^{-1}\nabla L(\boldsymbol{\theta}_0).
$$

**3. Approximating $H \approx \frac{1}{\eta}I$**

Then:
$$
\boldsymbol{\theta}^* = \boldsymbol{\theta}_0 - \left(\frac{1}{\eta}I\right)^{-1}\nabla L(\boldsymbol{\theta}_0) = \boldsymbol{\theta}_0 - \eta\nabla L(\boldsymbol{\theta}_0).
$$

This is the gradient descent step. Gradient descent is thus a special case of Newton's method with a scalar-isotropic Hessian approximation. The step size $\eta$ plays the role of $1/H$, i.e., the inverse of the assumed curvature.

**4. $L(w) = (w - 2)^2 + 1$, $w_0 = 0$**

$L'(w) = 2(w - 2)$, so $L'(0) = -4$. $L''(w) = 2$, so $H = 2$.

Newton step:
$$
w^* = 0 - \frac{1}{2}(-4) = 2.
$$

The Newton step reaches the exact minimum in one step - because the loss is quadratic, the Taylor approximation is exact.

**5. Gradient descent, $\eta = 0.1$, two steps**

$w_1 = 0 - 0.1 \cdot (-4) = 0.4$.

$L'(0.4) = 2(0.4 - 2) = -3.2$.
$w_2 = 0.4 - 0.1 \cdot (-3.2) = 0.4 + 0.32 = 0.72$.

After two steps, gradient descent is at $w = 0.72$, while Newton's method reached the optimum $w = 2$ in one step.

**6. When Newton vs. gradient descent**

- **Newton preferred:** when curvature information is available and the problem is low-dimensional; converges quadratically near the optimum; exact for quadratic loss.
- **Newton impractical:** when the Hessian is too large to compute or invert (e.g., millions of parameters); when the Hessian is indefinite (non-convex settings); when computational cost dominates.

**Further consideration: $L(w) = \log(1 + e^{-w}) + \frac{1}{2}w^2$ at $w_0 = 1$**

Let $\sigma(w) = 1/(1 + e^{-w})$ be the sigmoid. Then $\log(1 + e^{-w}) = -\log\sigma(w)$.

$L(w) = -\log\sigma(w) + \frac{1}{2}w^2$.

$L'(w) = -\frac{\sigma'(w)}{\sigma(w)} + w = -(1 - \sigma(w)) + w = w - 1 + \sigma(w)$.

At $w_0 = 1$: $\sigma(1) = 1/(1 + e^{-1}) = 1/(1 + 0.3679) \approx 0.7311$.

$L'(1) = 1 - 1 + 0.7311 = 0.7311$.

$L''(w) = 1 + \sigma'(w) = 1 + \sigma(w)(1 - \sigma(w))$.

At $w = 1$: $L''(1) = 1 + 0.7311 \cdot 0.2689 \approx 1 + 0.1966 = 1.1966$.

Newton step:
$$
w^* = 1 - \frac{0.7311}{1.1966} \approx 1 - 0.6110 = 0.3890.
$$

**Does Newton converge in one step?** No, because $L$ is not quadratic (the logistic term is non-quadratic). The Taylor approximation is only locally exact, and Newton's step moves to the minimum of the *approximation*, not the true minimum. In practice, Newton's method converges quadratically near the optimum but may require a few iterations for non-quadratic losses. For this specific non-quadratic loss, we would need to iterate Newton's method (or use line search) to reach the true minimum.

</details>

---

## References and Further Reading

1. **The Matrix Calculus You Need For Deep Learning** - Terence Parr and Jeremy Howard:  
   <https://explained.ai/matrix-calculus/>

2. **Mathematics for Machine Learning** - Deisenroth, Faisal, and Ong:  
   <https://mml-book.github.io/>

3. **Deep Learning** - Goodfellow, Bengio, and Courville:  
   <https://www.deeplearningbook.org/>

4. **Calculus: Early Transcendentals** - James Stewart:  
   <https://www.stewartcalculus.com/>

5. **Convex Optimization** - Boyd and Vandenberghe:  
   <https://web.stanford.edu/~boyd/cvxbook/>
