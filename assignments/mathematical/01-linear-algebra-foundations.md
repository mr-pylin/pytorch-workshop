# Linear Algebra Foundations

This assignment covers the linear algebra foundations that underlie every forward pass, backward pass, and parameter update in deep learning. It is a **mathematical** assessment: questions emphasize hand computation, derivation, and verification rather than conceptual explanation. Every question involves computing concrete quantities and showing the steps. Vector norms, dot products, matrix multiplication, rank, inverses, eigenvalues, SVD, matrix norms, and conditioning are all treated as tools that appear directly in deep-learning practice.

## Assignment Information

| Field | Description |
| --- | --- |
| **Topic** | Linear Algebra Foundations |
| **Category** | Mathematical |
| **Difficulty** | Beginner to Advanced |
| **Question Count** | 14 |

## Instructor

- **Name:** Amirhossein Heydari
- **Email:** [amirhosseinheydari78@gmail.com](mailto:amirhosseinheydari78@gmail.com)
- **GitHub:** [mr-pylin](https://github.com/mr-pylin)

## Learning Objectives

After completing this assignment, you should be able to:

- Compute vector norms ($\ell_1$, $\ell_2$, $\ell_\infty$), distances, and dot products by hand.
- Compute cosine similarities and angles between vectors.
- Project vectors onto other vectors and verify orthogonality of residuals.
- Multiply matrices by hand and verify transpose, associativity, and trace identities.
- Compute the rank of a matrix via row reduction and identify the null space.
- Compute $2 \times 2$ and $3 \times 3$ matrix inverses and solve linear systems by hand.
- Compute eigenvalues and eigenvectors of small matrices.
- Determine positive definiteness of symmetric matrices.
- Compute the singular value decomposition of small matrices.
- Compute Frobenius, spectral, and nuclear matrix norms.
- Compute condition numbers and connect them to optimization behavior.
- Connect linear-algebraic quantities to deep-learning quantities (forward passes, gradients, weight matrices, Hessians).

## Prerequisites

- Familiarity with vector addition, scalar multiplication, and basic notation.
- Familiarity with basic derivatives (for the condition-number connection at the end).
- No prior knowledge of deep learning is required, though the *further considerations* relate the mathematics to neural-network training.

## Table of Contents

- [Linear Algebra Foundations](#linear-algebra-foundations)
  - [Assignment Information](#assignment-information)
  - [Instructor](#instructor)
  - [Learning Objectives](#learning-objectives)
  - [Prerequisites](#prerequisites)
  - [Table of Contents](#table-of-contents)
  - [Section 1: Vectors and Vector Operations](#section-1-vectors-and-vector-operations)
    - [Q1. Vector Norms and Distances](#q1-vector-norms-and-distances)
    - [Q2. Dot Products and Cosine Similarity](#q2-dot-products-and-cosine-similarity)
    - [Q3. Orthogonality and Projections](#q3-orthogonality-and-projections)
  - [Section 2: Matrix Operations](#section-2-matrix-operations)
    - [Q4. Matrix Multiplication](#q4-matrix-multiplication)
    - [Q5. Transpose and Trace Identities](#q5-transpose-and-trace-identities)
    - [Q6. Matrix-Vector Product Interpretations](#q6-matrix-vector-product-interpretations)
  - [Section 3: Rank, Inverses, and Linear Systems](#section-3-rank-inverses-and-linear-systems)
    - [Q7. Rank and Row Reduction](#q7-rank-and-row-reduction)
    - [Q8. Matrix Inverses](#q8-matrix-inverses)
    - [Q9. Solving Linear Systems](#q9-solving-linear-systems)
  - [Section 4: Eigenvalues and Eigenvectors](#section-4-eigenvalues-and-eigenvectors)
    - [Q10. Eigenvalues and Eigenvectors of $2 \\times 2$ Matrices](#q10-eigenvalues-and-eigenvectors-of-2-times-2-matrices)
    - [Q11. Symmetric Matrices and Positive Definiteness](#q11-symmetric-matrices-and-positive-definiteness)
  - [Section 5: SVD and Matrix Norms](#section-5-svd-and-matrix-norms)
    - [Q12. Singular Value Decomposition](#q12-singular-value-decomposition)
    - [Q13. Matrix Norms](#q13-matrix-norms)
  - [Section 6: Conditioning and Optimization](#section-6-conditioning-and-optimization)
    - [Q14. Condition Number and Optimization](#q14-condition-number-and-optimization)
  - [References and Further Reading](#references-and-further-reading)

---

## Section 1: Vectors and Vector Operations

### Q1. Vector Norms and Distances

**ID:** `M-01-01`  
**Difficulty:** Beginner

Given the vectors $\mathbf{x} = (3, -4, 0)$ and $\mathbf{y} = (1, 2, -2)$:

1. Compute the $\ell_1$ norm $\|\mathbf{x}\|_1$.
2. Compute the $\ell_2$ norm $\|\mathbf{x}\|_2$.
3. Compute the $\ell_\infty$ norm $\|\mathbf{x}\|_\infty$.
4. Compute the $\ell_2$ distance $\|\mathbf{x} - \mathbf{y}\|_2$.
5. Verify the identity $\|\mathbf{x}\|_2^2 = \mathbf{x}^\top \mathbf{x}$.
6. Compute $\|\mathbf{x}\|_2 + \|\mathbf{y}\|_2$ and compare it with $\|\mathbf{x} + \mathbf{y}\|_2$. State which is larger and which inequality this illustrates.

**Further consideration:**

The $\ell_1$, $\ell_2$, and $\ell_\infty$ norms all satisfy the triangle inequality $\|\mathbf{a} + \mathbf{b}\| \le \|\mathbf{a}\| + \|\mathbf{b}\|$. Using your computed values, verify this inequality for $\mathbf{x}$ and $\mathbf{y}$ under each of the three norms. For which norm is the inequality tightest when tightness is measured by the smallest absolute gap $(\|\mathbf{x}\|+\|\mathbf{y}\|)-\|\mathbf{x}+\mathbf{y}\|$? Also comment on whether the answer changes if tightness is measured by the relative ratio $\|\mathbf{x}+\mathbf{y}\|/(\|\mathbf{x}\|+\|\mathbf{y}\|)$.

<details>
<summary>Show solution</summary>

**1. $\ell_1$ norm of $\mathbf{x}$**

$$
\|\mathbf{x}\|_1 = |3| + |-4| + |0| = 3 + 4 + 0 = 7.
$$

**2. $\ell_2$ norm of $\mathbf{x}$**

$$
\|\mathbf{x}\|_2 = \sqrt{3^2 + (-4)^2 + 0^2} = \sqrt{9 + 16 + 0} = \sqrt{25} = 5.
$$

**3. $\ell_\infty$ norm of $\mathbf{x}$**

$$
\|\mathbf{x}\|_\infty = \max(|3|, |-4|, |0|) = \max(3, 4, 0) = 4.
$$

**4. $\ell_2$ distance $\|\mathbf{x} - \mathbf{y}\|_2$**

$$
\mathbf{x} - \mathbf{y} = (3 - 1,\; -4 - 2,\; 0 - (-2)) = (2, -6, 2).
$$

$$
\|\mathbf{x} - \mathbf{y}\|_2 = \sqrt{2^2 + (-6)^2 + 2^2} = \sqrt{4 + 36 + 4} = \sqrt{44} = 2\sqrt{11} \approx 6.633.
$$

**5. Verify $\|\mathbf{x}\|_2^2 = \mathbf{x}^\top\mathbf{x}$**

$$
\mathbf{x}^\top\mathbf{x} = 3 \cdot 3 + (-4) \cdot (-4) + 0 \cdot 0 = 9 + 16 + 0 = 25.
$$

$$
\|\mathbf{x}\|_2^2 = (\sqrt{25})^2 = 25. \quad \checkmark
$$

The identity holds.

**6. Triangle inequality comparison**

$$
\|\mathbf{x}\|_2 + \|\mathbf{y}\|_2 = 5 + \sqrt{1^2 + 2^2 + (-2)^2} = 5 + \sqrt{9} = 5 + 3 = 8.
$$

$$
\mathbf{x} + \mathbf{y} = (3+1,\; -4+2,\; 0+(-2)) = (4, -2, -2).
$$
$$
\|\mathbf{x} + \mathbf{y}\|_2 = \sqrt{4^2 + (-2)^2 + (-2)^2} = \sqrt{16 + 4 + 4} = \sqrt{24} = 2\sqrt{6} \approx 4.899.
$$

Since $4.899 < 8$, we have $\|\mathbf{x} + \mathbf{y}\|_2 < \|\mathbf{x}\|_2 + \|\mathbf{y}\|_2$. This illustrates the **triangle inequality** $\|\mathbf{a} + \mathbf{b}\| \le \|\mathbf{a}\| + \|\mathbf{b}\|$. The inequality is strict here because $\mathbf{x}$ and $\mathbf{y}$ are not collinear in the same direction.

**Further consideration: verifying the triangle inequality under all three norms**

$\ell_1$:
$$
\|\mathbf{x}\|_1 = 7, \quad \|\mathbf{y}\|_1 = 1 + 2 + 2 = 5, \quad \|\mathbf{x} + \mathbf{y}\|_1 = |4| + |-2| + |-2| = 8.
$$
Since $8 < 7 + 5 = 12$, the inequality holds strictly.

$\ell_2$:
$$
\|\mathbf{x}\|_2 = 5, \quad \|\mathbf{y}\|_2 = 3, \quad \|\mathbf{x} + \mathbf{y}\|_2 = \sqrt{24} \approx 4.899 < 8.
$$

$\ell_\infty$:
$$
\|\mathbf{x}\|_\infty = 4, \quad \|\mathbf{y}\|_\infty = 2, \quad \|\mathbf{x} + \mathbf{y}\|_\infty = \max(4, 2, 2) = 4.
$$
Here $4 < 4 + 2 = 6$. The inequality holds strictly.

To compare tightness, we must state a metric. Using the absolute gap $(\|\mathbf{x}\|+\|\mathbf{y}\|)-\|\mathbf{x}+\mathbf{y}\|$:

- $\ell_1$: $12-8=4$.
- $\ell_2$: $8-\sqrt{24}\approx 3.101$.
- $\ell_\infty$: $6-4=2$.

Under this absolute-gap metric, $\ell_\infty$ has the smallest gap. However, absolute gap is scale-dependent. If instead tightness is measured by the relative ratio $\|\mathbf{x}+\mathbf{y}\|/(\|\mathbf{x}\|+\|\mathbf{y}\|)$, then:

- $\ell_1$: $8/12=2/3\approx 0.667$.
- $\ell_2$: $\sqrt{24}/8=\sqrt{6}/4\approx 0.612$.
- $\ell_\infty$: $4/6=2/3\approx 0.667$.

Thus $\ell_1$ and $\ell_\infty$ tie for tightest by relative ratio. The original question is ambiguous unless the tightness metric is specified.

</details>

---

### Q2. Dot Products and Cosine Similarity

**ID:** `M-01-02`  
**Difficulty:** Beginner

Given the vectors $\mathbf{u} = (1, 2, 2)$ and $\mathbf{v} = (2, -1, 2)$:

1. Compute the dot product $\mathbf{u} \cdot \mathbf{v}$.
2. Compute $\|\mathbf{u}\|_2$ and $\|\mathbf{v}\|_2$.
3. Compute the cosine similarity $\cos\theta = \dfrac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \, \|\mathbf{v}\|_2}$ and the angle $\theta$ in degrees.
4. Given the vector $\mathbf{w} = (2, -1, 2)$ (the same as $\mathbf{v}$), compute $\mathbf{u} \cdot \mathbf{w}$. Is $\mathbf{u}$ orthogonal to $\mathbf{w}$? Justify.
5. Given three more vectors $\mathbf{a} = (1, 1, 0)$, $\mathbf{b} = (1, 0, 1)$, $\mathbf{c} = (0, 1, 1)$, compute the three pairwise cosine similarities $\cos(\mathbf{a}, \mathbf{b})$, $\cos(\mathbf{a}, \mathbf{c})$, $\cos(\mathbf{b}, \mathbf{c})$.

**Further consideration:**

In high-dimensional embedding spaces, the cosine similarity between two random vectors tends to be near zero. Compute $\cos(\mathbf{a}, \mathbf{b})$ and $\cos(\mathbf{a}, \mathbf{c})$ above; are these the *same* value? Then briefly explain (in 2-3 sentences) why vectors whose coordinates are all positive tend to have *high* cosine similarity with each other, even when their dot product is small.

<details>
<summary>Show solution</summary>

**1. Dot product**

$$
\mathbf{u} \cdot \mathbf{v} = 1 \cdot 2 + 2 \cdot (-1) + 2 \cdot 2 = 2 - 2 + 4 = 4.
$$

**2. $\ell_2$ norms**

$$
\|\mathbf{u}\|_2 = \sqrt{1^2 + 2^2 + 2^2} = \sqrt{9} = 3.
$$
$$
\|\mathbf{v}\|_2 = \sqrt{2^2 + (-1)^2 + 2^2} = \sqrt{9} = 3.
$$

**3. Cosine similarity and angle**

$$
\cos\theta = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \, \|\mathbf{v}\|_2} = \frac{4}{3 \cdot 3} = \frac{4}{9} \approx 0.4444.
$$
$$
\theta = \arccos(4/9) \approx 63.61^\circ.
$$

**4. $\mathbf{u} \cdot \mathbf{w}$ for $\mathbf{w} = (2, -1, 2)$**

$$
\mathbf{u} \cdot \mathbf{w} = 1 \cdot 2 + 2 \cdot (-1) + 2 \cdot 2 = 2 - 2 + 4 = 4.
$$

$\mathbf{u}$ is **not** orthogonal to $\mathbf{w}$: $\mathbf{u} \cdot \mathbf{w} = 4 \ne 0$. Orthogonality requires the dot product to be exactly zero. (In fact $\mathbf{w} = \mathbf{v}$, so this is consistent with the earlier computation.)

**5. Pairwise cosine similarities**

- $\mathbf{a} = (1, 1, 0)$, $\mathbf{b} = (1, 0, 1)$:
  $$
  \mathbf{a} \cdot \mathbf{b} = 1, \quad \|\mathbf{a}\|_2 = \sqrt{2}, \quad \|\mathbf{b}\|_2 = \sqrt{2}, \quad \cos(\mathbf{a}, \mathbf{b}) = \frac{1}{\sqrt{2} \cdot \sqrt{2}} = \frac{1}{2} = 0.5.
  $$

- $\mathbf{a}$ and $\mathbf{c} = (0, 1, 1)$:
  $$
  \mathbf{a} \cdot \mathbf{c} = 0 + 1 + 0 = 1, \quad \|\mathbf{c}\|_2 = \sqrt{2}, \quad \cos(\mathbf{a}, \mathbf{c}) = \frac{1}{2} = 0.5.
  $$

- $\mathbf{b}$ and $\mathbf{c}$:
  $$
  \mathbf{b} \cdot \mathbf{c} = 0 + 0 + 1 = 1, \quad \cos(\mathbf{b}, \mathbf{c}) = \frac{1}{2} = 0.5.
  $$

All three pairwise cosine similarities are $0.5$, corresponding to angle $60^\circ$. This reflects the symmetry of the three vectors $\mathbf{a}$, $\mathbf{b}$, $\mathbf{c}$.

**Further consideration:**

The three pairwise cosine similarities are all $0.5$, exactly equal. This symmetry holds because $\mathbf{a}$, $\mathbf{b}$, $\mathbf{c}$ are permuted versions of each other (the same multiset of coordinates).

Vectors with all-positive coordinates tend to have *positive* cosine similarity, and often high cosine similarity, because the dot product has no canceling terms: every product is non-negative. In high dimensions, random vectors with **zero-mean** coordinates have $\mathbf{u} \cdot \mathbf{v} \approx 0$ because positive and negative terms cancel, so cosine similarity is near zero. By contrast, all-positive vectors have no cancellation, so their cosine similarity is systematically positive; it is closer to $1$ when their coordinate distributions are similarly shaped. This does not guarantee high cosine similarity in every case, but it explains the positive bias.

</details>

---

### Q3. Orthogonality and Projections

**ID:** `M-01-03`  
**Difficulty:** Intermediate

Given the vectors $\mathbf{a} = (1, 1, 0)$ and $\mathbf{b} = (1, 0, 1)$:

1. Compute $\mathbf{a} \cdot \mathbf{b}$. Are $\mathbf{a}$ and $\mathbf{b}$ orthogonal? Explain.
2. Compute the projection of $\mathbf{a}$ onto $\mathbf{b}$:
   $$
   \text{proj}_{\mathbf{b}}(\mathbf{a}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{b}\|_2^2} \, \mathbf{b}.
   $$
3. Compute the residual $\mathbf{r} = \mathbf{a} - \text{proj}_{\mathbf{b}}(\mathbf{a})$.
4. Verify that $\mathbf{r}$ is orthogonal to $\mathbf{b}$ by computing $\mathbf{r} \cdot \mathbf{b}$.
5. Verify the Pythagorean decomposition $\|\mathbf{a}\|_2^2 = \|\text{proj}_{\mathbf{b}}(\mathbf{a})\|_2^2 + \|\mathbf{r}\|_2^2$.

**Further consideration:**

Now take $\mathbf{c} = (1, 1, 1)$ and $\mathbf{b} = (1, 0, 1)$. Compute the projection of $\mathbf{c}$ onto $\mathbf{b}$ and the residual. Is the residual nonzero? What does a zero residual imply geometrically about the relationship between $\mathbf{c}$ and $\mathbf{b}$?

<details>
<summary>Show solution</summary>

**1. Dot product**

$$
\mathbf{a} \cdot \mathbf{b} = 1 \cdot 1 + 1 \cdot 0 + 0 \cdot 1 = 1.
$$

Since $\mathbf{a} \cdot \mathbf{b} = 1 \ne 0$, $\mathbf{a}$ and $\mathbf{b}$ are **not** orthogonal. The angle between them is $\arccos(1/2) = 60^\circ$.

**2. Projection of $\mathbf{a}$ onto $\mathbf{b}$**

$$
\text{proj}_{\mathbf{b}}(\mathbf{a}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{b}\|_2^2} \, \mathbf{b} = \frac{1}{1^2 + 0^2 + 1^2} \begin{pmatrix} 1 \\ 0 \\ 1 \end{pmatrix} = \frac{1}{2} \begin{pmatrix} 1 \\ 0 \\ 1 \end{pmatrix} = \begin{pmatrix} 0.5 \\ 0 \\ 0.5 \end{pmatrix}.
$$

**3. Residual $\mathbf{r}$**

$$
\mathbf{r} = \mathbf{a} - \text{proj}_{\mathbf{b}}(\mathbf{a}) = \begin{pmatrix} 1 \\ 1 \\ 0 \end{pmatrix} - \begin{pmatrix} 0.5 \\ 0 \\ 0.5 \end{pmatrix} = \begin{pmatrix} 0.5 \\ 1 \\ -0.5 \end{pmatrix}.
$$

**4. Verify orthogonality**

$$
\mathbf{r} \cdot \mathbf{b} = 0.5 \cdot 1 + 1 \cdot 0 + (-0.5) \cdot 1 = 0.5 + 0 - 0.5 = 0. \quad \checkmark
$$

The residual is orthogonal to $\mathbf{b}$, as required by the projection theorem.

**5. Pythagorean decomposition**

- $\|\mathbf{a}\|_2^2 = 1^2 + 1^2 + 0^2 = 2$.
- $\|\text{proj}_{\mathbf{b}}(\mathbf{a})\|_2^2 = 0.5^2 + 0^2 + 0.5^2 = 0.25 + 0 + 0.25 = 0.5$.
- $\|\mathbf{r}\|_2^2 = 0.5^2 + 1^2 + (-0.5)^2 = 0.25 + 1 + 0.25 = 1.5$.
- Sum: $0.5 + 1.5 = 2 = \|\mathbf{a}\|_2^2$. $\checkmark$

**Further consideration:**

$\mathbf{c} = (1, 1, 1)$, $\mathbf{b} = (1, 0, 1)$.

- $\mathbf{c} \cdot \mathbf{b} = 1 \cdot 1 + 1 \cdot 0 + 1 \cdot 1 = 2$.
- $\|\mathbf{b}\|_2^2 = 2$.
- $\text{proj}_{\mathbf{b}}(\mathbf{c}) = (2/2) \mathbf{b} = \mathbf{b} = (1, 0, 1)$.
- $\mathbf{r} = \mathbf{c} - \mathbf{b} = (1, 1, 1) - (1, 0, 1) = (0, 1, 0)$.

The residual is **not zero**: $\mathbf{r} = (0, 1, 0) \ne \mathbf{0}$. A zero residual would mean $\mathbf{c}$ is a scalar multiple of $\mathbf{b}$, i.e., $\mathbf{c}$ lies in the one-dimensional subspace spanned by $\mathbf{b}$. Here it does not: $\mathbf{c}$ has a component orthogonal to $\mathbf{b}$.

</details>

---

## Section 2: Matrix Operations

### Q4. Matrix Multiplication

**ID:** `M-01-04`  
**Difficulty:** Beginner

Given
$$
A = \begin{pmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{pmatrix} \in \mathbb{R}^{2 \times 3}, \quad
B = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{pmatrix} \in \mathbb{R}^{3 \times 2},
$$
compute:

1. $AB$ (a $2 \times 2$ matrix).
2. $BA$ (a $3 \times 3$ matrix).
3. Verify the identity $(AB)^\top = B^\top A^\top$ by computing both sides.
4. Is $AB = BA$? Justify your answer using both dimensions and your computed values.
5. Compute $A \cdot \mathbf{x}$ where $\mathbf{x} = (1, 0, -1)^\top$.

**Further consideration:**

Given a third matrix $C = \begin{pmatrix} 2 \\ 1 \end{pmatrix} \in \mathbb{R}^{2 \times 1}$, verify the associativity identity $(AB)C = A(BC)$ by computing both products explicitly.

<details>
<summary>Show solution</summary>

**1. $AB \in \mathbb{R}^{2 \times 2}$**

$$
AB = \begin{pmatrix}
1 \cdot 1 + 2 \cdot 0 + 3 \cdot 1 & 1 \cdot 0 + 2 \cdot 1 + 3 \cdot 1 \\
4 \cdot 1 + 5 \cdot 0 + 6 \cdot 1 & 4 \cdot 0 + 5 \cdot 1 + 6 \cdot 1
\end{pmatrix}
= \begin{pmatrix} 4 & 5 \\ 10 & 11 \end{pmatrix}.
$$

**2. $BA \in \mathbb{R}^{3 \times 3}$**

$$
BA = \begin{pmatrix}
1 \cdot 1 + 0 \cdot 4 & 1 \cdot 2 + 0 \cdot 5 & 1 \cdot 3 + 0 \cdot 6 \\
0 \cdot 1 + 1 \cdot 4 & 0 \cdot 2 + 1 \cdot 5 & 0 \cdot 3 + 1 \cdot 6 \\
1 \cdot 1 + 1 \cdot 4 & 1 \cdot 2 + 1 \cdot 5 & 1 \cdot 3 + 1 \cdot 6
\end{pmatrix}
= \begin{pmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \\ 5 & 7 & 9 \end{pmatrix}.
$$

**3. Verify $(AB)^\top = B^\top A^\top$**

Left side:
$$
(AB)^\top = \begin{pmatrix} 4 & 10 \\ 5 & 11 \end{pmatrix}.
$$

Right side:
$$
B^\top = \begin{pmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \end{pmatrix}, \quad
A^\top = \begin{pmatrix} 1 & 4 \\ 2 & 5 \\ 3 & 6 \end{pmatrix}.
$$
$$
B^\top A^\top = \begin{pmatrix}
1 \cdot 1 + 0 \cdot 2 + 1 \cdot 3 & 1 \cdot 4 + 0 \cdot 5 + 1 \cdot 6 \\
0 \cdot 1 + 1 \cdot 2 + 1 \cdot 3 & 0 \cdot 4 + 1 \cdot 5 + 1 \cdot 6
\end{pmatrix}
= \begin{pmatrix} 4 & 10 \\ 5 & 11 \end{pmatrix}. \quad \checkmark
$$

**4. Is $AB = BA$?**

No. $AB$ is $2 \times 2$ and $BA$ is $3 \times 3$. They have different shapes and cannot be equal. This illustrates that matrix multiplication is not commutative; in general $AB \ne BA$, and in this case they are not even the same size.

**5. Compute $A\mathbf{x}$ for $\mathbf{x} = (1, 0, -1)^\top$**

$$
A\mathbf{x} = \begin{pmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{pmatrix} \begin{pmatrix} 1 \\ 0 \\ -1 \end{pmatrix}
= \begin{pmatrix} 1 \cdot 1 + 2 \cdot 0 + 3 \cdot (-1) \\ 4 \cdot 1 + 5 \cdot 0 + 6 \cdot (-1) \end{pmatrix}
= \begin{pmatrix} -2 \\ -2 \end{pmatrix}.
$$

**Further consideration: associativity with $C = (2, 1)$**

$(AB)C$:
$$
(AB)C = \begin{pmatrix} 4 & 5 \\ 10 & 11 \end{pmatrix} \begin{pmatrix} 2 \\ 1 \end{pmatrix} = \begin{pmatrix} 4 \cdot 2 + 5 \cdot 1 \\ 10 \cdot 2 + 11 \cdot 1 \end{pmatrix} = \begin{pmatrix} 13 \\ 31 \end{pmatrix}.
$$

$BC$:
$$
BC = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{pmatrix} \begin{pmatrix} 2 \\ 1 \end{pmatrix} = \begin{pmatrix} 2 \\ 1 \\ 3 \end{pmatrix}.
$$

$A(BC)$:
$$
A(BC) = \begin{pmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{pmatrix} \begin{pmatrix} 2 \\ 1 \\ 3 \end{pmatrix} = \begin{pmatrix} 1 \cdot 2 + 2 \cdot 1 + 3 \cdot 3 \\ 4 \cdot 2 + 5 \cdot 1 + 6 \cdot 3 \end{pmatrix} = \begin{pmatrix} 13 \\ 31 \end{pmatrix}. \quad \checkmark
$$

Both products agree. Associativity holds.

</details>

---

### Q5. Transpose and Trace Identities

**ID:** `M-01-05`  
**Difficulty:** Intermediate

Given
$$
A = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}, \quad
B = \begin{pmatrix} 5 & 6 \\ 7 & 8 \end{pmatrix},
$$
answer each of the following:

1. Compute $A^\top$ and $B^\top$.
2. Compute $\operatorname{tr}(A)$ and $\operatorname{tr}(B)$.
3. Compute $AB$ and $BA$, then verify $\operatorname{tr}(AB) = \operatorname{tr}(BA)$.
4. Verify $\operatorname{tr}(A^\top) = \operatorname{tr}(A)$.
5. Verify $\operatorname{tr}(A + B) = \operatorname{tr}(A) + \operatorname{tr}(B)$.
6. Compute $\operatorname{tr}(A^\top A)$ and verify that it equals the Frobenius norm squared $\|A\|_F^2 = \sum_{i,j} A_{ij}^2$.

**Further consideration:**

Given a third matrix $C = \begin{pmatrix} -1 & 0 \\ 2 & 3 \end{pmatrix}$, verify the cyclic property $\operatorname{tr}(ABC) = \operatorname{tr}(BCA) = \operatorname{tr}(CAB)$ by computing all three traces explicitly.

<details>
<summary>Show solution</summary>

**1. Transposes**

$$
A^\top = \begin{pmatrix} 1 & 3 \\ 2 & 4 \end{pmatrix}, \quad
B^\top = \begin{pmatrix} 5 & 7 \\ 6 & 8 \end{pmatrix}.
$$

**2. Traces**

$$
\operatorname{tr}(A) = 1 + 4 = 5, \quad
\operatorname{tr}(B) = 5 + 8 = 13.
$$

**3. Compute $AB$, $BA$, and verify $\operatorname{tr}(AB) = \operatorname{tr}(BA)$**

$$
AB = \begin{pmatrix} 1 \cdot 5 + 2 \cdot 7 & 1 \cdot 6 + 2 \cdot 8 \\ 3 \cdot 5 + 4 \cdot 7 & 3 \cdot 6 + 4 \cdot 8 \end{pmatrix}
= \begin{pmatrix} 19 & 22 \\ 43 & 50 \end{pmatrix}.
$$
$$
\operatorname{tr}(AB) = 19 + 50 = 69.
$$

$$
BA = \begin{pmatrix} 5 \cdot 1 + 6 \cdot 3 & 5 \cdot 2 + 6 \cdot 4 \\ 7 \cdot 1 + 8 \cdot 3 & 7 \cdot 2 + 8 \cdot 4 \end{pmatrix}
= \begin{pmatrix} 23 & 34 \\ 31 & 46 \end{pmatrix}.
$$
$$
\operatorname{tr}(BA) = 23 + 46 = 69. \quad \checkmark
$$

**4. Verify $\operatorname{tr}(A^\top) = \operatorname{tr}(A)$**

$$
\operatorname{tr}(A^\top) = 1 + 4 = 5 = \operatorname{tr}(A). \quad \checkmark
$$

**5. Verify $\operatorname{tr}(A + B) = \operatorname{tr}(A) + \operatorname{tr}(B)$**

$$
A + B = \begin{pmatrix} 6 & 8 \\ 10 & 12 \end{pmatrix}, \quad \operatorname{tr}(A + B) = 6 + 12 = 18.
$$
$$
\operatorname{tr}(A) + \operatorname{tr}(B) = 5 + 13 = 18. \quad \checkmark
$$

**6. Verify $\operatorname{tr}(A^\top A) = \|A\|_F^2$**

$$
A^\top A = \begin{pmatrix} 1 & 3 \\ 2 & 4 \end{pmatrix} \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}
= \begin{pmatrix} 1 \cdot 1 + 3 \cdot 3 & 1 \cdot 2 + 3 \cdot 4 \\ 2 \cdot 1 + 4 \cdot 3 & 2 \cdot 2 + 4 \cdot 4 \end{pmatrix}
= \begin{pmatrix} 10 & 14 \\ 14 & 20 \end{pmatrix}.
$$
$$
\operatorname{tr}(A^\top A) = 10 + 20 = 30.
$$
$$
\|A\|_F^2 = 1^2 + 2^2 + 3^2 + 4^2 = 1 + 4 + 9 + 16 = 30. \quad \checkmark
$$

**Further consideration: cyclic trace property with $C = \begin{pmatrix} -1 & 0 \\ 2 & 3 \end{pmatrix}$**

First $AB = \begin{pmatrix} 19 & 22 \\ 43 & 50 \end{pmatrix}$.

$(AB)C$:
$$
(AB)C = \begin{pmatrix} 19 & 22 \\ 43 & 50 \end{pmatrix} \begin{pmatrix} -1 & 0 \\ 2 & 3 \end{pmatrix}
= \begin{pmatrix} -19 + 44 & 0 + 66 \\ -43 + 100 & 0 + 150 \end{pmatrix}
= \begin{pmatrix} 25 & 66 \\ 57 & 150 \end{pmatrix}.
$$
$$
\operatorname{tr}((AB)C) = 25 + 150 = 175.
$$

$BC$:
$$
BC = \begin{pmatrix} 5 & 6 \\ 7 & 8 \end{pmatrix} \begin{pmatrix} -1 & 0 \\ 2 & 3 \end{pmatrix}
= \begin{pmatrix} -5 + 12 & 0 + 18 \\ -7 + 16 & 0 + 24 \end{pmatrix}
= \begin{pmatrix} 7 & 18 \\ 9 & 24 \end{pmatrix}.
$$
$A(BC)$:
$$
A(BC) = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix} \begin{pmatrix} 7 & 18 \\ 9 & 24 \end{pmatrix}
= \begin{pmatrix} 7 + 18 & 18 + 48 \\ 21 + 36 & 54 + 96 \end{pmatrix}
= \begin{pmatrix} 25 & 66 \\ 57 & 150 \end{pmatrix}. \quad \checkmark
$$
$$
\operatorname{tr}(A(BC)) = 25 + 150 = 175.
$$

$CA$:
$$
CA = \begin{pmatrix} -1 & 0 \\ 2 & 3 \end{pmatrix} \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}
= \begin{pmatrix} -1 & -2 \\ 11 & 16 \end{pmatrix}.
$$
$B(CA)$:
$$
B(CA) = \begin{pmatrix} 5 & 6 \\ 7 & 8 \end{pmatrix} \begin{pmatrix} -1 & -2 \\ 11 & 16 \end{pmatrix}
= \begin{pmatrix} -5 + 66 & -10 + 96 \\ -7 + 88 & -14 + 128 \end{pmatrix}
= \begin{pmatrix} 61 & 86 \\ 81 & 114 \end{pmatrix}.
$$
$$
\operatorname{tr}(B(CA)) = 61 + 114 = 175. \quad \checkmark
$$

All three cyclic permutations give trace $175$.

</details>

---

### Q6. Matrix-Vector Product Interpretations

**ID:** `M-01-06`  
**Difficulty:** Intermediate

Given
$$
A = \begin{pmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{pmatrix}, \quad
\mathbf{x} = \begin{pmatrix} 1 \\ 0 \\ -1 \end{pmatrix}.
$$

1. Compute $A\mathbf{x}$ directly using the standard row-by-column rule.
2. Compute $A\mathbf{x}$ as a *linear combination of the columns of $A$* with coefficients from $\mathbf{x}$. That is, write $A\mathbf{x} = x_1 \mathbf{a}_1 + x_2 \mathbf{a}_2 + x_3 \mathbf{a}_3$, where $\mathbf{a}_j$ is the $j$-th column of $A$.
3. Verify the two results match.
4. Now compute $\mathbf{y}^\top A$ where $\mathbf{y} = (1, -1)^\top$. Express the result as a linear combination of the *rows* of $A$ with coefficients from $\mathbf{y}$.
5. Explain, in one sentence, how the column-interpretation and the row-interpretation of matrix-vector multiplication differ.

**Further consideration:**

In a linear layer $\mathbf{z} = W\mathbf{x} + \mathbf{b}$, the output $\mathbf{z}$ is a linear combination of the columns of $W$ with coefficients from $\mathbf{x}$. If $\mathbf{x}$ is a one-hot vector (all zeros except a single $1$ at position $k$), what does $\mathbf{z}$ equal? Interpret this geometrically.

<details>
<summary>Show solution</summary>

**1. Direct computation**

$$
A\mathbf{x} = \begin{pmatrix} 1 \cdot 1 + 2 \cdot 0 + 3 \cdot (-1) \\ 4 \cdot 1 + 5 \cdot 0 + 6 \cdot (-1) \end{pmatrix} = \begin{pmatrix} 1 - 3 \\ 4 - 6 \end{pmatrix} = \begin{pmatrix} -2 \\ -2 \end{pmatrix}.
$$

**2. Column combination**

Let $\mathbf{a}_1, \mathbf{a}_2, \mathbf{a}_3$ be the columns of $A$:
$$
\mathbf{a}_1 = \begin{pmatrix} 1 \\ 4 \end{pmatrix}, \quad \mathbf{a}_2 = \begin{pmatrix} 2 \\ 5 \end{pmatrix}, \quad \mathbf{a}_3 = \begin{pmatrix} 3 \\ 6 \end{pmatrix}.
$$
$$
A\mathbf{x} = x_1 \mathbf{a}_1 + x_2 \mathbf{a}_2 + x_3 \mathbf{a}_3 = 1 \cdot \begin{pmatrix} 1 \\ 4 \end{pmatrix} + 0 \cdot \begin{pmatrix} 2 \\ 5 \end{pmatrix} + (-1) \cdot \begin{pmatrix} 3 \\ 6 \end{pmatrix}.
$$
$$
= \begin{pmatrix} 1 \\ 4 \end{pmatrix} - \begin{pmatrix} 3 \\ 6 \end{pmatrix} = \begin{pmatrix} -2 \\ -2 \end{pmatrix}.
$$

**3. Match**

Both computations give $(-2, -2)^\top$. $\checkmark$

**4. $\mathbf{y}^\top A$ for $\mathbf{y} = (1, -1)^\top$**

$$
\mathbf{y}^\top A = (1, -1) \begin{pmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{pmatrix} = (1 \cdot 1 + (-1) \cdot 4,\; 1 \cdot 2 + (-1) \cdot 5,\; 1 \cdot 3 + (-1) \cdot 6).
$$
$$
= (1 - 4,\; 2 - 5,\; 3 - 6) = (-3, -3, -3).
$$

Row interpretation: let $\mathbf{r}_1 = (1, 2, 3)$ and $\mathbf{r}_2 = (4, 5, 6)$ be the rows of $A$. Then
$$
\mathbf{y}^\top A = y_1 \mathbf{r}_1 + y_2 \mathbf{r}_2 = 1 \cdot (1, 2, 3) + (-1) \cdot (4, 5, 6) = (1, 2, 3) - (4, 5, 6) = (-3, -3, -3). \quad \checkmark
$$

**5. Column- vs. row-interpretation**

- **Column interpretation:** $A\mathbf{x}$ is a linear combination of the columns of $A$, with coefficients from $\mathbf{x}$ - that is, the output lives in the column space of $A$.
- **Row interpretation:** $\mathbf{y}^\top A$ is a linear combination of the rows of $A$, with coefficients from $\mathbf{y}$ - that is, the output lives in the row space of $A$.

These are dual descriptions of the same product.

**Further consideration:**

In $\mathbf{z} = W\mathbf{x} + \mathbf{b}$, suppose $\mathbf{x} = \mathbf{e}_k$ (one-hot with $1$ at position $k$). Then
$$
\mathbf{z} = W\mathbf{e}_k + \mathbf{b} = \mathbf{w}_k + \mathbf{b},
$$
where $\mathbf{w}_k$ is the $k$-th column of $W$. Geometrically, the layer's output is the $k$-th column of $W$ shifted by the bias. In a classification setting, this means the logits equal the $k$-th class's "prototype" (column of $W$) plus a constant. This is why linear layer weights can be interpreted as class prototypes or templates.

</details>

---

## Section 3: Rank, Inverses, and Linear Systems

### Q7. Rank and Row Reduction

**ID:** `M-01-07`  
**Difficulty:** Intermediate

Given
$$
A = \begin{pmatrix} 1 & 2 & 3 \\ 2 & 4 & 6 \\ 1 & 1 & 1 \end{pmatrix}.
$$

1. Perform Gaussian elimination on $A$ to bring it to row-echelon form. Show each elementary row operation explicitly.
2. Continue to *reduced* row-echelon form and identify the pivot columns.
3. What is $\operatorname{rank}(A)$?
4. Find a basis for the null space (kernel) of $A$.
5. Is $A$ invertible? Justify using the rank.
6. Compute $\operatorname{rank}(A^\top)$ and state whether it equals $\operatorname{rank}(A)$.

**Further consideration:**

The rank-nullity theorem states $\operatorname{rank}(A) + \operatorname{nullity}(A) = n$, where $n$ is the number of columns. Verify this for the $3 \times 3$ matrix above.

<details>
<summary>Show solution</summary>

**1. Gaussian elimination to row-echelon form**

Start with
$$
\left[\begin{array}{ccc} 1 & 2 & 3 \\ 2 & 4 & 6 \\ 1 & 1 & 1 \end{array}\right]
$$

- $R_2 \leftarrow R_2 - 2 R_1$:
  $$
  R_2 = (2, 4, 6) - 2(1, 2, 3) = (0, 0, 0).
  $$
- $R_3 \leftarrow R_3 - R_1$:
  $$
  R_3 = (1, 1, 1) - (1, 2, 3) = (0, -1, -2).
  $$

Row-echelon form:
$$
\left[\begin{array}{ccc} 1 & 2 & 3 \\ 0 & 0 & 0 \\ 0 & -1 & -2 \end{array}\right]
$$

Swap $R_2$ and $R_3$ to place the pivot correctly:
$$
\left[\begin{array}{ccc} 1 & 2 & 3 \\ 0 & -1 & -2 \\ 0 & 0 & 0 \end{array}\right]
$$

Multiply $R_2$ by $-1$:
$$
\left[\begin{array}{ccc} 1 & 2 & 3 \\ 0 & 1 & 2 \\ 0 & 0 & 0 \end{array}\right]
$$

**2. Reduced row-echelon form**

- $R_1 \leftarrow R_1 - 2 R_2$:
  $$
  R_1 = (1, 2, 3) - 2(0, 1, 2) = (1, 0, -1).
  $$

Reduced row-echelon form:
$$
\left[\begin{array}{ccc} 1 & 0 & -1 \\ 0 & 1 & 2 \\ 0 & 0 & 0 \end{array}\right]
$$

**Pivot columns:** columns $1$ and $2$.

**3. Rank**

There are $2$ pivots, so $\operatorname{rank}(A) = 2$.

**4. Null space**

Solve $A\mathbf{x} = \mathbf{0}$. From RREF, the free variable is $x_3 = t$. Then:

- $x_1 - x_3 = 0 \Rightarrow x_1 = x_3 = t$.
- $x_2 + 2 x_3 = 0 \Rightarrow x_2 = -2 x_3 = -2t$.

So
$$
\mathbf{x} = t \begin{pmatrix} 1 \\ -2 \\ 1 \end{pmatrix}.
$$

Basis for the null space: $\{(1, -2, 1)^\top\}$.

**5. Invertibility**

$\operatorname{rank}(A) = 2 < 3$, so $A$ is not invertible. The determinant is zero (as the third row of RREF is zero), confirming non-invertibility.

**6. $\operatorname{rank}(A^\top)$**

By the fundamental theorem of linear algebra, $\operatorname{rank}(A^\top) = \operatorname{rank}(A) = 2$. Both the row space and column space have dimension $2$.

**Further consideration: rank-nullity**

$$
\operatorname{rank}(A) + \operatorname{nullity}(A) = 2 + 1 = 3 = n.
$$
Here $n = 3$ is the number of columns. $\checkmark$

</details>

---

### Q8. Matrix Inverses

**ID:** `M-01-08`  
**Difficulty:** Intermediate

**Part A.** Given
$$
A = \begin{pmatrix} 2 & 1 \\ 1 & 3 \end{pmatrix},
$$

1. Compute $\det(A)$.
2. Use the $2 \times 2$ inverse formula
   $$
   A^{-1} = \frac{1}{\det(A)} \begin{pmatrix} d & -b \\ -c & a \end{pmatrix}
   $$
   to compute $A^{-1}$.
3. Verify $A A^{-1} = I$ by explicit multiplication.
4. Solve $A\mathbf{x} = \mathbf{b}$ for $\mathbf{b} = (3, 5)^\top$ using $A^{-1}$.

**Part B.** Given
$$
C = \begin{pmatrix} 1 & 2 & 0 \\ 0 & 1 & 3 \\ 1 & 1 & 1 \end{pmatrix},
$$

1. Compute $\det(C)$ using cofactor expansion along the first row. Show the expansion explicitly.
2. Using $\det(C) \ne 0$ as evidence, conclude whether $C$ is invertible.

**Further consideration:**

For the $2 \times 2$ case, verify the general identity $A^{-1} = \dfrac{1}{\det(A)}\operatorname{adj}(A)$, where $\operatorname{adj}(A)$ is the adjugate. Show that the adjugate of $A = \begin{pmatrix} 2 & 1 \\ 1 & 3 \end{pmatrix}$ is $\begin{pmatrix} 3 & -1 \\ -1 & 2 \end{pmatrix}$.

<details>
<summary>Show solution</summary>

**Part A. $A = \begin{pmatrix} 2 & 1 \\ 1 & 3 \end{pmatrix}$**

**1. Determinant**

$$
\det(A) = 2 \cdot 3 - 1 \cdot 1 = 6 - 1 = 5.
$$

**2. Inverse**

$$
A^{-1} = \frac{1}{5}\begin{pmatrix} 3 & -1 \\ -1 & 2 \end{pmatrix}
= \begin{pmatrix} 3/5 & -1/5 \\ -1/5 & 2/5 \end{pmatrix}
= \begin{pmatrix} 0.6 & -0.2 \\ -0.2 & 0.4 \end{pmatrix}.
$$

**3. Verify $A A^{-1} = I$**

$$
A A^{-1} = \begin{pmatrix} 2 & 1 \\ 1 & 3 \end{pmatrix} \begin{pmatrix} 0.6 & -0.2 \\ -0.2 & 0.4 \end{pmatrix}
= \begin{pmatrix} 1.2 - 0.2 & -0.4 + 0.4 \\ 0.6 - 0.6 & -0.2 + 1.2 \end{pmatrix}
= \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}. \quad \checkmark
$$

**4. Solve $A\mathbf{x} = (3, 5)^\top$**

$$
\mathbf{x} = A^{-1}\mathbf{b} = \begin{pmatrix} 0.6 & -0.2 \\ -0.2 & 0.4 \end{pmatrix} \begin{pmatrix} 3 \\ 5 \end{pmatrix}
= \begin{pmatrix} 1.8 - 1.0 \\ -0.6 + 2.0 \end{pmatrix}
= \begin{pmatrix} 0.8 \\ 1.4 \end{pmatrix}.
$$

Verify: $A(0.8, 1.4)^\top = (1.6 + 1.4,\; 0.8 + 4.2)^\top = (3.0, 5.0)^\top$. $\checkmark$

**Part B. $C = \begin{pmatrix} 1 & 2 & 0 \\ 0 & 1 & 3 \\ 1 & 1 & 1 \end{pmatrix}$**

**1. Determinant via cofactor expansion along the first row**

$$
\det(C) = 1 \cdot \det\begin{pmatrix} 1 & 3 \\ 1 & 1 \end{pmatrix} - 2 \cdot \det\begin{pmatrix} 0 & 3 \\ 1 & 1 \end{pmatrix} + 0 \cdot \det\begin{pmatrix} 0 & 1 \\ 1 & 1 \end{pmatrix}.
$$

- $\det\begin{pmatrix} 1 & 3 \\ 1 & 1 \end{pmatrix} = 1 \cdot 1 - 3 \cdot 1 = -2$.
- $\det\begin{pmatrix} 0 & 3 \\ 1 & 1 \end{pmatrix} = 0 \cdot 1 - 3 \cdot 1 = -3$.
- The third term vanishes because the coefficient is $0$.

$$
\det(C) = 1 \cdot (-2) - 2 \cdot (-3) + 0 = -2 + 6 = 4.
$$

**2. Invertibility**

$\det(C) = 4 \ne 0$, so $C$ is invertible.

**Further consideration: adjugate**

$$
A = \begin{pmatrix} 2 & 1 \\ 1 & 3 \end{pmatrix}, \quad \det(A) = 5.
$$

The adjugate of a $2 \times 2$ matrix $\begin{pmatrix} a & b \\ c & d \end{pmatrix}$ is $\begin{pmatrix} d & -b \\ -c & a \end{pmatrix}$. So:
$$
\operatorname{adj}(A) = \begin{pmatrix} 3 & -1 \\ -1 & 2 \end{pmatrix}.
$$

Then
$$
A^{-1} = \frac{1}{\det(A)} \operatorname{adj}(A) = \frac{1}{5}\begin{pmatrix} 3 & -1 \\ -1 & 2 \end{pmatrix},
$$
which matches the earlier computation. $\checkmark$

</details>

---

### Q9. Solving Linear Systems

**ID:** `M-01-09`  
**Difficulty:** Intermediate

**Part A.** Consider the system $A\mathbf{x} = \mathbf{b}$ with
$$
A = \begin{pmatrix} 1 & 2 \\ 2 & 4 \end{pmatrix}, \quad \mathbf{b} = \begin{pmatrix} 1 \\ 2 \end{pmatrix}.
$$

1. Compute $\operatorname{rank}(A)$.
2. Is the system *consistent* (i.e., does a solution exist)? Justify using row reduction.
3. Find all solutions, or explain why none exist.

**Part B.** Now consider the same $A$ but with $\mathbf{b}' = (1, 3)^\top$.

1. Is the system $A\mathbf{x} = \mathbf{b}'$ consistent? Justify using row reduction.
2. If inconsistent, identify the contradictory row and explain why it cannot be satisfied.

**Further consideration:**

In general, the linear system $A\mathbf{x} = \mathbf{b}$ has a solution if and only if $\mathbf{b}$ lies in the column space of $A$. For the $A$ above, describe the column space geometrically (it is a subspace of $\mathbb{R}^2$ of some dimension). Which of $\mathbf{b}$ and $\mathbf{b}'$ lies in this subspace?

<details>
<summary>Show solution</summary>

**Part A. $A = \begin{pmatrix} 1 & 2 \\ 2 & 4 \end{pmatrix}$, $\mathbf{b} = (1, 2)^\top$**

**1. Rank**

$R_2 \leftarrow R_2 - 2 R_1$ gives $(0, 0)$. One pivot in $R_1$, so $\operatorname{rank}(A) = 1$.

**2. Consistency**

Augmented matrix:
$$
\left[\begin{array}{cc|c} 1 & 2 & 1 \\ 2 & 4 & 2 \end{array}\right] \xrightarrow{R_2 - 2R_1} \left[\begin{array}{cc|c} 1 & 2 & 1 \\ 0 & 0 & 0 \end{array}\right].
$$

The last row reads $0 = 0$, which is consistent. So the system is consistent.

**3. All solutions**

From the first equation: $x_1 + 2 x_2 = 1 \Rightarrow x_1 = 1 - 2 x_2$. Let $x_2 = t$:
$$
\mathbf{x} = \begin{pmatrix} 1 - 2t \\ t \end{pmatrix} = \begin{pmatrix} 1 \\ 0 \end{pmatrix} + t \begin{pmatrix} -2 \\ 1 \end{pmatrix}, \quad t \in \mathbb{R}.
$$

The solution set is a line passing through $(1, 0)$ with direction $(-2, 1)$.

**Part B. Same $A$, $\mathbf{b}' = (1, 3)^\top$**

**1. Consistency**

Augmented matrix:
$$
\left[\begin{array}{cc|c} 1 & 2 & 1 \\ 2 & 4 & 3 \end{array}\right] \xrightarrow{R_2 - 2R_1} \left[\begin{array}{cc|c} 1 & 2 & 1 \\ 0 & 0 & 1 \end{array}\right].
$$

The last row reads $0 = 1$, which is a contradiction. The system is **inconsistent**.

**2. Contradictory row**

The contradictory row is $0 \cdot x_1 + 0 \cdot x_2 = 1$, which no values of $x_1, x_2$ can satisfy. Equivalently, $\mathbf{b}'$ is not in the column space of $A$: the column space is spanned by $\mathbf{a}_1 = (1, 2)^\top$, and $\mathbf{b}' = (1, 3)^\top$ is not a scalar multiple of $\mathbf{a}_1$.

**Further consideration: column space**

The column space of $A = \begin{pmatrix} 1 & 2 \\ 2 & 4 \end{pmatrix}$ is spanned by the single vector $(1, 2)^\top$ (since the second column is $2 \times$ the first). Geometrically, this is the line in $\mathbb{R}^2$ through the origin with slope $2$, i.e., the set $\{(s, 2s) : s \in \mathbb{R}\}$.

- $\mathbf{b} = (1, 2)^\top$ has $1 \cdot 2 = 2$, so it lies on this line. **In column space.**
- $\mathbf{b}' = (1, 3)^\top$ has $1 \cdot 2 = 2 \ne 3$, so it does not lie on the line. **Not in column space.**

This is exactly why Part A is consistent and Part B is not.

</details>

---

## Section 4: Eigenvalues and Eigenvectors

### Q10. Eigenvalues and Eigenvectors of $2 \times 2$ Matrices

**ID:** `M-01-10`  
**Difficulty:** Intermediate

Given
$$
A = \begin{pmatrix} 4 & 1 \\ 2 & 3 \end{pmatrix}.
$$

1. Write the characteristic polynomial $\det(A - \lambda I)$ and expand it to the form $\lambda^2 + c_1\lambda + c_0 = 0$.
2. Solve for the eigenvalues $\lambda_1$ and $\lambda_2$.
3. For each eigenvalue, find an eigenvector by solving $(A - \lambda_i I)\mathbf{v}_i = \mathbf{0}$.
4. Verify $A\mathbf{v}_i = \lambda_i \mathbf{v}_i$ for each eigenpair by explicit multiplication.
5. Verify $\operatorname{tr}(A) = \lambda_1 + \lambda_2$ and $\det(A) = \lambda_1 \lambda_2$.

**Further consideration:**

Given a second matrix $B = \begin{pmatrix} 2 & 0 \\ 1 & 3 \end{pmatrix}$, compute its eigenvalues. (You may do this by inspection because $B$ is triangular.) Then explain the general rule: *the eigenvalues of a triangular matrix are its diagonal entries*.

<details>
<summary>Show solution</summary>

**1. Characteristic polynomial**

$$
A = \begin{pmatrix} 4 & 1 \\ 2 & 3 \end{pmatrix}.
$$

$$
\det(A - \lambda I) = \det\begin{pmatrix} 4 - \lambda & 1 \\ 2 & 3 - \lambda \end{pmatrix}
= (4 - \lambda)(3 - \lambda) - 2.
$$

Expand:
$$
(4 - \lambda)(3 - \lambda) - 2 = 12 - 4\lambda - 3\lambda + \lambda^2 - 2 = \lambda^2 - 7\lambda + 10.
$$

**2. Eigenvalues**

$$
\lambda^2 - 7\lambda + 10 = 0 \quad \Rightarrow \quad (\lambda - 2)(\lambda - 5) = 0.
$$

So $\lambda_1 = 2$ and $\lambda_2 = 5$.

**3. Eigenvectors**

For $\lambda_1 = 2$:
$$
(A - 2I)\mathbf{v} = \begin{pmatrix} 2 & 1 \\ 2 & 1 \end{pmatrix}\mathbf{v} = \mathbf{0}.
$$
Both rows give $2 v_1 + v_2 = 0$, so $v_2 = -2 v_1$. Choose $v_1 = 1$: $\mathbf{v}_1 = (1, -2)^\top$.

For $\lambda_2 = 5$:
$$
(A - 5I)\mathbf{v} = \begin{pmatrix} -1 & 1 \\ 2 & -2 \end{pmatrix}\mathbf{v} = \mathbf{0}.
$$
Both rows give $-v_1 + v_2 = 0$, so $v_2 = v_1$. Choose $v_1 = 1$: $\mathbf{v}_2 = (1, 1)^\top$.

**4. Verify $A\mathbf{v} = \lambda\mathbf{v}$**

For $\lambda_1 = 2$:
$$
A \mathbf{v}_1 = \begin{pmatrix} 4 & 1 \\ 2 & 3 \end{pmatrix} \begin{pmatrix} 1 \\ -2 \end{pmatrix} = \begin{pmatrix} 4 - 2 \\ 2 - 6 \end{pmatrix} = \begin{pmatrix} 2 \\ -4 \end{pmatrix} = 2 \begin{pmatrix} 1 \\ -2 \end{pmatrix}. \quad \checkmark
$$

For $\lambda_2 = 5$:
$$
A \mathbf{v}_2 = \begin{pmatrix} 4 & 1 \\ 2 & 3 \end{pmatrix} \begin{pmatrix} 1 \\ 1 \end{pmatrix} = \begin{pmatrix} 5 \\ 5 \end{pmatrix} = 5 \begin{pmatrix} 1 \\ 1 \end{pmatrix}. \quad \checkmark
$$

**5. Verify trace and determinant identities**

$$
\operatorname{tr}(A) = 4 + 3 = 7 = \lambda_1 + \lambda_2 = 2 + 5. \quad \checkmark
$$
$$
\det(A) = 4 \cdot 3 - 1 \cdot 2 = 12 - 2 = 10 = \lambda_1 \lambda_2 = 2 \cdot 5. \quad \checkmark
$$

**Further consideration: eigenvalues of $B = \begin{pmatrix} 2 & 0 \\ 1 & 3 \end{pmatrix}$**

$B$ is lower triangular, so its eigenvalues are the diagonal entries: $\lambda_1 = 2, \lambda_2 = 3$. (Direct check: $\det(B - \lambda I) = (2 - \lambda)(3 - \lambda) - 0 = 0$, giving $\lambda \in \{2, 3\}$.)

General rule: for any triangular matrix (upper or lower), $\det(T - \lambda I) = \prod_i (T_{ii} - \lambda)$, so the eigenvalues are exactly the diagonal entries.

</details>

---

### Q11. Symmetric Matrices and Positive Definiteness

**ID:** `M-01-11`  
**Difficulty:** Advanced

Given
$$
A = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}.
$$

1. Verify that $A$ is symmetric.
2. Find both eigenvalues of $A$ by solving the characteristic polynomial.
3. Find corresponding eigenvectors.
4. Classify $A$ as positive definite, positive semi-definite, negative definite, or indefinite. Justify using the eigenvalues.
5. Verify that the eigenvectors for distinct eigenvalues are orthogonal.
6. Compute the quadratic form $Q(\mathbf{x}) = \mathbf{x}^\top A \mathbf{x}$ for each of the following vectors:
   - $\mathbf{x} = (1, 0)^\top$
   - $\mathbf{x} = (0, 1)^\top$
   - $\mathbf{x} = (1, 1)^\top$
   - $\mathbf{x} = (1, -1)^\top$
7. Show algebraically that $Q(\mathbf{x}) > 0$ for every nonzero $\mathbf{x}$ by expressing $Q(\mathbf{x})$ as a sum of squares.

**Further consideration:**

The *Rayleigh quotient* of a symmetric matrix $A$ at a vector $\mathbf{x} \ne \mathbf{0}$ is
$$
R(A, \mathbf{x}) = \frac{\mathbf{x}^\top A \mathbf{x}}{\mathbf{x}^\top \mathbf{x}}.
$$
Compute $R(A, \mathbf{x})$ for $\mathbf{x} = (1, 1)^\top$ and for $\mathbf{x} = (1, -1)^\top$. Compare to the eigenvalues. What theorem does this illustrate?

<details>
<summary>Show solution</summary>

**1. Symmetry**

$$
A = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}, \quad A^\top = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix} = A. \quad \checkmark
$$

**2. Eigenvalues**

$$
\det(A - \lambda I) = (2 - \lambda)^2 - 1 = \lambda^2 - 4\lambda + 3 = (\lambda - 1)(\lambda - 3).
$$

So $\lambda_1 = 1$ and $\lambda_2 = 3$.

**3. Eigenvectors**

For $\lambda_1 = 1$:
$$
(A - I)\mathbf{v} = \begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}\mathbf{v} = \mathbf{0} \Rightarrow v_1 + v_2 = 0 \Rightarrow \mathbf{v}_1 = (1, -1)^\top.
$$

For $\lambda_2 = 3$:
$$
(A - 3I)\mathbf{v} = \begin{pmatrix} -1 & 1 \\ 1 & -1 \end{pmatrix}\mathbf{v} = \mathbf{0} \Rightarrow -v_1 + v_2 = 0 \Rightarrow \mathbf{v}_2 = (1, 1)^\top.
$$

**4. Positive definiteness**

Both eigenvalues are positive: $\lambda_1 = 1 > 0$, $\lambda_2 = 3 > 0$. Therefore $A$ is **positive definite**.

**5. Orthogonality of eigenvectors for distinct eigenvalues**

$$
\mathbf{v}_1 \cdot \mathbf{v}_2 = 1 \cdot 1 + (-1) \cdot 1 = 1 - 1 = 0. \quad \checkmark
$$

This is a general property of symmetric matrices: eigenvectors corresponding to *distinct* eigenvalues are orthogonal.

**6. Quadratic forms**

$$
Q(\mathbf{x}) = \mathbf{x}^\top A \mathbf{x} = 2 x_1^2 + 2 x_1 x_2 + 2 x_2^2.
$$

- $\mathbf{x} = (1, 0)^\top$: $Q = 2 \cdot 1 + 0 + 0 = 2$.
- $\mathbf{x} = (0, 1)^\top$: $Q = 0 + 0 + 2 \cdot 1 = 2$.
- $\mathbf{x} = (1, 1)^\top$: $Q = 2 + 2 + 2 = 6$.
- $\mathbf{x} = (1, -1)^\top$: $Q = 2 - 2 + 2 = 2$.

All positive for nonzero $\mathbf{x}$.

**7. Show $Q(\mathbf{x}) > 0$ via sum of squares**

$$
2 x_1^2 + 2 x_1 x_2 + 2 x_2^2 = (x_1^2 + 2 x_1 x_2 + x_2^2) + x_1^2 + x_2^2 = (x_1 + x_2)^2 + x_1^2 + x_2^2.
$$

For $\mathbf{x} \ne \mathbf{0}$:

- $(x_1 + x_2)^2 \ge 0$.
- $x_1^2 + x_2^2 > 0$ (since at least one of $x_1, x_2$ is nonzero).

Sum $> 0$. $\checkmark$

**Further consideration: Rayleigh quotient**

$$
R(A, \mathbf{x}) = \frac{\mathbf{x}^\top A \mathbf{x}}{\mathbf{x}^\top \mathbf{x}}.
$$

For $\mathbf{x} = (1, 1)^\top$:
$$
R(A, \mathbf{x}) = \frac{6}{2} = 3 = \lambda_2.
$$

For $\mathbf{x} = (1, -1)^\top$:
$$
R(A, \mathbf{x}) = \frac{2}{2} = 1 = \lambda_1.
$$

At the eigenvectors, the Rayleigh quotient equals the corresponding eigenvalues. This illustrates the **Rayleigh quotient theorem**: for a symmetric matrix $A$, the Rayleigh quotient at an eigenvector $\mathbf{v}_i$ equals the corresponding eigenvalue $\lambda_i$. More generally, $\lambda_{\min} \le R(A, \mathbf{x}) \le \lambda_{\max}$ for all nonzero $\mathbf{x}$, with equality at the extremizing eigenvectors.

</details>

---

## Section 5: SVD and Matrix Norms

### Q12. Singular Value Decomposition

**ID:** `M-01-12`  
**Difficulty:** Advanced

Consider
$$
A = \begin{pmatrix} 1 & 2 \\ 2 & 4 \end{pmatrix}.
$$

1. Compute $A^\top A$.
2. Find the eigenvalues of $A^\top A$. (Note: they are non-negative.)
3. Compute the singular values $\sigma_1 \ge \sigma_2 \ge 0$ of $A$ as the square roots of the eigenvalues of $A^\top A$.
4. Find the right singular vectors (the eigenvectors of $A^\top A$), normalized to unit length. Form the matrix $V$.
5. Compute $AV$ and derive the left singular vectors $U = AV \Sigma^{-1}$ for the nonzero singular values. Where a singular value is zero, choose any unit vector orthogonal to the previous ones.
6. Verify $A = U\Sigma V^\top$ by explicit multiplication.
7. What is $\operatorname{rank}(A)$? Justify using the singular values.

**Further consideration:**

The Moore-Penrose pseudoinverse $A^+$ of $A$ is defined as $A^+ = V\Sigma^+ U^\top$, where $\Sigma^+$ is the pseudoinverse of $\Sigma$ (reciprocals of the nonzero singular values, zeros preserved). Compute $A^+$ for the matrix above and verify $AA^+A = A$.

<details>
<summary>Show solution</summary>

**1. Compute $A^\top A$**

$$
A^\top A = \begin{pmatrix} 1 & 2 \\ 2 & 4 \end{pmatrix} \begin{pmatrix} 1 & 2 \\ 2 & 4 \end{pmatrix}
= \begin{pmatrix} 1 + 4 & 2 + 8 \\ 2 + 8 & 4 + 16 \end{pmatrix}
= \begin{pmatrix} 5 & 10 \\ 10 & 20 \end{pmatrix}.
$$

**2. Eigenvalues of $A^\top A$**

$$
\det\begin{pmatrix} 5 - \lambda & 10 \\ 10 & 20 - \lambda \end{pmatrix} = (5 - \lambda)(20 - \lambda) - 100.
$$
$$
= 100 - 5\lambda - 20\lambda + \lambda^2 - 100 = \lambda^2 - 25\lambda = \lambda(\lambda - 25).
$$

Eigenvalues: $\lambda_1 = 25$, $\lambda_2 = 0$.

**3. Singular values**

$$
\sigma_1 = \sqrt{25} = 5, \quad \sigma_2 = \sqrt{0} = 0.
$$

**4. Right singular vectors**

For $\lambda_1 = 25$: $(A^\top A - 25I)\mathbf{v} = \begin{pmatrix} -20 & 10 \\ 10 & -20 \end{pmatrix}\mathbf{v} = \mathbf{0}$, giving $-2 v_1 + v_2 = 0$, so $v_2 = 2 v_1$. Normalize $\mathbf{v}_1 = (1, 2)^\top / \sqrt{5}$.

For $\lambda_2 = 0$: $(A^\top A)\mathbf{v} = \begin{pmatrix} 5 & 10 \\ 10 & 20 \end{pmatrix}\mathbf{v} = \mathbf{0}$, giving $v_1 + 2 v_2 = 0$, so $v_1 = -2 v_2$. Normalize $\mathbf{v}_2 = (-2, 1)^\top / \sqrt{5}$.

$$
V = \begin{pmatrix} 1/\sqrt{5} & -2/\sqrt{5} \\ 2/\sqrt{5} & 1/\sqrt{5} \end{pmatrix}.
$$

Check: $V^\top V = I$. $\checkmark$

**5. Left singular vectors**

$$
AV = \begin{pmatrix} 1 & 2 \\ 2 & 4 \end{pmatrix} \begin{pmatrix} 1/\sqrt{5} & -2/\sqrt{5} \\ 2/\sqrt{5} & 1/\sqrt{5} \end{pmatrix}
= \begin{pmatrix} 1/\sqrt{5} + 4/\sqrt{5} & -2/\sqrt{5} + 2/\sqrt{5} \\ 2/\sqrt{5} + 8/\sqrt{5} & -4/\sqrt{5} + 4/\sqrt{5} \end{pmatrix}
= \begin{pmatrix} 5/\sqrt{5} & 0 \\ 10/\sqrt{5} & 0 \end{pmatrix}
= \begin{pmatrix} \sqrt{5} & 0 \\ 2\sqrt{5} & 0 \end{pmatrix}.
$$

Divide first column by $\sigma_1 = 5$:
$$
\mathbf{u}_1 = \frac{1}{5}\begin{pmatrix} \sqrt{5} \\ 2\sqrt{5} \end{pmatrix} = \begin{pmatrix} 1/\sqrt{5} \\ 2/\sqrt{5} \end{pmatrix}.
$$

For the second column (associated with $\sigma_2 = 0$), $AV$'s second column is zero, so we choose any unit vector orthogonal to $\mathbf{u}_1$. Choose $\mathbf{u}_2 = (-2/\sqrt{5}, 1/\sqrt{5})^\top$.

$$
U = \begin{pmatrix} 1/\sqrt{5} & -2/\sqrt{5} \\ 2/\sqrt{5} & 1/\sqrt{5} \end{pmatrix}.
$$

Note $U = V$ here (this is because $A$ is symmetric).

**6. Verify $A = U\Sigma V^\top$**

$$
\Sigma = \begin{pmatrix} 5 & 0 \\ 0 & 0 \end{pmatrix}.
$$

$$
U\Sigma = \begin{pmatrix} 1/\sqrt{5} & -2/\sqrt{5} \\ 2/\sqrt{5} & 1/\sqrt{5} \end{pmatrix} \begin{pmatrix} 5 & 0 \\ 0 & 0 \end{pmatrix}
= \begin{pmatrix} 5/\sqrt{5} & 0 \\ 10/\sqrt{5} & 0 \end{pmatrix}
= \begin{pmatrix} \sqrt{5} & 0 \\ 2\sqrt{5} & 0 \end{pmatrix}.
$$

$$
(U\Sigma) V^\top = \begin{pmatrix} \sqrt{5} & 0 \\ 2\sqrt{5} & 0 \end{pmatrix} \begin{pmatrix} 1/\sqrt{5} & 2/\sqrt{5} \\ -2/\sqrt{5} & 1/\sqrt{5} \end{pmatrix}
= \begin{pmatrix} \sqrt{5} \cdot 1/\sqrt{5} & \sqrt{5} \cdot 2/\sqrt{5} \\ 2\sqrt{5} \cdot 1/\sqrt{5} & 2\sqrt{5} \cdot 2/\sqrt{5} \end{pmatrix}
= \begin{pmatrix} 1 & 2 \\ 2 & 4 \end{pmatrix} = A. \quad \checkmark
$$

**7. Rank**

Only one nonzero singular value ($\sigma_1 = 5$, $\sigma_2 = 0$), so $\operatorname{rank}(A) = 1$.

**Further consideration: pseudoinverse**

$$
\Sigma^+ = \begin{pmatrix} 1/5 & 0 \\ 0 & 0 \end{pmatrix}.
$$

$$
A^+ = V \Sigma^+ U^\top = \begin{pmatrix} 1/\sqrt{5} & -2/\sqrt{5} \\ 2/\sqrt{5} & 1/\sqrt{5} \end{pmatrix} \begin{pmatrix} 1/5 & 0 \\ 0 & 0 \end{pmatrix} \begin{pmatrix} 1/\sqrt{5} & 2/\sqrt{5} \\ -2/\sqrt{5} & 1/\sqrt{5} \end{pmatrix}.
$$

$$
V\Sigma^+ = \begin{pmatrix} 1/(5\sqrt{5}) & 0 \\ 2/(5\sqrt{5}) & 0 \end{pmatrix}.
$$

$$
A^+ = \begin{pmatrix} 1/(5\sqrt{5}) & 0 \\ 2/(5\sqrt{5}) & 0 \end{pmatrix} \begin{pmatrix} 1/\sqrt{5} & 2/\sqrt{5} \\ -2/\sqrt{5} & 1/\sqrt{5} \end{pmatrix} = \begin{pmatrix} 1/25 & 2/25 \\ 2/25 & 4/25 \end{pmatrix} = \frac{1}{25}\begin{pmatrix} 1 & 2 \\ 2 & 4 \end{pmatrix}.
$$

Now verify $AA^+A = A$:
$$
AA^+ = \begin{pmatrix} 1 & 2 \\ 2 & 4 \end{pmatrix} \cdot \frac{1}{25}\begin{pmatrix} 1 & 2 \\ 2 & 4 \end{pmatrix} = \frac{1}{25} \begin{pmatrix} 5 & 10 \\ 10 & 20 \end{pmatrix} = \begin{pmatrix} 1/5 & 2/5 \\ 2/5 & 4/5 \end{pmatrix}.
$$
$$
(AA^+) A = \begin{pmatrix} 1/5 & 2/5 \\ 2/5 & 4/5 \end{pmatrix} \begin{pmatrix} 1 & 2 \\ 2 & 4 \end{pmatrix} = \begin{pmatrix} 1/5 + 4/5 & 2/5 + 8/5 \\ 2/5 + 8/5 & 4/5 + 16/5 \end{pmatrix} = \begin{pmatrix} 1 & 2 \\ 2 & 4 \end{pmatrix} = A. \quad \checkmark
$$

</details>

---

### Q13. Matrix Norms

**ID:** `M-01-13`  
**Difficulty:** Advanced

Given
$$
A = \begin{pmatrix} 3 & 0 \\ 0 & 4 \end{pmatrix}.
$$

1. Compute the Frobenius norm $\|A\|_F = \sqrt{\sum_{i,j} A_{ij}^2}$.
2. Compute the spectral norm $\|A\|_2 = \sigma_{\max}(A)$, the largest singular value.
3. Compute the nuclear norm $\|A\|_* = \sum_i \sigma_i(A)$, the sum of all singular values.
4. Verify the chain of inequalities $\|A\|_2 \le \|A\|_F \le \sqrt{r}\,\|A\|_2$, where $r = \operatorname{rank}(A)$.
5. Briefly interpret each norm in words: what does each measure?

**Further consideration:**

Now consider the matrix $B = \begin{pmatrix} 3 & 4 \\ 0 & 0 \end{pmatrix}$ - a rank-$1$ matrix. Compute $\|B\|_F$, $\|B\|_2$, and $\|B\|_*$, and discuss why for a rank-$1$ matrix all three norms coincide (up to the relationship between them).

<details>
<summary>Show solution</summary>

**1. Frobenius norm**

$$
\|A\|_F = \sqrt{3^2 + 0^2 + 0^2 + 4^2} = \sqrt{9 + 16} = \sqrt{25} = 5.
$$

**2. Spectral norm**

$A$ is diagonal, so its singular values are its diagonal entries in absolute value: $\sigma_1 = 4$, $\sigma_2 = 3$. The spectral norm is the largest:
$$
\|A\|_2 = \sigma_{\max} = 4.
$$

**3. Nuclear norm**

$$
\|A\|_* = \sigma_1 + \sigma_2 = 4 + 3 = 7.
$$

**4. Verify $\|A\|_2 \le \|A\|_F \le \sqrt{r}\,\|A\|_2$**

$\operatorname{rank}(A) = 2$, so $r = 2$.

- Left inequality: $4 \le 5$. $\checkmark$
- Right inequality: $5 \le \sqrt{2} \cdot 4 \approx 5.657$. $\checkmark$

**5. Interpretation**

- **Frobenius norm** $\|A\|_F$: the $\ell_2$ norm of the vectorized matrix - the total magnitude of all entries.
- **Spectral norm** $\|A\|_2$: the largest singular value - the maximum amplification the linear map $A$ applies to any unit vector.
- **Nuclear norm** $\|A\|_*$: the sum of all singular values - a convex surrogate for rank, used in low-rank regularization.

**Further consideration: $B = \begin{pmatrix} 3 & 4 \\ 0 & 0 \end{pmatrix}$**

$B$ is rank $1$. Its singular values: $B^\top B = \begin{pmatrix} 9 & 12 \\ 12 & 16 \end{pmatrix}$, trace $25$, determinant $0$, so $\lambda_1 = 25$, $\lambda_2 = 0$. So $\sigma_1 = 5$, $\sigma_2 = 0$.

- $\|B\|_F = \sqrt{9 + 16 + 0 + 0} = 5$.
- $\|B\|_2 = \sigma_1 = 5$.
- $\|B\|_* = \sigma_1 + \sigma_2 = 5 + 0 = 5$.

All three norms equal $5$ for this rank-$1$ matrix. This is a general property of rank-$1$ matrices: the Frobenius norm equals the spectral norm equals the nuclear norm, because all reduce to $\sigma_1$.

</details>

---

## Section 6: Conditioning and Optimization

### Q14. Condition Number and Optimization

**ID:** `M-01-14`  
**Difficulty:** Advanced

Consider a quadratic loss function $L(\mathbf{w}) = \tfrac{1}{2}\mathbf{w}^\top H\mathbf{w}$, where the Hessian $H$ is one of the two matrices:
$$
H_{\text{well}} = \begin{pmatrix} 2 & 0 \\ 0 & 1 \end{pmatrix}, \qquad
H_{\text{ill}} = \begin{pmatrix} 10 & 0 \\ 0 & 0.1 \end{pmatrix}.
$$

1. Compute the eigenvalues of each Hessian.
2. Compute the condition number $\kappa(H) = \lambda_{\max} / \lambda_{\min}$ for each Hessian.
3. Sketch (or describe in words) the shape of the level sets $L(\mathbf{w}) = c$ for each Hessian. Which is nearly circular, and which is highly elongated?
4. For gradient descent $\mathbf{w}_{t+1} = \mathbf{w}_t - \eta \nabla L(\mathbf{w}_t)$, the update is stable (does not diverge) if and only if $\eta < 2/\lambda_{\max}$. Compute the maximum stable learning rate $\eta_{\max}$ for each Hessian.
5. For $H_{\text{ill}}$, suppose we choose $\eta = \eta_{\max}/2$. Compute the convergence rate $|1 - \eta\lambda|$ for each eigenvalue. Which direction converges slowly, and by how much?
6. In one or two sentences, explain why ill-conditioning makes gradient descent slow, even when a stable learning rate is used.

**Further consideration:**

Suppose the Hessian is $H = \begin{pmatrix} \lambda_1 & 0 \\ 0 & \lambda_2 \end{pmatrix}$ with $\lambda_1 \gg \lambda_2 > 0$. Show that, for any stable learning rate $\eta < 2/\lambda_1$, the convergence rate in the slow direction is $1 - \eta\lambda_2$, and that the number of iterations required to reduce the error in the slow direction by a factor of $e$ is approximately $1/(\eta\lambda_2)$. What happens to this number as $\kappa = \lambda_1/\lambda_2$ grows?

<details>
<summary>Show solution</summary>

**1. Eigenvalues**

Both Hessians are diagonal, so their eigenvalues are their diagonal entries:

- $H_{\text{well}}$: $\lambda_1 = 2$, $\lambda_2 = 1$.
- $H_{\text{ill}}$: $\lambda_1 = 10$, $\lambda_2 = 0.1$.

**2. Condition numbers**

$$
\kappa(H_{\text{well}}) = \frac{2}{1} = 2.
$$
$$
\kappa(H_{\text{ill}}) = \frac{10}{0.1} = 100.
$$

**3. Level sets**

For $L(\mathbf{w})=\tfrac12\mathbf{w}^\top H\mathbf{w}=c$, the semi-axis in the direction of eigenvalue $\lambda_i$ has length $\sqrt{2c/\lambda_i}$.

- $H_{\text{well}}$: semi-axis lengths are $\sqrt{2c/2}=\sqrt{c}$ in the $\lambda_1=2$ direction and $\sqrt{2c/1}=\sqrt{2c}$ in the $\lambda_2=1$ direction. Their ratio is $\sqrt{2c}/\sqrt{c}=\sqrt{2}\approx 1.414$, so the ellipses are only moderately elongated and fairly close to circular.
- $H_{\text{ill}}$: semi-axis lengths are $\sqrt{2c/10}=\sqrt{c/5}$ in the $\lambda_1=10$ direction and $\sqrt{2c/0.1}=\sqrt{20c}$ in the $\lambda_2=0.1$ direction. Their ratio is $\sqrt{20c/(c/5)}=\sqrt{100}=10$. The level sets are highly elongated ellipses, squeezed in the $\mathbf{w}_1$ direction and stretched in the $\mathbf{w}_2$ direction.

**4. Maximum stable learning rates**

The stability condition is $\eta < 2/\lambda_{\max}$.

- $H_{\text{well}}$: $\lambda_{\max} = 2$, so $\eta_{\max} = 1$.
- $H_{\text{ill}}$: $\lambda_{\max} = 10$, so $\eta_{\max} = 0.2$.

**5. Convergence rates with $\eta = \eta_{\max}/2$**

- $H_{\text{well}}$: $\eta = 0.5$.
  - $\lambda_1 = 2$: $|1 - \eta \lambda_1| = |1 - 1| = 0$ (converges in one step).
  - $\lambda_2 = 1$: $|1 - \eta \lambda_2| = |1 - 0.5| = 0.5$ (halves per step).

- $H_{\text{ill}}$: $\eta = 0.1$.
  - $\lambda_1 = 10$: $|1 - \eta \lambda_1| = |1 - 1| = 0$ (converges in one step).
  - $\lambda_2 = 0.1$: $|1 - \eta \lambda_2| = |1 - 0.01| = 0.99$.

In the slow direction (associated with $\lambda_2 = 0.1$), the error decays by only $1\%$ per step. The number of steps to reduce the error by a factor of $e^{-1}$ is
$$N=\frac{-1}{\ln(0.99)}\approx 99.5\approx 100,$$
and for a factor of $10^{-20}$ it is
$$N=\frac{\ln(10^{-20})}{\ln(0.99)}\approx 4582\approx 4600.$$

Compare to $H_{\text{well}}$, where the slow direction decays by $50\%$ per step - a factor of $e^{-1}$ in about $1.44$ steps, and $10^{-20}$ in about $66$ steps. The ill-conditioned case is roughly $70\times$ slower in the slow direction.

**6. Why ill-conditioning makes gradient descent slow**

With a single learning rate, we must choose it small enough for stability in the steep direction ($\eta \le 0.2$ for $H_{\text{ill}}$). But that same small step, when applied to the flat direction ($\lambda_2 = 0.1$), produces only $0.01$ progress per step. The slow direction is bottlenecked by the ratio $\kappa = \lambda_1 / \lambda_2 = 100$, so the total number of iterations required scales with $\kappa$.

**Further consideration: general scaling**

For $H = \operatorname{diag}(\lambda_1, \lambda_2)$ with $\lambda_1 \gg \lambda_2 > 0$ and $\eta < 2/\lambda_1$, the convergence rate in the slow direction is $\rho = |1 - \eta \lambda_2|$. For $\eta$ near the stability limit $\eta \approx 2/\lambda_1$, this is
$$
\rho \approx \left|1 - \frac{2\lambda_2}{\lambda_1}\right| = 1 - \frac{2}{\kappa}.
$$

The number of iterations to reduce the error by a factor of $e$ is roughly
$$
N \approx \frac{1}{2/\kappa} = \frac{\kappa}{2}.
$$

So the number of iterations grows *linearly* with the condition number $\kappa$. For $\kappa = 2$, about $1$ iteration; for $\kappa = 100$, about $50$ iterations; for $\kappa = 10^6$ (common in poorly-conditioned neural-network loss landscapes), about $5 \times 10^5$ iterations - hopelessly slow. This is why preconditioning, momentum, and adaptive optimizers (which rescale per-parameter updates to reduce effective conditioning) are essential in deep learning.

</details>

---

## References and Further Reading

1. **Mathematics for Machine Learning** - Deisenroth, Faisal, and Ong:  
   <https://mml-book.github.io/>

2. **Linear Algebra Done Right** - Sheldon Axler:  
   <https://linear.axler.net/>

3. **Introduction to Linear Algebra** - Gilbert Strang:  
   <https://math.mit.edu/~gs/linearalgebra/>

4. **The Matrix Calculus You Need For Deep Learning** - Terence Parr and Jeremy Howard:  
   <https://explained.ai/matrix-calculus/>

5. **Deep Learning** - Goodfellow, Bengio, and Courville:  
   <https://www.deeplearningbook.org/>
