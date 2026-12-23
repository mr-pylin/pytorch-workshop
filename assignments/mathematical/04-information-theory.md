# Information Theory

This assignment covers the information-theoretic foundations that underlie loss functions, variational inference, generative models, and representation learning. It is a **mathematical** assessment: questions emphasize hand computation, derivation, and verification. Entropy, joint and conditional entropy, mutual information, KL divergence (including the Gaussian and Bernoulli closed forms), cross-entropy, Jensen's inequality, the data processing inequality, and the connection between cross-entropy minimization and maximum likelihood are all treated as tools that appear directly in deep-learning practice.

All logarithms are **natural logarithms** ($\ln$), so entropies are measured in **nats**. Recall that $1$ bit $= \ln 2 \approx 0.6931$ nats.

## Assignment Information

| Field | Description |
| --- | --- |
| **Topic** | Information Theory |
| **Category** | Mathematical |
| **Difficulty** | Beginner to Advanced |
| **Question Count** | 14 |

## Instructor

- **Name:** Amirhossein Heydari
- **Email:** [amirhosseinheydari78@gmail.com](mailto:amirhosseinheydari78@gmail.com)
- **GitHub:** [mr-pylin](https://github.com/mr-pylin)

## Learning Objectives

After completing this assignment, you should be able to:

- Compute the entropy of discrete distributions and interpret it.
- Compute the binary entropy function and determine its maximum.
- Verify the entropy bounds $0 \le H(X) \le \ln K$.
- Compute joint and conditional entropy from a joint distribution.
- Compute mutual information and verify its symmetry and non-negativity.
- Apply the chain rule for entropy.
- Show that independence is equivalent to zero mutual information.
- Compute KL divergence between discrete distributions and demonstrate asymmetry.
- Derive the closed-form KL divergence for Gaussian and Bernoulli distributions.
- Relate cross-entropy to entropy and KL divergence.
- Compute cross-entropy loss and its gradient for softmax outputs.
- Apply Jensen's inequality to prove the concavity of entropy.
- Verify the data processing inequality on a concrete Markov chain.

## Prerequisites

- Familiarity with logarithms, exponential functions, and summation notation.
- Familiarity with discrete probability distributions (see `02-probability-and-statistics-foundations.md`).
- Familiarity with the softmax function and the cross-entropy loss (see `03-calculus-and-matrix-calculus.md`).

## Table of Contents

- [Information Theory](#information-theory)
  - [Assignment Information](#assignment-information)
  - [Instructor](#instructor)
  - [Learning Objectives](#learning-objectives)
  - [Prerequisites](#prerequisites)
  - [Table of Contents](#table-of-contents)
  - [Section 1: Entropy](#section-1-entropy)
    - [Q1. Entropy of a Discrete Distribution](#q1-entropy-of-a-discrete-distribution)
    - [Q2. The Binary Entropy Function](#q2-the-binary-entropy-function)
    - [Q3. Entropy Bounds](#q3-entropy-bounds)
  - [Section 2: Joint, Conditional, and Mutual Information](#section-2-joint-conditional-and-mutual-information)
    - [Q4. Joint Entropy](#q4-joint-entropy)
    - [Q5. Conditional Entropy](#q5-conditional-entropy)
    - [Q6. Mutual Information](#q6-mutual-information)
    - [Q7. The Chain Rule for Entropy](#q7-the-chain-rule-for-entropy)
  - [Section 3: KL Divergence](#section-3-kl-divergence)
    - [Q8. KL Divergence for Discrete Distributions](#q8-kl-divergence-for-discrete-distributions)
    - [Q9. KL Divergence for Gaussians](#q9-kl-divergence-for-gaussians)
    - [Q10. KL Divergence for Bernoulli](#q10-kl-divergence-for-bernoulli)
  - [Section 4: Cross-Entropy and Loss Functions](#section-4-cross-entropy-and-loss-functions)
    - [Q11. Cross-Entropy and its Relationship to KL Divergence](#q11-cross-entropy-and-its-relationship-to-kl-divergence)
    - [Q12. Softmax Cross-Entropy Loss and its Gradient](#q12-softmax-cross-entropy-loss-and-its-gradient)
  - [Section 5: Inequalities and Data Processing](#section-5-inequalities-and-data-processing)
    - [Q13. Jensen's Inequality and the Concavity of Entropy](#q13-jensens-inequality-and-the-concavity-of-entropy)
    - [Q14. The Data Processing Inequality](#q14-the-data-processing-inequality)
  - [References and Further Reading](#references-and-further-reading)

---

## Section 1: Entropy

### Q1. Entropy of a Discrete Distribution

**ID:** `M-04-01`
**Difficulty:** Beginner

The entropy of a discrete distribution $p = (p_1, \ldots, p_K)$ is

$$
H(p) = -\sum_{k=1}^{K} p_k \ln p_k,
$$

with the convention $0 \ln 0 = 0$.

Compute the entropy (in nats) of each distribution. For each, show each term in the sum explicitly.

1. The uniform distribution on $4$ outcomes: $p = (0.25, 0.25, 0.25, 0.25)$.
2. The distribution $p = (0.5, 0.25, 0.25, 0)$.
3. The deterministic distribution $p = (1, 0, 0, 0)$.
4. The distribution $p = (0.7, 0.1, 0.1, 0.1)$.
5. Rank the four distributions from lowest entropy to highest.
6. For the uniform distribution on $4$ outcomes, compute the entropy in bits and verify that it equals $2$ bits.

**Further consideration:**

Show that $-\ln p$ is the "surprise" of outcome $p$: outcomes with lower probability produce larger surprise. Explain why entropy can be interpreted as the *expected surprise*.

<details>
<summary>Show Solution</summary>

Recall $H(p) = -\sum_k p_k \ln p_k$, with $0\ln 0 = 0$.

**1. Uniform on $4$ outcomes: $p = (0.25, 0.25, 0.25, 0.25)$**

Each term: $-0.25 \ln 0.25 = -0.25 \cdot (-1.3863) = 0.3466$.

$$
H(p) = 4 \cdot 0.3466 = 1.3863 \text{ nats}.
$$

**2. $p = (0.5, 0.25, 0.25, 0)$**

Terms:

- $-0.5 \ln 0.5 = 0.5 \ln 2 \approx 0.3465735903$.
- $-0.25 \ln 0.25 = 0.25 \ln 4 \approx 0.3465735903$ (twice).
- $-0 \ln 0 = 0$ (by convention).

$$
H(p) = 0.3465735903 + 0.3465735903 + 0.3465735903 + 0
\approx 1.0397207708 \approx 1.0397 \text{ nats}.
$$

**3. Deterministic: $p = (1, 0, 0, 0)$**

All terms with $p_k = 0$ contribute zero. Only $p_1 = 1$: $-1 \ln 1 = 0$.

$$
H(p) = 0 \text{ nats}.
$$

**4. $p = (0.7, 0.1, 0.1, 0.1)$**

Terms:

- $-0.7 \ln 0.7 \approx 0.2496724608$.
- $-0.1 \ln 0.1 \approx 0.2302585093$ (three times).

$$
H(p) = 0.2496724608 + 3 \cdot 0.2302585093
= 0.9404479887 \approx 0.9404 \text{ nats}.
$$

**5. Ranking**

$$
\text{deterministic } (0) < p_4\text{ }(0.9404) < p_2\text{ }(1.0397) < \text{uniform } (1.3863).
$$

Entropy increases as the distribution becomes more uniform.

**6. Uniform in bits**

$$
H_{\text{bits}} = \frac{H_{\text{nats}}}{\ln 2} = \frac{1.3863}{0.6931} \approx 2.0000 \text{ bits}. \quad \checkmark
$$

This matches the expected $\log_2 4 = 2$ bits for a uniform distribution on $4$ outcomes.

**Further consideration: expected surprise**

The "surprise" of an outcome with probability $p_k$ is defined as $-\ln p_k$. Rare events ($p_k$ small) produce larger surprise; certain events ($p_k = 1$) produce zero surprise. Entropy is the *expected* surprise:

$$
H(p) = \mathbb{E}_{k \sim p}[-\ln p_k] = \sum_k p_k \cdot (-\ln p_k).
$$

This interpretation motivates the use of entropy as a measure of uncertainty: distributions concentrated on few outcomes have low expected surprise (low entropy), while uniform distributions maximize it.

</details>

---

### Q2. The Binary Entropy Function

**ID:** `M-04-02`
**Difficulty:** Beginner

The binary entropy function is

$$
H_b(p) = -p \ln p - (1-p) \ln(1-p), \quad p \in [0, 1].
$$

1. Compute $H_b(0.1)$ by hand, showing both terms.
2. Compute $H_b(0.5)$.
3. Compute $H_b(0.9)$.
4. Verify the symmetry $H_b(p) = H_b(1 - p)$ using your values for $p = 0.1$ and $p = 0.9$.
5. Show that $H_b'(p) = \ln\!\left(\frac{1-p}{p}\right)$.
6. Set $H_b'(p) = 0$ and solve for $p$ to find the maximum. Compute $H_b$ at the maximum.
7. Compute $H_b(0.1)$ in bits by dividing the nats value by $\ln 2$.

**Further consideration:**

Show that $H_b(p)$ is concave on $(0, 1)$ by computing $H_b''(p)$ and verifying it is negative. What does concavity imply about mixtures of distributions?

<details>
<summary>Show Solution</summary>

**1. $H_b(0.1)$**

$$
H_b(0.1) = -0.1 \ln 0.1 - 0.9 \ln 0.9 = -0.1(-2.3026) - 0.9(-0.1054) = 0.2303 + 0.0948 = 0.3251 \text{ nats}.
$$

**2. $H_b(0.5)$**

$$
H_b(0.5) = -0.5 \ln 0.5 - 0.5 \ln 0.5 = 2 \cdot (-0.5)(-0.6931) = 0.6931 \text{ nats}.
$$

**3. $H_b(0.9)$**

$$
H_b(0.9) = -0.9 \ln 0.9 - 0.1 \ln 0.1 = 0.0948 + 0.2303 = 0.3251 \text{ nats}.
$$

**4. Symmetry**

$$
H_b(0.1) = 0.3251 = H_b(0.9). \quad \checkmark
$$

This holds because the formula is symmetric under $p \leftrightarrow 1-p$: swapping the roles of $p$ and $1-p$ in the sum just swaps the two terms.

**5. Derivative**

$$
H_b'(p) = \frac{d}{dp}[-p\ln p - (1-p)\ln(1-p)].
$$

First term: $\frac{d}{dp}[-p\ln p] = -\ln p - 1$.

Second term: let $u = 1-p$, so $f(p) = -u \ln u$ with $du/dp = -1$. Using the chain rule,
$$
\frac{d}{dp}[-(1-p)\ln(1-p)] = -(\ln u + 1)\cdot \frac{du}{dp} = -(\ln(1-p) + 1)(-1) = \ln(1-p) + 1.
$$

So:

$$
H_b'(p) = -\ln p - 1 + \ln(1-p) + 1 = \ln\frac{1-p}{p}. \quad \checkmark
$$

**6. Maximum**

Set $H_b'(p) = 0$: $\ln\frac{1-p}{p} = 0 \Rightarrow \frac{1-p}{p} = 1 \Rightarrow 1-p = p \Rightarrow p = 0.5$.

$$
H_b(0.5) = 0.6931 \text{ nats (maximum)}.
$$

**7. $H_b(0.1)$ in bits**

$$
H_b(0.1) = \frac{0.3251}{0.6931} \approx 0.4690 \text{ bits}.
$$

**Further consideration: concavity**

$$
H_b''(p) = \frac{d}{dp}\ln\frac{1-p}{p} = \frac{d}{dp}[\ln(1-p) - \ln p] = -\frac{1}{1-p} - \frac{1}{p} = -\frac{1}{p(1-p)}.
$$

For $p \in (0, 1)$, $p(1-p) > 0$, so $H_b''(p) < 0$. This shows $H_b$ is strictly concave, confirming that the maximum at $p = 0.5$ is unique.

Concavity means that the entropy of a mixture is at least the weighted average of the component entropies - $H_b(\lambda p + (1-\lambda)q) \ge \lambda H_b(p) + (1-\lambda) H_b(q)$. In particular, mixing cannot reduce entropy below the weighted average of the component entropies.

</details>

---

### Q3. Entropy Bounds

**ID:** `M-04-03`
**Difficulty:** Intermediate

For a distribution over $K$ outcomes, entropy satisfies

$$
0 \le H(p) \le \ln K.
$$

1. State the lower bound and the distribution that achieves it.
2. State the upper bound and the distribution that achieves it.
3. Verify the lower bound using the deterministic distribution $p = (1, 0, 0, 0)$.
4. Verify the upper bound using the uniform distribution on $K = 4$ outcomes.
5. For the distribution $p = (0.7, 0.1, 0.1, 0.1)$ over $K = 4$, compute $H(p)$ and verify $0 \le H(p) \le \ln 4$.
6. Compute the ratio $H(p) / \ln K$ for the distribution in part 5. What does this ratio represent?

**Further consideration:**

Use Jensen's inequality on the concave function $\ln$ to prove $H(p) \le \ln K$:

$$
H(p) = \sum_k p_k \ln \frac{1}{p_k} \le \ln \sum_k p_k \cdot \frac{1}{p_k} = \ln K.
$$

Justify each step.

<details>
<summary>Show Solution</summary>

**1. Lower bound**

$H(p) \ge 0$, with equality for any deterministic distribution $p = (1, 0, \ldots, 0)$.

**2. Upper bound**

$H(p) \le \ln K$, with equality for the uniform distribution $p = (1/K, \ldots, 1/K)$.

**3. Lower bound check**

$p = (1, 0, 0, 0)$: $H(p) = -1 \ln 1 - 0 - 0 - 0 = 0$. $\checkmark$

**4. Upper bound check**

$p = (1/4, 1/4, 1/4, 1/4)$: $H(p) = 4 \cdot (0.25 \ln 4) = \ln 4 \approx 1.3863$. $\checkmark$

**5. $p = (0.7, 0.1, 0.1, 0.1)$ with $K = 4$**

From Q1: $H(p) \approx 0.9404$ nats.

Check: $0 \le 0.9404 \le \ln 4 \approx 1.3863$. $\checkmark$

**6. Ratio**

$$
\frac{H(p)}{\ln K} = \frac{0.9404}{1.3863} \approx 0.6784.
$$

This ratio is the **normalized entropy**: $0$ means deterministic, $1$ means uniform. A value of $0.6784$ indicates the distribution is moderately concentrated but still has substantial uncertainty. (It should not be confused with KL divergence, which is also called relative entropy.)

**Further consideration: proof of upper bound**

$$
H(p) = \sum_k p_k \ln\frac{1}{p_k} \overset{\text{Jensen}}{\le} \ln\sum_k p_k \cdot \frac{1}{p_k} = \ln K.
$$

Step-by-step:

1. Rewrite $-\sum_k p_k \ln p_k = \sum_k p_k \ln(1/p_k)$.
2. Apply Jensen's inequality to the concave function $\ln$: $\sum_k p_k \ln x_k \le \ln\sum_k p_k x_k$ for any $x_k > 0$ and $\sum_k p_k = 1$.
3. Set $x_k = 1/p_k$: $\sum_k p_k \ln(1/p_k) \le \ln\sum_k p_k \cdot (1/p_k) = \ln\sum_k 1 = \ln K$.

Equality holds iff all $x_k$ are equal (Jensen equality condition), i.e., $1/p_k$ constant, i.e., $p_k = 1/K$ for all $k$ - the uniform distribution.

</details>

---

## Section 2: Joint, Conditional, and Mutual Information

### Q4. Joint Entropy

**ID:** `M-04-04`
**Difficulty:** Intermediate

The joint distribution of two binary random variables $X, Y \in \{0, 1\}$ is given by:

| | $Y = 0$ | $Y = 1$ |
| --- | --- | --- |
| $X = 0$ | $0.4$ | $0.1$ |
| $X = 1$ | $0.1$ | $0.4$ |

1. Compute the marginals $P(X = 0)$, $P(X = 1)$, $P(Y = 0)$, $P(Y = 1)$.
2. Compute the marginal entropy $H(X)$. Show the computation.
3. Compute the marginal entropy $H(Y)$.
4. Compute the joint entropy $H(X, Y) = -\sum_{x, y} p(x, y) \ln p(x, y)$. Show each term.
5. Verify $H(X, Y) \le H(X) + H(Y)$. Compute the gap $H(X) + H(Y) - H(X, Y)$.
6. Compute the mutual information $I(X; Y) = H(X) + H(Y) - H(X, Y)$.
7. Verify that the gap in part 5 equals $I(X; Y)$.

**Further consideration:**

If the joint distribution were the product of the marginals ($P(x, y) = P(x)P(y)$), what would $H(X, Y)$ be? Verify that $I(X; Y) = 0$ in that case.

<details>
<summary>Show Solution</summary>

**1. Marginals**

$$
P(X = 0) = 0.4 + 0.1 = 0.5, \quad P(X = 1) = 0.1 + 0.4 = 0.5.
$$

$$
P(Y = 0) = 0.4 + 0.1 = 0.5, \quad P(Y = 1) = 0.1 + 0.4 = 0.5.
$$

**2. $H(X)$**

$$
H(X) = -0.5\ln 0.5 - 0.5\ln 0.5 = \ln 2 \approx 0.6931 \text{ nats}.
$$

**3. $H(Y)$**

$$
H(Y) = -0.5\ln 0.5 - 0.5\ln 0.5 = \ln 2 \approx 0.6931 \text{ nats}.
$$

**4. $H(X, Y)$**

Each cell has probability $0.4$ or $0.1$:

- $-0.4\ln 0.4 \approx 0.366516$ (twice, for the two $0.4$ cells).
- $-0.1\ln 0.1 \approx 0.230259$ (twice, for the two $0.1$ cells).

$$
H(X, Y) = 2 \cdot 0.366516 + 2 \cdot 0.230259
\approx 0.733032 + 0.460517
= 1.193549 \approx 1.193550 \text{ nats}.
$$

**5. Verify $H(X, Y) \le H(X) + H(Y)$**

$$
H(X) + H(Y) = 2\ln 2 \approx 1.386294.
$$

$$
H(X, Y) \approx 1.193550 < 1.386294. \quad \checkmark
$$

Gap:

$$
1.386294 - 1.193550 \approx 0.192745 \text{ nats}.
$$

**6. Mutual information**

$$
I(X; Y) = H(X) + H(Y) - H(X, Y)
\approx 1.386294 - 1.193550
\approx 0.192745 \text{ nats}.
$$

**7. Verify**

The gap in part 5 equals the MI:

$$
0.192745 = 0.192745. \quad \checkmark
$$

**Further consideration: product distribution**

If $P(x, y) = P(x) P(y)$ (independence), the joint distribution over $(0,0), (0,1), (1,0), (1,1)$ would be $(0.25, 0.25, 0.25, 0.25)$.

$$
H(X, Y) = -\sum_{x,y} 0.25 \ln 0.25 = \ln 4 = 1.3863 \text{ nats}.
$$

Then $I(X; Y) = H(X) + H(Y) - H(X,Y) = 1.3863 - 1.3863 = 0$. $\checkmark$

This confirms that independence implies zero MI.

</details>

---

### Q5. Conditional Entropy

**ID:** `M-04-05`
**Difficulty:** Intermediate

Using the same joint distribution as in Q4:

| | $Y = 0$ | $Y = 1$ |
| --- | --- | --- |
| $X = 0$ | $0.4$ | $0.1$ |
| $X = 1$ | $0.1$ | $0.4$ |

The conditional entropy is defined as

$$
H(Y \mid X) = \sum_x p(x) H(Y \mid X = x).
$$

1. Compute $P(Y = 0 \mid X = 0)$ and $P(Y = 1 \mid X = 0)$.
2. Compute $H(Y \mid X = 0)$.
3. Compute $P(Y = 0 \mid X = 1)$ and $P(Y = 1 \mid X = 1)$.
4. Compute $H(Y \mid X = 1)$.
5. Compute $H(Y \mid X) = P(X=0) H(Y \mid X=0) + P(X=1) H(Y \mid X=1)$.
6. Verify $H(Y \mid X) = H(X, Y) - H(X)$ using the joint entropy from Q4 and the marginal entropy $H(X)$.
7. Compute $I(X; Y)$ using $I(X; Y) = H(Y) - H(Y \mid X)$ and verify it matches the value from Q4.

**Further consideration:**

Compute $H(X \mid Y)$ analogously and verify $H(X \mid Y) = H(X, Y) - H(Y)$. Compare $H(X \mid Y)$ and $H(Y \mid X)$ - are they equal for this joint distribution? Explain why.

<details>
<summary>Show Solution</summary>

**1. $P(Y \mid X = 0)$**

$$
P(X = 0) = 0.5, \quad P(X = 0, Y = 0) = 0.4, \quad P(X = 0, Y = 1) = 0.1.
$$

$$
P(Y = 0 \mid X = 0) = \frac{0.4}{0.5} = 0.8, \quad P(Y = 1 \mid X = 0) = \frac{0.1}{0.5} = 0.2.
$$

**2. $H(Y \mid X = 0)$**

$$
H(Y \mid X = 0) = -0.8\ln 0.8 - 0.2\ln 0.2 = 0.8 \cdot 0.2231 + 0.2 \cdot 1.6094 = 0.1785 + 0.3219 = 0.5004 \text{ nats}.
$$

**3. $P(Y \mid X = 1)$**

$$
P(Y = 0 \mid X = 1) = \frac{0.1}{0.5} = 0.2, \quad P(Y = 1 \mid X = 1) = \frac{0.4}{0.5} = 0.8.
$$

**4. $H(Y \mid X = 1)$**

$$
H(Y \mid X = 1) = -0.2\ln 0.2 - 0.8\ln 0.8 = 0.5004 \text{ nats}.
$$

**5. $H(Y \mid X)$**

$$
H(Y \mid X) = 0.5 \cdot 0.5004 + 0.5 \cdot 0.5004 = 0.5004 \text{ nats}.
$$

**6. Verify $H(Y \mid X) = H(X, Y) - H(X)$**

$$
H(X, Y) - H(X)
\approx 1.193550 - 0.693147
= 0.500402 \approx 0.5004. \quad \checkmark
$$

**7. MI via conditional entropy**

$$
I(X; Y) = H(Y) - H(Y \mid X)
\approx 0.693147 - 0.500402
= 0.192745 \approx 0.1927. \quad \checkmark
$$

Matches the value from Q4.

**Further consideration: $H(X \mid Y)$**

By symmetry of the table (it's symmetric under $X \leftrightarrow Y$), $H(X \mid Y = 0) = H_b(0.8) = 0.500402$ and $H(X \mid Y = 1) = H_b(0.2) = 0.500402$, so $H(X \mid Y) = 0.500402$.

$$
H(X \mid Y) = H(X, Y) - H(Y)
\approx 1.193550 - 0.693147
= 0.500402. \quad \checkmark
$$

They are equal here because the joint distribution is symmetric in $X$ and $Y$. In general, $H(X \mid Y) \neq H(Y \mid X)$ - for example, if $Y$ were deterministically derived from $X$, then $H(Y \mid X) = 0$ but $H(X \mid Y) > 0$.

</details>

---

### Q6. Mutual Information

**ID:** `M-04-06`
**Difficulty:** Intermediate

Mutual information between $X$ and $Y$ is defined as

$$
I(X; Y) = \sum_{x, y} p(x, y) \ln \frac{p(x, y)}{p(x) p(y)}.
$$

Using the same joint distribution as in Q4:

| | $Y = 0$ | $Y = 1$ |
| --- | --- | --- |
| $X = 0$ | $0.4$ | $0.1$ |
| $X = 1$ | $0.1$ | $0.4$ |

1. Compute each of the four terms $p(x, y) \ln \frac{p(x, y)}{p(x) p(y)}$ explicitly.
2. Sum the four terms to obtain $I(X; Y)$ directly.
3. Verify that the result matches $I(X; Y) = H(X) + H(Y) - H(X, Y)$.
4. Verify that $I(X; Y) = I(Y; X)$ by symmetry of the formula. (You do not need to recompute - argue from the formula.)
5. Show that $I(X; Y) \ge 0$.
6. Show that $I(X; Y) = 0$ if and only if $X$ and $Y$ are independent.

**Further consideration:**

Compute the pointwise mutual information (PMI) for each cell: $\text{PMI}(x, y) = \ln \frac{p(x, y)}{p(x) p(y)}$. For which cells is the PMI positive? Negative? What does a positive PMI indicate?

<details>
<summary>Show Solution</summary>

**1-2. Direct computation of $I(X; Y)$**

Marginals: $P(X=0) = P(X=1) = P(Y=0) = P(Y=1) = 0.5$.

For each of the four cells:

- $(0, 0)$: $p = 0.4$, $p(x)p(y) = 0.25$. Term: $0.4 \ln(0.4/0.25) = 0.4 \ln 1.6 = 0.4 \cdot 0.4700 = 0.1880$.
- $(0, 1)$: $p = 0.1$, $p(x)p(y) = 0.25$. Term: $0.1 \ln(0.1/0.25) = 0.1 \ln 0.4 = 0.1 \cdot (-0.9163) = -0.0916$.
- $(1, 0)$: $p = 0.1$, $p(x)p(y) = 0.25$. Term: $0.1 \ln 0.4 = -0.0916$.
- $(1, 1)$: $p = 0.4$, $p(x)p(y) = 0.25$. Term: $0.4 \ln 1.6 = 0.1880$.

Using the unrounded cell terms:

- $(0,0)$: $0.4\ln 1.6 = 0.188001452\ldots$
- $(0,1)$: $0.1\ln 0.4 = -0.091629073\ldots$
- $(1,0)$: $0.1\ln 0.4 = -0.091629073\ldots$
- $(1,1)$: $0.4\ln 1.6 = 0.188001452\ldots$

Sum:

$$
I(X; Y)
= 2(0.188001452) - 2(0.091629073)
= 0.376002904 - 0.183258146
= 0.192744758 \approx 0.192745 \approx 0.1927 \text{ nats}.
$$

**3. Verify against $H(X) + H(Y) - H(X, Y)$**

Using the corrected values from Q4:

$$
H(X)+H(Y)-H(X,Y)
\approx 1.386294 - 1.193550
= 0.192745 \approx 0.1927. \quad \checkmark
$$

**4. Symmetry $I(X; Y) = I(Y; X)$**

The formula $I(X; Y) = \sum_{x, y} p(x, y) \ln \frac{p(x,y)}{p(x)p(y)}$ is symmetric in $X$ and $Y$: swapping $x \leftrightarrow y$ throughout gives the same sum because the denominator $p(x)p(y) = p(y)p(x)$ and the joint $p(x,y) = p(y,x)$ are symmetric. So $I(X; Y) = I(Y; X)$.

**5. Non-negativity**

$$
I(X; Y) = \sum_{x, y} p(x, y) \ln \frac{p(x, y)}{p(x) p(y)} = D_{KL}\big(p(x, y) \,\|\, p(x) p(y)\big).
$$

Since KL divergence is always non-negative (proved via Jensen's inequality on the convex function $-\ln$), $I(X; Y) \ge 0$. $\checkmark$

(Individual terms can be negative; it is the *sum* - a KL divergence - that is guaranteed non-negative.)

**6. Zero MI iff independence**

- If $X \perp Y$: $p(x, y) = p(x)p(y)$ for all cells, so each term is $p(x,y) \ln 1 = 0$. So $I(X; Y) = 0$.
- If $I(X; Y) = 0$: since $I = D_{KL} \ge 0$ with equality iff $p(x,y) = p(x)p(y)$, this means the joint equals the product of marginals, i.e., independence.

**Further consideration: PMI**

$$
\text{PMI}(x, y) = \ln\frac{p(x, y)}{p(x) p(y)}.
$$

- $(0, 0)$: $\ln(0.4/0.25) = \ln 1.6 \approx +0.4700$.
- $(0, 1)$: $\ln(0.1/0.25) = \ln 0.4 \approx -0.9163$.
- $(1, 0)$: $\ln 0.4 \approx -0.9163$.
- $(1, 1)$: $\ln 1.6 \approx +0.4700$.

**Positive PMI** for $(0, 0)$ and $(1, 1)$: these combinations occur more often than independence would predict (positive association). **Negative PMI** for $(0, 1)$ and $(1, 0)$: these occur less often (negative association). Positive PMI indicates that $x$ and $y$ co-occur more than expected under independence.

</details>

---

### Q7. The Chain Rule for Entropy

**ID:** `M-04-07`
**Difficulty:** Intermediate

The chain rule for entropy states

$$
H(X_1, X_2, \ldots, X_n) = \sum_{i=1}^{n} H(X_i \mid X_1, \ldots, X_{i-1}).
$$

Consider three binary random variables $X_1, X_2, X_3$ defined as follows:

- $X_1 \sim \text{Bernoulli}(0.5)$.
- $X_2 = X_1$ with probability $0.8$ and $X_2 \neq X_1$ with probability $0.2$ (independent of $X_1$'s value given this probability).
- $X_3 = X_2$ deterministically.

1. Compute $H(X_1)$.
2. Compute the conditional distribution $P(X_2 = 0 \mid X_1 = 0)$ and $P(X_2 = 1 \mid X_1 = 0)$, then compute $H(X_2 \mid X_1 = 0)$.
3. By symmetry, compute $H(X_2 \mid X_1 = 1)$ and $H(X_2 \mid X_1)$.
4. Compute $H(X_3 \mid X_1, X_2)$. (Hint: $X_3$ is deterministic given $X_2$.)
5. Use the chain rule to compute $H(X_1, X_2, X_3)$.
6. Verify the result independently by recognizing that $H(X_1, X_2, X_3) = H(X_1, X_2)$.

**Further consideration:**

Now suppose $X_3 = X_1 \oplus X_2$ (XOR) instead of $X_3 = X_2$. Recompute $H(X_3 \mid X_1, X_2)$ and the chain rule sum. Compare with part 5. What does this illustrate about the chain rule?

<details>
<summary>Show Solution</summary>

**1. $H(X_1)$**

$X_1 \sim \text{Bernoulli}(0.5)$, so $H(X_1) = \ln 2 \approx 0.6931$ nats.

**2. $H(X_2 \mid X_1 = 0)$**

$X_2 = X_1 = 0$ with probability $0.8$; $X_2 = 1$ with probability $0.2$. So $P(X_2 = 0 \mid X_1 = 0) = 0.8$, $P(X_2 = 1 \mid X_1 = 0) = 0.2$.

$$
H(X_2 \mid X_1 = 0) = H_b(0.8) = -0.8\ln 0.8 - 0.2\ln 0.2 = 0.5004 \text{ nats}.
$$

**3. $H(X_2 \mid X_1)$**

By symmetry, $H(X_2 \mid X_1 = 1) = H_b(0.8) = 0.5004$ (since $X_2 = 1$ with probability $0.8$ given $X_1 = 1$). So

$$
H(X_2 \mid X_1) = 0.5 \cdot 0.5004 + 0.5 \cdot 0.5004 = 0.5004 \text{ nats}.
$$

**4. $H(X_3 \mid X_1, X_2)$**

$X_3 = X_2$ deterministically, so given $X_2$, $X_3$ is fixed (zero uncertainty). $H(X_3 \mid X_1, X_2) = 0$.

**5. Chain rule**

$$
H(X_1, X_2, X_3) = H(X_1) + H(X_2 \mid X_1) + H(X_3 \mid X_1, X_2) = 0.6931 + 0.5004 + 0 = 1.1935 \text{ nats}.
$$

**6. Independent verification**

Since $X_3 = X_2$ deterministically, $(X_1, X_2, X_3)$ is equivalent in information to $(X_1, X_2)$:

$$
H(X_1, X_2, X_3) = H(X_1, X_2) = H(X_1) + H(X_2 \mid X_1) = 0.6931 + 0.5004 = 1.1935. \quad \checkmark
$$

**Further consideration: XOR case**

If $X_3 = X_1 \oplus X_2$, then $X_3$ is deterministically determined by $(X_1, X_2)$, so $H(X_3 \mid X_1, X_2) = 0$ again. The chain rule gives the same result:

$$
H(X_1) + H(X_2 \mid X_1) + 0
\approx 0.693147 + 0.500402
= 1.193550 \approx 1.1935 \text{ nats}.
$$

However, $X_3$ is **not** uniform. Since $X_2 = X_1$ with probability $0.8$ and $X_2 \neq X_1$ with probability $0.2$,

$$
P(X_3 = 0) = P(X_1 = X_2) = 0.8,
\qquad
P(X_3 = 1) = P(X_1 \neq X_2) = 0.2.
$$

Therefore,

$$
H(X_3) = H_b(0.8)
= -0.8\ln 0.8 - 0.2\ln 0.2
\approx 0.500402 \text{ nats},
$$

not $\ln 2$.

Despite $X_3$ having entropy $0.5004$ nats, the chain-rule sum is unchanged. The lesson: conditional entropy captures the *additional* information beyond the conditioning variables; variables that are functions of previous ones add zero to the chain sum.

</details>

---

## Section 3: KL Divergence

### Q8. KL Divergence for Discrete Distributions

**ID:** `M-04-08`
**Difficulty:** Intermediate

The Kullback-Leibler (KL) divergence from $P$ to $Q$ is

$$
D_{KL}(P \,\|\, Q) = \sum_k P(k) \ln \frac{P(k)}{Q(k)}.
$$

Consider two distributions over $K = 2$ outcomes:

$$
P = (0.5, 0.5), \qquad Q = (0.9, 0.1).
$$

1. Compute $D_{KL}(P \,\|\, Q)$ by writing out both terms of the sum explicitly.
2. Compute $D_{KL}(Q \,\|\, P)$.
3. Compare the two values. Are they equal? What does this imply about KL divergence?
4. Show that $D_{KL}(P \,\|\, Q) \ge 0$.
5. Compute $H(P)$ and $H(Q)$.
6. Verify $D_{KL}(P \,\|\, Q) = H(P, Q) - H(P)$, where $H(P, Q) = -\sum_k P(k) \ln Q(k)$ is the cross-entropy.

**Further consideration:**

Now consider $P = (0.5, 0.5)$ and $Q = (0.5, 0.5)$. Compute $D_{KL}(P \,\|\, Q)$. Show that the minimum of KL divergence is zero and is achieved if and only if $P = Q$.

<details>
<summary>Show Solution</summary>

$P = (0.5, 0.5)$, $Q = (0.9, 0.1)$.

**1. $D_{KL}(P \,\|\, Q)$**

Term 1: $0.5 \ln(0.5/0.9) = 0.5 \ln(5/9) = 0.5 \cdot (-0.5878) = -0.2939$.
Term 2: $0.5 \ln(0.5/0.1) = 0.5 \ln 5 = 0.5 \cdot 1.6094 = 0.8047$.

$$
D_{KL}(P \,\|\, Q) = -0.2939 + 0.8047 = 0.5108 \text{ nats}.
$$

**2. $D_{KL}(Q \,\|\, P)$**

Term 1: $0.9 \ln(0.9/0.5) = 0.9 \ln 1.8 = 0.9 \cdot 0.5878 = 0.5290$.
Term 2: $0.1 \ln(0.1/0.5) = 0.1 \ln 0.2 = 0.1 \cdot (-1.6094) = -0.1609$.

$$
D_{KL}(Q \,\|\, P) = 0.5290 - 0.1609 = 0.3681 \text{ nats}.
$$

**3. Asymmetry**

$D_{KL}(P \,\|\, Q) = 0.5108 \neq 0.3681 = D_{KL}(Q \,\|\, P)$.

KL divergence is **not symmetric**. This means KL is a *divergence*, not a distance - it is directional.

**4. Non-negativity**

Both $0.5108 \ge 0$ and $0.3681 \ge 0$. The general proof: $D_{KL}(P \,\|\, Q) = \mathbb{E}_{P}[-\ln(Q/P)] \ge -\ln(\mathbb{E}_{P}[Q/P]) = -\ln 1 = 0$ by Jensen's inequality on the convex function $-\ln$.

**5. $H(P)$ and $H(Q)$**

$$
H(P) = -0.5\ln 0.5 - 0.5\ln 0.5 = \ln 2 = 0.6931.
$$

$$
H(Q) = -0.9\ln 0.9 - 0.1\ln 0.1 = 0.0948 + 0.2303 = 0.3251.
$$

**6. Verify $D_{KL}(P \,\|\, Q) = H(P, Q) - H(P)$**

$$
H(P, Q) = -0.5\ln 0.9 - 0.5\ln 0.1
\approx 0.052680258 + 1.151292546
= 1.203972804.
$$

$$
H(P) = \ln 2 \approx 0.693147181.
$$

Therefore,

$$
H(P, Q) - H(P)
\approx 1.203972804 - 0.693147181
= 0.510825623
\approx 0.5108. \quad \checkmark
$$

**Further consideration: $P = Q$**

If $Q = P = (0.5, 0.5)$, then each term is $0.5 \ln(0.5/0.5) = 0.5 \ln 1 = 0$, so $D_{KL} = 0$. More generally, $D_{KL}(P \,\|\, Q) = 0$ iff $P = Q$ almost everywhere. This is a consequence of the strict convexity of $-\ln$.

</details>

---

### Q9. KL Divergence for Gaussians

**ID:** `M-04-09`
**Difficulty:** Advanced

The KL divergence between two univariate Gaussians is

$$
D_{KL}\!\left(\mathcal{N}(\mu_1, \sigma_1^2) \,\|\, \mathcal{N}(\mu_2, \sigma_2^2)\right) = \ln \frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}.
$$

1. Verify that when $\mu_1 = \mu_2$ and $\sigma_1 = \sigma_2$, the divergence is zero.
2. Compute the divergence for $\mu_1 = 0$, $\sigma_1 = 1$, $\mu_2 = 1$, $\sigma_2 = 2$. Show each term.
3. Compute the divergence for $\mu_1 = 0$, $\sigma_1 = 2$, $\mu_2 = 0$, $\sigma_2 = 1$.
4. Compare the two values from parts 2 and 3. Are they equal? Explain why or why not.
5. Show that if $\sigma_1 = \sigma_2 = 1$, the divergence reduces to $\frac{1}{2}(\mu_1 - \mu_2)^2$.
6. Show that if $\mu_1 = \mu_2$, the divergence is $\ln\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2}{2\sigma_2^2} - \frac{1}{2}$, and verify it is non-negative for any positive $\sigma_1, \sigma_2$.

**Further consideration:**

For a Gaussian prior $\mathcal{N}(0, I)$ and a factorized Gaussian posterior $\mathcal{N}(\boldsymbol{\mu}, \text{diag}(\boldsymbol{\sigma}^2))$ over $d$ dimensions, the KL divergence decomposes as a sum of $d$ univariate KL terms:

$$
D_{KL} = \frac{1}{2}\sum_{j=1}^{d}\left(\mu_j^2 + \sigma_j^2 - \ln \sigma_j^2 - 1\right).
$$

Show that each per-dimension term $\frac{1}{2}(\mu_j^2 + \sigma_j^2 - \ln \sigma_j^2 - 1)$ is non-negative, with equality iff $\mu_j = 0$ and $\sigma_j = 1$.

<details>
<summary>Show Solution</summary>

**1. Equal parameters**

With $\mu_1 = \mu_2 = \mu$ and $\sigma_1 = \sigma_2 = \sigma$:

$$
D_{KL} = \ln(\sigma/\sigma) + \frac{\sigma^2 + 0}{2\sigma^2} - \frac{1}{2} = 0 + \frac{1}{2} - \frac{1}{2} = 0. \quad \checkmark
$$

**2. $\mu_1 = 0, \sigma_1 = 1, \mu_2 = 1, \sigma_2 = 2$**

- $\ln(\sigma_2/\sigma_1) = \ln 2 = 0.6931$.
- $\frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} = \frac{1 + (-1)^2}{2 \cdot 4} = \frac{2}{8} = 0.25$.
- $-1/2 = -0.5$.

$$
D_{KL} = 0.6931 + 0.25 - 0.5 = 0.4431 \text{ nats}.
$$

**3. $\mu_1 = 0, \sigma_1 = 2, \mu_2 = 0, \sigma_2 = 1$**

- $\ln(1/2) = -\ln 2 = -0.6931$.
- $\frac{4 + 0}{2 \cdot 1} = 2$.
- $-1/2 = -0.5$.

$$
D_{KL} = -0.6931 + 2 - 0.5 = 0.8069 \text{ nats}.
$$

**4. Comparison**

$0.4431 \neq 0.8069$. KL divergence for Gaussians is asymmetric - as expected.

**5. Equal variances $\sigma_1 = \sigma_2 = 1$**

$$
D_{KL} = \ln 1 + \frac{1 + (\mu_1 - \mu_2)^2}{2} - \frac{1}{2} = 0 + \frac{1 + (\mu_1 - \mu_2)^2}{2} - \frac{1}{2} = \frac{(\mu_1 - \mu_2)^2}{2}. \quad \checkmark
$$

**6. Equal means**

$$
D_{KL} = \ln\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2}{2\sigma_2^2} - \frac{1}{2}.
$$

Let $r = \sigma_1^2/\sigma_2^2 > 0$. Then

$$
D_{KL} = -\frac{1}{2}\ln r + \frac{r}{2} - \frac{1}{2} = \frac{1}{2}(r - 1 - \ln r).
$$

The function $g(r) = r - 1 - \ln r$ has minimum at $r = 1$ (since $g'(r) = 1 - 1/r = 0 \Rightarrow r = 1$), with $g(1) = 0$. For $r \neq 1$, $g(r) > 0$. So $D_{KL} \ge 0$. $\checkmark$

**Further consideration: factorized Gaussian KL**

Per-dimension term:

$$
\frac{1}{2}(\mu_j^2 + \sigma_j^2 - \ln\sigma_j^2 - 1).
$$

Let $f(\mu, \sigma) = \mu^2 + \sigma^2 - \ln\sigma^2 - 1$.

- At $\mu = 0, \sigma = 1$: $f = 0 + 1 - 0 - 1 = 0$.
- $\mu^2 \ge 0$, so we need $\sigma^2 - \ln\sigma^2 - 1 \ge 0$. Let $u = \sigma^2 > 0$. Then $g(u) = u - \ln u - 1$. $g'(u) = 1 - 1/u = 0 \Rightarrow u = 1$. $g(1) = 0$. $g''(u) = 1/u^2 > 0$ (convex), so $g$ has a global minimum at $u = 1$ with value $0$. Therefore $g(u) \ge 0$ for all $u > 0$, with equality iff $u = 1$.

Combined with $\mu_j^2 \ge 0$ (equality iff $\mu_j = 0$), each per-dimension term is $\ge 0$, with equality iff $\mu_j = 0$ and $\sigma_j^2 = 1$ (i.e., $q = p = \mathcal{N}(0, I)$).

</details>

---

### Q10. KL Divergence for Bernoulli

**ID:** `M-04-10`
**Difficulty:** Advanced

The KL divergence between two Bernoulli distributions with parameters $p, q \in (0, 1)$ is

$$
D_{KL}(B(p) \,\|\, B(q)) = p \ln \frac{p}{q} + (1 - p) \ln \frac{1-p}{1-q}.
$$

1. Write out both terms of the divergence explicitly for $p = 0.3$ and $q = 0.5$.
2. Compute each term numerically and sum them.
3. Compute $H_b(p)$ and $H_b(q)$.
4. Verify the identity $H(p, q) = H_b(p) + D_{KL}(B(p) \,\|\, B(q))$ where $H(p, q) = -p\ln q - (1-p)\ln(1-q)$.
5. Show that when $p = q$, the divergence is zero.
6. Show that $D_{KL}(B(p) \,\|\, B(q)) \ge 0$ by writing the divergence as a sum of "log-ratio" terms and applying the log-sum inequality, or by referencing the general non-negativity of KL divergence.
7. For $p = 0.9$ and $q = 0.1$, compute the divergence. Compare with the divergence for $p = 0.3$ and $q = 0.5$. Which is larger and why?

**Further consideration:**

Show that $D_{KL}(B(p) \,\|\, B(q))$ is asymmetric by computing $D_{KL}(B(0.1) \,\|\, B(0.5))$ and $D_{KL}(B(0.5) \,\|\, B(0.1))$. Which is larger?

<details>
<summary>Show Solution</summary>

**1. Explicit terms**

$$
D_{KL}(B(0.3) \,\|\, B(0.5)) = 0.3 \ln\frac{0.3}{0.5} + 0.7 \ln\frac{0.7}{0.5}.
$$

**2. Numerical**

- $0.3 \ln 0.6 = 0.3 \cdot (-0.5108) = -0.1532$.
- $0.7 \ln 1.4 = 0.7 \cdot 0.3365 = 0.2355$.

$$
D_{KL} = -0.1532 + 0.2355 = 0.0823 \text{ nats}.
$$

**3. $H_b(0.3)$ and $H_b(0.5)$**

$$
H_b(0.3) = -0.3\ln 0.3 - 0.7\ln 0.7 = 0.3 \cdot 1.2040 + 0.7 \cdot 0.3567 = 0.3612 + 0.2497 = 0.6109.
$$

$$
H_b(0.5) = 0.6931.
$$

**4. Verify $H(p, q) = H_b(p) + D_{KL}(B(p) \,\|\, B(q))$**

$$
H(p, q) = -0.3\ln 0.5 - 0.7\ln 0.5
= \ln 2
\approx 0.693147181.
$$

Using unrounded values,

$$
H_b(0.3) \approx 0.610864302,
\qquad
D_{KL}(B(0.3)\,\|\,B(0.5)) \approx 0.082282879.
$$

Therefore,

$$
H_b(0.3) + D_{KL}
\approx 0.610864302 + 0.082282879
= 0.693147181
\approx \ln 2. \quad \checkmark
$$

**5. $p = q$**

If $p = q$, both terms are $\ln 1 = 0$, so $D_{KL} = 0$. $\checkmark$

**6. Non-negativity**

$D_{KL}(B(p) \,\|\, B(q)) = p\ln(p/q) + (1-p)\ln((1-p)/(1-q))$. This is the KL divergence between two Bernoulli distributions, which is a special case of the general $D_{KL} \ge 0$ result. Alternatively, apply the log-sum inequality with $a = (p, 1-p)$ and $b = (q, 1-q)$:

$$
\sum_k a_k \ln\frac{a_k}{b_k} \ge \left(\sum_k a_k\right) \ln\frac{\sum_k a_k}{\sum_k b_k} = 1 \cdot \ln\frac{1}{1} = 0.
$$

**7. $p = 0.9, q = 0.1$**

$$
D_{KL} = 0.9 \ln 9 + 0.1 \ln(0.1/0.9) = 0.9 \cdot 2.1972 + 0.1 \cdot (-2.1972) = 1.9775 - 0.2197 = 1.7578 \text{ nats}.
$$

Comparing: $D_{KL}(0.3 \,\|\, 0.5) = 0.0823$ and $D_{KL}(0.9 \,\|\, 0.1) = 1.7578$. The latter is much larger - the distributions $B(0.9)$ and $B(0.1)$ are far apart, while $B(0.3)$ and $B(0.5)$ are relatively close.

**Further consideration: asymmetry**

$$
D_{KL}(B(0.1) \,\|\, B(0.5)) = 0.1 \ln 0.2 + 0.9 \ln 1.8 = 0.1 \cdot (-1.6094) + 0.9 \cdot 0.5878 = -0.1609 + 0.5290 = 0.3681.
$$

$$
D_{KL}(B(0.5) \,\|\, B(0.1)) = 0.5 \ln 5 + 0.5 \ln(0.5/0.9) = 0.5 \cdot 1.6094 + 0.5 \cdot (-0.5878) = 0.8047 - 0.2939 = 0.5108.
$$

$D_{KL}(B(0.1) \,\|\, B(0.5)) = 0.3681 \neq 0.5108 = D_{KL}(B(0.5) \,\|\, B(0.1))$. Asymmetric, as expected.

</details>

---

## Section 4: Cross-Entropy and Loss Functions

### Q11. Cross-Entropy and its Relationship to KL Divergence

**ID:** `M-04-11`
**Difficulty:** Intermediate

The cross-entropy between two distributions $p$ and $q$ is

$$
H(p, q) = -\sum_k p_k \ln q_k.
$$

Consider

$$
p = (0.7, 0.2, 0.1), \qquad q = (0.6, 0.3, 0.1).
$$

1. Compute $H(p)$. Show each term.
2. Compute $H(p, q)$. Show each term.
3. Compute $D_{KL}(p \,\|\, q)$ directly from the definition.
4. Verify $D_{KL}(p \,\|\, q) = H(p, q) - H(p)$ using your values.
5. Explain why cross-entropy is the standard loss for classification: why not use KL divergence directly?
6. Now consider a one-hot target $p = (0, 0, 1)$. Compute $H(p, q)$ and $H(p)$ for the same $q$. What do you observe about the relationship between cross-entropy and $-\ln q_3$?

**Further consideration:**

Show that if $p$ is a fixed target distribution (e.g., the empirical distribution of labels in a dataset), then minimizing $H(p, q)$ over $q$ is equivalent to minimizing $D_{KL}(p \,\|\, q)$.

<details>
<summary>Show Solution</summary>

$p = (0.7, 0.2, 0.1)$, $q = (0.6, 0.3, 0.1)$.

**1. $H(p)$**

$$
H(p) = -0.7\ln 0.7 - 0.2\ln 0.2 - 0.1\ln 0.1.
$$

- $-0.7\ln 0.7 \approx 0.2496724607$.
- $-0.2\ln 0.2 \approx 0.3218875824$.
- $-0.1\ln 0.1 \approx 0.2302585093$.

$$
H(p) \approx 0.2496724607 + 0.3218875824 + 0.2302585093
= 0.8018185524
\approx 0.8018 \text{ nats}.
$$

**2. $H(p, q)$**

$$
H(p, q) = -0.7\ln 0.6 - 0.2\ln 0.3 - 0.1\ln 0.1.
$$

- $-0.7\ln 0.6 \approx 0.3575779367$.
- $-0.2\ln 0.3 \approx 0.2407945609$.
- $-0.1\ln 0.1 \approx 0.2302585093$.

$$
H(p, q) \approx 0.3575779367 + 0.2407945609 + 0.2302585093
= 0.8286310069
\approx 0.8286 \text{ nats}.
$$

**3. $D_{KL}(p \,\|\, q)$ directly**

$$
D_{KL} = \sum_k p_k \ln(p_k/q_k) = 0.7\ln(0.7/0.6) + 0.2\ln(0.2/0.3) + 0.1\ln(0.1/0.1).
$$

- $0.7 \ln(1.1667) = 0.7 \cdot 0.1542 = 0.1079$.
- $0.2 \ln(0.6667) = 0.2 \cdot (-0.4055) = -0.0811$.
- $0.1 \ln 1 = 0$.

$$
D_{KL} = 0.1079 - 0.0811 + 0 = 0.0268 \text{ nats}.
$$

**4. Verify $D_{KL} = H(p, q) - H(p)$**

$$
H(p, q) - H(p)
\approx 0.8286310069 - 0.8018185524
= 0.0268124545
\approx 0.0268 \text{ nats}. \quad \checkmark
$$

**5. Why cross-entropy as loss**

Cross-entropy $H(p, q) = H(p) + D_{KL}(p \,\|\, q)$. Since the target $p$ is fixed during training, $H(p)$ is a constant with respect to $q$. Therefore minimizing $H(p, q)$ over $q$ is equivalent to minimizing $D_{KL}(p \,\|\, q)$. Cross-entropy is preferred because:

- It is directly computable from samples (only needs $-\ln q_{y}$ for the true label).
- It does not require computing $\ln p$ (which is problematic when $p$ has zeros).
- It is the negative log-likelihood - a natural training objective derived from maximum likelihood.

**6. One-hot target $p = (0, 0, 1)$**

$$
H(p, q) = -0 \cdot \ln 0.6 - 0 \cdot \ln 0.3 - 1 \cdot \ln 0.1 = -\ln 0.1 = 2.3026 \text{ nats}.
$$

$$
H(p) = -1 \ln 1 = 0.
$$

The cross-entropy equals $-\ln q_3$, where $q_3$ is the probability assigned to the correct class. This is exactly the negative log-likelihood - the standard softmax cross-entropy loss for a one-hot target.

**Further consideration**

$$
D_{KL}(p \,\|\, q) = H(p, q) - H(p) = H(p, q) - \text{const}.
$$

Since $H(p)$ is a constant independent of $q$, minimizing $H(p, q)$ and $D_{KL}(p \,\|\, q)$ are equivalent.

</details>

---

### Q12. Softmax Cross-Entropy Loss and its Gradient

**ID:** `M-04-12`
**Difficulty:** Advanced

Consider a $K$-class classification problem. Let $\mathbf{z} = (z_1, \ldots, z_K)$ be the logits, let $\mathbf{p} = \text{softmax}(\mathbf{z})$ be the predicted probabilities, and let $\mathbf{y}$ be a one-hot target with $\sum_k y_k = 1$. The cross-entropy loss is

$$
L(\mathbf{z}) = -\sum_{k=1}^{K} y_k \ln p_k.
$$

1. Write out $L$ for a single example with $\mathbf{z} = (1, 2, 3)$ and $\mathbf{y} = (0, 0, 1)$.
2. Compute $\mathbf{p} = \text{softmax}(\mathbf{z})$ numerically (3 decimal places).
3. Compute $L(\mathbf{z})$.
4. Using the softmax Jacobian $\partial p_i / \partial z_j = p_i(\delta_{ij} - p_j)$, derive $\partial L / \partial z_j$ and show that $\nabla_\mathbf{z} L = \mathbf{p} - \mathbf{y}$.
5. Evaluate $\nabla_\mathbf{z} L$ for the same $\mathbf{z}$ and $\mathbf{y}$.
6. Verify that $\sum_j \partial L / \partial z_j = 0$. Interpret this: what does it imply about how the loss changes when all logits are increased by the same constant?
7. For a second example with target class $2$ ($\mathbf{y} = (0, 1, 0)$) and the same logits, compute $L$ and $\nabla_\mathbf{z} L$. Compare to the previous example.

**Further consideration:**

With **temperature scaling** $p_k = \text{softmax}(\mathbf{z}/\tau)_k$, compute $\nabla_\mathbf{z} L$. As $\tau \to \infty$ and as $\tau \to 0$, what happens to the gradient? Interpret these limits in terms of the softmax's sharpness.

<details>
<summary>Show Solution</summary>

**1. $L$ for $\mathbf{z} = (1, 2, 3)$, $\mathbf{y} = (0, 0, 1)$**

$$
L = -0 \cdot \ln p_1 - 0 \cdot \ln p_2 - 1 \cdot \ln p_3 = -\ln p_3.
$$

**2. Softmax**

$e^1 \approx 2.7183$, $e^2 \approx 7.3891$, $e^3 \approx 20.0855$. Sum $\approx 30.1929$.

$$
\mathbf{p} \approx (0.090, 0.245, 0.665).
$$

**3. Loss**

$$
L = -\ln 0.665 \approx 0.4076 \text{ nats}.
$$

**4. Gradient**

$$
\frac{\partial L}{\partial z_j} = \sum_k \frac{\partial L}{\partial p_k} \cdot \frac{\partial p_k}{\partial z_j} = \sum_k \left(-\frac{y_k}{p_k}\right) p_k(\delta_{kj} - p_j) = -y_j + p_j\sum_k y_k = p_j - y_j.
$$

$$
\nabla_\mathbf{z} L = \mathbf{p} - \mathbf{y}.
$$

**5. Numerically**

$$
\nabla_\mathbf{z} L = (0.090 - 0, 0.245 - 0, 0.665 - 1) = (0.090, 0.245, -0.335).
$$

**6. Sum of components**

$$
0.090 + 0.245 - 0.335 = 0.000. \quad \checkmark
$$

The sum of gradient components is zero. This means that if all logits are increased by the same constant $c$ (i.e., $\mathbf{z} \to \mathbf{z} + c\mathbf{1}$), the first-order change in the loss is $\nabla_\mathbf{z}L \cdot c\mathbf{1} = c \cdot 0 = 0$ - consistent with softmax's invariance to additive shifts.

**7. Second target $\mathbf{y} = (0, 1, 0)$, same logits**

Using the unrounded softmax value $p_2 \approx 0.244728471$,

$$
L = -\ln p_2 \approx -\ln(0.244728471) \approx 1.407606 \text{ nats}.
$$

(If one uses the rounded $p_2\approx 0.245$, then $-\ln 0.245\approx 1.4065$, not $1.4064$.)

$$
\nabla_\mathbf{z} L = \mathbf{p}-\mathbf{y}
\approx (0.090031, 0.244728 - 1, 0.665241)
\approx (0.090031, -0.755272, 0.665241).
$$

Sum: $0.090031 - 0.755272 + 0.665241 \approx 0.000$. $\checkmark$

The loss is larger for target class 2 (less likely under the model), and the gradient is correspondingly larger in magnitude.

**Further consideration: temperature**

With $\mathbf{p} = \text{softmax}(\mathbf{z}/\tau)$:

$$
\nabla_\mathbf{z} L = \frac{1}{\tau}(\mathbf{p} - \mathbf{y}).
$$

- **$\tau \to \infty$:** $\mathbf{z}/\tau \to \mathbf{0}$, so $\mathbf{p} \to \mathbf{1}/K$ (uniform). Gradient: $\frac{1}{\tau}(\mathbf{1}/K - \mathbf{y}) \to \mathbf{0}$. The softmax is flat, and the gradient vanishes.
- **$\tau \to 0$:** $\mathbf{p}$ approaches a one-hot vector concentrated on the largest logit. If the target $\mathbf{y}$ does **not** match that largest-logit class, then $\mathbf{p}-\mathbf{y}$ tends to a nonzero vector, so $\frac{1}{\tau}(\mathbf{p}-\mathbf{y})$ diverges in magnitude - the gradient blows up. If $\mathbf{y}$ **does** match the largest-logit class, then $\mathbf{p}-\mathbf{y}\to 0$ exponentially and the gradient tends to $0$. In general, small $\tau$ makes the softmax sharp and can cause numerical instability for incorrect targets.

Interpretation: high temperature → uniform predictions → tiny gradients; low temperature → sharp predictions → gradients can become very large for misclassified targets.

</details>

---

## Section 5: Inequalities and Data Processing

### Q13. Jensen's Inequality and the Concavity of Entropy

**ID:** `M-04-13`
**Difficulty:** Advanced

Jensen's inequality for a concave function $f$ states $f(\mathbb{E}[X]) \ge \mathbb{E}[f(X)]$.

1. Compute $H(p)$ for two distributions over $K = 2$: $p_a = (1, 0)$ and $p_b = (0, 1)$.
2. Compute the uniform mixture $p_m = 0.5 p_a + 0.5 p_b = (0.5, 0.5)$.
3. Verify Jensen's inequality for the concave entropy: $H(p_m) \ge 0.5 H(p_a) + 0.5 H(p_b)$.
4. Generalize: for any two distributions $p, q$ over the same support, show that $H(\lambda p + (1-\lambda) q) \ge \lambda H(p) + (1-\lambda) H(q)$ for $\lambda \in [0, 1]$. (You may cite the log-sum inequality as the main step.)
5. State the log-sum inequality: for non-negative $a_k, b_k$ with $\sum_k a_k = \sum_k b_k = 1$,

$$
\sum_k a_k \ln \frac{a_k}{b_k} \ge 0.
$$

Show that this is equivalent to $D_{KL}(a \,\|\, b) \ge 0$.
6. Use the log-sum inequality to prove that
$$
H(p,q)=H(p)+D_{KL}(p\,\|\,q)\ge H(p)
$$
for any distributions $p,q$ over the same finite support. (This is the "cross-entropy lower bound" on entropy.)

**Further consideration:**

Now use Jensen's inequality on $f(x) = \ln x$ (concave) to prove the AM-GM inequality and to prove that the arithmetic mean of any distribution's probabilities is at least the geometric mean: $(1/K)\sum_k p_k \ge \left(\prod_k p_k\right)^{1/K}$.

<details>
<summary>Show Solution</summary>

**1. $H(p_a)$ and $H(p_b)$**

$p_a = (1, 0)$: $H(p_a) = -1 \ln 1 - 0 \ln 0 = 0$.

$p_b = (0, 1)$: $H(p_b) = 0$.

**2. Mixture**

$p_m = 0.5(1, 0) + 0.5(0, 1) = (0.5, 0.5)$.

**3. Verify Jensen**

$$
H(p_m) = -\ln(0.5) = \ln 2 \approx 0.6931.
$$

$$
0.5 H(p_a) + 0.5 H(p_b) = 0 + 0 = 0.
$$

$0.6931 \ge 0$. $\checkmark$ Jensen's inequality holds (strictly).

**4. General concavity**

For any $\lambda \in [0, 1]$ and distributions $p, q$:

$$
H(\lambda p + (1-\lambda)q) \ge \lambda H(p) + (1-\lambda)H(q).
$$

**Proof sketch.** Let $r = \lambda p + (1-\lambda)q$. Then

$$
H(r) = -\sum_k r_k \ln r_k.
$$

By the log-sum inequality (which states $\sum_k a_k \ln(a_k/b_k) \ge (\sum a_k)\ln(\sum a_k / \sum b_k)$ for non-negative $a_k, b_k$), with appropriate substitutions and using convexity of $x \ln x$, the desired inequality follows. Alternatively, the concavity of entropy is a direct consequence of the concavity of $f(x) = -x \ln x$ (which has $f''(x) = -1/x < 0$), since $H(p) = \sum_k f(p_k)$ is a sum of concave functions of $p_k$, and thus concave in $p$.

**5. Log-sum inequality**

$$
\sum_k a_k \ln \frac{a_k}{b_k} \ge 0
$$

for non-negative $a_k, b_k$ with equal sums. This is exactly $D_{KL}(a \,\|\, b) \ge 0$ if both sums equal $1$.

**6. Cross-entropy lower bound**

$$
H(p, q) = -\sum_k p_k \ln q_k = -\sum_k p_k \ln p_k - \sum_k p_k \ln\frac{q_k}{p_k} = H(p) + D_{KL}(p \,\|\, q) \ge H(p).
$$

**Further consideration: AM-GM via Jensen**

Jensen on $\ln$ (concave):

$$
\ln\left(\frac{1}{K}\sum_k p_k\right) \ge \frac{1}{K}\sum_k \ln p_k.
$$

Exponentiating:

$$
\frac{1}{K}\sum_k p_k \ge \exp\left(\frac{1}{K}\sum_k \ln p_k\right) = \left(\prod_k p_k\right)^{1/K}.
$$

This is AM-GM: the arithmetic mean dominates the geometric mean.

</details>

---

### Q14. The Data Processing Inequality

**ID:** `M-04-14`
**Difficulty:** Advanced

The data processing inequality (DPI) states that if $X \to Y \to Z$ is a Markov chain, then

$$
I(X; Z) \le I(X; Y).
$$

Consider the following Markov chain:

- $X \sim \text{Bernoulli}(0.5)$.
- $Y = X$ with probability $0.9$; $Y = 1 - X$ with probability $0.1$.
- $Z = Y$ with probability $0.9$; $Z = 1 - Y$ with probability $0.1$.

The flips at each stage are independent.

1. Compute $H(X)$.
2. Compute $H(Y \mid X = 0)$ and $H(Y \mid X = 1)$, then $H(Y \mid X)$.
3. Compute $H(Y)$ (using the fact that $Y$ is symmetric around the uniform input).
4. Compute $I(X; Y)$.
5. Compute the conditional distribution of $Z$ given $X = 0$: $P(Z = 0 \mid X = 0)$ and $P(Z = 1 \mid X = 0)$.
6. Compute $H(Z \mid X)$.
7. Compute $H(Z)$.
8. Compute $I(X; Z)$.
9. Verify the DPI: $I(X; Z) \le I(X; Y)$. Show that the inequality is strict.

**Further consideration:**

Show that if the second stage were noise-free ($Z = Y$ with probability $1$), then $I(X; Z) = I(X; Y)$. What does this illustrate about DPI's equality condition?

<details>
<summary>Show Solution</summary>

**1. $H(X)$**

$X \sim \text{Bernoulli}(0.5)$: $H(X) = \ln 2 = 0.6931$ nats.

**2. $H(Y \mid X)$**

Given $X = 0$: $P(Y = 0) = 0.9$, $P(Y = 1) = 0.1$.

$$
H(Y \mid X = 0) = H_b(0.1) = 0.3251.
$$

By symmetry, $H(Y \mid X = 1) = H_b(0.1) = 0.3251$.

$$
H(Y \mid X) = 0.5 \cdot 0.3251 + 0.5 \cdot 0.3251 = 0.3251.
$$

**3. $H(Y)$**

By symmetry around the uniform input, $P(Y = 0) = 0.5 \cdot 0.9 + 0.5 \cdot 0.1 = 0.5$. So $Y$ is uniform on $\{0, 1\}$.

$$
H(Y) = \ln 2 = 0.6931.
$$

**4. $I(X; Y)$**

$$
I(X; Y) = H(Y) - H(Y \mid X) = 0.6931 - 0.3251 = 0.3680 \text{ nats}.
$$

**5. $P(Z \mid X = 0)$**

Given $X = 0$, $Y = 0$ with probability $0.9$ and $Y = 1$ with probability $0.1$. Then $Z$:

- If $Y = 0$: $Z = 0$ with probability $0.9$, $Z = 1$ with probability $0.1$.
- If $Y = 1$: $Z = 1$ with probability $0.9$, $Z = 0$ with probability $0.1$.

So:

$$
P(Z = 0 \mid X = 0) = 0.9 \cdot 0.9 + 0.1 \cdot 0.1 = 0.81 + 0.01 = 0.82.
$$

$$
P(Z = 1 \mid X = 0) = 0.9 \cdot 0.1 + 0.1 \cdot 0.9 = 0.09 + 0.09 = 0.18.
$$

**6. $H(Z \mid X)$**

$$
H(Z \mid X = 0) = H_b(0.18) = -0.18\ln 0.18 - 0.82\ln 0.82.
$$

- $-0.18\ln 0.18 \approx 0.18 \cdot 1.714798 = 0.308664$.
- $-0.82\ln 0.82 \approx 0.82 \cdot 0.198451 = 0.162730$.

$$
H(Z \mid X = 0)
\approx 0.308664 + 0.162730
= 0.471393
\approx 0.4714.
$$

By symmetry, $H(Z \mid X) = 0.4714$.

**7. $H(Z)$**

By symmetry, $Z$ is also uniform on $\{0, 1\}$: $P(Z = 0) = 0.5 \cdot 0.82 + 0.5 \cdot 0.18 = 0.5$. So $H(Z) = \ln 2 \approx 0.6931$.

**8. $I(X; Z)$**

$$
I(X; Z) = H(Z) - H(Z \mid X)
\approx 0.693147 - 0.471393
= 0.221754
\approx 0.2218 \text{ nats}.
$$

**9. Verify DPI**

$$
I(X; Z) \approx 0.2218
<
0.3681 \approx I(X; Y). \quad \checkmark
$$

The DPI holds, and the inequality is strict - each noisy channel reduces the information about $X$.

**Further consideration: noise-free second stage**

If $Z = Y$ with probability $1$:

- $H(Z \mid X) = H(Y \mid X) = 0.3251$.
- $H(Z) = H(Y) = 0.6931$.
- $I(X; Z) = 0.6931 - 0.3251 = 0.3680 = I(X; Y)$.

This shows that the equality in DPI holds when the second transformation is **deterministic** - a bijection or function that preserves all information. Any further noise strictly reduces information.

</details>

---

## References and Further Reading

1. **Elements of Information Theory** - Thomas M. Cover and Joy A. Thomas:
   <https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X>

2. **Information Theory, Inference, and Learning Algorithms** - David J. C. MacKay:
   <https://www.inference.org.uk/itila/>

3. **Pattern Recognition and Machine Learning** - Christopher Bishop:
   <https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/>

4. **Deep Learning** - Ian Goodfellow, Yoshua Bengio, and Aaron Courville:
   <https://www.deeplearningbook.org/>

5. **Mathematics for Machine Learning** - Marc Peter Deisenroth, A. Aldo Faisal, and Cheng Soon Ong:
   <https://mml-book.github.io/>
