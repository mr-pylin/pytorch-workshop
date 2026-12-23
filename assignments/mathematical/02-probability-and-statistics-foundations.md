# Probability and Statistics Foundations

This assignment covers the probability and statistics foundations that underlie loss functions, variational inference, generative models, and the analysis of training. It is a **mathematical** assessment: questions emphasize hand computation, derivation, and verification. Joint, marginal, and conditional distributions, Bayes' rule, expectation and variance, covariance and correlation, Gaussian linear transformations and conditioning, maximum likelihood and maximum a posteriori estimation, and foundational inequalities and limit results are all treated as tools that appear directly in deep-learning practice.

## Assignment Information

| Field | Description |
| --- | --- |
| **Topic** | Probability and Statistics Foundations |
| **Category** | Mathematical |
| **Difficulty** | Beginner to Advanced |
| **Question Count** | 15 |

## Instructor

- **Name:** Amirhossein Heydari
- **Email:** [amirhosseinheydari78@gmail.com](mailto:amirhosseinheydari78@gmail.com)
- **GitHub:** [mr-pylin](https://github.com/mr-pylin)

## Learning Objectives

After completing this assignment, you should be able to:

- Compute probability mass functions, probability density functions, and cumulative distribution functions for common distributions.
- Compute expectations and variances from a specified distribution by hand.
- Work with Bernoulli, Binomial, Categorical, Uniform, Gaussian, and Exponential distributions.
- Compute joint, marginal, and conditional probabilities from a joint distribution.
- Apply Bayes' rule to reverse conditional probabilities.
- Apply the law of total probability and the law of total expectation.
- Apply linearity of expectation, variance addition rules, and covariance formulas.
- Determine whether two random variables are independent.
- Compute covariances and correlations.
- Apply linear transformations to Gaussian random variables.
- Compute marginal and conditional distributions of jointly Gaussian random variables.
- Derive maximum likelihood estimators for Bernoulli and Gaussian models.
- Derive the maximum a posteriori estimator with a Gaussian prior (ridge regression connection).
- Apply Jensen's inequality and compute the variance of a sample mean.

## Prerequisites

- Familiarity with summation notation, products, and basic calculus (derivatives of $\log$, exponentials).
- Familiarity with the standard Gaussian CDF $\Phi$ and exponential functions.
- Basic linear algebra (vectors, matrices, transposes) - see [01-linear-algebra-foundations.md](./01-linear-algebra-foundations.md).

## Table of Contents

- [Probability and Statistics Foundations](#probability-and-statistics-foundations)
  - [Assignment Information](#assignment-information)
  - [Instructor](#instructor)
  - [Learning Objectives](#learning-objectives)
  - [Prerequisites](#prerequisites)
  - [Table of Contents](#table-of-contents)
  - [Section 1: Random Variables and Distributions](#section-1-random-variables-and-distributions)
    - [Q1. PMF and CDF of a Discrete Random Variable](#q1-pmf-and-cdf-of-a-discrete-random-variable)
    - [Q2. Common Discrete Distributions](#q2-common-discrete-distributions)
    - [Q3. Common Continuous Distributions](#q3-common-continuous-distributions)
  - [Section 2: Joint, Marginal, Conditional, and Bayes](#section-2-joint-marginal-conditional-and-bayes)
    - [Q4. Joint, Marginal, and Conditional Probabilities](#q4-joint-marginal-and-conditional-probabilities)
    - [Q5. Bayes' Rule](#q5-bayes-rule)
    - [Q6. Law of Total Probability](#q6-law-of-total-probability)
  - [Section 3: Expectation, Variance, and Covariance](#section-3-expectation-variance-and-covariance)
    - [Q7. Expectation and Variance of a Discrete Random Variable](#q7-expectation-and-variance-of-a-discrete-random-variable)
    - [Q8. Linearity of Expectation and Variance Rules](#q8-linearity-of-expectation-and-variance-rules)
    - [Q9. Covariance and Correlation](#q9-covariance-and-correlation)
  - [Section 4: Independence](#section-4-independence)
    - [Q10. Independence and Its Consequences](#q10-independence-and-its-consequences)
  - [Section 5: Gaussian Distributions](#section-5-gaussian-distributions)
    - [Q11. Linear Transformations of Gaussian Random Variables](#q11-linear-transformations-of-gaussian-random-variables)
    - [Q12. Marginal and Conditional Gaussian](#q12-marginal-and-conditional-gaussian)
  - [Section 6: Estimation - MLE and MAP](#section-6-estimation---mle-and-map)
    - [Q13. Maximum Likelihood for Bernoulli](#q13-maximum-likelihood-for-bernoulli)
    - [Q14. Maximum Likelihood for Gaussian and MAP with a Prior](#q14-maximum-likelihood-for-gaussian-and-map-with-a-prior)
  - [Section 7: Inequalities and Limit Theorems](#section-7-inequalities-and-limit-theorems)
    - [Q15. Jensen's Inequality and Sample Mean Variance](#q15-jensens-inequality-and-sample-mean-variance)
  - [References and Further Reading](#references-and-further-reading)

---

## Section 1: Random Variables and Distributions

### Q1. PMF and CDF of a Discrete Random Variable

**ID:** `M-02-01`  
**Difficulty:** Beginner

A discrete random variable $X$ takes values in $\{0, 1, 2, 3\}$ with probabilities:

$$
P(X = 0) = 0.1, \quad P(X = 1) = 0.2, \quad P(X = 2) = 0.4, \quad P(X = 3) = 0.3.
$$

1. Verify that the probabilities sum to $1$.
2. Write the probability mass function (PMF) as a piecewise function.
3. Compute the cumulative distribution function (CDF) $F(x) = P(X \le x)$ for all real $x$.
4. Compute $P(X \ge 2)$.
5. Compute $P(1 \le X \le 2)$.
6. Compute $\mathbb{E}[X]$ and $\text{Var}(X)$.

**Further consideration:**

Now consider a second random variable $Y = 2X - 1$. Without recomputing the full distribution of $Y$, use linearity of expectation and the variance rule $\text{Var}(aX + b) = a^2 \text{Var}(X)$ to compute $\mathbb{E}[Y]$ and $\text{Var}(Y)$. Verify the results by computing the PMF of $Y$ directly.

<details>
<summary>Show solution</summary>

**1. Sum to $1$**

$$
0.1 + 0.2 + 0.4 + 0.3 = 1.0. \quad \checkmark
$$

**2. PMF**

$$
p_X(x) =
\begin{cases}
0.1 & x = 0 \\
0.2 & x = 1 \\
0.4 & x = 2 \\
0.3 & x = 3 \\
0 & \text{otherwise}
\end{cases}
$$

**3. CDF $F(x) = P(X \le x)$**

- For $x < 0$: $F(x) = 0$.
- For $0 \le x < 1$: $F(x) = P(X = 0) = 0.1$.
- For $1 \le x < 2$: $F(x) = 0.1 + 0.2 = 0.3$.
- For $2 \le x < 3$: $F(x) = 0.3 + 0.4 = 0.7$.
- For $x \ge 3$: $F(x) = 0.7 + 0.3 = 1.0$.

Piecewise:
$$
F(x) =
\begin{cases}
0 & x < 0 \\
0.1 & 0 \le x < 1 \\
0.3 & 1 \le x < 2 \\
0.7 & 2 \le x < 3 \\
1 & x \ge 3
\end{cases}
$$

**4. $P(X \ge 2)$**

$$
P(X \ge 2) = P(X = 2) + P(X = 3) = 0.4 + 0.3 = 0.7.
$$

Alternatively:

$$
P(X \geq 2)=1-F(1)=1-P(X\leq 1)=1-0.3=0.7. \quad \checkmark
$$

**5. $P(1 \le X \le 2)$**

$$
P(1 \le X \le 2) = P(X = 1) + P(X = 2) = 0.2 + 0.4 = 0.6.
$$

**6. $\mathbb{E}[X]$ and $\text{Var}(X)$**

$$
\mathbb{E}[X] = 0 \cdot 0.1 + 1 \cdot 0.2 + 2 \cdot 0.4 + 3 \cdot 0.3 = 0 + 0.2 + 0.8 + 0.9 = 1.9.
$$

$$
\mathbb{E}[X^2] = 0 \cdot 0.1 + 1 \cdot 0.2 + 4 \cdot 0.4 + 9 \cdot 0.3 = 0 + 0.2 + 1.6 + 2.7 = 4.5.
$$

$$
\text{Var}(X) = \mathbb{E}[X^2] - (\mathbb{E}[X])^2 = 4.5 - (1.9)^2 = 4.5 - 3.61 = 0.89.
$$

**Further consideration:**

$Y = 2X - 1$. Using linearity of expectation:
$$
\mathbb{E}[Y] = 2\mathbb{E}[X] - 1 = 2 \cdot 1.9 - 1 = 3.8 - 1 = 2.8.
$$

Using the variance rule $\text{Var}(aX + b) = a^2 \text{Var}(X)$:
$$
\text{Var}(Y) = 2^2 \cdot \text{Var}(X) = 4 \cdot 0.89 = 3.56.
$$

**Verification by direct computation.** The PMF of $Y$: when $X \in \{0, 1, 2, 3\}$, $Y \in \{-1, 1, 3, 5\}$, with the same probabilities as $X$:

- $P(Y = -1) = 0.1$ (from $X = 0$)
- $P(Y = 1) = 0.2$ (from $X = 1$)
- $P(Y = 3) = 0.4$ (from $X = 2$)
- $P(Y = 5) = 0.3$ (from $X = 3$)

$\mathbb{E}[Y] = -1 \cdot 0.1 + 1 \cdot 0.2 + 3 \cdot 0.4 + 5 \cdot 0.3 = -0.1 + 0.2 + 1.2 + 1.5 = 2.8$. $\checkmark$

$\mathbb{E}[Y^2] = 1 \cdot 0.1 + 1 \cdot 0.2 + 9 \cdot 0.4 + 25 \cdot 0.3 = 0.1 + 0.2 + 3.6 + 7.5 = 11.4$.

$\text{Var}(Y) = 11.4 - (2.8)^2 = 11.4 - 7.84 = 3.56$. $\checkmark$

</details>

---

### Q2. Common Discrete Distributions

**ID:** `M-02-02`  
**Difficulty:** Beginner

**Part A. Bernoulli.** A coin with bias $p = 0.3$ is flipped once. Let $X \in \{0, 1\}$ be the outcome.

1. Write the PMF of $X$.
2. Compute $\mathbb{E}[X]$.
3. Compute $\text{Var}(X)$.

**Part B. Binomial.** A coin with bias $p = 0.2$ is flipped $n = 5$ times. Let $X$ be the number of heads.

1. Compute $\mathbb{E}[X]$ and $\text{Var}(X)$.
2. Compute $P(X = 2)$ by hand.
3. Compute $P(X \ge 1)$.

**Part C. Categorical.** A categorical random variable takes values $\{0, 1, 2\}$ with probabilities $\mathbf{p} = (0.1, 0.6, 0.3)$.

1. Compute $\mathbb{E}[X]$.
2. Compute $\text{Var}(X)$.

**Further consideration:**

Show that for a Bernoulli random variable with mean $p$, the variance formula $\text{Var}(X) = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$ simplifies to $p(1 - p)$. (Hint: use $\mathbb{E}[X^2] = \mathbb{E}[X]$ for a Bernoulli variable.)

<details>
<summary>Show solution</summary>

**Part A. Bernoulli with $p = 0.3$**

**1. PMF**

$$
p_X(x) =
\begin{cases}
0.3 & x = 1 \\
0.7 & x = 0
\end{cases}
$$

**2. $\mathbb{E}[X]$**

$$
\mathbb{E}[X] = 1 \cdot 0.3 + 0 \cdot 0.7 = 0.3 = p. \quad \checkmark
$$

**3. $\text{Var}(X)$**

$$
\mathbb{E}[X^2] = 1^2 \cdot 0.3 + 0^2 \cdot 0.7 = 0.3.
$$
$$
\text{Var}(X) = 0.3 - (0.3)^2 = 0.3 - 0.09 = 0.21 = p(1-p). \quad \checkmark
$$

**Part B. Binomial with $n = 5$, $p = 0.2$**

**1. $\mathbb{E}[X]$ and $\text{Var}(X)$**

$$
\mathbb{E}[X] = np = 5 \cdot 0.2 = 1.
$$
$$
\text{Var}(X) = np(1-p) = 5 \cdot 0.2 \cdot 0.8 = 0.8.
$$

**2. $P(X = 2)$**

$$
P(X = 2) = \binom{5}{2} p^2 (1-p)^3 = 10 \cdot (0.2)^2 \cdot (0.8)^3.
$$
$$
= 10 \cdot 0.04 \cdot 0.512 = 0.2048.
$$

**3. $P(X \ge 1)$**

$$
P(X \ge 1) = 1 - P(X = 0) = 1 - (0.8)^5 = 1 - 0.32768 = 0.67232.
$$

**Part C. Categorical with $\mathbf{p} = (0.1, 0.6, 0.3)$**

**1. $\mathbb{E}[X]$**

$$
\mathbb{E}[X] = 0 \cdot 0.1 + 1 \cdot 0.6 + 2 \cdot 0.3 = 0 + 0.6 + 0.6 = 1.2.
$$

**2. $\text{Var}(X)$**

$$
\mathbb{E}[X^2] = 0^2 \cdot 0.1 + 1^2 \cdot 0.6 + 2^2 \cdot 0.3 = 0 + 0.6 + 1.2 = 1.8.
$$
$$
\text{Var}(X) = 1.8 - (1.2)^2 = 1.8 - 1.44 = 0.36.
$$

**Further consideration: Bernoulli variance simplification**

For a Bernoulli variable, $X \in \{0, 1\}$, so $X^2 = X$ for every outcome. Taking expectations:
$$
\mathbb{E}[X^2] = \mathbb{E}[X] = p.
$$
Therefore
$$
\text{Var}(X) = \mathbb{E}[X^2] - (\mathbb{E}[X])^2 = p - p^2 = p(1-p). \quad \checkmark
$$

</details>

---

### Q3. Common Continuous Distributions

**ID:** `M-02-03`  
**Difficulty:** Intermediate

**Part A. Uniform.** $U \sim \text{Unif}(0, 4)$.

1. Compute $\mathbb{E}[U]$ and $\text{Var}(U)$.
2. Compute $P(U \le 2)$ and $P(1 \le U \le 3)$.

**Part B. Gaussian.** $Z \sim \mathcal{N}(\mu = 1, \sigma^2 = 4)$. (The standard deviation is $\sigma = 2$.)

1. Compute $P(Z \le 1)$.
2. Compute $P(Z \le 3)$ in terms of $\Phi$, the standard normal CDF.
3. Evaluate $P(Z \le 3)$ numerically, given $\Phi(1) \approx 0.8413$.
4. Compute $P(0 \le Z \le 2)$.

**Part C. Exponential.** $Y \sim \text{Exp}(\lambda = 0.5)$, with PDF $f(y) = \lambda e^{-\lambda y}$ for $y \ge 0$.

1. Compute $\mathbb{E}[Y]$ and $\text{Var}(Y)$.
2. Compute $P(Y > 4)$.

**Further consideration:**

Show that the Gaussian CDF can be expressed via the standard normal CDF as
$$
P(Z \le z) = \Phi\left(\frac{z - \mu}{\sigma}\right)
$$
by substituting $u = (t - \mu)/\sigma$ into the Gaussian CDF integral. Use your answer to **Part B.2** to verify this.

<details>
<summary>Show solution</summary>

**Part A. $U \sim \text{Unif}(0, 4)$**

**1. Mean and variance**

For $U \sim \text{Unif}(a, b)$: $\mathbb{E}[U] = (a + b)/2$ and $\text{Var}(U) = (b - a)^2 / 12$. With $a = 0$, $b = 4$:
$$
\mathbb{E}[U] = \frac{0 + 4}{2} = 2, \quad \text{Var}(U) = \frac{(4 - 0)^2}{12} = \frac{16}{12} = \frac{4}{3} \approx 1.333.
$$

**2. Probabilities**

The PDF is $f(u) = 1/4$ for $u \in [0, 4]$, zero elsewhere.
$$
P(U \le 2) = \int_0^2 \frac{1}{4} \, du = \frac{2}{4} = 0.5.
$$
$$
P(1 \le U \le 3) = \int_1^3 \frac{1}{4} \, du = \frac{2}{4} = 0.5.
$$

**Part B. $Z \sim \mathcal{N}(1, 4)$**

**1. $P(Z \le 1)$**

The mean is $\mu = 1$, so
$$
P(Z \le 1) = P(Z \le \mu) = 0.5.
$$

**2. $P(Z \le 3)$ in terms of $\Phi$**

$$
P(Z \le 3) = P\!\left(\frac{Z - 1}{2} \le \frac{3 - 1}{2}\right) = \Phi(1).
$$

**3. Numerically**

$\Phi(1) \approx 0.8413$, so $P(Z \le 3) \approx 0.8413$.

**4. $P(0 \le Z \le 2)$**

$$
P(0 \le Z \le 2) = P\!\left(\frac{0 - 1}{2} \le \frac{Z - 1}{2} \le \frac{2 - 1}{2}\right) = P(-0.5 \le \mathcal{N}(0, 1) \le 0.5).
$$
$$
= \Phi(0.5) - \Phi(-0.5) = 2\Phi(0.5) - 1.
$$
Using $\Phi(0.5) \approx 0.6915$:
$$
P(0 \le Z \le 2) \approx 2(0.6915) - 1 = 0.383.
$$

**Part C. $Y \sim \text{Exp}(\lambda = 0.5)$**

**1. Mean and variance**

For $Y \sim \text{Exp}(\lambda)$: $\mathbb{E}[Y] = 1/\lambda$ and $\text{Var}(Y) = 1/\lambda^2$. So
$$
\mathbb{E}[Y] = \frac{1}{0.5} = 2, \quad \text{Var}(Y) = \frac{1}{(0.5)^2} = 4.
$$

**2. $P(Y > 4)$**

For $Y \sim \text{Exp}(\lambda)$: $P(Y > y) = e^{-\lambda y}$. So
$$
P(Y > 4) = e^{-0.5 \cdot 4} = e^{-2} \approx 0.1353.
$$

**Further consideration: Gaussian CDF substitution**

The Gaussian CDF is
$$
P(Z \le z) = \int_{-\infty}^{z} \frac{1}{\sqrt{2\pi\sigma^2}} \exp\!\left(-\frac{(t - \mu)^2}{2\sigma^2}\right) dt.
$$

Substitute $u = (t - \mu)/\sigma$. Then $dt = \sigma \, du$, and the limits change from $t = -\infty$ to $u = -\infty$ and $t = z$ to $u = (z - \mu)/\sigma$:

$$
P(Z \le z) = \int_{-\infty}^{(z-\mu)/\sigma} \frac{1}{\sqrt{2\pi\sigma^2}} e^{-u^2/2} \cdot \sigma \, du = \int_{-\infty}^{(z-\mu)/\sigma} \frac{1}{\sqrt{2\pi}} e^{-u^2/2} \, du = \Phi\!\left(\frac{z - \mu}{\sigma}\right). \quad \checkmark
$$

For $z = 3$, $\mu = 1$, $\sigma = 2$: $(z - \mu)/\sigma = 1$, confirming $P(Z \le 3) = \Phi(1)$.

</details>

---

## Section 2: Joint, Marginal, Conditional, and Bayes

### Q4. Joint, Marginal, and Conditional Probabilities

**ID:** `M-02-04`  
**Difficulty:** Intermediate

The joint distribution of two discrete random variables $X$ and $Y$ is given by:

| | $Y = 0$ | $Y = 1$ |
| --- | --- | --- |
| $X = 0$ | $0.1$ | $0.3$ |
| $X = 1$ | $0.4$ | $0.2$ |

1. Compute the marginal $P(X = 0)$ and $P(X = 1)$.
2. Compute the marginal $P(Y = 0)$ and $P(Y = 1)$.
3. Compute the conditional $P(Y = 1 \mid X = 0)$.
4. Compute the conditional $P(X = 1 \mid Y = 1)$.
5. Are $X$ and $Y$ independent? Justify by comparing joint and product-of-marginals.
6. Compute $\mathbb{E}[X \mid Y = 1]$.

**Further consideration:**

Verify the law of total probability in this example: show that
$$
P(Y = 1) = P(Y = 1 \mid X = 0) P(X = 0) + P(Y = 1 \mid X = 1) P(X = 1).
$$

<details>
<summary>Show solution</summary>

**1. Marginal $P(X)$**

$$
P(X = 0) = 0.1 + 0.3 = 0.4, \quad P(X = 1) = 0.4 + 0.2 = 0.6.
$$
Sum: $0.4 + 0.6 = 1$. $\checkmark$

**2. Marginal $P(Y)$**

$$
P(Y = 0) = 0.1 + 0.4 = 0.5, \quad P(Y = 1) = 0.3 + 0.2 = 0.5.
$$
Sum: $0.5 + 0.5 = 1$. $\checkmark$

**3. $P(Y = 1 \mid X = 0)$**

$$
P(Y = 1 \mid X = 0) = \frac{P(X = 0, Y = 1)}{P(X = 0)} = \frac{0.3}{0.4} = 0.75.
$$

**4. $P(X = 1 \mid Y = 1)$**

$$
P(X = 1 \mid Y = 1) = \frac{P(X = 1, Y = 1)}{P(Y = 1)} = \frac{0.2}{0.5} = 0.4.
$$

**5. Independence?**

Compare a joint probability to the product of marginals:
$$
P(X = 0, Y = 0) = 0.1, \quad P(X = 0) P(Y = 0) = 0.4 \cdot 0.5 = 0.2.
$$
Since $0.1 \ne 0.2$, we have $P(X = 0, Y = 0) \ne P(X = 0) P(Y = 0)$, so $X$ and $Y$ are **not independent**.

**6. $\mathbb{E}[X \mid Y = 1]$**

$$
P(X = 0 \mid Y = 1) = \frac{P(X = 0, Y = 1)}{P(Y = 1)} = \frac{0.3}{0.5} = 0.6.
$$
$$
P(X = 1 \mid Y = 1) = 1 - 0.6 = 0.4. \quad \text{(consistent with part 4)} \checkmark
$$
$$
\mathbb{E}[X \mid Y = 1] = 0 \cdot 0.6 + 1 \cdot 0.4 = 0.4.
$$

**Further consideration: law of total probability verification**

$$
P(Y = 1 \mid X = 0) P(X = 0) + P(Y = 1 \mid X = 1) P(X = 1).
$$

From part 3, $P(Y = 1 \mid X = 0) = 0.75$. From the joint, $P(Y = 1, X = 1) = 0.2$, so $P(Y = 1 \mid X = 1) = 0.2 / 0.6 = 1/3 \approx 0.3333$.

$$
0.75 \cdot 0.4 + \frac{1}{3} \cdot 0.6 = 0.3 + 0.2 = 0.5 = P(Y = 1). \quad \checkmark
$$

</details>

---

### Q5. Bayes' Rule

**ID:** `M-02-05`  
**Difficulty:** Intermediate

A rare disease has prevalence $P(D) = 0.01$ in the population. A diagnostic test is available with:

- **Sensitivity:** $P(+ \mid D) = 0.95$ (true positive rate).
- **Specificity:** $P(- \mid \neg D) = 0.90$ (true negative rate), so the false positive rate is $P(+ \mid \neg D) = 0.10$.

1. Using the law of total probability, compute $P(+)$, the overall probability that a randomly selected person tests positive.
2. Using Bayes' rule, compute $P(D \mid +)$, the probability that a person who tests positive actually has the disease.
3. Interpret the result: given that the test is quite accurate (95% sensitivity, 90% specificity), why is $P(D \mid +)$ so low?
4. Compute $P(\neg D \mid +) = 1 - P(D \mid +)$.

**Further consideration:**

Suppose the prevalence were $P(D) = 0.10$ instead of $0.01$. Recompute $P(D \mid +)$ with the same sensitivity and specificity. Discuss how the posterior depends on the prior prevalence.

<details>
<summary>Show solution</summary>

Given $P(D) = 0.01$, $P(+ \mid D) = 0.95$, $P(+ \mid \neg D) = 0.10$.

**1. $P(+)$**

$$
P(+) = P(+ \mid D) P(D) + P(+ \mid \neg D) P(\neg D).
$$
$$
= 0.95 \cdot 0.01 + 0.10 \cdot 0.99 = 0.0095 + 0.099 = 0.1085.
$$

**2. $P(D \mid +)$**

By Bayes' rule:
$$
P(D \mid +) = \frac{P(+ \mid D) P(D)}{P(+)} = \frac{0.0095}{0.1085} \approx 0.0876.
$$

**3. Interpretation**

Despite high sensitivity (95%) and reasonable specificity (90%), the posterior probability of disease given a positive test is only about $8.76\%$. The reason: the disease is so rare ($1\%$) that most positives come from the *large* healthy population, where the $10\%$ false positive rate produces many false alarms. The base rate dominates the evidence.

**4. $P(\neg D \mid +)$**

$$
P(\neg D \mid +) = 1 - 0.0876 = 0.9124 \approx 91.24\%.
$$

About $91\%$ of positive tests are false positives in this low-prevalence setting.

**Further consideration: higher prevalence**

With $P(D) = 0.10$:
$$
P(+) = 0.95 \cdot 0.10 + 0.10 \cdot 0.90 = 0.095 + 0.090 = 0.185.
$$
$$
P(D \mid +) = \frac{0.095}{0.185} \approx 0.5135.
$$

The posterior jumps from $\approx 8.76\%$ to $\approx 51.35\%$ when the prior prevalence goes from $1\%$ to $10\%$. This illustrates how strongly the posterior depends on the prior - a central theme of Bayesian reasoning.

</details>

---

### Q6. Law of Total Probability

**ID:** `M-02-06`  
**Difficulty:** Intermediate

A factory has three machines, $M_1$, $M_2$, and $M_3$, producing $20\%$, $30\%$, and $50\%$ of the total output, respectively. The defect rates for each machine are:

$$
P(D \mid M_1) = 0.02, \quad P(D \mid M_2) = 0.03, \quad P(D \mid M_3) = 0.01.
$$

1. Compute $P(D)$, the overall probability that a randomly selected item is defective.
2. Given that an item is defective, compute $P(M_1 \mid D)$.
3. Given that an item is defective, compute $P(M_2 \mid D)$.
4. Given that an item is defective, compute $P(M_3 \mid D)$.
5. Verify that the three conditional probabilities $P(M_i \mid D)$ sum to $1$.
6. Interpret your findings: which machine is most likely responsible for a defect, and does this match its production share?

**Further consideration:**

Suppose all three machines produced an equal share of the output ($1/3$ each) with the same defect rates. Recompute $P(D)$ and $P(M_2 \mid D)$. How does the interpretation change?

<details>
<summary>Show solution</summary>

Given $P(M_1) = 0.20$, $P(M_2) = 0.30$, $P(M_3) = 0.50$, and $P(D \mid M_1) = 0.02$, $P(D \mid M_2) = 0.03$, $P(D \mid M_3) = 0.01$.

**1. $P(D)$**

$$
P(D) = \sum_{i=1}^{3} P(D \mid M_i) P(M_i)
= 0.02 \cdot 0.20 + 0.03 \cdot 0.30 + 0.01 \cdot 0.50.
$$

$$
= 0.004 + 0.009 + 0.005 = 0.018.
$$

**2. $P(M_1 \mid D)$**

$$
P(M_1 \mid D) = \frac{P(D \mid M_1) P(M_1)}{P(D)}
= \frac{0.004}{0.018}
= \frac{4}{18}
= \frac{2}{9}
\approx 0.2222.
$$

**3. $P(M_2 \mid D)$**

$$
P(M_2 \mid D) = \frac{0.009}{0.018} = \frac{1}{2} = 0.5.
$$

**4. $P(M_3 \mid D)$**

$$
P(M_3 \mid D) = \frac{0.005}{0.018} = \frac{5}{18} \approx 0.2778.
$$

**5. Sum to $1$**

$$
\frac{4}{18} + \frac{9}{18} + \frac{5}{18} = \frac{18}{18} = 1. \quad \checkmark
$$

**6. Interpretation**

Machine $M_2$ is most likely responsible for a defective item: it contributes $50\%$ of all defects, even though it produces only $30\%$ of the total output. This happens because $M_2$ has the highest defect rate, $3\%$.

Machine $M_1$ contributes the fewest defective items in normalized terms: $P(M_1 \mid D) = 2/9 \approx 22.2\%$. This is slightly above its $20\%$ production share because its defect rate, $2\%$, is slightly above the overall defect rate $1.8\%$.

Machine $M_3$ produces the largest share of output ($50\%$) but contributes only $5/18 \approx 27.8\%$ of the defects, which is below its production share. This is because $M_3$ has the lowest defect rate, $1\%$.

So the ranking of responsibility for a defect is:

$$
M_2 \;(50\%) > M_3 \;(27.8\%) > M_1 \;(22.2\%).
$$

Relative to production shares, $M_2$ is strongly overrepresented among defects, $M_1$ is slightly overrepresented, and $M_3$ is underrepresented.

**Further consideration: equal production shares**

With $P(M_i) = 1/3$ each:

$$
P(D) = (0.02 + 0.03 + 0.01) \cdot \frac{1}{3}
= \frac{0.06}{3}
= 0.02.
$$

$$
P(M_2 \mid D)
= \frac{0.03 \cdot 1/3}{0.02}
= \frac{0.01}{0.02}
= 0.5.
$$

The overall defect rate increases from $1.8\%$ to $2\%$ because the highest-defect machine, $M_2$, now produces a larger share of the output. Machine $M_2$ is still the most likely source of a defect, with posterior probability $50\%$.

In this equal-share scenario, the full posterior is:

$$
P(M_1 \mid D) = \frac{0.02}{0.06} = \frac{1}{3}, \qquad
P(M_2 \mid D) = \frac{0.03}{0.06} = \frac{1}{2}, \qquad
P(M_3 \mid D) = \frac{0.01}{0.06} = \frac{1}{6}.
$$

Thus $M_2$ is overrepresented among defects relative to its $1/3$ production share, $M_1$ matches its production share because its defect rate equals the overall defect rate, and $M_3$ is underrepresented because it has the lowest defect rate.

</details>

---

## Section 3: Expectation, Variance, and Covariance

### Q7. Expectation and Variance of a Discrete Random Variable

**ID:** `M-02-07`  
**Difficulty:** Intermediate

A random variable $X$ has the distribution:

$$
P(X = -1) = 0.1, \quad P(X = 0) = 0.3, \quad P(X = 1) = 0.4, \quad P(X = 2) = 0.2.
$$

1. Compute $\mathbb{E}[X]$.
2. Compute $\mathbb{E}[X^2]$.
3. Compute $\text{Var}(X)$ using $\text{Var}(X) = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$.
4. Compute $\mathbb{E}[(X - 1)^2]$ directly from the distribution.
5. Verify that $\mathbb{E}[(X - 1)^2] = \text{Var}(X) + (\mathbb{E}[X] - 1)^2$.
6. Compute $\mathbb{E}[3X^2 - 2X + 1]$ using linearity of expectation.

**Further consideration:**

Let $Y = X + 2$. Compute $\mathbb{E}[Y]$ and $\text{Var}(Y)$ without computing the distribution of $Y$ directly, using the rules for expectations and variances under shifts.

<details>
<summary>Show solution</summary>

Distribution: $P(X = -1) = 0.1$, $P(X = 0) = 0.3$, $P(X = 1) = 0.4$, $P(X = 2) = 0.2$.

**1. $\mathbb{E}[X]$**

$$
\mathbb{E}[X] = -1 \cdot 0.1 + 0 \cdot 0.3 + 1 \cdot 0.4 + 2 \cdot 0.2 = -0.1 + 0 + 0.4 + 0.4 = 0.7.
$$

**2. $\mathbb{E}[X^2]$**

$$
\mathbb{E}[X^2] = 1 \cdot 0.1 + 0 \cdot 0.3 + 1 \cdot 0.4 + 4 \cdot 0.2 = 0.1 + 0 + 0.4 + 0.8 = 1.3.
$$

**3. $\text{Var}(X)$**

$$
\text{Var}(X) = \mathbb{E}[X^2] - (\mathbb{E}[X])^2 = 1.3 - (0.7)^2 = 1.3 - 0.49 = 0.81.
$$

**4. $\mathbb{E}[(X - 1)^2]$ directly**

$$
(X - 1)^2 \text{ values: } (-2)^2 = 4, \; (-1)^2 = 1, \; 0^2 = 0, \; 1^2 = 1.
$$
$$
\mathbb{E}[(X - 1)^2] = 4 \cdot 0.1 + 1 \cdot 0.3 + 0 \cdot 0.4 + 1 \cdot 0.2 = 0.4 + 0.3 + 0 + 0.2 = 0.9.
$$

**5. Verify the identity**

$$
\mathbb{E}[(X - 1)^2] = \text{Var}(X) + (\mathbb{E}[X] - 1)^2 = 0.81 + (0.7 - 1)^2 = 0.81 + 0.09 = 0.9. \quad \checkmark
$$

**6. $\mathbb{E}[3X^2 - 2X + 1]$**

By linearity of expectation:
$$
\mathbb{E}[3X^2 - 2X + 1] = 3\mathbb{E}[X^2] - 2\mathbb{E}[X] + 1 = 3 \cdot 1.3 - 2 \cdot 0.7 + 1 = 3.9 - 1.4 + 1 = 3.5.
$$

**Further consideration: $Y = X + 2$**

$$
\mathbb{E}[Y] = \mathbb{E}[X + 2] = \mathbb{E}[X] + 2 = 2.7.
$$
$$
\text{Var}(Y) = \text{Var}(X + 2) = \text{Var}(X) = 0.81 \quad \text{(shifts do not change variance).}
$$

</details>

---

### Q8. Linearity of Expectation and Variance Rules

**ID:** `M-02-08`  
**Difficulty:** Intermediate

Let $X$ and $Y$ be random variables with:

$$
\mathbb{E}[X] = 3, \quad \mathbb{E}[Y] = -1, \quad \text{Var}(X) = 4, \quad \text{Var}(Y) = 9, \quad \text{Cov}(X, Y) = 2.
$$

1. Compute $\mathbb{E}[2X + 3Y]$.
2. Compute $\mathbb{E}[X - Y]$.
3. Compute $\text{Var}(2X + 3Y)$.
4. Compute $\text{Var}(X - Y)$.
5. Compute $\text{Var}(X + Y)$.
6. If $X$ and $Y$ were independent, what would $\text{Var}(X + Y)$ be? Justify using the relationship between independence and covariance.

**Further consideration:**

Show algebraically that $\text{Var}(X + Y) = \text{Var}(X) + \text{Var}(Y) + 2 \text{Cov}(X, Y)$ and $\text{Var}(X - Y) = \text{Var}(X) + \text{Var}(Y) - 2 \text{Cov}(X, Y)$. Use the expansion $\text{Var}(Z) = \mathbb{E}[Z^2] - (\mathbb{E}[Z])^2$.

<details>
<summary>Show solution</summary>

Given $\mathbb{E}[X] = 3$, $\mathbb{E}[Y] = -1$, $\text{Var}(X) = 4$, $\text{Var}(Y) = 9$, $\text{Cov}(X, Y) = 2$.

**1. $\mathbb{E}[2X + 3Y]$**

$$
\mathbb{E}[2X + 3Y] = 2\mathbb{E}[X] + 3\mathbb{E}[Y] = 2 \cdot 3 + 3 \cdot (-1) = 6 - 3 = 3.
$$

**2. $\mathbb{E}[X - Y]$**

$$
\mathbb{E}[X - Y] = \mathbb{E}[X] - \mathbb{E}[Y] = 3 - (-1) = 4.
$$

**3. $\text{Var}(2X + 3Y)$**

$$
\text{Var}(2X + 3Y) = 4\text{Var}(X) + 9\text{Var}(Y) + 2 \cdot 2 \cdot 3 \cdot \text{Cov}(X, Y).
$$
$$
= 4 \cdot 4 + 9 \cdot 9 + 12 \cdot 2 = 16 + 81 + 24 = 121.
$$

**4. $\text{Var}(X - Y)$**

$$
\text{Var}(X - Y) = \text{Var}(X) + \text{Var}(Y) - 2\text{Cov}(X, Y) = 4 + 9 - 4 = 9.
$$

**5. $\text{Var}(X + Y)$**

$$
\text{Var}(X + Y) = \text{Var}(X) + \text{Var}(Y) + 2\text{Cov}(X, Y) = 4 + 9 + 4 = 17.
$$

**6. Independence case**

If $X$ and $Y$ are independent, then $\text{Cov}(X, Y) = 0$, so
$$
\text{Var}(X + Y) = \text{Var}(X) + \text{Var}(Y) = 4 + 9 = 13.
$$

Independence implies zero covariance (the converse is false in general).

**Further consideration: algebraic derivation**

Start with $\text{Var}(Z) = \mathbb{E}[Z^2] - (\mathbb{E}[Z])^2$.

For $Z = X + Y$:
$$
\mathbb{E}[(X + Y)^2] = \mathbb{E}[X^2 + 2XY + Y^2] = \mathbb{E}[X^2] + 2\mathbb{E}[XY] + \mathbb{E}[Y^2].
$$
$$
(\mathbb{E}[X + Y])^2 = (\mathbb{E}[X] + \mathbb{E}[Y])^2 = (\mathbb{E}[X])^2 + 2\mathbb{E}[X]\mathbb{E}[Y] + (\mathbb{E}[Y])^2.
$$
Subtracting:
$$
\text{Var}(X + Y) = \left[\mathbb{E}[X^2] - (\mathbb{E}[X])^2\right] + \left[\mathbb{E}[Y^2] - (\mathbb{E}[Y])^2\right] + 2\left[\mathbb{E}[XY] - \mathbb{E}[X]\mathbb{E}[Y]\right].
$$
$$
= \text{Var}(X) + \text{Var}(Y) + 2\text{Cov}(X, Y). \quad \checkmark
$$

For $Z = X - Y$: replace $Y$ by $-Y$ throughout. Since $\text{Cov}(X, -Y) = -\text{Cov}(X, Y)$:
$$
\text{Var}(X - Y) = \text{Var}(X) + \text{Var}(Y) - 2\text{Cov}(X, Y). \quad \checkmark
$$

</details>

---

### Q9. Covariance and Correlation

**ID:** `M-02-09`  
**Difficulty:** Intermediate

The joint distribution of two discrete random variables $X, Y \in \{0, 1, 2\}$ is given by:

| | $Y = 0$ | $Y = 1$ | $Y = 2$ |
| --- | --- | --- | --- |
| $X = 0$ | $0.1$ | $0.1$ | $0.0$ |
| $X = 1$ | $0.0$ | $0.2$ | $0.3$ |
| $X = 2$ | $0.1$ | $0.1$ | $0.1$ |

1. Compute the marginals $P(X = x)$ for $x \in \{0, 1, 2\}$ and $P(Y = y)$ for $y \in \{0, 1, 2\}$.
2. Compute $\mathbb{E}[X]$ and $\mathbb{E}[Y]$.
3. Compute $\mathbb{E}[X^2]$, $\mathbb{E}[Y^2]$, $\text{Var}(X)$, and $\text{Var}(Y)$.
4. Compute $\mathbb{E}[XY]$.
5. Compute $\text{Cov}(X, Y) = \mathbb{E}[XY] - \mathbb{E}[X] \mathbb{E}[Y]$.
6. Compute the correlation $\rho(X, Y) = \text{Cov}(X, Y) / \sqrt{\text{Var}(X) \text{Var}(Y)}$.
7. Are $X$ and $Y$ independent? Justify using a single joint probability comparison.

**Further consideration:**

Given that $\rho(X, Y) \approx 0.153$ is close to zero, one might mistakenly conclude that $X$ and $Y$ are independent. Find a specific pair $(x, y)$ where $P(X = x, Y = y) \ne P(X = x) P(Y = y)$ to show that zero (or near-zero) correlation does not imply independence.

<details>
<summary>Show solution</summary>

**1. Marginals**

$$
P(X = 0) = 0.1 + 0.1 + 0.0 = 0.2, \quad P(X = 1) = 0.0 + 0.2 + 0.3 = 0.5, \quad P(X = 2) = 0.1 + 0.1 + 0.1 = 0.3.
$$
Sum: $0.2 + 0.5 + 0.3 = 1$. $\checkmark$

$$
P(Y = 0) = 0.1 + 0.0 + 0.1 = 0.2, \quad P(Y = 1) = 0.1 + 0.2 + 0.1 = 0.4, \quad P(Y = 2) = 0.0 + 0.3 + 0.1 = 0.4.
$$
Sum: $0.2 + 0.4 + 0.4 = 1$. $\checkmark$

**2. $\mathbb{E}[X]$ and $\mathbb{E}[Y]$**

$$
\mathbb{E}[X] = 0 \cdot 0.2 + 1 \cdot 0.5 + 2 \cdot 0.3 = 0 + 0.5 + 0.6 = 1.1.
$$
$$
\mathbb{E}[Y] = 0 \cdot 0.2 + 1 \cdot 0.4 + 2 \cdot 0.4 = 0 + 0.4 + 0.8 = 1.2.
$$

**3. Second moments and variances**

$$
\mathbb{E}[X^2] = 0 \cdot 0.2 + 1 \cdot 0.5 + 4 \cdot 0.3 = 0 + 0.5 + 1.2 = 1.7.
$$
$$
\text{Var}(X) = 1.7 - (1.1)^2 = 1.7 - 1.21 = 0.49.
$$
$$
\mathbb{E}[Y^2] = 0 \cdot 0.2 + 1 \cdot 0.4 + 4 \cdot 0.4 = 0 + 0.4 + 1.6 = 2.0.
$$
$$
\text{Var}(Y) = 2.0 - (1.2)^2 = 2.0 - 1.44 = 0.56.
$$

**4. $\mathbb{E}[XY]$**

$$
\mathbb{E}[XY] = \sum_{x, y} xy \cdot P(X = x, Y = y).
$$

Nonzero contributions:

- $(x, y) = (1, 1)$: $1 \cdot 1 \cdot 0.2 = 0.2$.
- $(x, y) = (1, 2)$: $1 \cdot 2 \cdot 0.3 = 0.6$.
- $(x, y) = (2, 1)$: $2 \cdot 1 \cdot 0.1 = 0.2$.
- $(x, y) = (2, 2)$: $2 \cdot 2 \cdot 0.1 = 0.4$.

$$
\mathbb{E}[XY] = 0.2 + 0.6 + 0.2 + 0.4 = 1.4.
$$

**5. $\text{Cov}(X, Y)$**

$$
\text{Cov}(X, Y) = \mathbb{E}[XY] - \mathbb{E}[X] \mathbb{E}[Y] = 1.4 - 1.1 \cdot 1.2 = 1.4 - 1.32 = 0.08.
$$

**6. $\rho(X, Y)$**

$$
\rho(X, Y) = \frac{\text{Cov}(X, Y)}{\sqrt{\text{Var}(X) \text{Var}(Y)}} = \frac{0.08}{\sqrt{0.49 \cdot 0.56}} = \frac{0.08}{\sqrt{0.2744}}.
$$
$$
\sqrt{0.2744} \approx 0.5238 \quad \Rightarrow \quad \rho \approx \frac{0.08}{0.5238} \approx 0.1527.
$$

The correlation is small but positive.

**7. Independence?**

Check any joint probability against the product of marginals. Consider $(X = 0, Y = 0)$:
$$
P(X = 0, Y = 0) = 0.1, \quad P(X = 0) P(Y = 0) = 0.2 \cdot 0.2 = 0.04.
$$
Since $0.1 \ne 0.04$, $X$ and $Y$ are **not independent**.

**Further consideration: zero correlation vs. independence**

Despite the small correlation ($\rho \approx 0.153$), $X$ and $Y$ are not independent. To see this, check $(X = 0, Y = 0)$: $P(X = 0, Y = 0) = 0.1 \ne 0.04 = P(X = 0)P(Y = 0)$.

More dramatically, consider $(X = 0, Y = 2)$: $P(X = 0, Y = 2) = 0.0$, but $P(X = 0) P(Y = 2) = 0.2 \cdot 0.4 = 0.08$. A zero-joint probability versus a positive product - a stark violation of independence. This confirms the general lesson: **zero correlation is necessary but not sufficient for independence**. Correlation only captures linear dependence; non-linear dependencies can exist with zero correlation.

</details>

---

## Section 4: Independence

### Q10. Independence and Its Consequences

**ID:** `M-02-10`  
**Difficulty:** Intermediate

Let $X \sim \text{Bernoulli}(0.3)$ and $Y \sim \text{Bernoulli}(0.5)$ be **independent**.

1. Compute $P(X = 1, Y = 1)$.
2. Compute $P(X + Y = 1)$.
3. Compute $P(X + Y = 2)$.
4. Compute $\mathbb{E}[X \cdot Y]$.
5. Compute $\text{Var}(X + Y)$.
6. Compute $\text{Cov}(X, Y)$.

**Further consideration:**

Now suppose $X$ and $Y$ are **not** independent but have $\text{Cov}(X, Y) = -0.05$. Recompute $\text{Var}(X + Y)$. Compare to the independent case. Does the negative covariance increase or decrease the variance of the sum?

<details>
<summary>Show solution</summary>

$X \sim \text{Bernoulli}(0.3)$, $Y \sim \text{Bernoulli}(0.5)$, independent.

**1. $P(X = 1, Y = 1)$**

$$
P(X = 1, Y = 1) = P(X = 1) P(Y = 1) = 0.3 \cdot 0.5 = 0.15.
$$

**2. $P(X + Y = 1)$**

Two disjoint cases: $X = 1, Y = 0$ or $X = 0, Y = 1$.
$$
P(X = 1, Y = 0) = 0.3 \cdot 0.5 = 0.15.
$$
$$
P(X = 0, Y = 1) = 0.7 \cdot 0.5 = 0.35.
$$
$$
P(X + Y = 1) = 0.15 + 0.35 = 0.5.
$$

**3. $P(X + Y = 2)$**

Only $X = 1, Y = 1$:
$$
P(X + Y = 2) = 0.15.
$$

**4. $\mathbb{E}[XY]$**

Independence implies $\mathbb{E}[XY] = \mathbb{E}[X] \mathbb{E}[Y] = 0.3 \cdot 0.5 = 0.15$.

Direct check: $XY \in \{0, 1\}$, and $XY = 1$ iff $X = 1$ and $Y = 1$, which has probability $0.15$. So $\mathbb{E}[XY] = 0.15$. $\checkmark$

**5. $\text{Var}(X + Y)$**

$$
\text{Var}(X) = 0.3 \cdot 0.7 = 0.21, \quad \text{Var}(Y) = 0.5 \cdot 0.5 = 0.25.
$$
$$
\text{Var}(X + Y) = 0.21 + 0.25 = 0.46 \quad \text{(independence).}
$$

**6. $\text{Cov}(X, Y)$**

Independence implies $\text{Cov}(X, Y) = 0$.

**Further consideration: negative covariance**

With $\text{Cov}(X, Y) = -0.05$:
$$
\text{Var}(X + Y) = \text{Var}(X) + \text{Var}(Y) + 2\text{Cov}(X, Y) = 0.21 + 0.25 - 0.10 = 0.36.
$$

The negative covariance **decreases** the variance of the sum. Intuitively: when $X$ is large, $Y$ tends to be small, so the sum varies less than it would under independence. This is the "hedging" effect of negative correlation.

</details>

---

## Section 5: Gaussian Distributions

### Q11. Linear Transformations of Gaussian Random Variables

**ID:** `M-02-11`  
**Difficulty:** Advanced

Let $\mathbf{X} \sim \mathcal{N}(\boldsymbol{\mu}, \Sigma)$ with

$$
\boldsymbol{\mu} = \begin{pmatrix} 1 \\ 2 \end{pmatrix}, \quad
\Sigma = \begin{pmatrix} 4 & 1 \\ 1 & 9 \end{pmatrix}.
$$

Let $Y = \mathbf{a}^\top \mathbf{X} + b$ with $\mathbf{a} = (1, -1)^\top$ and $b = 3$.

1. Compute $\mathbb{E}[Y] = \mathbf{a}^\top \boldsymbol{\mu} + b$.
2. Compute $\text{Var}(Y) = \mathbf{a}^\top \Sigma \mathbf{a}$.
3. What is the distribution of $Y$?
4. Now consider a vector transformation $\mathbf{Y} = A \mathbf{X} + \mathbf{b}$ with $A = \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}$ and $\mathbf{b} = \mathbf{0}$. Compute the mean vector $\boldsymbol{\mu}_Y$ and covariance matrix $\Sigma_Y$.
5. Verify that $\Sigma_Y$ is symmetric.

**Further consideration:**

Show that if $\mathbf{X} \sim \mathcal{N}(\boldsymbol{\mu}, \Sigma)$, then any affine transformation $\mathbf{Y} = A\mathbf{X} + \mathbf{b}$ is also Gaussian with $\boldsymbol{\mu}_Y = A\boldsymbol{\mu} + \mathbf{b}$ and $\Sigma_Y = A\Sigma A^\top$. In your answer, explain why $\Sigma_Y$ is always symmetric and positive semi-definite.

<details>
<summary>Show solution</summary>

Given $\boldsymbol{\mu} = (1, 2)^\top$, $\Sigma = \begin{pmatrix} 4 & 1 \\ 1 & 9 \end{pmatrix}$, $\mathbf{a} = (1, -1)^\top$, $b = 3$.

**1. $\mathbb{E}[Y] = \mathbf{a}^\top \boldsymbol{\mu} + b$**

$$
\mathbf{a}^\top \boldsymbol{\mu} = (1, -1) \begin{pmatrix} 1 \\ 2 \end{pmatrix} = 1 - 2 = -1.
$$
$$
\mathbb{E}[Y] = -1 + 3 = 2.
$$

**2. $\text{Var}(Y) = \mathbf{a}^\top \Sigma \mathbf{a}$**

First compute $\Sigma \mathbf{a}$:
$$
\Sigma \mathbf{a} = \begin{pmatrix} 4 & 1 \\ 1 & 9 \end{pmatrix} \begin{pmatrix} 1 \\ -1 \end{pmatrix} = \begin{pmatrix} 4 - 1 \\ 1 - 9 \end{pmatrix} = \begin{pmatrix} 3 \\ -8 \end{pmatrix}.
$$
Then:
$$
\mathbf{a}^\top \Sigma \mathbf{a} = (1, -1) \begin{pmatrix} 3 \\ -8 \end{pmatrix} = 3 + 8 = 11.
$$

**3. Distribution of $Y$**

Any affine transformation of a Gaussian is Gaussian. So
$$
Y \sim \mathcal{N}(2, 11).
$$

**4. Vector transformation $\mathbf{Y} = A\mathbf{X}$ with $A = \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}$, $\mathbf{b} = \mathbf{0}$**

Mean:
$$
\boldsymbol{\mu}_Y = A \boldsymbol{\mu} = \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix} \begin{pmatrix} 1 \\ 2 \end{pmatrix} = \begin{pmatrix} 1 + 2 \\ 1 - 2 \end{pmatrix} = \begin{pmatrix} 3 \\ -1 \end{pmatrix}.
$$

Covariance:
$$
\Sigma_Y = A \Sigma A^\top.
$$

First $A\Sigma$:
$$
A\Sigma = \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix} \begin{pmatrix} 4 & 1 \\ 1 & 9 \end{pmatrix} = \begin{pmatrix} 5 & 10 \\ 3 & -8 \end{pmatrix}.
$$

Then $(A\Sigma) A^\top$:
$$
A^\top = \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}, \quad
\Sigma_Y = \begin{pmatrix} 5 & 10 \\ 3 & -8 \end{pmatrix} \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix} = \begin{pmatrix} 5 + 10 & 5 - 10 \\ 3 - 8 & 3 + 8 \end{pmatrix} = \begin{pmatrix} 15 & -5 \\ -5 & 11 \end{pmatrix}.
$$

**5. Symmetry of $\Sigma_Y$**

$$
\Sigma_Y^\top = \begin{pmatrix} 15 & -5 \\ -5 & 11 \end{pmatrix}^\top = \begin{pmatrix} 15 & -5 \\ -5 & 11 \end{pmatrix} = \Sigma_Y. \quad \checkmark
$$

**Further consideration: why $\Sigma_Y$ is symmetric and PSD**

Symmetry: $(A\Sigma A^\top)^\top = (A^\top)^\top \Sigma^\top A^\top = A \Sigma A^\top$ since $\Sigma = \Sigma^\top$.

Positive semi-definiteness: for any vector $\mathbf{v}$, $\mathbf{v}^\top A\Sigma A^\top \mathbf{v} = (A^\top \mathbf{v})^\top \Sigma (A^\top \mathbf{v}) \ge 0$ since $\Sigma$ is PSD. So $\Sigma_Y$ is PSD. This ensures $\mathbf{Y}$ is a valid Gaussian with a valid covariance matrix.

</details>

---

### Q12. Marginal and Conditional Gaussian

**ID:** `M-02-12`  
**Difficulty:** Advanced

Let $\mathbf{X} = (X_1, X_2)^\top \sim \mathcal{N}(\boldsymbol{\mu}, \Sigma)$ with

$$
\boldsymbol{\mu} = \begin{pmatrix} 1 \\ 2 \end{pmatrix}, \quad
\Sigma = \begin{pmatrix} 3 & 1 \\ 1 & 4 \end{pmatrix}.
$$

1. Compute the marginal distribution of $X_1$.
2. Compute the marginal distribution of $X_2$.
3. Compute the conditional distribution of $X_1 \mid X_2 = 3$.
4. Compute the conditional variance $\text{Var}(X_1 \mid X_2 = 3)$. Is it smaller than $\text{Var}(X_1)$? Explain in one sentence.
5. Compute the conditional mean $\mathbb{E}[X_1 \mid X_2 = 3]$. Compare it to $\mathbb{E}[X_1]$.
6. Verify that the conditional distribution you computed is Gaussian with mean and variance given by the standard formulas:
   $$
   \mu_{1|2} = \mu_1 + \Sigma_{12} \Sigma_{22}^{-1} (x_2 - \mu_2), \quad
   \Sigma_{1|2} = \Sigma_{11} - \Sigma_{12} \Sigma_{22}^{-1} \Sigma_{21}.
   $$

**Further consideration:**

Now consider a second conditional computation: $X_2 \mid X_1 = 1$. Compute the mean and variance. Note that this is a *different* conditional distribution from the one above, even though the joint is the same. Explain briefly why the two conditionals are different.

<details>
<summary>Show solution</summary>

Given $\boldsymbol{\mu} = (1, 2)^\top$, $\Sigma = \begin{pmatrix} 3 & 1 \\ 1 & 4 \end{pmatrix}$.

**1. Marginal $X_1$**

The marginal of a jointly Gaussian is Gaussian with mean equal to the corresponding component of $\boldsymbol{\mu}$ and variance equal to the corresponding diagonal entry of $\Sigma$:
$$
X_1 \sim \mathcal{N}(1, 3).
$$

**2. Marginal $X_2$**

$$
X_2 \sim \mathcal{N}(2, 4).
$$

**3. Conditional $X_1 \mid X_2 = 3$**

Using the standard formulas:
$$
\mu_{1|2} = \mu_1 + \Sigma_{12} \Sigma_{22}^{-1} (x_2 - \mu_2).
$$
Here $\Sigma_{12} = 1$, $\Sigma_{22} = 4$, $x_2 = 3$, $\mu_2 = 2$:
$$
\mu_{1|2} = 1 + 1 \cdot \frac{1}{4} \cdot (3 - 2) = 1 + 0.25 = 1.25.
$$

$$
\Sigma_{1|2} = \Sigma_{11} - \Sigma_{12} \Sigma_{22}^{-1} \Sigma_{21} = 3 - 1 \cdot \frac{1}{4} \cdot 1 = 3 - 0.25 = 2.75.
$$

So
$$
X_1 \mid X_2 = 3 \sim \mathcal{N}(1.25, 2.75).
$$

**4. Conditional variance vs. marginal variance**

$\text{Var}(X_1) = 3$ and $\text{Var}(X_1 \mid X_2 = 3) = 2.75$. The conditional variance is **smaller** than the marginal variance. This is the general phenomenon: conditioning on $X_2$ provides information that reduces uncertainty about $X_1$ (because $X_1$ and $X_2$ are correlated). The reduction in variance is exactly $\Sigma_{12}^2 / \Sigma_{22} = 1/4 = 0.25$.

**5. Conditional mean vs. marginal mean**

$\mathbb{E}[X_1] = 1$ and $\mathbb{E}[X_1 \mid X_2 = 3] = 1.25$. The conditional mean shifts upward because $x_2 = 3 > \mu_2 = 2$, and the positive covariance ($1$) means that $X_1$ tends to be larger when $X_2$ is larger than its mean.

**6. Verify the conditional formulas**

The formulas used are standard results for multivariate Gaussians. To verify with the data: $\mu_{1|2} = 1.25$, and the formulas are exactly the ones stated. $\checkmark$

**Further consideration: $X_2 \mid X_1 = 1$**

$$
\mu_{2|1} = \mu_2 + \Sigma_{21} \Sigma_{11}^{-1} (x_1 - \mu_1) = 2 + 1 \cdot \frac{1}{3} \cdot (1 - 1) = 2.
$$
$$
\Sigma_{2|1} = \Sigma_{22} - \Sigma_{21} \Sigma_{11}^{-1} \Sigma_{12} = 4 - 1 \cdot \frac{1}{3} \cdot 1 = 4 - \frac{1}{3} = \frac{11}{3} \approx 3.667.
$$

So $X_2 \mid X_1 = 1 \sim \mathcal{N}(2, 11/3)$.

**Why the two conditionals differ:** The conditional distributions are different because they condition on different variables and different observed values. The conditional mean depends on the observed value and the covariance, while the conditional variance depends on which variable is conditioned on:

$$
\operatorname{Var}(X_1\mid X_2)
=3-\frac{1^2}{4}=2.75,
$$

$$
\operatorname{Var}(X_2\mid X_1)
=4-\frac{1^2}{3}=\frac{11}{3}.
$$

These differ because the denominators are the marginal variances $\Sigma_{22}=4$ and $\Sigma_{11}=3$, which are unequal.

</details>

---

## Section 6: Estimation - MLE and MAP

### Q13. Maximum Likelihood for Bernoulli

**ID:** `M-02-13`  
**Difficulty:** Advanced

Let $X_1, \ldots, X_n$ be i.i.d. Bernoulli random variables with unknown parameter $p \in [0, 1]$, so that each has PMF $P(X_i = 1) = p$ and $P(X_i = 0) = 1 - p$.

1. Write the likelihood $L(p) = P(X_1 = x_1, \ldots, X_n = x_n; p)$.
2. Simplify the likelihood using $k = \sum_i x_i$ (the number of successes) and $n - k$ (the number of failures).
3. Write the log-likelihood $\ell(p) = \log L(p)$.
4. Take the derivative $d\ell/dp$ and set it to zero to find the MLE $\hat{p}$.
5. Verify that $\hat{p} = k/n$ is a maximum by checking that the second derivative is negative.
6. Evaluate the MLE for $k = 7$, $n = 10$.

**Further consideration:**

Compute the MLE for $k = 0$ and for $k = n$. What do these edge cases illustrate about MLE and the problem of zero-count events? How might a Bayesian (MAP) approach with a Beta prior $\text{Beta}(\alpha, \beta)$ alter the estimate in those edge cases? (You may state the MAP formula without deriving it.)

<details>
<summary>Show solution</summary>

**1. Likelihood**

$$
L(p) = P(X_1 = x_1, \ldots, X_n = x_n; p) = \prod_{i=1}^{n} p^{x_i} (1 - p)^{1 - x_i}.
$$

**2. Simplified likelihood**

Let $k = \sum_i x_i$ be the number of successes. Then there are $k$ factors of $p$ and $n - k$ factors of $(1 - p)$:
$$
L(p) = p^k (1 - p)^{n - k}.
$$

**3. Log-likelihood**

$$
\ell(p) = \log L(p) = k \log p + (n - k) \log(1 - p).
$$

**4. Derivative and MLE**

$$
\frac{d\ell}{dp} = \frac{k}{p} - \frac{n - k}{1 - p}.
$$

Set to zero:
$$
\frac{k}{p} = \frac{n - k}{1 - p} \quad \Rightarrow \quad k(1 - p) = (n - k)p \quad \Rightarrow \quad k - kp = np - kp \quad \Rightarrow \quad k = np.
$$

Solving: $\hat{p} = k/n$.

**5. Second derivative check**

$$
\frac{d^2\ell}{dp^2} = -\frac{k}{p^2} - \frac{n - k}{(1 - p)^2} < 0
$$
for $p \in (0, 1)$ and $0 < k < n$. (At the boundaries, special care is needed; see further consideration.) So $\hat{p} = k/n$ is a maximum.

**6. MLE for $k = 7$, $n = 10$**

$$
\hat{p} = \frac{7}{10} = 0.7.
$$

**Further consideration: edge cases**

For $k = 0$: $\hat{p} = 0/n = 0$. The MLE is $0$, meaning the model concludes that the event has zero probability. This is a problem: **zero-count events are assigned zero probability**, which is incompatible with future observations of the event.

For $k = n$: $\hat{p} = n/n = 1$. Similarly, the MLE assigns probability $1$ to the event.

**MAP with a Beta prior.** With prior $p \sim \text{Beta}(\alpha, \beta)$, the likelihood is proportional to $p^k (1-p)^{n-k}$, and the prior is proportional to $p^{\alpha-1} (1-p)^{\beta-1}$. The posterior is $\text{Beta}(\alpha + k, \beta + n - k)$, When the posterior distribution has an interior mode (i.e., $\alpha+k>1$ and $\beta+n-k>1$), the MAP estimate is:
$$
\hat{p}_{\text{MAP}} = \frac{\alpha + k - 1}{\alpha + \beta + n - 2}.
$$

For $k = 0$ and $\alpha = \beta = 1$ (uniform prior), this gives $\hat{p} = 0 / (n) = 0$ - still zero. But for $\alpha, \beta > 1$ (e.g., $\alpha = \beta = 2$), the estimate is positive even with zero observations. This smooths out the zero-count problem. The MAP with an informative prior avoids the degenerate zero probability of MLE.

</details>

---

### Q14. Maximum Likelihood for Gaussian and MAP with a Prior

**ID:** `M-02-14`  
**Difficulty:** Advanced

**Part A. MLE for Gaussian mean.** Let $X_1, \ldots, X_n$ be i.i.d. $\mathcal{N}(\mu, \sigma^2)$ with $\sigma^2$ **known** and $\mu$ unknown.

1. Write the log-likelihood $\ell(\mu)$.
2. Take the derivative with respect to $\mu$ and set it to zero.
3. Solve for the MLE $\hat{\mu}$.
4. Show that $\hat{\mu} = \bar{x} = \frac{1}{n}\sum_i x_i$, the sample mean.
5. Evaluate $\hat{\mu}$ for the data $\{1, 2, 4, 5\}$.

**Part B. MAP with a Gaussian prior.** Now place a Gaussian prior $\mu \sim \mathcal{N}(0, \tau^2)$ on the mean.

1. Write the MAP objective as $\log p(X \mid \mu) + \log p(\mu)$.
2. Take the derivative with respect to $\mu$ and set it to zero.
3. Solve for the MAP estimator $\hat{\mu}_{\text{MAP}}$.
4. Show that $\hat{\mu}_{\text{MAP}} = \frac{n \tau^2}{n \tau^2 + \sigma^2} \bar{x}$. This is a *shrinkage* estimator: it shrinks the MLE toward the prior mean $0$.
5. Evaluate $\hat{\mu}_{\text{MAP}}$ for the data $\{1, 2, 4, 5\}$, with $\sigma^2 = 1$ and $\tau^2 = 4$.

**Further consideration:**

Show that as $n \to \infty$ (with $\sigma^2, \tau^2$ fixed), $\hat{\mu}_{\text{MAP}} \to \hat{\mu}_{\text{MLE}}$. Interpret this result: as we collect more data, the prior matters less. Conversely, as $n \to 0$, $\hat{\mu}_{\text{MAP}} \to 0$. What does this imply about the role of the prior with no data?

<details>
<summary>Show solution</summary>

**Part A. MLE for Gaussian mean (variance known)**

**1. Log-likelihood**

The Gaussian PDF is $p(x_i \mid \mu) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\!\left(-\frac{(x_i - \mu)^2}{2\sigma^2}\right)$. So
$$
\ell(\mu) = \sum_{i=1}^{n} \log p(x_i \mid \mu) = -\frac{n}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_{i=1}^{n} (x_i - \mu)^2.
$$

**2. Derivative**

$$
\frac{d\ell}{d\mu} = -\frac{1}{2\sigma^2} \sum_{i=1}^{n} 2(x_i - \mu)(-1) = \frac{1}{\sigma^2}\sum_{i=1}^{n}(x_i - \mu).
$$

Set to zero:
$$
\sum_{i=1}^{n} (x_i - \mu) = 0 \quad \Rightarrow \quad \sum_i x_i = n\mu \quad \Rightarrow \quad \hat{\mu} = \frac{1}{n}\sum_i x_i = \bar{x}.
$$

**3. MLE**

$$
\hat{\mu} = \bar{x}.
$$

**4. Sample mean**

The MLE is the sample mean - a result consistent with the general pattern that the MLE for a location parameter is the empirical average.

**5. $\hat{\mu}$ for data $\{1, 2, 4, 5\}$**

$$
\bar{x} = \frac{1 + 2 + 4 + 5}{4} = \frac{12}{4} = 3.
$$

**Part B. MAP with Gaussian prior**

**1. MAP objective**

Prior: $\mu \sim \mathcal{N}(0, \tau^2)$, so
$$
\log p(\mu) = -\frac{1}{2\tau^2}\mu^2 + C_1.
$$

The MAP objective is:
$$
\log p(X \mid \mu) + \log p(\mu) = -\frac{1}{2\sigma^2}\sum_i (x_i - \mu)^2 - \frac{1}{2\tau^2}\mu^2 + C_2.
$$

**2. Derivative**

$$
\frac{d}{d\mu}\left[-\frac{1}{2\sigma^2}\sum_i (x_i - \mu)^2 - \frac{1}{2\tau^2}\mu^2\right] = \frac{1}{\sigma^2}\sum_i (x_i - \mu) - \frac{1}{\tau^2}\mu.
$$

Set to zero:
$$
\frac{n\bar{x} - n\mu}{\sigma^2} - \frac{\mu}{\tau^2} = 0.
$$

**3. Solve for $\hat{\mu}_{\text{MAP}}$**

Multiply both sides by $\sigma^2 \tau^2$:
$$
\tau^2(n\bar{x} - n\mu) - \sigma^2 \mu = 0.
$$
$$
n \tau^2 \bar{x} - n \tau^2 \mu - \sigma^2 \mu = 0.
$$
$$
n \tau^2 \bar{x} = (n \tau^2 + \sigma^2) \mu.
$$
$$
\hat{\mu}_{\text{MAP}} = \frac{n \tau^2}{n \tau^2 + \sigma^2} \bar{x}.
$$

**4. Shrinkage form**

Let $\lambda = \sigma^2 / \tau^2 \ge 0$. Then
$$
\hat{\mu}_{\text{MAP}} = \frac{n}{n + \lambda} \bar{x}.
$$

This is the **shrinkage estimator**: it shrinks the MLE $\bar{x}$ toward the prior mean (here $0$), with shrinkage factor $\frac{n}{n + \lambda} < 1$.

**5. Numerical evaluation**

Data $\{1, 2, 4, 5\}$, so $n = 4$, $\bar{x} = 3$. $\sigma^2 = 1$, $\tau^2 = 4$.

$$
\hat{\mu}_{\text{MAP}} = \frac{4 \cdot 4}{4 \cdot 4 + 1} \cdot 3 = \frac{16}{17} \cdot 3 = \frac{48}{17} \approx 2.824.
$$

The MAP estimate (2.824) is shrunk toward zero relative to the MLE (3).

**Further consideration: limits**

As $n \to \infty$ (with $\sigma^2, \tau^2$ fixed):
$$
\frac{n \tau^2}{n \tau^2 + \sigma^2} = \frac{\tau^2}{\tau^2 + \sigma^2/n} \to \frac{\tau^2}{\tau^2 + 0} = 1.
$$
So $\hat{\mu}_{\text{MAP}} \to \bar{x} = \hat{\mu}_{\text{MLE}}$. As data grows, the likelihood dominates the prior - a familiar statistical property.

As $n \to 0$:
$$
\frac{n \tau^2}{n \tau^2 + \sigma^2} \to 0.
$$
So $\hat{\mu}_{\text{MAP}} \to 0$ (the prior mean). With no data, the prior completely determines the estimate. This illustrates the Bayesian principle: the prior dominates when data is scarce, and the likelihood dominates when data is abundant.

</details>

---

## Section 7: Inequalities and Limit Theorems

### Q15. Jensen's Inequality and Sample Mean Variance

**ID:** `M-02-15`  
**Difficulty:** Advanced

**Part A. Jensen's inequality.** Jensen's inequality states that for a convex function $f$ and a random variable $X$:

$$
f(\mathbb{E}[X]) \le \mathbb{E}[f(X)].
$$

1. Verify Jensen's inequality for the convex function $f(x) = x^2$ and a random variable $X$ with $\mathbb{E}[X] = 2$ and $\text{Var}(X) = 3$. That is, compute both $f(\mathbb{E}[X])$ and $\mathbb{E}[f(X)]$ and check the inequality.

2. Now consider the convex function $f(x) = -\log(x)$ and a discrete random variable $X$ taking values $0.5$ and $2$ with equal probability. Compute $\mathbb{E}[X]$, $f(\mathbb{E}[X])$, and $\mathbb{E}[f(X)]$, and verify Jensen's inequality.

3. What does Jensen's inequality imply about the relationship between the arithmetic mean and the geometric mean (AM-GM) for two positive numbers? State briefly.

**Part B. Sample mean variance.** Let $X_1, \ldots, X_n$ be i.i.d. with mean $\mu$ and variance $\sigma^2$. The sample mean is $\bar{X}_n = \frac{1}{n}\sum_{i=1}^{n} X_i$.

1. Show that $\mathbb{E}[\bar{X}_n] = \mu$.
2. Show that $\text{Var}(\bar{X}_n) = \sigma^2 / n$.
3. Compute $\text{Var}(\bar{X}_n)$ for $n = 100$ and $\sigma^2 = 4$. What is the standard error (the square root of the variance of $\bar{X}_n$)?
4. State the law of large numbers in one sentence and explain how your answer to **part B.2** is consistent with it.

**Further consideration:**

For the same data-generating process, let $S_n = \sum_{i=1}^{n} X_i$ (the *sum*, not the mean). Show that $\text{Var}(S_n) = n \sigma^2$. Compare the growth rates of $\text{Var}(\bar{X}_n)$ and $\text{Var}(S_n)$ as $n$ increases. What does this tell you about why averaging reduces noise while summing does not?

<details>
<summary>Show solution</summary>

**Part A. Jensen's inequality**

**1. $f(x) = x^2$**

$f$ is convex (its second derivative is $2 > 0$). Jensen states $f(\mathbb{E}[X]) \le \mathbb{E}[f(X)]$.

With $\mathbb{E}[X] = 2$, $\text{Var}(X) = 3$:

- $f(\mathbb{E}[X]) = (2)^2 = 4$.
- $\mathbb{E}[f(X)] = \mathbb{E}[X^2] = \text{Var}(X) + (\mathbb{E}[X])^2 = 3 + 4 = 7$.

Check: $4 \le 7$. $\checkmark$ The gap is exactly $\text{Var}(X) = 3$.

**2. $f(x) = -\log(x)$**

$f$ is convex on $(0, \infty)$ because $f''(x) = 1/x^2 > 0$.

$X$ takes values $0.5$ and $2$ with probability $1/2$ each.

- $\mathbb{E}[X] = 0.5 \cdot (1/2) + 2 \cdot (1/2) = 0.25 + 1 = 1.25$.
- $f(\mathbb{E}[X]) = -\log(1.25) \approx -0.2231$.
- $\mathbb{E}[f(X)] = \frac{1}{2}(-\log 0.5) + \frac{1}{2}(-\log 2) = \frac{1}{2}(\log 2) + \frac{1}{2}(-\log 2) = 0$.

Check: $-0.2231 \le 0$. $\checkmark$

**3. AM-GM**

For two positive numbers $a, b$, the arithmetic mean is $(a+b)/2$ and the geometric mean is $\sqrt{ab}$. Apply Jensen to $f(x) = -\log(x)$ with $X$ taking $a$ and $b$ with probability $1/2$:
$$
f(\mathbb{E}[X]) \le \mathbb{E}[f(X)] \quad \Rightarrow \quad -\log\!\left(\frac{a + b}{2}\right) \le -\frac{1}{2}(\log a + \log b) = -\log\sqrt{ab}.
$$

Multiplying by $-1$ reverses the inequality:
$$
\log\!\left(\frac{a+b}{2}\right) \ge \log\sqrt{ab} \quad \Rightarrow \quad \frac{a+b}{2} \ge \sqrt{ab}.
$$

This is exactly the AM-GM inequality. Jensen's inequality for $-\log$ generalizes AM-GM.

**Part B. Sample mean variance**

**1. Show $\mathbb{E}[\bar{X}_n] = \mu$**

$$
\mathbb{E}[\bar{X}_n] = \mathbb{E}\!\left[\frac{1}{n}\sum_i X_i\right] = \frac{1}{n}\sum_i \mathbb{E}[X_i] = \frac{1}{n} \cdot n\mu = \mu. \quad \checkmark
$$

**2. Show $\text{Var}(\bar{X}_n) = \sigma^2 / n$**

Since $X_1, \ldots, X_n$ are i.i.d., they are uncorrelated, so $\text{Cov}(X_i, X_j) = 0$ for $i \ne j$. Then
$$
\text{Var}\!\left(\frac{1}{n}\sum_i X_i\right) = \frac{1}{n^2}\text{Var}\!\left(\sum_i X_i\right) = \frac{1}{n^2}\sum_i \text{Var}(X_i) = \frac{1}{n^2} \cdot n\sigma^2 = \frac{\sigma^2}{n}. \quad \checkmark
$$

**3. Numerical: $n = 100$, $\sigma^2 = 4$**

$$
\text{Var}(\bar{X}_n) = \frac{4}{100} = 0.04.
$$

Standard error: $\sqrt{0.04} = 0.2$.

**4. Law of large numbers**

The law of large numbers states that as $n \to \infty$, the sample mean $\bar{X}_n$ converges in probability (or almost surely) to the population mean $\mu$. Our answer to **part B.2** supports this: $\text{Var}(\bar{X}_n) = \sigma^2 / n \to 0$ as $n \to \infty$. Since $\mathbb{E}[\bar{X}_n] = \mu$ and its variance goes to zero, $\bar{X}_n \to \mu$ in probability.

**Further consideration: sum vs. mean variance**

$S_n = \sum_{i=1}^{n} X_i$.

By the variance addition rule (independence):
$$
\text{Var}(S_n) = \sum_{i=1}^{n} \text{Var}(X_i) = n \sigma^2.
$$

Growth rates:

- $\text{Var}(\bar{X}_n) = \sigma^2/n \to 0$ as $n \to \infty$.
- $\text{Var}(S_n) = n \sigma^2 \to \infty$ as $n \to \infty$.

Averaging reduces noise because the averaging by $1/n$ shrinks the variance by $1/n^2$, offsetting the linear growth of the sum's variance. Summing does not reduce noise because the fluctuations of individual terms add up rather than cancel. This is why we use the sample *mean* to estimate $\mu$ and not the sample sum.

</details>

---

## References and Further Reading

1. **Mathematics for Machine Learning** - Deisenroth, Faisal, and Ong:  
   <https://mml-book.github.io/>

2. **Introduction to Probability** - Bertsekas and Tsitsiklis:  
   <https://www.probabilitycourse.com/>

3. **Pattern Recognition and Machine Learning** - Christopher Bishop:  
   <https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/>

4. **Deep Learning** - Goodfellow, Bengio, and Courville:  
   <https://www.deeplearningbook.org/>

5. **The Matrix Calculus You Need For Deep Learning** - Terence Parr and Jeremy Howard:  
   <https://explained.ai/matrix-calculus/>
