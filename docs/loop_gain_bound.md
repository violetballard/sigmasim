# A bound on the dependence a loop leaves behind

This note gives the full derivation of the bound in Section 4.3 of *Claiming Context in Causal Discovery*. The code that goes with it is `src/sigmasim/loop_information.py` and `experiments/loop_information.py`.

## Setup

Take one loop of $L$ variables, $v_1$ to $v_L$, in which each variable feeds the next and the last feeds the first. The links have slopes no larger than 1 in size, and the noise is additive and independent. One outside parent, $A$, enters the first node, and the other, $C$, enters node $m$, with $m \neq 1$. Write $s_k$ for the total input to node $k$, so that

$$v_k = f(s_k) + e_k, \qquad s_k = w_k v_{k-1} + (\text{outside parent, if any}), \qquad |f'| \le 1.$$

Let $G = |w_1 w_2 \cdots w_L|$ be the loop gain, with $G < 1$.

## The only tie between A and C

Changing variables from the noise to the loop multiplies the density by a determinant. For a single loop that determinant is

$$\det(I - M) = 1 - \prod_{k=1}^{L} w_k f'(s_k).$$

Given the loop, $s_1$ depends only on $A$, $s_m$ depends only on $C$, and the other inputs are fixed. The density of $A$ and $C$ given the loop is therefore

$$p(a, c \mid v) \propto g(a)\, h(c)\, J(a, c), \qquad J(a, c) = 1 - \kappa\, f'(s_1) f'(s_m), \qquad |\kappa| \le G,$$

where $g$ collects the terms in $a$ and $h$ the terms in $c$. With linear links the slopes are constant, so $J$ is constant, and $A$ and $C$ are independent given the loop, as d-separation says. With nonlinear links $J$ varies, but it stays between $1 - G$ and $1 + G$.

## The bound

Let $Q$ be the distribution proportional to $g(a)h(c)$, under which $A$ and $C$ are independent. Mutual information is the smallest divergence from any distribution of that kind, so

$$I(A; C \mid v) \le \mathrm{KL}(p \,\|\, Q) \le \log \frac{\mathbb{E}_Q[J^2]}{(\mathbb{E}_Q[J])^2} \le \log \frac{((1-G) + (1+G))^2}{4(1-G)(1+G)} = -\log(1 - G^2).$$

The second step is Jensen's inequality and the third is Kantorovich's. The bound holds at every value of the loop, and so on average, whatever the densities of the noise and the outside parents.

By Pinsker's inequality it also limits every test. With $n$ rows and an average dependence of $I$ nats, no test of this independence at level $\alpha$ has power above $\alpha + \sqrt{nI/2}$.

## The dependence itself, and an ideal test

The bound is a ceiling. `loop_information.dependence` computes the actual value by integrating the density over $A$ and $C$ at 3,000 equilibrium draws of each loop. It is zero for linear loops, and in simulated rows the average log density ratio agrees with it (`tests/test_loop_information.py`).

The power of a likelihood-ratio test that knows the model is approximated by treating its statistic as normal with mean $nI$ or $-nI$ and variance $2nI$. Simulating that test in four settings gave powers of 1.00, 1.00, 0.60, and 0.03 where the approximation gives 1.00, 1.00, 0.47, and 0.05. No researcher has such a test. It shows what the data contain, not what an analysis could recover.

At a gain of 0.5, splitting the gain unevenly across the links lowered the dependence by 4 to 14 percent. Going from two nodes to five at the same gain lowered it by 83 percent with sine links and by 92 percent with tanh links. Gain sets the ceiling, and length and curvature set how far below it the dependence falls.
